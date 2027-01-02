"""Stage 5 Clean-Anchored DRFM & Multi-Step AR Fine-Tuning for RegionalFlash v7.

Ported from FlashNet v2 v2.2 (`flashnet_v2/train_ar.py`) and unified with RegionalFlash's
multimodal (`CERRA + SatWeave + OPERA Radar + sparse METAR`) pipeline:

  1. `diff_flow` (DEFAULT — Clean-Anchored Differentiable Rollout Flow Matching, DRFM):
       - Unrolls `K - 1` consecutive 3h steps in a single differentiable forward pass at
         high-noise `t_s ~ U(diff_t_min, 1.0)` (default `0.5`) using gradient checkpointing
         with explicit per-step tensor arguments (ZERO Python loop closures!).
       - Feeds predictions forward via differentiable on-manifold AR projection AND updates
         `past_tendency = compute_past_tendency(cur_g, prev_g, ...)` dynamically at every step.
       - Supervises step `K - 1` (plus optional intermediate steps `0..K-2` at zero extra forward
         cost) with full Rectified Flow `v-loss` + modality-matched `fv-loss`.
       - Mixes a **50% Clean-Context Full-`t` Anchor (`--clean-anchor-weight 0.5`)** on step 0
         across `t in (0.005, 1.0]` (`8%` exact `t = 1.0`) so low-`t` sharpness stays locked
         while the AR branch suppresses multi-step precipitation/storm dissipation and drift.
  2. `flow_rollout`:
       - Rolls EMA model `K - 1` steps under `no_grad` with fast Heun/Euler ODE and supervises
         every step `0..K-1` with full Rectified Flow `v-loss` + `fv-loss`.
  3. `strata_det` / `joint_strata_flow` (legacy):
       - Preserved for backwards-compatible STRATA deterministic Huber ablations.

Supports `LocalDomainRegionalFlash` (`--local-window`), `NorMuon` + `WSD (1 - sqrt)` schedule,
`miniwx` CERRA channel weights, `PastTendencyEmbed`, and gradient accumulation (`--grad-accum`).
"""

from __future__ import annotations

import argparse
import copy
import logging
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader

from . import config
from .dataset import (
    ObsNormProfile,
    RegionalFlashSequenceDataset,
    get_norm_profile,
    load_cerra_delta_scale,
    seed_worker,
)
from .flow import (
    C_CERRA,
    C_GRID,
    C_METAR,
    C_SAT,
    _build_grid_residual_mask,
    _build_metar_residual_mask,
    _expand_grid_delta_scale,
    _expand_metar_delta_scale,
    _focal_log_freq_loss,
    _sample_flow_time,
    append_flow_time,
    compute_past_tendency,
    project_ar_feedback,
    sample_next_step,
    structured_gaussian_noise,
    trainer_step,
)
from .local_domain import LocalDomainRegionalFlash
from .model import (
    RegionalFlashJiT3D,
    infer_air_attn_heads,
    infer_fused_swiglu,
    infer_metar_head_type,
    infer_past_tendency_channels,
    infer_solar_2d_channels,
    infer_use_q_gain,
)
from .optim import build_optimizer, lr_multiplier, set_lr_multiplier
from .solar import N_SOLAR_2D_CHANNELS
from .train import _disable_thp_linux, build_cerra_channel_weights, compute_fv_lambda, update_ema

log = logging.getLogger(__name__)


def _huber_frame_loss(
    pred_g: torch.Tensor,
    pred_m: torch.Tensor,
    gt_g: torch.Tensor,
    gt_m: torch.Tensor,
    sat_m: torch.Tensor,
    rad_m: torch.Tensor,
    met_m: torch.Tensor,
    cerra_ch_weights: torch.Tensor | None,
    huber_delta: float,
    sat_loss_weight: float,
    radar_loss_weight: float,
    metar_loss_weight: float,
    metar_count_denom: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Channel-normalized Huber loss on a single rollout frame `(pred_g, pred_m)` vs ground truth."""
    cerra_err = F.huber_loss(pred_g[:, :C_CERRA], gt_g[:, :C_CERRA], reduction="none", delta=huber_delta)
    cerra_per_ch = cerra_err.mean(dim=(0, 2, 3))
    loss_cerra = (cerra_per_ch * cerra_ch_weights).mean() if cerra_ch_weights is not None else cerra_per_ch.mean()

    if sat_loss_weight > 0.0:
        sat_err = F.huber_loss(pred_g[:, C_CERRA : C_CERRA + C_SAT], gt_g[:, C_CERRA : C_CERRA + C_SAT], reduction="none", delta=huber_delta)
        loss_sat = (sat_err * sat_m).sum() / (sat_m.sum() * C_SAT).clamp(min=1.0)
    else:
        with torch.no_grad():
            sat_err = F.huber_loss(pred_g[:, C_CERRA : C_CERRA + C_SAT].detach(), gt_g[:, C_CERRA : C_CERRA + C_SAT], reduction="none", delta=huber_delta)
            loss_sat = (sat_err * sat_m).sum() / (sat_m.sum() * C_SAT).clamp(min=1.0)

    if radar_loss_weight > 0.0:
        rad_err = F.huber_loss(pred_g[:, C_CERRA + C_SAT :], gt_g[:, C_CERRA + C_SAT :], reduction="none", delta=huber_delta)
        loss_radar = (rad_err * rad_m).sum() / rad_m.sum().clamp(min=1.0)
    else:
        with torch.no_grad():
            rad_err = F.huber_loss(pred_g[:, C_CERRA + C_SAT :].detach(), gt_g[:, C_CERRA + C_SAT :], reduction="none", delta=huber_delta)
            loss_radar = (rad_err * rad_m).sum() / rad_m.sum().clamp(min=1.0)

    if metar_loss_weight > 0.0:
        met_err = F.huber_loss(pred_m, gt_m, reduction="none", delta=huber_delta)
        n_i = met_m[:, :1].sum(dim=(1, 2, 3))
        cnt_ic = met_m.sum(dim=(2, 3)).clamp(min=1.0)
        loss_metar = (((met_err * met_m).sum(dim=(2, 3)) / cnt_ic) * (n_i / float(metar_count_denom))[:, None]).mean()
    else:
        with torch.no_grad():
            met_err = F.huber_loss(pred_m.detach(), gt_m, reduction="none", delta=huber_delta)
            n_i = met_m[:, :1].sum(dim=(1, 2, 3))
            cnt_ic = met_m.sum(dim=(2, 3)).clamp(min=1.0)
            loss_metar = (((met_err * met_m).sum(dim=(2, 3)) / cnt_ic) * (n_i / float(metar_count_denom))[:, None]).mean()

    total = loss_cerra
    if sat_loss_weight > 0.0:
        total = total + sat_loss_weight * loss_sat
    if radar_loss_weight > 0.0:
        total = total + radar_loss_weight * loss_radar
    if metar_loss_weight > 0.0:
        total = total + metar_loss_weight * loss_metar

    metrics = {
        "loss": float(total.detach().item()),
        "loss_cerra": float(loss_cerra.detach().item()),
        "loss_sat": float(loss_sat.detach().item()),
        "loss_radar": float(loss_radar.detach().item()),
        "loss_metar": float(loss_metar.detach().item()),
    }
    return total, metrics


def build_metar_channel_weights(
    device: torch.device,
    t2m_weight: float = 1.0,
) -> torch.Tensor | None:
    """Mean-normalized per-channel METAR weights (`ch 0 = tmpc`), or `None` when uniform."""
    w0 = float(t2m_weight)
    if abs(w0 - 1.0) < 1e-6:
        return None
    w = torch.ones(C_METAR, device=device, dtype=torch.float32)
    w[0] = max(w0, 1e-3)
    return w / w.mean()


def _rf_xpred_loss(
    pred_grid: torch.Tensor,
    pred_metar: torch.Tensor,
    x0_grid: torch.Tensor,
    x0_metar: torch.Tensor,
    t_4d: torch.Tensor,
    sat_m: torch.Tensor,
    rad_m: torch.Tensor,
    met_m: torch.Tensor,
    cerra_ch_weights: torch.Tensor | None,
    has_tendency_norm: bool,
    metar_loss_weight: float = 1.0,
    metar_ch_weights: torch.Tensor | None = None,
    sat_loss_weight: float | None = None,
    radar_loss_weight: float = 0.25,
    metar_count_denom: float = 15.0,
    fv_lambda: float = 0.0,
    fv_cerra_scale: float = 0.0,
    fv_radar_scale: float = 0.0,
    fv_alpha: float = 10.0,
    fv_scale: float = 0.4,
    time_sampler: str = "uniform",
) -> tuple[torch.Tensor, dict[str, float]]:
    """Rectified Flow x-prediction loss (v-loss + modality-matched fv-loss) matching `flow.trainer_step`."""
    _, _, H, W = pred_grid.shape
    t_floor = 0.05 if time_sampler == "logit_normal" else 1e-2
    w_t = (1.0 / (t_4d + t_floor) ** 2).clamp(0.9, 10.0)

    pred_cerra = pred_grid[:, :C_CERRA]
    tgt_cerra = x0_grid[:, :C_CERRA]
    cerra_err = w_t * (pred_cerra - tgt_cerra) ** 2
    cerra_per_ch = cerra_err.mean(dim=(0, 2, 3))
    loss_cerra = (cerra_per_ch * cerra_ch_weights).mean() if cerra_ch_weights is not None else cerra_per_ch.mean()

    pred_sat = pred_grid[:, C_CERRA : C_CERRA + C_SAT]
    tgt_sat = x0_grid[:, C_CERRA : C_CERRA + C_SAT]
    sat_err = w_t * (pred_sat - tgt_sat) ** 2
    loss_sat = (sat_err * sat_m).sum() / (sat_m.sum() * C_SAT).clamp(min=1.0)

    pred_rad = pred_grid[:, C_CERRA + C_SAT :]
    tgt_rad = x0_grid[:, C_CERRA + C_SAT :]
    rad_err = w_t * (pred_rad - tgt_rad) ** 2
    loss_radar = (rad_err * rad_m).sum() / rad_m.sum().clamp(min=1.0)

    lam = max(0.0, min(1.0, float(fv_lambda)))
    lam_c = lam * max(0.0, min(1.0, float(fv_cerra_scale)))
    lam_r = lam * max(0.0, min(1.0, float(fv_radar_scale)))
    f_cerra = (
        _focal_log_freq_loss(pred_cerra, tgt_cerra, w_t, mask=None, ch_weights=cerra_ch_weights, alpha=fv_alpha, scale=fv_scale)
        if lam_c > 0.0 else loss_cerra.new_zeros(())
    )
    f_sat = (
        _focal_log_freq_loss(pred_sat, tgt_sat, w_t, mask=sat_m, ch_weights=None, alpha=fv_alpha, scale=fv_scale)
        if lam > 0.0 else loss_sat.new_zeros(())
    )
    f_radar = (
        _focal_log_freq_loss(pred_rad, tgt_rad, w_t, mask=rad_m, ch_weights=None, alpha=fv_alpha, scale=fv_scale)
        if lam_r > 0.0 else loss_radar.new_zeros(())
    )

    met_err = w_t * (pred_metar - x0_metar) ** 2
    mcw = (
        metar_ch_weights.to(device=met_err.device, dtype=met_err.dtype)
        if metar_ch_weights is not None else None
    )
    if metar_count_denom > 0:
        area_scale = float(H * W) / float(config.PATCH_SIZE * config.PATCH_SIZE)
        n_i = met_m[:, :1].sum(dim=(1, 2, 3))
        count_factor = n_i / (float(metar_count_denom) * area_scale)
        cnt_ic = met_m.sum(dim=(2, 3)).clamp(min=1.0)
        patch_mean_ic = (met_err * met_m).sum(dim=(2, 3)) / cnt_ic
        if mcw is not None:
            patch_mean_ic = patch_mean_ic * mcw[None, :]
        loss_metar = (patch_mean_ic * count_factor[:, None]).mean()
    else:
        w_m = met_m * mcw.view(1, C_METAR, 1, 1) if mcw is not None else met_m
        loss_metar = (met_err * w_m).sum() / w_m.sum().clamp(min=1.0)

    eff_sat_w = (1.2 if has_tendency_norm else 0.35) if sat_loss_weight is None else float(sat_loss_weight)
    cerra_loss = ((1.0 - lam_c) * loss_cerra + lam_c * f_cerra) if lam_c > 0.0 else loss_cerra
    sat_loss = ((1.0 - lam) * loss_sat + lam * f_sat) if lam > 0.0 else loss_sat
    radar_loss = ((1.0 - lam_r) * loss_radar + lam_r * f_radar) if lam_r > 0.0 else loss_radar
    total = cerra_loss + eff_sat_w * sat_loss + radar_loss_weight * radar_loss + metar_loss_weight * loss_metar
    metrics = {
        "loss": float(total.detach().item()),
        "loss_cerra": float(loss_cerra.detach().item()),
        "loss_sat": float(loss_sat.detach().item()),
        "loss_radar": float(loss_radar.detach().item()),
        "loss_metar": float(loss_metar.detach().item()),
        "f_sat": float(f_sat.detach().item()),
    }
    return total, metrics


def _strata_det_step(
    model: torch.nn.Module,
    batch: dict[str, torch.Tensor],
    device: torch.device,
    k_steps: int,
    cerra_ch_weights: torch.Tensor | None = None,
    huber_delta: float = 1.0,
    sat_loss_weight: float = 0.35,
    radar_loss_weight: float = 0.25,
    metar_loss_weight: float = 1.0,
    metar_count_denom: float = 8.0,
    cerra_delta_scale: torch.Tensor | None = None,
    metar_delta_scale: torch.Tensor | None = None,
    norm_profile: ObsNormProfile | None = None,
    supervise_all_steps: bool = True,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Differentiable K-step deterministic rollout with Huber loss on all steps `1..K` (or final step only)."""
    prof = norm_profile or get_norm_profile("v3")
    sat_lo, sat_hi = prof.sat_clip
    rad_lo, rad_hi = prof.radar_clip
    met_lo, met_hi = prof.metar_clip
    grid_seq = batch["grid_seq"].to(device, non_blocking=True)
    metar_seq = batch["metar_seq"].to(device, non_blocking=True)
    sat_m_seq = batch["sat_mask_seq"].to(device, non_blocking=True)
    rad_m_seq = batch["radar_mask_seq"].to(device, non_blocking=True)
    met_m_seq = batch["metar_mask_seq"].to(device, non_blocking=True)
    static = batch["static"].to(device, non_blocking=True)
    landcover = batch["landcover"].to(device, non_blocking=True) if "landcover" in batch else None
    solar_2d_seq = batch["solar_2d_seq"].to(device, non_blocking=True) if "solar_2d_seq" in batch else None
    past_tend_0 = batch["past_tendency"].to(device, non_blocking=True) if "past_tendency" in batch else None
    g_cond_seq = batch["global_cond_seq"].to(device, non_blocking=True)

    B = grid_seq.shape[0]
    g_rmask = _build_grid_residual_mask(device)
    m_rmask = _build_metar_residual_mask(device)
    g_scale = _expand_grid_delta_scale(cerra_delta_scale, device, grid_seq.dtype, unbatched=False)
    m_scale = _expand_metar_delta_scale(metar_delta_scale, device, metar_seq.dtype, unbatched=False)

    cur_g = grid_seq[:, 0]
    cur_m = metar_seq[:, 0]
    cur_pt = past_tend_0
    met_m0 = met_m_seq[:, 0].bool()
    met_any0 = met_m0.any(dim=1, keepdim=True).float()

    zeros_g = torch.zeros_like(cur_g)
    zeros_m = torch.zeros_like(cur_m)
    t_one = torch.ones((B, 1), device=device, dtype=g_cond_seq.dtype)

    def _one_step(g_in, m_in, sm_c, sm_t, rm_c, rm_t, gc_base, sol_s, pt_s):
        f0 = torch.cat([g_in, m_in, sm_c, rm_c, met_any0, static], dim=1)
        f1 = torch.cat([zeros_g, zeros_m, sm_t, rm_t, met_any0, static], dim=1)
        x_in = torch.stack([f0, f1], dim=2)
        gc = append_flow_time(gc_base, t_one)
        x0_g, x0_m = model(
            x_in, gc, m_in, zeros_m, met_any0, static,
            landcover=landcover, solar_2d=sol_s, past_tendency=pt_s,
        )
        g_step = x0_g * g_scale if g_scale is not None else x0_g
        m_step = x0_m * m_scale if m_scale is not None else x0_m
        pg = torch.where(g_rmask, g_step + g_in, x0_g)
        pm = torch.where(m_rmask & met_m0, m_step + m_in, x0_m)
        return pg, pm

    total_loss: torch.Tensor | None = None
    acc_metrics: dict[str, float] = {}
    n_supervised = 0

    for s in range(k_steps):
        sm_c, sm_t = sat_m_seq[:, s], sat_m_seq[:, s + 1]
        rm_c, rm_t = rad_m_seq[:, s], rad_m_seq[:, s + 1]
        gc_base = g_cond_seq[:, s]
        sol_s = solar_2d_seq[:, s] if solar_2d_seq is not None else None
        is_last = (s == k_steps - 1)
        if not is_last:
            pg, pm = checkpoint(_one_step, cur_g, cur_m, sm_c, sm_t, rm_c, rm_t, gc_base, sol_s, cur_pt, use_reentrant=False)
        else:
            pg, pm = _one_step(cur_g, cur_m, sm_c, sm_t, rm_c, rm_t, gc_base, sol_s, cur_pt)

        if supervise_all_steps or is_last:
            step_loss, step_m = _huber_frame_loss(
                pred_g=pg,
                pred_m=pm,
                gt_g=grid_seq[:, s + 1],
                gt_m=metar_seq[:, s + 1],
                sat_m=sm_t.float(),
                rad_m=rm_t.float(),
                met_m=met_m_seq[:, s + 1].float(),
                cerra_ch_weights=cerra_ch_weights,
                huber_delta=huber_delta,
                sat_loss_weight=sat_loss_weight,
                radar_loss_weight=radar_loss_weight,
                metar_loss_weight=metar_loss_weight,
                metar_count_denom=metar_count_denom,
            )
            total_loss = step_loss if total_loss is None else (total_loss + step_loss)
            for mk, mv in step_m.items():
                acc_metrics[mk] = acc_metrics.get(mk, 0.0) + mv
            n_supervised += 1

        if not is_last:
            prev_g = cur_g
            cur_g = torch.cat([
                pg[:, :C_CERRA].clamp(-8.0, 8.0),
                torch.where(sm_t > 0.5, pg[:, C_CERRA : C_CERRA + C_SAT].clamp(sat_lo, sat_hi), torch.zeros_like(pg[:, C_CERRA : C_CERRA + C_SAT])),
                torch.where(rm_t > 0.5, pg[:, C_CERRA + C_SAT :].clamp(rad_lo, rad_hi), torch.zeros_like(pg[:, C_CERRA + C_SAT :])),
            ], dim=1)
            cur_m = torch.where(met_m0, pm.clamp(met_lo, met_hi), torch.zeros_like(pm))
            if past_tend_0 is not None:
                cur_pt = compute_past_tendency(cur_g, prev_g, sm_t, sm_c, rm_t, rm_c, cerra_delta_scale)

    assert total_loss is not None and n_supervised > 0
    total_loss = total_loss / float(n_supervised)
    metrics = {mk: mv / float(n_supervised) for mk, mv in acc_metrics.items()}
    return total_loss, metrics


def flow_rollout_step(
    train_model: torch.nn.Module,
    rollout_model: torch.nn.Module,
    batch: dict[str, torch.Tensor],
    device: torch.device,
    k_steps: int,
    rollout_ode_steps: int = 6,
    rollout_solver: str = "heun",
    rollout_t_power: float = 1.0,
    clean_step_weight: float = 1.0,
    cerra_ch_weights: torch.Tensor | None = None,
    metar_drop_frac: float = 0.15,
    metar_loss_weight: float = 1.0,
    metar_ch_weights: torch.Tensor | None = None,
    sat_loss_weight: float | None = None,
    noise_rho: float = 0.0,
    step_seed: int = 42,
    cerra_delta_scale: torch.Tensor | None = None,
    metar_delta_scale: torch.Tensor | None = None,
    norm_profile: ObsNormProfile | None = None,
    fv_lambda: float = 0.0,
    fv_cerra_scale: float = 0.0,
    fv_radar_scale: float = 0.0,
    fv_alpha: float = 10.0,
    fv_scale: float = 0.4,
    time_sampler: str = "uniform",
    pure_noise_t_prob: float = 0.08,
    ctx_noise_std: float = 0.0,
    supervise_all_steps: bool = True,
    backward_per_step: bool = False,
    grad_accum: int = 1,
    amp_enabled: bool = False,
) -> tuple[torch.Tensor | None, dict[str, float]]:
    """Rollout-Conditioned Rectified Flow: roll under `no_grad` (Heun/Euler), supervise steps `0..K-1`."""
    grid_seq = batch["grid_seq"].to(device, non_blocking=True)
    metar_seq = batch["metar_seq"].to(device, non_blocking=True)
    sat_m_seq = batch["sat_mask_seq"].to(device, non_blocking=True)
    rad_m_seq = batch["radar_mask_seq"].to(device, non_blocking=True)
    met_m_seq = batch["metar_mask_seq"].to(device, non_blocking=True)
    static = batch["static"].to(device, non_blocking=True)
    landcover = batch["landcover"].to(device, non_blocking=True) if "landcover" in batch else None
    solar_2d_seq = batch["solar_2d_seq"].to(device, non_blocking=True) if "solar_2d_seq" in batch else None
    past_tend_0 = batch["past_tendency"].to(device, non_blocking=True) if "past_tendency" in batch else None
    g_cond_seq = batch["global_cond_seq"].to(device, non_blocking=True)

    cur_g = grid_seq[:, 0]
    cur_m = metar_seq[:, 0]
    cur_mm = met_m_seq[:, 0]
    cur_pt = past_tend_0

    steps_to_sup = list(range(k_steps)) if supervise_all_steps else [k_steps - 1]
    step_weights = {s: (float(clean_step_weight) if s == 0 else 1.0) for s in steps_to_sup}
    w_sum = sum(step_weights.values())

    total_loss: torch.Tensor | None = None
    acc_metrics: dict[str, float] = {}

    for s in range(k_steps):
        is_last = (s == k_steps - 1)
        if s in step_weights:
            step_batch: dict[str, torch.Tensor] = {
                "grid_ctx": cur_g,
                "grid_tgt": grid_seq[:, s + 1],
                "metar_ctx": cur_m,
                "metar_tgt": metar_seq[:, s + 1],
                "sat_mask_ctx": sat_m_seq[:, s],
                "sat_mask_tgt": sat_m_seq[:, s + 1],
                "radar_mask_ctx": rad_m_seq[:, s],
                "radar_mask_tgt": rad_m_seq[:, s + 1],
                "metar_mask_ctx": cur_mm,
                "metar_mask_tgt": met_m_seq[:, s + 1],
                "static": static,
                "global_cond": g_cond_seq[:, s],
            }
            if landcover is not None:
                step_batch["landcover"] = landcover
            if solar_2d_seq is not None:
                step_batch["solar_2d"] = solar_2d_seq[:, s]
            if cur_pt is not None:
                step_batch["past_tendency"] = cur_pt

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                loss_s, m_s = trainer_step(
                    train_model,
                    step_batch,
                    device,
                    cerra_ch_weights=cerra_ch_weights,
                    use_residual=True,
                    metar_drop_frac=(metar_drop_frac if s == 0 else 0.0),
                    metar_loss_weight=metar_loss_weight,
                    metar_ch_weights=metar_ch_weights,
                    sat_loss_weight=sat_loss_weight,
                    noise_rho=noise_rho,
                    cerra_delta_scale=cerra_delta_scale,
                    metar_delta_scale=metar_delta_scale,
                    fv_lambda=fv_lambda,
                    fv_cerra_scale=fv_cerra_scale,
                    fv_radar_scale=fv_radar_scale,
                    fv_alpha=fv_alpha,
                    fv_scale=fv_scale,
                    time_sampler=time_sampler,
                    pure_noise_t_prob=pure_noise_t_prob,
                    ctx_noise_std=(ctx_noise_std if s == 0 else 0.0),
                )
            norm_w = step_weights[s] / w_sum
            if backward_per_step:
                (loss_s * (norm_w / float(max(grad_accum, 1)))).backward()
            else:
                ws = loss_s * norm_w
                total_loss = ws if total_loss is None else (total_loss + ws)
            for mk, mv in m_s.items():
                acc_metrics[mk] = acc_metrics.get(mk, 0.0) + mv * norm_w

        if not is_last:
            was_training = rollout_model.training
            rollout_model.eval()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                pg, pm = sample_next_step(
                    rollout_model,
                    grid_ctx=cur_g,
                    metar_ctx=cur_m,
                    sat_mask_ctx=sat_m_seq[:, s],
                    sat_mask_tgt=sat_m_seq[:, s + 1],
                    radar_mask_ctx=rad_m_seq[:, s],
                    radar_mask_tgt=rad_m_seq[:, s + 1],
                    metar_mask_ctx=cur_mm,
                    static=static,
                    global_cond_base=g_cond_seq[:, s],
                    n_steps=rollout_ode_steps,
                    use_residual=True,
                    noise_rho=noise_rho,
                    seed=step_seed + s,
                    landcover=landcover,
                    solar_2d=(solar_2d_seq[:, s] if solar_2d_seq is not None else None),
                    past_tendency=cur_pt,
                    solver=rollout_solver,
                    t_power=rollout_t_power,
                    cerra_delta_scale=cerra_delta_scale,
                    metar_delta_scale=metar_delta_scale,
                )
                prev_g = cur_g
                cur_g, cur_m = project_ar_feedback(
                    pg, pm, sat_m_seq[:, s + 1], rad_m_seq[:, s + 1], cur_mm, norm_profile=norm_profile,
                )
                if past_tend_0 is not None:
                    cur_pt = compute_past_tendency(
                        cur_g, prev_g, sat_m_seq[:, s + 1], sat_m_seq[:, s],
                        rad_m_seq[:, s + 1], rad_m_seq[:, s], cerra_delta_scale,
                    )
            if was_training:
                rollout_model.train()

    if backward_per_step:
        return None, acc_metrics
    assert total_loss is not None
    return total_loss, acc_metrics


_flow_rollout_step = flow_rollout_step


def diff_flow_step(
    model: torch.nn.Module,
    batch: dict[str, torch.Tensor],
    device: torch.device,
    k_steps: int,
    diff_t_min: float = 0.5,
    clean_step_weight: float = 1.0,
    clean_anchor_weight: float = 0.5,
    cerra_ch_weights: torch.Tensor | None = None,
    metar_drop_frac: float = 0.15,
    sat_loss_weight: float | None = None,
    radar_loss_weight: float = 0.25,
    metar_loss_weight: float = 1.0,
    metar_ch_weights: torch.Tensor | None = None,
    noise_rho: float = 0.0,
    cerra_delta_scale: torch.Tensor | None = None,
    metar_delta_scale: torch.Tensor | None = None,
    norm_profile: ObsNormProfile | None = None,
    fv_lambda: float = 0.0,
    fv_cerra_scale: float = 0.0,
    fv_radar_scale: float = 0.0,
    fv_alpha: float = 10.0,
    fv_scale: float = 0.4,
    time_sampler: str = "uniform",
    pure_noise_t_prob: float = 0.08,
    ctx_noise_std: float = 0.0,
    supervise_all_steps: bool = True,
    use_checkpoint: bool = True,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Clean-Anchored Differentiable Rollout Flow Matching (DRFM, ported from FlashNet v2 v2.2).

    Unrolls steps `0..K-2` with a single differentiable forward pass at `t_s ~ U(diff_t_min, 1.0)`
    using gradient checkpointing with explicit per-step tensor arguments (zero loop closures!)
    and supervises step `K-1` (plus optional intermediate steps `0..K-2` at zero extra forward cost)
    with full Rectified Flow `v-loss` + modality-matched `fv-loss`.

    When `clean_anchor_weight > 0` (recommended `0.5`), also mixes a clean-context step-0
    Rectified Flow loss across full `t in (0.005, 1.0]` (`8%` exact `t = 1.0`) so the low-`t`
    fine denoiser stays locked onto sharp single-step contexts while the AR branch learns
    multi-step precipitation retention and synoptic stability.
    """
    prof = norm_profile or get_norm_profile("v4")
    sat_lo, sat_hi = prof.sat_clip
    rad_lo, rad_hi = prof.radar_clip
    met_lo, met_hi = prof.metar_clip

    grid_seq = batch["grid_seq"].to(device, non_blocking=True)
    metar_seq = batch["metar_seq"].to(device, non_blocking=True)
    sat_m_seq = batch["sat_mask_seq"].to(device, non_blocking=True)
    rad_m_seq = batch["radar_mask_seq"].to(device, non_blocking=True)
    met_m_seq = batch["metar_mask_seq"].to(device, non_blocking=True)
    static = batch["static"].to(device, non_blocking=True)
    landcover = batch["landcover"].to(device, non_blocking=True) if "landcover" in batch else None
    solar_2d_seq = batch["solar_2d_seq"].to(device, non_blocking=True) if "solar_2d_seq" in batch else None
    past_tend_0 = batch["past_tendency"].to(device, non_blocking=True) if "past_tendency" in batch else None
    g_cond_seq = batch["global_cond_seq"].to(device, non_blocking=True)

    B = grid_seq.shape[0]
    g_rmask = _build_grid_residual_mask(device)
    m_rmask = _build_metar_residual_mask(device)
    g_scale = _expand_grid_delta_scale(cerra_delta_scale, device, grid_seq.dtype, unbatched=False)
    m_scale = _expand_metar_delta_scale(metar_delta_scale, device, metar_seq.dtype, unbatched=False)

    cur_g = grid_seq[:, 0]
    cur_m = metar_seq[:, 0]
    cur_mm = met_m_seq[:, 0]
    cur_pt = past_tend_0
    met_m0 = cur_mm.bool()
    met_any0 = met_m0.any(dim=1, keepdim=True).float()

    # Pure function with ALL per-step inputs passed explicitly (no loop-variable closures!)
    def _run_model(
        g_in: torch.Tensor,
        m_in: torch.Tensor,
        sm_c: torch.Tensor,
        sm_t: torch.Tensor,
        rm_c: torch.Tensor,
        rm_t: torch.Tensor,
        ma_in: torch.Tensor,
        gc_base: torch.Tensor,
        xt_g: torch.Tensor,
        xt_m: torch.Tensor,
        t_vec: torch.Tensor,
        sol_s: torch.Tensor | None,
        pt_s: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        f0 = torch.cat([g_in, m_in, sm_c, rm_c, ma_in, static], dim=1)
        f1 = torch.cat([xt_g, xt_m, sm_t, rm_t, ma_in, static], dim=1)
        x_in = torch.stack([f0, f1], dim=2)
        gc = append_flow_time(gc_base, t_vec)
        return model(
            x_in=x_in,
            global_cond=gc,
            ctx_metar=m_in,
            noisy_metar=xt_m,
            ctx_metar_mask=ma_in,
            static=static,
            landcover=landcover,
            solar_2d=sol_s,
            past_tendency=pt_s,
        )

    ar_loss_sum: torch.Tensor | None = None
    ar_metrics: dict[str, float] = {}
    w_sum = 0.0

    for s in range(k_steps):
        is_last = (s == k_steps - 1)
        sm_c, sm_t = sat_m_seq[:, s], sat_m_seq[:, s + 1]
        rm_c, rm_t = rad_m_seq[:, s], rad_m_seq[:, s + 1]
        gc_base = g_cond_seq[:, s]
        sol_s = solar_2d_seq[:, s] if solar_2d_seq is not None else None
        gt_g_next = grid_seq[:, s + 1]
        gt_m_next = metar_seq[:, s + 1]
        met_m_next = met_m_seq[:, s + 1]

        if is_last:
            t_s = _sample_flow_time(
                B, device=device, time_sampler=time_sampler, pure_noise_t_prob=pure_noise_t_prob
            ).to(dtype=gc_base.dtype)
        else:
            t_s = (
                float(diff_t_min) + (1.0 - float(diff_t_min)) * torch.rand(B, device=device, dtype=gc_base.dtype)
            )
        t_vec = t_s.unsqueeze(1)
        t_4d = t_s.view(B, 1, 1, 1)

        # Build noisy target state x_t around detached context reference so noise injection has zero leakage
        g_diff_ref = gt_g_next - cur_g.detach()
        if g_scale is not None:
            g_diff_ref = g_diff_ref / g_scale
        x0_g_ref = torch.where(g_rmask, g_diff_ref, gt_g_next)

        both_m = met_m0 & met_m_next.bool()
        m_diff_ref = gt_m_next - cur_m.detach()
        if m_scale is not None:
            m_diff_ref = (m_diff_ref / m_scale).clamp(-10.0, 10.0)
        x0_m_ref = torch.where(m_rmask & both_m, m_diff_ref, gt_m_next)
        x0_m_ref = torch.where(met_m_next.bool(), x0_m_ref, torch.zeros_like(x0_m_ref))

        eps_g = structured_gaussian_noise(x0_g_ref.shape, device, x0_g_ref.dtype, rho=noise_rho)
        eps_m = torch.randn_like(x0_m_ref)
        xt_g = (1.0 - t_4d) * x0_g_ref + t_4d * eps_g
        xt_m = (1.0 - t_4d) * x0_m_ref + t_4d * eps_m

        if use_checkpoint and not is_last:
            x0_g, x0_m = checkpoint(
                _run_model,
                cur_g, cur_m, sm_c, sm_t, rm_c, rm_t, met_any0, gc_base, xt_g, xt_m, t_vec, sol_s, cur_pt,
                use_reentrant=False,
            )
        else:
            x0_g, x0_m = _run_model(
                cur_g, cur_m, sm_c, sm_t, rm_c, rm_t, met_any0, gc_base, xt_g, xt_m, t_vec, sol_s, cur_pt,
            )

        if supervise_all_steps or is_last:
            # Target uses LIVE cur_g / cur_m so residual error `(pg - gt) / scale` backprops through AR steps!
            g_diff_tgt = gt_g_next - cur_g
            if g_scale is not None:
                g_diff_tgt = g_diff_tgt / g_scale
            x0_g_tgt = torch.where(g_rmask, g_diff_tgt, gt_g_next)

            m_diff_tgt = gt_m_next - cur_m
            if m_scale is not None:
                m_diff_tgt = (m_diff_tgt / m_scale).clamp(-10.0, 10.0)
            x0_m_tgt = torch.where(m_rmask & both_m, m_diff_tgt, gt_m_next)

            loss_s, m_s = _rf_xpred_loss(
                pred_grid=x0_g,
                pred_metar=x0_m,
                x0_grid=x0_g_tgt,
                x0_metar=x0_m_tgt,
                t_4d=t_4d,
                sat_m=sm_t.float(),
                rad_m=rm_t.float(),
                met_m=met_m_next.float(),
                cerra_ch_weights=cerra_ch_weights,
                has_tendency_norm=(cerra_delta_scale is not None),
                metar_loss_weight=metar_loss_weight,
                metar_ch_weights=metar_ch_weights,
                sat_loss_weight=sat_loss_weight,
                radar_loss_weight=radar_loss_weight,
                fv_lambda=fv_lambda,
                fv_cerra_scale=fv_cerra_scale,
                fv_radar_scale=fv_radar_scale,
                fv_alpha=fv_alpha,
                fv_scale=fv_scale,
                time_sampler=time_sampler,
            )
            w_s = float(clean_step_weight) if s == 0 else 1.0
            ws = loss_s * w_s
            ar_loss_sum = ws if ar_loss_sum is None else (ar_loss_sum + ws)
            for mk, mv in m_s.items():
                ar_metrics[mk] = ar_metrics.get(mk, 0.0) + mv * w_s
            w_sum += w_s

        if not is_last:
            g_step = x0_g * g_scale if g_scale is not None else x0_g
            m_step = x0_m * m_scale if m_scale is not None else x0_m
            pg = torch.where(g_rmask, g_step + cur_g, x0_g)
            pm = torch.where(m_rmask & met_m0, m_step + cur_m, x0_m)

            prev_g = cur_g
            cur_g = torch.cat([
                pg[:, :C_CERRA].clamp(-8.0, 8.0),
                torch.where(sm_t > 0.5, pg[:, C_CERRA : C_CERRA + C_SAT].clamp(sat_lo, sat_hi), torch.zeros_like(pg[:, C_CERRA : C_CERRA + C_SAT])),
                torch.where(rm_t > 0.5, pg[:, C_CERRA + C_SAT :].clamp(rad_lo, rad_hi), torch.zeros_like(pg[:, C_CERRA + C_SAT :])),
            ], dim=1)
            cur_m = torch.where(met_m0, pm.clamp(met_lo, met_hi), torch.zeros_like(pm))
            if past_tend_0 is not None:
                cur_pt = compute_past_tendency(cur_g, prev_g, sm_t, sm_c, rm_t, rm_c, cerra_delta_scale)

    assert ar_loss_sum is not None and w_sum > 0.0
    ar_loss = ar_loss_sum / w_sum
    out_metrics = {mk: mv / w_sum for mk, mv in ar_metrics.items()}

    # Optional 50% Clean-Context Full-t Anchor on step 0 to lock single-step low-t sharpness!
    w_anc = max(0.0, min(0.95, float(clean_anchor_weight)))
    if w_anc > 0.0:
        clean_batch: dict[str, torch.Tensor] = {
            "grid_ctx": grid_seq[:, 0],
            "grid_tgt": grid_seq[:, 1],
            "metar_ctx": metar_seq[:, 0],
            "metar_tgt": metar_seq[:, 1],
            "sat_mask_ctx": sat_m_seq[:, 0],
            "sat_mask_tgt": sat_m_seq[:, 1],
            "radar_mask_ctx": rad_m_seq[:, 0],
            "radar_mask_tgt": rad_m_seq[:, 1],
            "metar_mask_ctx": met_m_seq[:, 0],
            "metar_mask_tgt": met_m_seq[:, 1],
            "static": static,
            "global_cond": g_cond_seq[:, 0],
        }
        if landcover is not None:
            clean_batch["landcover"] = landcover
        if solar_2d_seq is not None:
            clean_batch["solar_2d"] = solar_2d_seq[:, 0]
        if past_tend_0 is not None:
            clean_batch["past_tendency"] = past_tend_0

        loss_c, m_c = trainer_step(
            model=model,
            batch=clean_batch,
            device=device,
            cerra_ch_weights=cerra_ch_weights,
            use_residual=True,
            metar_drop_frac=metar_drop_frac,
            metar_loss_weight=metar_loss_weight,
            metar_ch_weights=metar_ch_weights,
            sat_loss_weight=sat_loss_weight,
            radar_loss_weight=radar_loss_weight,
            noise_rho=noise_rho,
            cerra_delta_scale=cerra_delta_scale,
            metar_delta_scale=metar_delta_scale,
            fv_lambda=fv_lambda,
            fv_cerra_scale=fv_cerra_scale,
            fv_radar_scale=fv_radar_scale,
            fv_alpha=fv_alpha,
            fv_scale=fv_scale,
            time_sampler=time_sampler,
            pure_noise_t_prob=pure_noise_t_prob,
            ctx_noise_std=ctx_noise_std,
        )
        total_loss = (1.0 - w_anc) * ar_loss + w_anc * loss_c
        for mk in out_metrics:
            if mk in m_c:
                out_metrics[mk] = (1.0 - w_anc) * out_metrics[mk] + w_anc * m_c[mk]
        out_metrics["loss_ar"] = float(ar_loss.detach().item())
        out_metrics["loss_clean"] = float(loss_c.detach().item())
        return total_loss, out_metrics

    return ar_loss, out_metrics


_diff_flow_step = diff_flow_step


@torch.no_grad()
def evaluate_ar(
    model: torch.nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    max_steps: int,
    t2m_std: float,
    sample_steps: int = 11,
    solver: str = "heun",
    max_batches: int = 6,
    ar_mode: str = "diff_flow",
    cerra_delta_scale: torch.Tensor | None = None,
    metar_delta_scale: torch.Tensor | None = None,
    norm_profile: ObsNormProfile | None = None,
) -> dict[str, float]:
    """Run true multi-step (+3h .. +3*max_steps h) AR rollouts on val and measure physical metrics."""
    model.eval()
    prof = norm_profile or get_norm_profile("v4")
    cerra_t2m_idx = config.DYN_CHANNELS.index("t2m")
    ir11_idx = C_CERRA + 8
    rad_idx = C_CERRA + C_SAT
    metar_t2m_std = float(prof.metar_std[0])
    ir11_std = float(prof.sat_std[8])
    g_rmask = _build_grid_residual_mask(device)
    m_rmask = _build_metar_residual_mask(device)
    g_scale = _expand_grid_delta_scale(cerra_delta_scale, device, torch.float32, unbatched=False)
    m_scale = _expand_metar_delta_scale(metar_delta_scale, device, torch.float32, unbatched=False)

    c_err = [0.0] * max_steps
    c_cnt = [0] * max_steps
    m_err = [0.0] * max_steps
    m_cnt = [0] * max_steps
    ir_err = [0.0] * max_steps
    ir_cnt = [0] * max_steps
    rad_pr = [0.0] * max_steps
    rad_gt = [0.0] * max_steps
    rad_cnt = [0] * max_steps

    for bi, batch in enumerate(val_loader):
        if bi >= max_batches:
            break
        grid_seq = batch["grid_seq"].to(device)
        metar_seq = batch["metar_seq"].to(device)
        sat_m_seq = batch["sat_mask_seq"].to(device)
        rad_m_seq = batch["radar_mask_seq"].to(device)
        met_m_seq = batch["metar_mask_seq"].to(device)
        static = batch["static"].to(device)
        landcover = batch["landcover"].to(device) if "landcover" in batch else None
        solar_2d_seq = batch["solar_2d_seq"].to(device) if "solar_2d_seq" in batch else None
        past_tend_0 = batch["past_tendency"].to(device) if "past_tendency" in batch else None
        g_cond_seq = batch["global_cond_seq"].to(device)

        cur_g = grid_seq[:, 0]
        cur_m = metar_seq[:, 0]
        cur_mm = met_m_seq[:, 0]
        cur_pt = past_tend_0
        met_any0 = cur_mm.bool().any(dim=1, keepdim=True).float()
        zeros_g = torch.zeros_like(cur_g)
        zeros_m = torch.zeros_like(cur_m)
        t_one = torch.ones((cur_g.shape[0], 1), device=device, dtype=g_cond_seq.dtype)

        for s in range(max_steps):
            sol_s = solar_2d_seq[:, s] if solar_2d_seq is not None else None
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                if ar_mode == "strata_det":
                    f0 = torch.cat([cur_g, cur_m, sat_m_seq[:, s], rad_m_seq[:, s], met_any0, static], dim=1)
                    f1 = torch.cat([zeros_g, zeros_m, sat_m_seq[:, s + 1], rad_m_seq[:, s + 1], met_any0, static], dim=1)
                    x_in = torch.stack([f0, f1], dim=2)
                    gc = append_flow_time(g_cond_seq[:, s], t_one)
                    x0_g, x0_m = model(
                        x_in, gc, cur_m, zeros_m, met_any0, static,
                        landcover=landcover, solar_2d=sol_s, past_tendency=cur_pt,
                    )
                    g_step = x0_g * g_scale.to(x0_g.dtype) if g_scale is not None else x0_g
                    m_step = x0_m * m_scale.to(x0_m.dtype) if m_scale is not None else x0_m
                    pg = torch.where(g_rmask, g_step + cur_g, x0_g)
                    pm = torch.where(m_rmask & cur_mm.bool(), m_step + cur_m, x0_m)
                else:
                    pg, pm = sample_next_step(
                        model,
                        grid_ctx=cur_g,
                        metar_ctx=cur_m,
                        sat_mask_ctx=sat_m_seq[:, s],
                        sat_mask_tgt=sat_m_seq[:, s + 1],
                        radar_mask_ctx=rad_m_seq[:, s],
                        radar_mask_tgt=rad_m_seq[:, s + 1],
                        metar_mask_ctx=cur_mm,
                        static=static,
                        global_cond_base=g_cond_seq[:, s],
                        n_steps=sample_steps,
                        solver=solver,
                        use_residual=True,
                        seed=200 + bi * 10 + s,
                        landcover=landcover,
                        solar_2d=sol_s,
                        past_tendency=cur_pt,
                        cerra_delta_scale=cerra_delta_scale,
                        metar_delta_scale=metar_delta_scale,
                    )
            gt_t2m = grid_seq[:, s + 1, cerra_t2m_idx]
            c_err[s] += float((pg[:, cerra_t2m_idx] - gt_t2m).abs().sum().item()) * t2m_std
            c_cnt[s] += gt_t2m.numel()

            mm = met_m_seq[:, s + 1, 0].bool()
            if mm.any():
                m_err[s] += float((pm[:, 0][mm] - metar_seq[:, s + 1, 0][mm]).abs().sum().item()) * metar_t2m_std
                m_cnt[s] += int(mm.sum().item())

            sm = sat_m_seq[:, s + 1, 0] > 0.5
            if sm.any():
                ir_err[s] += float((pg[:, ir11_idx][sm] - grid_seq[:, s + 1, ir11_idx][sm]).abs().sum().item()) * ir11_std
                ir_cnt[s] += int(sm.sum().item())

            rm = rad_m_seq[:, s + 1, 0] > 0.5
            if rm.any():
                gt_r = prof.denormalize_radar(grid_seq[:, s + 1, rad_idx][rm].float().cpu().numpy())
                pr_r = prof.denormalize_radar(pg[:, rad_idx][rm].float().cpu().numpy())
                rad_gt[s] += float(gt_r.sum())
                rad_pr[s] += float(pr_r.sum())
                rad_cnt[s] += int(rm.sum().item())

            prev_g = cur_g
            cur_g, cur_m = project_ar_feedback(
                pg.float(), pm.float(), sat_m_seq[:, s + 1], rad_m_seq[:, s + 1], cur_mm, norm_profile=prof,
            )
            if past_tend_0 is not None:
                cur_pt = compute_past_tendency(
                    cur_g, prev_g, sat_m_seq[:, s + 1], sat_m_seq[:, s],
                    rad_m_seq[:, s + 1], rad_m_seq[:, s], cerra_delta_scale,
                )

    out: dict[str, float] = {}
    for s in range(max_steps):
        lead_h = 3 * (s + 1)
        out[f"cerra_t2m_{lead_h}h"] = c_err[s] / max(c_cnt[s], 1)
        out[f"metar_t2m_{lead_h}h"] = m_err[s] / max(m_cnt[s], 1)
        if ir_cnt[s] > 0:
            out[f"ir11_{lead_h}h"] = ir_err[s] / ir_cnt[s]
        if rad_cnt[s] > 0:
            out[f"rad_pr_{lead_h}h"] = rad_pr[s] / rad_cnt[s]
            out[f"rad_gt_{lead_h}h"] = rad_gt[s] / rad_cnt[s]
    model.train()
    return out


def main() -> None:
    _disable_thp_linux()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(description="Stage 5 Clean-Anchored DRFM Multi-Step AR Fine-Tuning for RegionalFlash v7")
    p.add_argument("--data-dir", type=Path, default=config.PROCESSED_DIR)
    p.add_argument("--init-from", type=Path, required=True, help="Pretrained 1-step EMA checkpoint (last.pt / best.pt)")
    p.add_argument("--out-dir", type=Path, default=config.ROOT_DIR / "runs" / "jit3d_v7_ar")
    p.add_argument("--img-size", type=int, default=0, help="Crop size (0 = inherit from checkpoint)")
    p.add_argument("--ar-mode", choices=["diff_flow", "flow_rollout", "strata_det", "joint_strata_flow"], default="diff_flow")
    p.add_argument("--max-steps", type=int, default=3, help="Max AR steps (3 = +9h, 4 = +12h)")
    p.add_argument("--diff-t-min", type=float, default=0.5, help="Min intermediate flow time t_s ~ U(t_min, 1.0) in diff_flow")
    p.add_argument("--clean-anchor-weight", type=float, default=0.5, help="Mix weight for step-0 clean-context full-t anchor in diff_flow (0.5 = 50/50)")
    p.add_argument("--clean-step-weight", type=float, default=1.0, help="Relative weight on step 0 inside the AR branch")
    p.add_argument("--strata-weight", type=float, default=0.5, help="Weight of STRATA Huber loss in joint_strata_flow")
    p.add_argument("--rollout-ode-steps", type=int, default=6, help="ODE steps during K-1 rollout in flow_rollout")
    p.add_argument("--rollout-solver", choices=["heun", "euler"], default="heun")
    p.add_argument("--rollout-t-power", type=float, default=1.0)
    p.add_argument("--p-1step", type=float, default=0.0, help="Optional fraction of batches kept at K=1")
    p.add_argument("--huber-delta", type=float, default=1.0)
    p.add_argument("--supervise-all-steps", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--fixed-k", action=argparse.BooleanOptionalAction, default=True, help="Keep K=max_steps fixed throughout DRFM (flashnet_v2 v2.2 recipe)")

    # Local-window flex_attention (auto-inherited if checkpoint has v7_local)
    p.add_argument("--local-window", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--window-radius", type=int, default=-1)
    p.add_argument("--local-backend", choices=["auto", "flex", "sdpa_mask"], default="auto")
    p.add_argument("--block-global-cond", action=argparse.BooleanOptionalAction, default=False,
                   help="Use per-macro-block (B, n_blocks, 14) solar+lat/lon AdaLN matching full-Europe inference")

    # Optimization & loss schedule (v7 defaults)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--train-samples-per-epoch", type=int, default=8192)
    p.add_argument("--val-samples", type=int, default=512)
    p.add_argument("--optimizer", choices=["normuon", "adamw"], default="adamw")
    p.add_argument("--optim-backend", choices=["auto", "dion", "torch"], default="auto")
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--min-lr", type=float, default=1e-6)
    p.add_argument("--muon-lr", type=float, default=2e-4)
    p.add_argument("--muon-wd", type=float, default=0.05)
    p.add_argument("--lr-schedule", choices=["wsd", "cosine"], default="wsd")
    p.add_argument("--lr-decay-frac", type=float, default=0.4)
    p.add_argument("--warmup-steps", type=int, default=200)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--metar-drop-frac", type=float, default=0.15)
    p.add_argument("--metar-trunk-grad-scale", type=float, default=-1.0,
                   help="Soft-joint METAR->trunk grad scale s*tokens+(1-s)*tokens.detach() (<0 = inherit from checkpoint)")
    p.add_argument("--metar-loss-weight", type=float, default=1.0, help="Total METAR modality loss weight")
    p.add_argument("--metar-t2m-weight", type=float, default=1.0, help="Relative weight on METAR tmpc (ch 0) inside loss_metar")
    p.add_argument("--ctx-noise-std", type=float, default=0.0, help="Optional tendency-scaled CERRA context perturbation std on step-0 anchor")
    p.add_argument("--cerra-weight-mode", choices=["miniwx", "uniform"], default=None, help="None = inherit from checkpoint")
    p.add_argument("--upper-wind-weight", type=float, default=2.0)
    p.add_argument("--t2m-loss-weight", type=float, default=1.0)
    p.add_argument("--sat-loss-weight", type=float, default=-1.0)
    p.add_argument("--fv-lambda-start", type=float, default=0.25)
    p.add_argument("--fv-lambda-end", type=float, default=0.12)
    p.add_argument("--fv-cerra-scale", type=float, default=0.0)
    p.add_argument("--fv-radar-scale", type=float, default=0.0)
    p.add_argument("--time-sampler", choices=["uniform", "logit_normal"], default="uniform")
    p.add_argument("--pure-noise-t-prob", type=float, default=0.08)
    p.add_argument("--noise-rho", type=float, default=0.0)
    p.add_argument("--shard-reuse", type=int, default=8)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--prefetch-factor", type=int, default=1)
    p.add_argument("--add-solar-2d", action="store_true")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--resume", type=Path, default=None, help="Resume interrupted AR run from last.pt")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    ckpt = torch.load(args.init_from, map_location=device, weights_only=False)
    c_args = ckpt.get("args", {})
    v7_meta = ckpt.get("v7_local") or {}
    ema_sd = ckpt["ema"]

    lc_w = ema_sd.get("landcover_embed.soft_emb.0.weight")
    c_landcover = int(lc_w.shape[1]) if lc_w is not None else 0
    ckpt_solar_2d = infer_solar_2d_channels(ema_sd)
    c_solar_2d = ckpt_solar_2d if ckpt_solar_2d > 0 else (N_SOLAR_2D_CHANNELS if args.add_solar_2d else 0)
    c_past_tendency = infer_past_tendency_channels(ema_sd)
    air_attn_heads = infer_air_attn_heads(ema_sd)
    use_q_gain = infer_use_q_gain(ema_sd)
    fused_swiglu = infer_fused_swiglu(ema_sd)
    use_xsa = bool(c_args.get("xsa", False))
    fp32_head = bool(c_args.get("fp32_head", True))
    norm_version = str(c_args.get("norm_version", "v4"))
    norm_profile = get_norm_profile(norm_version)
    img_size = args.img_size if args.img_size > 0 else int(c_args.get("img_size", config.PATCH_SIZE))
    use_local = bool(v7_meta.get("local_window", False)) if args.local_window is None else bool(args.local_window)
    window_radius = args.window_radius if args.window_radius > 0 else int(v7_meta.get("window_radius", c_args.get("window_radius", 8)))
    cerra_weight_mode = args.cerra_weight_mode or str(c_args.get("cerra_weight_mode", "uniform"))

    block_px = 8 * int(c_args.get("patch_xy", 8))
    train_ds = RegionalFlashSequenceDataset(
        args.data_dir,
        split="train",
        max_steps=args.max_steps,
        patch_size=img_size,
        random_crop=True,
        samples_per_epoch=args.train_samples_per_epoch,
        shard_reuse=args.shard_reuse,
        norm_version=norm_version,
        include_past_tendency=(c_past_tendency > 0),
        block_global_cond=bool(args.block_global_cond and use_local),
        block_px=block_px,
    )
    val_ds = RegionalFlashSequenceDataset(
        args.data_dir,
        split="val",
        max_steps=args.max_steps,
        patch_size=img_size,
        random_crop=True,
        samples_per_epoch=args.val_samples,
        seed=123,
        norm_version=norm_version,
        include_past_tendency=(c_past_tendency > 0),
        block_global_cond=bool(args.block_global_cond and use_local),
        block_px=block_px,
    )
    log.info(
        "Loaded AR Sequence dataset (img=%d, max_steps=%d, norm=%s, past_tend=%d, block_gc=%s): %d train, %d val anchors",
        img_size, args.max_steps, norm_profile.version, c_past_tendency,
        bool(args.block_global_cond and use_local), len(train_ds.anchors), len(val_ds.anchors),
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=(args.num_workers > 0),
        prefetch_factor=(args.prefetch_factor if args.num_workers > 0 else None),
        worker_init_fn=(seed_worker if args.num_workers > 0 else None),
    )
    val_workers = min(4, max(2, args.num_workers // 2)) if args.num_workers > 0 else 0
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=val_workers,
        pin_memory=True,
        prefetch_factor=(1 if val_workers > 0 else None),
        worker_init_fn=(seed_worker if val_workers > 0 else None),
    )

    metar_trunk_grad_scale = (
        float(c_args.get("metar_trunk_grad_scale", 0.15))
        if args.metar_trunk_grad_scale < 0.0
        else float(args.metar_trunk_grad_scale)
    )
    model = RegionalFlashJiT3D(
        img_size=(img_size, img_size),
        patch_size=(1, c_args.get("patch_xy", 8), c_args.get("patch_xy", 8)),
        embed_dim=c_args.get("embed_dim", 1024),
        depth=c_args.get("depth", 12),
        num_heads=c_args.get("num_heads", 16),
        kv_ctx_noise=0.0,
        metar_head_type=infer_metar_head_type(ema_sd),
        metar_head_layers=c_args.get("metar_head_layers", 2),
        metar_trunk_grad_scale=metar_trunk_grad_scale,
        c_landcover=c_landcover,
        c_solar_2d=c_solar_2d,
        c_past_tendency=c_past_tendency,
        air_attn_heads=air_attn_heads,
        use_xsa=use_xsa,
        use_q_gain=use_q_gain,
        fused_swiglu=fused_swiglu,
        fp32_head=fp32_head,
    ).to(device)
    strict_load = (ckpt_solar_2d == c_solar_2d)
    miss, unexp = model.load_state_dict(ema_sd, strict=strict_load)
    ema_model = copy.deepcopy(model).eval()
    for p_ema in ema_model.parameters():
        p_ema.requires_grad_(False)
    log.info(
        "Loaded EMA from %s (local_win=%s(r=%d), xsa=%s, q_gain=%s, fused_swiglu=%s, past_tend=%d, "
        "ar_mode=%s, clean_anchor=%.2f, fv=%.2f->%.2f, metar_s=%.2f, metar_w=%.2f, metar_t2m_w=%.2f, missing=%s, unexpected=%s)",
        args.init_from, use_local, window_radius, use_xsa, use_q_gain, fused_swiglu, c_past_tendency,
        args.ar_mode, args.clean_anchor_weight, args.fv_lambda_start, args.fv_lambda_end,
        metar_trunk_grad_scale, args.metar_loss_weight, args.metar_t2m_weight, miss, unexp,
    )

    opt = build_optimizer(
        model,
        optimizer_type=args.optimizer,
        adam_lr=args.lr,
        adam_wd=args.weight_decay,
        muon_lr=args.muon_lr,
        muon_wd=args.muon_wd,
        backend=args.optim_backend,
    )

    start_epoch = 0
    global_step = 0
    best_ar_score = float("inf")
    if args.resume and args.resume.exists():
        r_ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(r_ckpt["model"])
        ema_model.load_state_dict(r_ckpt["ema"])
        opt.load_state_dict(r_ckpt["opt"])
        start_epoch = int(r_ckpt["epoch"]) + 1
        global_step = int(r_ckpt["global_step"])
        best_ar_score = float(r_ckpt.get("best_val", float("inf")))
        log.info("Resumed AR run from %s (epoch=%d, step=%d, best=%.4f)", args.resume, start_epoch, global_step, best_ar_score)

    if use_local:
        train_model: torch.nn.Module = LocalDomainRegionalFlash(
            model, window_radius=window_radius, backend=args.local_backend, compile_flex=args.compile
        )
        eval_model: torch.nn.Module = LocalDomainRegionalFlash(
            ema_model, window_radius=window_radius, backend=args.local_backend, compile_flex=args.compile
        ).eval()
    else:
        train_model = torch.compile(model) if args.compile else model
        eval_model = ema_model

    cerra_ch_weights = build_cerra_channel_weights(
        args.data_dir,
        device,
        tendency_norm=norm_profile.tendency_norm,
        t2m_weight=args.t2m_loss_weight,
        weight_mode=cerra_weight_mode,
        upper_wind_weight=args.upper_wind_weight,
    )
    metar_ch_weights = build_metar_channel_weights(device, t2m_weight=args.metar_t2m_weight)
    cerra_delta_scale = (
        torch.from_numpy(load_cerra_delta_scale(args.data_dir)).to(device)
        if norm_profile.tendency_norm else None
    )
    metar_delta_scale = (
        torch.from_numpy(norm_profile.metar_residual_scale).to(device)
        if norm_profile.tendency_norm else None
    )
    sat_loss_weight = (
        (1.2 if norm_profile.tendency_norm else 0.35)
        if args.sat_loss_weight < 0
        else float(args.sat_loss_weight)
    )
    t2m_std = float(train_ds.cerra_std[config.DYN_CHANNELS.index("t2m"), 0, 0])

    grad_accum = max(1, int(args.grad_accum))
    n_batches = len(train_loader)
    opt_steps_per_epoch = math.ceil(n_batches / grad_accum)
    total_steps = args.epochs * opt_steps_per_epoch
    min_lr_ratio = float(args.min_lr) / max(float(args.lr), 1e-12)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    def _log_ar_val(prefix: str, m: dict[str, float]) -> None:
        leads = [3 * (s + 1) for s in range(args.max_steps)]
        t2m_s = " ".join(f"{h}h={m.get(f'cerra_t2m_{h}h', float('nan')):.2f}°C" for h in leads)
        met_s = " ".join(f"{h}h={m.get(f'metar_t2m_{h}h', float('nan')):.2f}°C" for h in leads)
        ir_s = " ".join(f"{h}h={m.get(f'ir11_{h}h', float('nan')):.2f}°C" for h in leads)
        h_last = leads[-1]
        rad_s = f"Rad@{h_last}h={m.get(f'rad_pr_{h_last}h', float('nan')):.2f}/{m.get(f'rad_gt_{h_last}h', float('nan')):.2f}dBZ"
        log.info("%s | CERRA T2m: %s | METAR: %s | IR11: %s | %s", prefix, t2m_s, met_s, ir_s, rad_s)

    if start_epoch == 0:
        base_val = evaluate_ar(
            eval_model, val_loader, device, args.max_steps, t2m_std,
            ar_mode=args.ar_mode, cerra_delta_scale=cerra_delta_scale,
            metar_delta_scale=metar_delta_scale, norm_profile=norm_profile,
        )
        _log_ar_val("BASELINE (Ep 00) AR VAL", base_val)

    for epoch in range(start_epoch, args.epochs):
        train_model.train()
        t0_ep = time.time()
        running: dict[str, float] = {}
        opt.zero_grad(set_to_none=True)

        if args.fixed_k:
            cur_max_k = args.max_steps
        elif args.ar_mode in ("strata_det", "joint_strata_flow"):
            cur_max_k = 2 if epoch < max(1, int(round(0.47 * args.epochs))) else args.max_steps
        else:
            cur_max_k = min(args.max_steps, 2 + int(epoch * (args.max_steps - 1) / max(int(0.4 * args.epochs), 1)))
        log.info("Starting AR Ep %02d/%02d (k=%d, mode=%s)", epoch + 1, args.epochs, cur_max_k, args.ar_mode)

        for step_i, batch in enumerate(train_loader, 1):
            mult = lr_multiplier(
                step=global_step,
                total_steps=total_steps,
                warmup_steps=args.warmup_steps,
                schedule=args.lr_schedule,
                decay_frac=args.lr_decay_frac,
                min_lr_ratio=min_lr_ratio,
            )
            lr = float(args.lr) * mult
            fv_lam = compute_fv_lambda(global_step, total_steps, args.fv_lambda_start, args.fv_lambda_end)

            if args.fixed_k or args.ar_mode in ("strata_det", "joint_strata_flow"):
                k_steps = cur_max_k
            elif args.p_1step > 0.0 and torch.rand(1).item() < args.p_1step:
                k_steps = 1
            else:
                k_steps = int(torch.randint(2, cur_max_k + 1, (1,)).item())

            window_size = grad_accum if (step_i <= (n_batches // grad_accum) * grad_accum) else (n_batches % grad_accum)

            if args.ar_mode == "flow_rollout":
                _, metrics = flow_rollout_step(
                    train_model=train_model,
                    rollout_model=eval_model,
                    batch=batch,
                    device=device,
                    k_steps=k_steps,
                    rollout_ode_steps=args.rollout_ode_steps,
                    rollout_solver=args.rollout_solver,
                    rollout_t_power=args.rollout_t_power,
                    clean_step_weight=args.clean_step_weight,
                    cerra_ch_weights=cerra_ch_weights,
                    metar_drop_frac=args.metar_drop_frac,
                    metar_loss_weight=args.metar_loss_weight,
                    metar_ch_weights=metar_ch_weights,
                    sat_loss_weight=sat_loss_weight,
                    noise_rho=args.noise_rho,
                    step_seed=global_step * 17 + step_i,
                    cerra_delta_scale=cerra_delta_scale,
                    metar_delta_scale=metar_delta_scale,
                    norm_profile=norm_profile,
                    fv_lambda=fv_lam,
                    fv_cerra_scale=args.fv_cerra_scale,
                    fv_radar_scale=args.fv_radar_scale,
                    time_sampler=args.time_sampler,
                    pure_noise_t_prob=args.pure_noise_t_prob,
                    ctx_noise_std=args.ctx_noise_std,
                    supervise_all_steps=args.supervise_all_steps,
                    backward_per_step=True,
                    grad_accum=window_size,
                    amp_enabled=(device.type == "cuda"),
                )
            elif args.ar_mode == "diff_flow":
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    loss, metrics = diff_flow_step(
                        model=train_model,
                        batch=batch,
                        device=device,
                        k_steps=k_steps,
                        diff_t_min=args.diff_t_min,
                        clean_step_weight=args.clean_step_weight,
                        clean_anchor_weight=args.clean_anchor_weight,
                        cerra_ch_weights=cerra_ch_weights,
                        metar_drop_frac=args.metar_drop_frac,
                        metar_loss_weight=args.metar_loss_weight,
                        metar_ch_weights=metar_ch_weights,
                        sat_loss_weight=sat_loss_weight,
                        noise_rho=args.noise_rho,
                        cerra_delta_scale=cerra_delta_scale,
                        metar_delta_scale=metar_delta_scale,
                        norm_profile=norm_profile,
                        fv_lambda=fv_lam,
                        fv_cerra_scale=args.fv_cerra_scale,
                        fv_radar_scale=args.fv_radar_scale,
                        time_sampler=args.time_sampler,
                        pure_noise_t_prob=args.pure_noise_t_prob,
                        ctx_noise_std=args.ctx_noise_std,
                        supervise_all_steps=args.supervise_all_steps,
                    )
                (loss / float(window_size)).backward()
            elif args.ar_mode == "joint_strata_flow":
                clean_batch = {
                    "grid_ctx": batch["grid_seq"][:, 0],
                    "grid_tgt": batch["grid_seq"][:, 1],
                    "metar_ctx": batch["metar_seq"][:, 0],
                    "metar_tgt": batch["metar_seq"][:, 1],
                    "sat_mask_ctx": batch["sat_mask_seq"][:, 0],
                    "sat_mask_tgt": batch["sat_mask_seq"][:, 1],
                    "radar_mask_ctx": batch["radar_mask_seq"][:, 0],
                    "radar_mask_tgt": batch["radar_mask_seq"][:, 1],
                    "metar_mask_ctx": batch["metar_mask_seq"][:, 0],
                    "metar_mask_tgt": batch["metar_mask_seq"][:, 1],
                    "static": batch["static"],
                    "global_cond": batch["global_cond_seq"][:, 0],
                }
                if "landcover" in batch:
                    clean_batch["landcover"] = batch["landcover"]
                if "solar_2d_seq" in batch:
                    clean_batch["solar_2d"] = batch["solar_2d_seq"][:, 0]
                if "past_tendency" in batch:
                    clean_batch["past_tendency"] = batch["past_tendency"]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    loss_flow, m_flow = trainer_step(
                        train_model, clean_batch, device,
                        cerra_ch_weights=cerra_ch_weights, use_residual=True,
                        metar_drop_frac=args.metar_drop_frac, sat_loss_weight=sat_loss_weight,
                        noise_rho=args.noise_rho, cerra_delta_scale=cerra_delta_scale,
                        metar_delta_scale=metar_delta_scale, fv_lambda=fv_lam,
                        pure_noise_t_prob=args.pure_noise_t_prob,
                    )
                (loss_flow / float(window_size)).backward()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    loss_ar, m_ar = _strata_det_step(
                        model=train_model, batch=batch, device=device, k_steps=k_steps,
                        cerra_ch_weights=cerra_ch_weights, huber_delta=args.huber_delta,
                        sat_loss_weight=0.0, radar_loss_weight=0.0, metar_loss_weight=1.0,
                        cerra_delta_scale=cerra_delta_scale, metar_delta_scale=metar_delta_scale,
                        norm_profile=norm_profile, supervise_all_steps=args.supervise_all_steps,
                    )
                ((args.strata_weight * loss_ar) / float(window_size)).backward()
                metrics = {
                    "loss": m_flow["loss"] + args.strata_weight * m_ar["loss"],
                    "loss_cerra": m_flow["loss_cerra"],
                    "loss_sat": m_flow["loss_sat"],
                    "loss_radar": m_flow["loss_radar"],
                    "loss_metar": m_ar["loss_metar"],
                }
            else:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    loss, metrics = _strata_det_step(
                        model=train_model, batch=batch, device=device, k_steps=k_steps,
                        cerra_ch_weights=cerra_ch_weights, huber_delta=args.huber_delta,
                        cerra_delta_scale=cerra_delta_scale, metar_delta_scale=metar_delta_scale,
                        norm_profile=norm_profile, supervise_all_steps=args.supervise_all_steps,
                    )
                (loss / float(window_size)).backward()

            if step_i % grad_accum == 0 or step_i == n_batches:
                set_lr_multiplier(opt, mult)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                update_ema(ema_model, model, args.ema_decay)
                global_step += 1

            for k, v in metrics.items():
                running[k] = running.get(k, 0.0) + v

            if step_i % 50 == 0 or step_i == n_batches:
                avg = {k: v / step_i for k, v in running.items()}
                anc_s = f" ar={avg['loss_ar']:.4f} cln={avg['loss_clean']:.4f}" if "loss_clean" in avg else ""
                log.info(
                    "AR Ep %02d [%d/%d] k=%d lr=%.2e fv=%.2f | loss=%.4f%s (cerra=%.4f sat=%.4f rad=%.4f metar=%.4f)",
                    epoch + 1, step_i, n_batches, k_steps, lr, fv_lam,
                    avg["loss"], anc_s, avg["loss_cerra"], avg["loss_sat"], avg["loss_radar"], avg["loss_metar"],
                )

        val_ar = evaluate_ar(
            eval_model, val_loader, device, args.max_steps, t2m_std,
            ar_mode=args.ar_mode, cerra_delta_scale=cerra_delta_scale,
            metar_delta_scale=metar_delta_scale, norm_profile=norm_profile,
        )
        lead_max = 3 * args.max_steps
        ar_score = val_ar[f"cerra_t2m_{lead_max}h"] + 0.5 * val_ar[f"metar_t2m_{lead_max}h"]
        _log_ar_val(f"AR Ep {epoch + 1:02d} DONE ({time.time() - t0_ep:.1f}s)", val_ar)

        merged_args = {
            **c_args,
            **vars(args),
            "img_size": img_size,
            "xsa": use_xsa,
            "metar_trunk_grad_scale": metar_trunk_grad_scale,
        }
        state = {
            "epoch": epoch,
            "global_step": global_step,
            "best_val": min(best_ar_score, ar_score),
            "model": model.state_dict(),
            "ema": ema_model.state_dict(),
            "opt": opt.state_dict(),
            "args": merged_args,
            "v7_local": ({"local_window": True, "window_radius": int(window_radius)} if use_local else None),
        }
        torch.save(state, args.out_dir / "last.pt")
        if ar_score < best_ar_score:
            best_ar_score = ar_score
            state["best_val"] = best_ar_score
            torch.save(state, args.out_dir / "best.pt")
            log.info("New best AR checkpoint -> %s (ar_score=%.4f)", args.out_dir / "best.pt", best_ar_score)


if __name__ == "__main__":
    main()
