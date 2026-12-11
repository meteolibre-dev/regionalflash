"""STRATA-inspired Multi-Step Autoregressive (AR) Fine-Tuning for RegionalFlash JiT-3D.

Inspired by STRATA (arXiv:2606.31248) and Isobar/GraphCast multi-step rollout fine-tuning:
after 1-step pretraining, fine-tune the model autoregressively for up to K=4 steps (+12h)
so it learns to suppress rollout drift, phase lag, and compounding artifacts over 24h rollouts.

Supports four AR modes (`--ar-mode`):
  1. `joint_strata_flow` (DEFAULT):
     - Combines clean 1-step Rectified Flow (`trainer_step`) with multi-step differentiable
       STRATA CERRA+METAR Huber rollout loss (`_strata_det_step`) using sequential backward.
  2. `flow_rollout`:
     - Preserves full generative sharpness & ensemble spread (no blurry deterministic collapse).
     - Rolls the EMA model `K - 1` steps under `no_grad` with fast Euler ODE (`--rollout-ode-steps 6`),
       hybrid METAR forcing, and FlashEdges on-manifold `project_ar_feedback`.
     - Computes the full Rectified Flow x-prediction loss on every rollout step `1..K`
       (when `--supervise-all-steps` is enabled, accumulating gradients per step for constant VRAM)
       or only on the final step `K` (`--no-supervise-all-steps`).
  3. `diff_flow`:
     - Differentiable Rollout Flow Matching (DRFM): unrolls `K - 1` steps with a single
       differentiable forward pass at random `t_1 ~ U(diff_t_min, 1.0)`, then computes full
       Rectified Flow x-prediction loss with gradients flowing through earlier steps (and
       optionally supervises every intermediate step `1..K-1` with zero extra forward passes).
  4. `strata_det`:
     - Unrolls `K` differentiable deterministic steps (`t_flow = 1.0`, `xt = 0`) using gradient
       checkpointing and computes channel-normalized Huber loss (`delta=1.0`) averaged across
       all rollout steps `1..K` (`--supervise-all-steps`, default) or on the final frame only.

Logs true 4-step (+3h, +6h, +9h, +12h) autoregressive validation T2m MAE (CERRA & METAR)
every epoch and saves `best.pt` on the lowest +12h AR error.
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
    project_ar_feedback,
    sample_next_step,
    trainer_step,
)
from .model import RegionalFlashJiT3D, infer_air_attn_heads, infer_metar_head_type, infer_solar_2d_channels
from .solar import N_SOLAR_2D_CHANNELS
from .train import build_cerra_channel_weights, update_ema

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
    sat_loss_weight: float | None = None,
    radar_loss_weight: float = 0.25,
    metar_count_denom: float = 15.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Rectified Flow x-prediction loss matching `flow.trainer_step` for intermediate DRFM steps."""
    _, _, H, W = pred_grid.shape
    w_t = (1.0 / (t_4d + 1e-2) ** 2).clamp(0.9, 10.0)

    cerra_err = w_t * (pred_grid[:, :C_CERRA] - x0_grid[:, :C_CERRA]) ** 2
    cerra_per_ch = cerra_err.mean(dim=(0, 2, 3))
    loss_cerra = (cerra_per_ch * cerra_ch_weights).mean() if cerra_ch_weights is not None else cerra_per_ch.mean()

    sat_err = w_t * (pred_grid[:, C_CERRA : C_CERRA + C_SAT] - x0_grid[:, C_CERRA : C_CERRA + C_SAT]) ** 2
    loss_sat = (sat_err * sat_m).sum() / (sat_m.sum() * C_SAT).clamp(min=1.0)

    rad_err = w_t * (pred_grid[:, C_CERRA + C_SAT :] - x0_grid[:, C_CERRA + C_SAT :]) ** 2
    loss_radar = (rad_err * rad_m).sum() / rad_m.sum().clamp(min=1.0)

    met_err = w_t * (pred_metar - x0_metar) ** 2
    if metar_count_denom > 0:
        area_scale = float(H * W) / float(config.PATCH_SIZE * config.PATCH_SIZE)
        n_i = met_m[:, :1].sum(dim=(1, 2, 3))
        count_factor = n_i / (float(metar_count_denom) * area_scale)
        cnt_ic = met_m.sum(dim=(2, 3)).clamp(min=1.0)
        patch_mean_ic = (met_err * met_m).sum(dim=(2, 3)) / cnt_ic
        loss_metar = (patch_mean_ic * count_factor[:, None]).mean()
    else:
        loss_metar = (met_err * met_m).sum() / met_m.sum().clamp(min=1.0)

    eff_sat_w = (1.2 if has_tendency_norm else 0.35) if sat_loss_weight is None else float(sat_loss_weight)
    total = loss_cerra + eff_sat_w * loss_sat + radar_loss_weight * loss_radar + metar_loss_weight * loss_metar
    metrics = {
        "loss": float(total.detach().item()),
        "loss_cerra": float(loss_cerra.detach().item()),
        "loss_sat": float(loss_sat.detach().item()),
        "loss_radar": float(loss_radar.detach().item()),
        "loss_metar": float(loss_metar.detach().item()),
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
    grid_seq = batch["grid_seq"].to(device, non_blocking=True)             # (B, L, 69, H, W)
    metar_seq = batch["metar_seq"].to(device, non_blocking=True)           # (B, L, 6, H, W)
    sat_m_seq = batch["sat_mask_seq"].to(device, non_blocking=True)        # (B, L, 1, H, W)
    rad_m_seq = batch["radar_mask_seq"].to(device, non_blocking=True)      # (B, L, 1, H, W)
    met_m_seq = batch["metar_mask_seq"].to(device, non_blocking=True)      # (B, L, 6, H, W)
    static = batch["static"].to(device, non_blocking=True)                 # (B, 6, H, W)
    landcover = batch["landcover"].to(device, non_blocking=True) if "landcover" in batch else None
    solar_2d_seq = batch["solar_2d_seq"].to(device, non_blocking=True) if "solar_2d_seq" in batch else None
    g_cond_seq = batch["global_cond_seq"].to(device, non_blocking=True)    # (B, K_max, 14)

    B, _, _, H, W = grid_seq.shape
    g_rmask = _build_grid_residual_mask(device)
    m_rmask = _build_metar_residual_mask(device)
    g_scale = _expand_grid_delta_scale(cerra_delta_scale, device, grid_seq.dtype, unbatched=False)
    m_scale = _expand_metar_delta_scale(metar_delta_scale, device, metar_seq.dtype, unbatched=False)

    cur_g = grid_seq[:, 0]
    cur_m = metar_seq[:, 0]
    met_m0 = met_m_seq[:, 0].bool()
    met_any0 = met_m0.any(dim=1, keepdim=True).float()

    zeros_g = torch.zeros_like(cur_g)
    zeros_m = torch.zeros_like(cur_m)
    t_one = torch.ones((B, 1), device=device, dtype=g_cond_seq.dtype)

    def _one_step(g_in, m_in, sm_c, sm_t, rm_c, rm_t, gc_base, sol_s):
        f0 = torch.cat([g_in, m_in, sm_c, rm_c, met_any0, static], dim=1)
        f1 = torch.cat([zeros_g, zeros_m, sm_t, rm_t, met_any0, static], dim=1)
        x_in = torch.stack([f0, f1], dim=2)
        gc = torch.cat([gc_base, t_one], dim=1)
        x0_g, x0_m = model(x_in, gc, m_in, zeros_m, met_any0, static, landcover=landcover, solar_2d=sol_s)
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
            pg, pm = checkpoint(_one_step, cur_g, cur_m, sm_c, sm_t, rm_c, rm_t, gc_base, sol_s, use_reentrant=False)
        else:
            pg, pm = _one_step(cur_g, cur_m, sm_c, sm_t, rm_c, rm_t, gc_base, sol_s)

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
            # Differentiable on-manifold clamping & masking for intermediate AR steps
            cur_g = torch.cat([
                pg[:, :C_CERRA].clamp(-8.0, 8.0),
                torch.where(sm_t > 0.5, pg[:, C_CERRA : C_CERRA + C_SAT].clamp(sat_lo, sat_hi), torch.zeros_like(pg[:, C_CERRA : C_CERRA + C_SAT])),
                torch.where(rm_t > 0.5, pg[:, C_CERRA + C_SAT :].clamp(rad_lo, rad_hi), torch.zeros_like(pg[:, C_CERRA + C_SAT :])),
            ], dim=1)
            cur_m = torch.where(met_m0, pm.clamp(met_lo, met_hi), torch.zeros_like(pm))

    assert total_loss is not None and n_supervised > 0
    total_loss = total_loss / float(n_supervised)
    metrics = {mk: mv / float(n_supervised) for mk, mv in acc_metrics.items()}
    return total_loss, metrics


def _flow_rollout_step(
    train_model: torch.nn.Module,
    rollout_model: torch.nn.Module,
    batch: dict[str, torch.Tensor],
    device: torch.device,
    k_steps: int,
    rollout_ode_steps: int,
    cerra_ch_weights: torch.Tensor | None,
    metar_drop_frac: float,
    noise_rho: float,
    step_seed: int,
    cerra_delta_scale: torch.Tensor | None = None,
    metar_delta_scale: torch.Tensor | None = None,
    norm_profile: ObsNormProfile | None = None,
    supervise_all_steps: bool = True,
    backward_per_step: bool = False,
    amp_enabled: bool = False,
) -> tuple[torch.Tensor | None, dict[str, float]]:
    """Rollout-Conditioned Rectified Flow: roll under `no_grad`, flow-match step `K` or all steps `1..K`.

    When `supervise_all_steps=True` and `backward_per_step=True`, each step's scaled loss
    `(loss_s / k_steps)` is backpropagated immediately before advancing the detached rollout,
    keeping peak VRAM identical to 1-step training.
    """
    grid_seq = batch["grid_seq"].to(device, non_blocking=True)
    metar_seq = batch["metar_seq"].to(device, non_blocking=True)
    sat_m_seq = batch["sat_mask_seq"].to(device, non_blocking=True)
    rad_m_seq = batch["radar_mask_seq"].to(device, non_blocking=True)
    met_m_seq = batch["metar_mask_seq"].to(device, non_blocking=True)
    static = batch["static"].to(device, non_blocking=True)
    landcover = batch["landcover"].to(device, non_blocking=True) if "landcover" in batch else None
    solar_2d_seq = batch["solar_2d_seq"].to(device, non_blocking=True) if "solar_2d_seq" in batch else None
    g_cond_seq = batch["global_cond_seq"].to(device, non_blocking=True)

    cur_g = grid_seq[:, 0]
    cur_m = metar_seq[:, 0]
    cur_mm = met_m_seq[:, 0]

    total_loss: torch.Tensor | None = None
    acc_metrics: dict[str, float] = {}
    n_sup = k_steps if supervise_all_steps else 1

    for s in range(k_steps):
        is_last = (s == k_steps - 1)
        if supervise_all_steps or is_last:
            step_batch = {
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

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                loss_s, m_s = trainer_step(
                    train_model,
                    step_batch,
                    device,
                    cerra_ch_weights=cerra_ch_weights,
                    use_residual=True,
                    metar_drop_frac=(metar_drop_frac if s == 0 else 0.0),
                    noise_rho=noise_rho,
                    cerra_delta_scale=cerra_delta_scale,
                    metar_delta_scale=metar_delta_scale,
                )
            if backward_per_step:
                (loss_s / float(n_sup)).backward()
            else:
                total_loss = loss_s if total_loss is None else (total_loss + loss_s)
            for mk, mv in m_s.items():
                acc_metrics[mk] = acc_metrics.get(mk, 0.0) + mv

        # Advance rollout under no_grad with exact on-manifold AR feedback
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
                    cerra_delta_scale=cerra_delta_scale,
                    metar_delta_scale=metar_delta_scale,
                )
                cur_g, cur_m = project_ar_feedback(
                    pg, pm, sat_m_seq[:, s + 1], rad_m_seq[:, s + 1], cur_mm, norm_profile=norm_profile,
                )
            if was_training:
                rollout_model.train()

    metrics = {mk: mv / float(n_sup) for mk, mv in acc_metrics.items()}
    if backward_per_step:
        return None, metrics
    assert total_loss is not None
    return total_loss / float(n_sup), metrics


def _diff_flow_step(
    model: torch.nn.Module,
    batch: dict[str, torch.Tensor],
    device: torch.device,
    k_steps: int,
    diff_t_min: float,
    cerra_ch_weights: torch.Tensor | None,
    metar_drop_frac: float,
    noise_rho: float,
    cerra_delta_scale: torch.Tensor | None = None,
    metar_delta_scale: torch.Tensor | None = None,
    norm_profile: ObsNormProfile | None = None,
    supervise_all_steps: bool = True,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Differentiable Rollout Flow Matching (DRFM) with random intermediate flow time t_1 ~ U(t_min, 1.0):
      - For k_steps == 1: standard clean 1-step Rectified Flow anchor.
      - For k_steps >= 2: unrolls K-1 steps with a single differentiable forward pass per step
        starting from noisy target at random t_1 ~ Uniform(diff_t_min, 1.0) (covering the full
        sharp-to-coarse blur spectrum and sending AR gradients across the whole flow trajectory),
        and when `supervise_all_steps=True` also supervises each intermediate x-prediction at zero
        extra forward-pass cost before computing the final step-K Rectified Flow loss.
    """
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
    g_cond_seq = batch["global_cond_seq"].to(device, non_blocking=True)

    B = grid_seq.shape[0]
    g_rmask = _build_grid_residual_mask(device)
    m_rmask = _build_metar_residual_mask(device)
    g_scale = _expand_grid_delta_scale(cerra_delta_scale, device, grid_seq.dtype, unbatched=False)
    m_scale = _expand_metar_delta_scale(metar_delta_scale, device, metar_seq.dtype, unbatched=False)

    cur_g = grid_seq[:, 0]
    cur_m = metar_seq[:, 0]
    cur_mm = met_m_seq[:, 0]
    met_m0 = cur_mm.bool()
    met_any0 = met_m0.any(dim=1, keepdim=True).float()

    def _diff_randt_x0(g_in, m_in, sm_c, sm_t, rm_c, rm_t, gc_base, xt_g, xt_m, t_vec, sol_s):
        f0 = torch.cat([g_in, m_in, sm_c, rm_c, met_any0, static], dim=1)
        f1 = torch.cat([xt_g, xt_m, sm_t, rm_t, met_any0, static], dim=1)
        x_in = torch.stack([f0, f1], dim=2)
        gc = torch.cat([gc_base, t_vec], dim=1)
        return model(x_in, gc, m_in, xt_m, met_any0, static, landcover=landcover, solar_2d=sol_s)

    inter_loss: torch.Tensor | None = None
    acc_metrics: dict[str, float] = {}
    n_sup = 0

    for s in range(k_steps - 1):
        sm_c, sm_t = sat_m_seq[:, s], sat_m_seq[:, s + 1]
        rm_c, rm_t = rad_m_seq[:, s], rad_m_seq[:, s + 1]
        gc_base = g_cond_seq[:, s]
        sol_s = solar_2d_seq[:, s] if solar_2d_seq is not None else None

        # Sample random intermediate flow time t_1 ~ Uniform(diff_t_min, 1.0) per sample
        t_1 = diff_t_min + (1.0 - diff_t_min) * torch.rand((B, 1), device=device, dtype=gc_base.dtype)
        t_4d = t_1.view(B, 1, 1, 1)

        # Build noisy state xt at flow time t_1 around the ground-truth next frame (detached target)
        gt_g_next = grid_seq[:, s + 1]
        gt_m_next = metar_seq[:, s + 1]
        g_diff_ref = gt_g_next - cur_g.detach()
        if g_scale is not None:
            g_diff_ref = g_diff_ref / g_scale
        x0_g_ref = torch.where(g_rmask, g_diff_ref, gt_g_next)
        both_m = met_m0 & met_m_seq[:, s + 1].bool()
        m_diff_ref = gt_m_next - cur_m.detach()
        if m_scale is not None:
            m_diff_ref = (m_diff_ref / m_scale).clamp(-10.0, 10.0)
        x0_m_ref = torch.where(m_rmask & both_m, m_diff_ref, gt_m_next)
        # Keep non-station METAR x0_ref at 0 so xt_m matches the exact t*eps training marginal
        x0_m_ref = torch.where(met_m_seq[:, s + 1].bool(), x0_m_ref, torch.zeros_like(x0_m_ref))

        xt_g = (1.0 - t_4d) * x0_g_ref + t_4d * torch.randn_like(x0_g_ref)
        xt_m = (1.0 - t_4d) * x0_m_ref + t_4d * torch.randn_like(x0_m_ref)

        x0_g, x0_m = checkpoint(
            _diff_randt_x0, cur_g, cur_m, sm_c, sm_t, rm_c, rm_t, gc_base, xt_g, xt_m, t_1, sol_s,
            use_reentrant=False,
        )

        if supervise_all_steps:
            # Target uses live cur_g/cur_m so residual error `(pg - gt) / scale` backprops into earlier steps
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
                met_m=met_m_seq[:, s + 1].float(),
                cerra_ch_weights=cerra_ch_weights,
                has_tendency_norm=(cerra_delta_scale is not None),
            )
            inter_loss = loss_s if inter_loss is None else (inter_loss + loss_s)
            for mk, mv in m_s.items():
                acc_metrics[mk] = acc_metrics.get(mk, 0.0) + mv
            n_sup += 1

        g_step = x0_g * g_scale if g_scale is not None else x0_g
        m_step = x0_m * m_scale if m_scale is not None else x0_m
        pg = torch.where(g_rmask, g_step + cur_g, x0_g)
        pm = torch.where(m_rmask & met_m0, m_step + cur_m, x0_m)

        # Differentiable on-manifold AR feedback
        cur_g = torch.cat([
            pg[:, :C_CERRA].clamp(-8.0, 8.0),
            torch.where(sm_t > 0.5, pg[:, C_CERRA : C_CERRA + C_SAT].clamp(sat_lo, sat_hi), torch.zeros_like(pg[:, C_CERRA : C_CERRA + C_SAT])),
            torch.where(rm_t > 0.5, pg[:, C_CERRA + C_SAT :].clamp(rad_lo, rad_hi), torch.zeros_like(pg[:, C_CERRA + C_SAT :])),
        ], dim=1)
        cur_m = torch.where(met_m0, pm.clamp(met_lo, met_hi), torch.zeros_like(pm))

    # Step K: full Rectified Flow x-prediction at random t in (0, 1) with gradients into cur_g/cur_m!
    step_batch = {
        "grid_ctx": cur_g,
        "grid_tgt": grid_seq[:, k_steps],
        "metar_ctx": cur_m,
        "metar_tgt": metar_seq[:, k_steps],
        "sat_mask_ctx": sat_m_seq[:, k_steps - 1],
        "sat_mask_tgt": sat_m_seq[:, k_steps],
        "radar_mask_ctx": rad_m_seq[:, k_steps - 1],
        "radar_mask_tgt": rad_m_seq[:, k_steps],
        "metar_mask_ctx": cur_mm,
        "metar_mask_tgt": met_m_seq[:, k_steps],
        "static": static,
        "global_cond": g_cond_seq[:, k_steps - 1],
    }
    if landcover is not None:
        step_batch["landcover"] = landcover
    if solar_2d_seq is not None:
        step_batch["solar_2d"] = solar_2d_seq[:, k_steps - 1]

    loss_last, m_last = trainer_step(
        model,
        step_batch,
        device,
        cerra_ch_weights=cerra_ch_weights,
        use_residual=True,
        metar_drop_frac=(metar_drop_frac if k_steps == 1 else 0.0),
        noise_rho=noise_rho,
        cerra_delta_scale=cerra_delta_scale,
        metar_delta_scale=metar_delta_scale,
    )
    if inter_loss is None:
        return loss_last, m_last

    n_sup += 1
    total_loss = (inter_loss + loss_last) / float(n_sup)
    for mk, mv in m_last.items():
        acc_metrics[mk] = acc_metrics.get(mk, 0.0) + mv
    metrics = {mk: mv / float(n_sup) for mk, mv in acc_metrics.items()}
    return total_loss, metrics


@torch.no_grad()
def evaluate_ar(
    model: torch.nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    max_steps: int,
    t2m_std: float,
    sample_steps: int = 12,
    max_batches: int = 6,
    ar_mode: str = "flow_rollout",
    cerra_delta_scale: torch.Tensor | None = None,
    metar_delta_scale: torch.Tensor | None = None,
    norm_profile: ObsNormProfile | None = None,
) -> dict[str, float]:
    """Run true multi-step (+3h .. +3*max_steps h) AR rollouts on val and measure physical T2m MAE."""
    model.eval()
    prof = norm_profile or get_norm_profile("v3")
    cerra_t2m_idx = config.DYN_CHANNELS.index("t2m")
    metar_t2m_std = float(prof.metar_std[0])
    g_rmask = _build_grid_residual_mask(device)
    m_rmask = _build_metar_residual_mask(device)
    g_scale = _expand_grid_delta_scale(cerra_delta_scale, device, torch.float32, unbatched=False)
    m_scale = _expand_metar_delta_scale(metar_delta_scale, device, torch.float32, unbatched=False)

    c_err = [0.0] * max_steps
    c_cnt = [0] * max_steps
    m_err = [0.0] * max_steps
    m_cnt = [0] * max_steps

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
        g_cond_seq = batch["global_cond_seq"].to(device)

        cur_g = grid_seq[:, 0]
        cur_m = metar_seq[:, 0]
        cur_mm = met_m_seq[:, 0]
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
                    gc = torch.cat([g_cond_seq[:, s], t_one], dim=1)
                    x0_g, x0_m = model(x_in, gc, cur_m, zeros_m, met_any0, static, landcover=landcover, solar_2d=sol_s)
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
                        use_residual=True,
                        seed=200 + bi * 10 + s,
                        landcover=landcover,
                        solar_2d=sol_s,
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

            cur_g, cur_m = project_ar_feedback(
                pg.float(), pm.float(), sat_m_seq[:, s + 1], rad_m_seq[:, s + 1], cur_mm, norm_profile=prof,
            )

    out: dict[str, float] = {}
    for s in range(max_steps):
        lead_h = 3 * (s + 1)
        out[f"cerra_t2m_{lead_h}h"] = c_err[s] / max(c_cnt[s], 1)
        out[f"metar_t2m_{lead_h}h"] = m_err[s] / max(m_cnt[s], 1)
    model.train()
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(description="STRATA-inspired Multi-Step AR Fine-Tuning for RegionalFlash")
    p.add_argument("--data-dir", type=Path, default=config.PROCESSED_DIR)
    p.add_argument("--init-from", type=Path, required=True, help="Pretrained 1-step checkpoint (best.pt)")
    p.add_argument("--out-dir", type=Path, default=config.ROOT_DIR / "runs" / "jit3d_ar_ft")
    p.add_argument("--ar-mode", choices=["flow_rollout", "strata_det", "diff_flow", "joint_strata_flow"], default="joint_strata_flow")
    p.add_argument("--max-steps", type=int, default=4, help="Max AR steps (4 = 12h rollout)")
    p.add_argument("--strata-weight", type=float, default=0.5, help="Weight of CERRA+METAR multi-step STRATA Huber loss in joint_strata_flow")
    p.add_argument("--rollout-ode-steps", type=int, default=6, help="ODE steps during K-1 rollout in flow_rollout mode")
    p.add_argument("--diff-t-min", type=float, default=0.2, help="Min intermediate flow time t_1 ~ U(t_min, 1.0) in diff_flow mode")
    p.add_argument("--p-1step", type=float, default=0.25, help="Fraction of batches kept at K=1 anchor in flow_rollout")
    p.add_argument("--huber-delta", type=float, default=1.0, help="Huber delta in strata_det mode")
    p.add_argument(
        "--supervise-all-steps",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Average AR supervision across all rollout steps 1..K (use --no-supervise-all-steps for final step K only)",
    )

    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--train-samples-per-epoch", type=int, default=16384)
    p.add_argument("--val-samples", type=int, default=512)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--min-lr", type=float, default=2e-6)
    p.add_argument("--warmup-steps", type=int, default=200)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--metar-drop-frac", type=float, default=0.15)
    p.add_argument("--noise-rho", type=float, default=0.0)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--prefetch-factor", type=int, default=1)
    p.add_argument("--add-solar-2d", action="store_true", help="Attach zero-initialized Solar2DEmbed when warm-starting from a pre-v4 checkpoint")
    p.add_argument("--compile", action="store_true")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    ckpt = torch.load(args.init_from, map_location=device, weights_only=False)
    c_args = ckpt.get("args", {})
    ema_sd = ckpt["ema"]
    lc_w = ema_sd.get("landcover_embed.soft_emb.0.weight")
    c_landcover = int(lc_w.shape[1]) if lc_w is not None else 0
    ckpt_solar_2d = infer_solar_2d_channels(ema_sd)
    air_attn_heads = infer_air_attn_heads(ema_sd)
    c_solar_2d = ckpt_solar_2d if ckpt_solar_2d > 0 else (N_SOLAR_2D_CHANNELS if args.add_solar_2d else 0)
    norm_version = str(c_args.get("norm_version", "v3"))
    norm_profile = get_norm_profile(norm_version)

    train_ds = RegionalFlashSequenceDataset(
        args.data_dir,
        split="train",
        max_steps=args.max_steps,
        random_crop=True,
        samples_per_epoch=args.train_samples_per_epoch,
        norm_version=norm_version,
    )
    val_ds = RegionalFlashSequenceDataset(
        args.data_dir,
        split="val",
        max_steps=args.max_steps,
        random_crop=True,
        samples_per_epoch=args.val_samples,
        seed=123,
        norm_version=norm_version,
    )
    log.info(
        "Loaded AR Sequence dataset (max_steps=%d, norm=%s, tendency_norm=%s): %d train anchors, %d val anchors",
        args.max_steps, norm_profile.version, norm_profile.tendency_norm, len(train_ds.anchors), len(val_ds.anchors),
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

    model = RegionalFlashJiT3D(
        img_size=(config.PATCH_SIZE, config.PATCH_SIZE),
        patch_size=(1, c_args.get("patch_xy", 8), c_args.get("patch_xy", 8)),
        embed_dim=c_args.get("embed_dim", 1024),
        depth=c_args.get("depth", 12),
        num_heads=c_args.get("num_heads", 16),
        kv_ctx_noise=0.0,
        metar_head_type=infer_metar_head_type(ema_sd),
        metar_head_layers=c_args.get("metar_head_layers", 2),
        c_landcover=c_landcover,
        c_solar_2d=c_solar_2d,
        air_attn_heads=air_attn_heads,
    ).to(device)
    strict_load = (ckpt_solar_2d == c_solar_2d)
    miss, unexp = model.load_state_dict(ema_sd, strict=strict_load)
    ema_model = copy.deepcopy(model).eval()
    for p_ema in ema_model.parameters():
        p_ema.requires_grad_(False)
    log.info(
        "Loaded pretrained EMA weights from %s (landcover=%d, solar_2d=%d, ar_mode=%s, supervise_all_steps=%s, missing=%s, unexpected=%s)",
        args.init_from, c_landcover, c_solar_2d, args.ar_mode, args.supervise_all_steps, miss, unexp,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95))
    train_model = torch.compile(model) if args.compile else model
    cerra_ch_weights = build_cerra_channel_weights(args.data_dir, device, tendency_norm=norm_profile.tendency_norm)
    cerra_delta_scale = (
        torch.from_numpy(load_cerra_delta_scale(args.data_dir)).to(device)
        if norm_profile.tendency_norm else None
    )
    metar_delta_scale = (
        torch.from_numpy(norm_profile.metar_residual_scale).to(device)
        if norm_profile.tendency_norm else None
    )
    t2m_std = float(train_ds.cerra_std[config.DYN_CHANNELS.index("t2m"), 0, 0])

    total_steps = args.epochs * len(train_loader)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    global_step = 0
    best_ar_score = float("inf")

    # Baseline 4-step AR evaluation before fine-tuning!
    base_val = evaluate_ar(
        ema_model, val_loader, device, args.max_steps, t2m_std,
        ar_mode=args.ar_mode, cerra_delta_scale=cerra_delta_scale,
        metar_delta_scale=metar_delta_scale, norm_profile=norm_profile,
    )
    log.info(
        "BASELINE (Ep 00) AR VAL (%s) | CERRA T2m: 3h=%.2f°C 6h=%.2f°C 9h=%.2f°C 12h=%.2f°C | "
        "METAR T2m: 3h=%.2f°C 6h=%.2f°C 9h=%.2f°C 12h=%.2f°C",
        "det" if args.ar_mode == "strata_det" else "ode12",
        base_val.get("cerra_t2m_3h", float("nan")), base_val.get("cerra_t2m_6h", float("nan")),
        base_val.get("cerra_t2m_9h", float("nan")), base_val.get("cerra_t2m_12h", float("nan")),
        base_val.get("metar_t2m_3h", float("nan")), base_val.get("metar_t2m_6h", float("nan")),
        base_val.get("metar_t2m_9h", float("nan")), base_val.get("metar_t2m_12h", float("nan")),
    )
    if args.ar_mode == "joint_strata_flow":
        base_det = evaluate_ar(
            ema_model, val_loader, device, args.max_steps, t2m_std,
            ar_mode="strata_det", cerra_delta_scale=cerra_delta_scale,
            metar_delta_scale=metar_delta_scale, norm_profile=norm_profile,
        )
        log.info(
            "BASELINE (Ep 00) AR VAL (det)   | CERRA T2m: 3h=%.2f°C 6h=%.2f°C 9h=%.2f°C 12h=%.2f°C | "
            "METAR T2m: 3h=%.2f°C 6h=%.2f°C 9h=%.2f°C 12h=%.2f°C",
            base_det.get("cerra_t2m_3h", float("nan")), base_det.get("cerra_t2m_6h", float("nan")),
            base_det.get("cerra_t2m_9h", float("nan")), base_det.get("cerra_t2m_12h", float("nan")),
            base_det.get("metar_t2m_3h", float("nan")), base_det.get("metar_t2m_6h", float("nan")),
            base_det.get("metar_t2m_9h", float("nan")), base_det.get("metar_t2m_12h", float("nan")),
        )

    for epoch in range(args.epochs):
        train_model.train()
        t0_ep = time.time()
        running: dict[str, float] = {}

        # STRATA Appendix E schedule: Stage 1 (N=2) for first ~47% of epochs, Stage 2 (N=4) for remainder
        if args.ar_mode in ("strata_det", "joint_strata_flow"):
            cur_max_k = 2 if epoch < max(1, int(round(0.47 * args.epochs))) else args.max_steps
        else:
            cur_max_k = min(args.max_steps, 2 + int(epoch * (args.max_steps - 1) / max(int(0.4 * args.epochs), 1)))
        log.info("Starting AR Ep %02d/%02d (curriculum k=%d, mode=%s)", epoch + 1, args.epochs, cur_max_k, args.ar_mode)

        for step_i, batch in enumerate(train_loader, 1):
            if global_step < args.warmup_steps:
                lr = args.lr * (global_step + 1) / max(args.warmup_steps, 1)
            else:
                prog = (global_step - args.warmup_steps) / max(total_steps - args.warmup_steps, 1)
                lr = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * min(prog, 1.0)))
            for pg in opt.param_groups:
                pg["lr"] = lr

            # Sample horizon K for this batch
            if args.ar_mode in ("strata_det", "joint_strata_flow"):
                k_steps = cur_max_k
            elif torch.rand(1).item() < args.p_1step:
                k_steps = 1
            else:
                k_steps = int(torch.randint(2, cur_max_k + 1, (1,)).item())

            opt.zero_grad(set_to_none=True)
            if args.ar_mode == "joint_strata_flow":
                # Sequential backward to keep peak VRAM identical to strata_det (~55 GB)!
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
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    loss_flow, m_flow = trainer_step(
                        train_model,
                        clean_batch,
                        device,
                        cerra_ch_weights=cerra_ch_weights,
                        use_residual=True,
                        metar_drop_frac=args.metar_drop_frac,
                        noise_rho=args.noise_rho,
                        cerra_delta_scale=cerra_delta_scale,
                        metar_delta_scale=metar_delta_scale,
                    )
                loss_flow.backward()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    loss_ar, m_ar = _strata_det_step(
                        model=train_model,
                        batch=batch,
                        device=device,
                        k_steps=k_steps,
                        cerra_ch_weights=cerra_ch_weights,
                        huber_delta=args.huber_delta,
                        sat_loss_weight=0.0,
                        radar_loss_weight=0.0,
                        metar_loss_weight=1.0,
                        cerra_delta_scale=cerra_delta_scale,
                        metar_delta_scale=metar_delta_scale,
                        norm_profile=norm_profile,
                        supervise_all_steps=args.supervise_all_steps,
                    )
                (args.strata_weight * loss_ar).backward()
                metrics = {
                    "loss": m_flow["loss"] + args.strata_weight * m_ar["loss"],
                    "loss_cerra": m_flow["loss_cerra"],
                    "loss_sat": m_flow["loss_sat"],
                    "loss_radar": m_flow["loss_radar"],
                    "loss_metar": m_ar["loss_metar"],
                }
            elif args.ar_mode == "flow_rollout":
                _, metrics = _flow_rollout_step(
                    train_model=train_model,
                    rollout_model=ema_model,
                    batch=batch,
                    device=device,
                    k_steps=k_steps,
                    rollout_ode_steps=args.rollout_ode_steps,
                    cerra_ch_weights=cerra_ch_weights,
                    metar_drop_frac=args.metar_drop_frac,
                    noise_rho=args.noise_rho,
                    step_seed=global_step * 17,
                    cerra_delta_scale=cerra_delta_scale,
                    metar_delta_scale=metar_delta_scale,
                    norm_profile=norm_profile,
                    supervise_all_steps=args.supervise_all_steps,
                    backward_per_step=True,
                    amp_enabled=(device.type == "cuda"),
                )
            else:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    if args.ar_mode == "diff_flow":
                        loss, metrics = _diff_flow_step(
                            model=train_model,
                            batch=batch,
                            device=device,
                            k_steps=k_steps,
                            diff_t_min=args.diff_t_min,
                            cerra_ch_weights=cerra_ch_weights,
                            metar_drop_frac=args.metar_drop_frac,
                            noise_rho=args.noise_rho,
                            cerra_delta_scale=cerra_delta_scale,
                            metar_delta_scale=metar_delta_scale,
                            norm_profile=norm_profile,
                            supervise_all_steps=args.supervise_all_steps,
                        )
                    else:
                        loss, metrics = _strata_det_step(
                            model=train_model,
                            batch=batch,
                            device=device,
                            k_steps=k_steps,
                            cerra_ch_weights=cerra_ch_weights,
                            huber_delta=args.huber_delta,
                            cerra_delta_scale=cerra_delta_scale,
                            metar_delta_scale=metar_delta_scale,
                            norm_profile=norm_profile,
                            supervise_all_steps=args.supervise_all_steps,
                        )
                loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            update_ema(ema_model, model, args.ema_decay)
            global_step += 1

            for k, v in metrics.items():
                running[k] = running.get(k, 0.0) + v

            if step_i % 50 == 0 or step_i == len(train_loader):
                avg = {k: v / step_i for k, v in running.items()}
                log.info(
                    "AR Ep %02d [%d/%d] k=%d lr=%.2e | loss=%.4f (cerra=%.4f sat=%.4f rad=%.4f metar=%.4f)",
                    epoch + 1, step_i, len(train_loader), k_steps, lr,
                    avg["loss"], avg["loss_cerra"], avg["loss_sat"], avg["loss_radar"], avg["loss_metar"],
                )

        val_ar = evaluate_ar(
            ema_model, val_loader, device, args.max_steps, t2m_std,
            ar_mode=args.ar_mode, cerra_delta_scale=cerra_delta_scale,
            metar_delta_scale=metar_delta_scale, norm_profile=norm_profile,
        )
        lead_max = 3 * args.max_steps
        ar_score = val_ar[f"cerra_t2m_{lead_max}h"] + 0.5 * val_ar[f"metar_t2m_{lead_max}h"]
        log.info(
            "AR Ep %02d DONE (%.1fs) [%s] | CERRA T2m: 3h=%.2f°C 6h=%.2f°C 9h=%.2f°C 12h=%.2f°C | "
            "METAR T2m: 3h=%.2f°C 6h=%.2f°C 9h=%.2f°C 12h=%.2f°C",
            epoch + 1, time.time() - t0_ep,
            "det" if args.ar_mode == "strata_det" else "ode12",
            val_ar.get("cerra_t2m_3h", float("nan")), val_ar.get("cerra_t2m_6h", float("nan")),
            val_ar.get("cerra_t2m_9h", float("nan")), val_ar.get("cerra_t2m_12h", float("nan")),
            val_ar.get("metar_t2m_3h", float("nan")), val_ar.get("metar_t2m_6h", float("nan")),
            val_ar.get("metar_t2m_9h", float("nan")), val_ar.get("metar_t2m_12h", float("nan")),
        )
        if args.ar_mode == "joint_strata_flow":
            val_det = evaluate_ar(
                ema_model, val_loader, device, args.max_steps, t2m_std,
                ar_mode="strata_det", cerra_delta_scale=cerra_delta_scale,
                metar_delta_scale=metar_delta_scale, norm_profile=norm_profile,
            )
            log.info(
                "AR Ep %02d VAL  [det]   | CERRA T2m: 3h=%.2f°C 6h=%.2f°C 9h=%.2f°C 12h=%.2f°C | "
                "METAR T2m: 3h=%.2f°C 6h=%.2f°C 9h=%.2f°C 12h=%.2f°C",
                epoch + 1,
                val_det.get("cerra_t2m_3h", float("nan")), val_det.get("cerra_t2m_6h", float("nan")),
                val_det.get("cerra_t2m_9h", float("nan")), val_det.get("cerra_t2m_12h", float("nan")),
                val_det.get("metar_t2m_3h", float("nan")), val_det.get("metar_t2m_6h", float("nan")),
                val_det.get("metar_t2m_9h", float("nan")), val_det.get("metar_t2m_12h", float("nan")),
            )

        merged_args = {**c_args, **vars(args)}
        state = {
            "epoch": epoch,
            "global_step": global_step,
            "best_val": min(best_ar_score, ar_score),
            "model": model.state_dict(),
            "ema": ema_model.state_dict(),
            "opt": opt.state_dict(),
            "args": merged_args,
        }
        torch.save(state, args.out_dir / "last.pt")
        if ar_score < best_ar_score:
            best_ar_score = ar_score
            state["best_val"] = best_ar_score
            torch.save(state, args.out_dir / "best.pt")
            log.info("New best AR checkpoint -> %s (ar_score=%.4f)", args.out_dir / "best.pt", best_ar_score)


if __name__ == "__main__":
    main()
