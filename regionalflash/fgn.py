"""1-step Functional Generative Network (FGN) Fair CRPS training & tiled inference for RegionalFlash v6.

Inspired by Google DeepMind's WeatherNext 2 (arXiv:2506.10772), adapted for 5.5 km regional
pan-European multimodal forecasting (`CERRA + SatWeave + OPERA Radar + METAR`):
  - 2-frame history input `[(t - 3h), (t)] -> (t + 3h)` (same T=2 sequence length as v5.1!)
  - Dual stochasticity:
      1. 32-d global noise `z_global ~ N(0, I)` modulating all AdaLN blocks (shared across all
         tiles of an ensemble member for seamless global synoptic coherence).
      2. Low-resolution 2D spatial Gaussian random field `z_spatial` (bilinearly upsampled from a
         coarse 1/8 grid on the full canvas and cropped per tile) for localized 5.5 km convection
         and cirrus filaments without tile seams.
  - Strictly proper unbiased Ensemble Fair CRPS loss (`M >= 2` draws per sample):
        CRPS_fair(X_{1:M}, y) = (1/M) sum |X_i - y| - (1 / (2 M (M - 1))) sum_{i != j} |X_i - X_j|
  - Single-pass (`1 NFE`) tiled full-Europe inference (`~20x` faster than 21-NFE Heun-11!).
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from . import config
from .flow import (
    C_CERRA,
    C_GRID,
    C_METAR,
    C_RADAR,
    C_SAT,
    _axis_tile_starts,
    _build_grid_residual_mask,
    _build_metar_residual_mask,
    _expand_grid_delta_scale,
    _expand_metar_delta_scale,
    _focal_log_freq_loss,
    default_tile_stride,
)
from .solar import solar_step_features, solar_step_insolation_2d_from_latlon


def _smooth_abs(x: torch.Tensor, eps: float = 1e-10) -> torch.Tensor:
    """C^inf smooth |x| in float32 (NaN-proof at x == 0 during Fair CRPS backward)."""
    return torch.sqrt(x * x + eps)


def sample_smooth_spatial_noise(
    B: int,
    C: int,
    H: int,
    W: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    coarse_stride: int = 8,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample a smooth 2D Gaussian random field of shape `(B, C, H, W)` with ~unit pixel variance.

    Samples i.i.d. N(0, 1) on a coarse `(H / coarse_stride, W / coarse_stride)` grid and
    bilinearly upsamples to `(H, W)` with variance-restoring gain `1.5`. Because the coarse grid
    spacing is fixed in physical pixels (~44 km), the spatial correlation length is invariant across
    128x128, 256x256, 512x512, and full 1069x1069 tiled inference.
    """
    if C <= 0:
        return torch.empty((B, 0, H, W), device=device, dtype=dtype)
    hc = max(2, math.ceil(H / coarse_stride) + 1)
    wc = max(2, math.ceil(W / coarse_stride) + 1)
    coarse = torch.randn((B, C, hc, wc), device=device, dtype=torch.float32, generator=generator)
    smooth = F.interpolate(coarse, size=(H, W), mode="bilinear", align_corners=False) * 1.5
    return smooth.to(dtype=dtype)


def fair_crps_components(
    preds: torch.Tensor,
    target: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute elementwise unbiased ensemble Fair CRPS and pairwise spread.

    Args:
        preds:  `(M, B, C, H, W)` float32 ensemble predictions (`M >= 2`).
        target: `(B, C, H, W)` float32 ground truth.
    Returns:
        crps:   `(B, C, H, W)` unbiased Fair CRPS (`skill - 0.5 * spread`).
        spread: `(B, C, H, W)` mean pairwise absolute difference `E|X_i - X_j|`.
    """
    M = preds.shape[0]
    assert M >= 2, f"Unbiased Fair CRPS requires M >= 2 ensemble draws, got M={M}"
    p = preds.float()
    t = target.float()
    skill = _smooth_abs(p - t.unsqueeze(0)).mean(dim=0)
    if M == 2:
        spread = _smooth_abs(p[0] - p[1])
    else:
        acc = torch.zeros_like(skill)
        n_pairs = 0
        for i in range(M):
            for j in range(i + 1, M):
                acc = acc + _smooth_abs(p[i] - p[j])
                n_pairs += 1
        spread = acc / float(n_pairs)
    crps = skill - 0.5 * spread
    return crps, spread


def spatial_gradient_fair_crps(
    preds: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor | None = None,
    ch_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Strictly proper Fair CRPS on 1-pixel horizontal & vertical spatial differences (dx, dy).

    Scores the joint distribution of adjacent-pixel transitions, which:
      - Directly crushes 8x8 ViT patch-boundary discontinuities,
      - Preserves sharp convective radar edges & cloud filaments without shrinking 95%-zero radar,
      - Masks both endpoints (mask[..., 1:] * mask[..., :-1]) so FOV borders never inject false edges.
    """
    p = preds.float()
    t = target.float()
    dx_p = p[..., :, 1:] - p[..., :, :-1]
    dx_t = t[..., :, 1:] - t[..., :, :-1]
    dy_p = p[..., 1:, :] - p[..., :-1, :]
    dy_t = t[..., 1:, :] - t[..., :-1, :]

    crps_dx, _ = fair_crps_components(dx_p, dx_t)
    crps_dy, _ = fair_crps_components(dy_p, dy_t)

    if mask is not None:
        m = mask.float()
        mx = m[..., :, 1:] * m[..., :, :-1]
        my = m[..., 1:, :] * m[..., :-1, :]
        c = p.shape[2]
        lx = (crps_dx * mx).sum() / (mx.sum() * c).clamp(min=1.0)
        ly = (crps_dy * my).sum() / (my.sum() * c).clamp(min=1.0)
        return 0.5 * (lx + ly)

    if ch_weights is not None:
        w = ch_weights.float()
        lx = (crps_dx.mean(dim=(0, 2, 3)) * w).mean()
        ly = (crps_dy.mean(dim=(0, 2, 3)) * w).mean()
        return 0.5 * (lx + ly)

    return 0.5 * (crps_dx.mean() + crps_dy.mean())


def fgn_trainer_step(
    model: torch.nn.Module,
    batch: dict[str, torch.Tensor],
    device: torch.device,
    cerra_ch_weights: torch.Tensor | None = None,
    use_residual: bool = True,
    n_ensemble: int = 2,
    global_noise_dim: int = 32,
    spatial_noise_ch: int = 4,
    spatial_noise_stride: int = 8,
    metar_drop_frac: float = 0.15,
    sat_loss_weight: float = 0.6,
    radar_loss_weight: float = 0.5,
    metar_loss_weight: float = 1.0,
    metar_count_denom: float = 15.0,
    cerra_delta_scale: torch.Tensor | None = None,
    metar_delta_scale: torch.Tensor | None = None,
    fv_sat_weight: float = 0.0,
    fv_alpha: float = 10.0,
    fv_scale: float = 0.4,
    grad_crps_cerra_weight: float = 0.0,
    grad_crps_sat_weight: float = 0.0,
    grad_crps_radar_weight: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """One 1-step FGN Fair CRPS training step on a 2-frame-history `(t-3h, t) -> (t+3h)` batch."""
    grid_prev = batch["grid_prev"].to(device, non_blocking=True)
    grid_ctx = batch["grid_ctx"].to(device, non_blocking=True)
    grid_tgt = batch["grid_tgt"].to(device, non_blocking=True)
    metar_prev = batch["metar_prev"].to(device, non_blocking=True)
    metar_ctx = batch["metar_ctx"].to(device, non_blocking=True)
    metar_tgt = batch["metar_tgt"].to(device, non_blocking=True)
    sat_m_prev = batch["sat_mask_prev"].to(device, non_blocking=True)
    sat_m_ctx = batch["sat_mask_ctx"].to(device, non_blocking=True)
    sat_m_tgt = batch["sat_mask_tgt"].to(device, non_blocking=True)
    rad_m_prev = batch["radar_mask_prev"].to(device, non_blocking=True)
    rad_m_ctx = batch["radar_mask_ctx"].to(device, non_blocking=True)
    rad_m_tgt = batch["radar_mask_tgt"].to(device, non_blocking=True)
    met_m_prev = batch["metar_mask_prev"].to(device, non_blocking=True).bool()
    met_m_ctx = batch["metar_mask_ctx"].to(device, non_blocking=True).bool()
    met_m_tgt = batch["metar_mask_tgt"].to(device, non_blocking=True).bool()
    static = batch["static"].to(device, non_blocking=True)
    landcover = batch["landcover"].to(device, non_blocking=True) if "landcover" in batch else None
    solar_2d = batch["solar_2d"].to(device, non_blocking=True) if "solar_2d" in batch else None
    g_cond = batch["global_cond"].to(device, non_blocking=True)

    B, _, H, W = grid_ctx.shape
    M = max(2, int(n_ensemble))

    # METAR station context dropout applied consistently to both t-3h and t so dropped stations
    # cannot leak from frame 0 and directly supervise unseen-location spatial interpolation.
    metar_prev_in = metar_prev
    metar_ctx_in = metar_ctx
    met_m_prev_in = met_m_prev
    met_m_ctx_in = met_m_ctx
    met_any_prev = met_m_prev_in.any(dim=1, keepdim=True)
    met_any_ctx = met_m_ctx_in.any(dim=1, keepdim=True)
    if metar_drop_frac > 0.0 and model.training:
        drop = (torch.rand(B, 1, H, W, device=device) < metar_drop_frac) & (met_any_ctx | met_any_prev)
        if drop.any():
            metar_prev_in = torch.where(drop, torch.zeros_like(metar_prev), metar_prev)
            metar_ctx_in = torch.where(drop, torch.zeros_like(metar_ctx), metar_ctx)
            met_m_prev_in = met_m_prev_in & ~drop
            met_m_ctx_in = met_m_ctx_in & ~drop
            met_any_prev = met_any_prev & ~drop
            met_any_ctx = met_any_ctx & ~drop

    # Build clean x0 targets (Norm v4 tendency-scaled residual for CERRA + slow METAR; absolute for Sat/Radar/fast METAR)
    if use_residual:
        g_rmask = _build_grid_residual_mask(device)
        m_rmask = _build_metar_residual_mask(device)
        g_scale = _expand_grid_delta_scale(cerra_delta_scale, device, grid_tgt.dtype, unbatched=False)
        m_scale = _expand_metar_delta_scale(metar_delta_scale, device, metar_tgt.dtype, unbatched=False)
        g_diff = grid_tgt - grid_ctx
        if g_scale is not None:
            g_diff = g_diff / g_scale
        x0_grid = torch.where(g_rmask, g_diff, grid_tgt)

        both_valid = met_m_ctx_in & met_m_tgt
        m_diff = metar_tgt - metar_ctx_in
        if m_scale is not None:
            m_diff = (m_diff / m_scale).clamp(-10.0, 10.0)
        x0_metar = torch.where(m_rmask & both_valid, m_diff, metar_tgt)
    else:
        x0_grid = grid_tgt
        x0_metar = metar_tgt

    # Assemble 2-frame history 5D input (B, 84, 2, H, W): frame0=(t-3h), frame1=(t)
    frame0 = torch.cat([grid_prev, metar_prev_in, sat_m_prev, rad_m_prev, met_any_prev.float(), static], dim=1)
    frame1 = torch.cat([grid_ctx, metar_ctx_in, sat_m_ctx, rad_m_ctx, met_any_ctx.float(), static], dim=1)
    x_in = torch.stack([frame0, frame1], dim=2)  # (B, 84, 2, H, W)

    # Repeat inputs M times along batch dim -> (M*B, ...) and draw M independent noise realizations
    x_in_m = x_in.repeat(M, 1, 1, 1, 1)
    g_cond_m = g_cond.repeat(M, 1)
    ctx_m_m = metar_ctx_in.repeat(M, 1, 1, 1)
    prev_m_m = metar_prev_in.repeat(M, 1, 1, 1)
    ctx_mm_m = met_any_ctx.float().repeat(M, 1, 1, 1)
    static_m = static.repeat(M, 1, 1, 1)
    lc_m = landcover.repeat(M, 1, 1, 1) if landcover is not None else None
    sol_m = solar_2d.repeat(M, 1, 1, 1) if solar_2d is not None else None

    z_global = torch.randn((M * B, global_noise_dim), device=device, dtype=g_cond.dtype)
    z_spatial = (
        sample_smooth_spatial_noise(
            M * B, spatial_noise_ch, H, W, device=device, dtype=grid_ctx.dtype, coarse_stride=spatial_noise_stride
        )
        if spatial_noise_ch > 0 else None
    )

    pred_grid_mb, pred_metar_mb = model(
        x_in=x_in_m,
        global_cond=g_cond_m,
        z_global=z_global,
        z_spatial=z_spatial,
        ctx_metar=ctx_m_m,
        prev_metar=prev_m_m,
        ctx_metar_mask=ctx_mm_m,
        static=static_m,
        landcover=lc_m,
        solar_2d=sol_m,
    )

    pred_grid = pred_grid_mb.view(M, B, C_GRID, H, W)
    pred_metar = pred_metar_mb.view(M, B, C_METAR, H, W)

    # 1. CERRA Fair CRPS (57 ch, unmasked, FastNet / t2m channel weights)
    crps_c, spr_c = fair_crps_components(pred_grid[:, :, :C_CERRA], x0_grid[:, :C_CERRA])
    crps_c_per_ch = crps_c.mean(dim=(0, 2, 3))
    if cerra_ch_weights is not None:
        loss_cerra = (crps_c_per_ch * cerra_ch_weights.float()).mean()
    else:
        loss_cerra = crps_c_per_ch.mean()
    spread_cerra = spr_c.mean()

    # 2. SatWeave Fair CRPS (11 ch, masked by geostationary FOV)
    sat_m = sat_m_tgt.float()
    crps_s, spr_s = fair_crps_components(
        pred_grid[:, :, C_CERRA : C_CERRA + C_SAT], x0_grid[:, C_CERRA : C_CERRA + C_SAT]
    )
    sat_denom = (sat_m.sum() * C_SAT).clamp(min=1.0)
    loss_sat = (crps_s * sat_m).sum() / sat_denom
    spread_sat = (spr_s * sat_m).sum() / sat_denom

    # Optional Sat-only ortho-FFT spectral sharpness term (default 0.0 for pure Fair CRPS test)
    if fv_sat_weight > 0.0:
        w_one = torch.ones((M * B, 1, 1, 1), device=device, dtype=torch.float32)
        f_sat = _focal_log_freq_loss(
            pred_grid_mb[:, C_CERRA : C_CERRA + C_SAT],
            x0_grid[:, C_CERRA : C_CERRA + C_SAT].repeat(M, 1, 1, 1),
            w_one,
            mask=sat_m.repeat(M, 1, 1, 1),
            ch_weights=None,
            alpha=fv_alpha,
            scale=fv_scale,
        )
    else:
        f_sat = loss_sat.new_zeros(())

    # 3. OPERA Radar Fair CRPS (1 ch, masked by valid radar coverage)
    rad_m = rad_m_tgt.float()
    crps_r, spr_r = fair_crps_components(
        pred_grid[:, :, C_CERRA + C_SAT :], x0_grid[:, C_CERRA + C_SAT :]
    )
    rad_denom = rad_m.sum().clamp(min=1.0)
    loss_radar = (crps_r * rad_m).sum() / rad_denom
    spread_radar = (spr_r * rad_m).sum() / rad_denom

    # Optional strictly proper spatial-gradient Fair CRPS (dx, dy) for cross-patch coherence & sharpness
    if grad_crps_cerra_weight > 0.0:
        gcrps_cerra = spatial_gradient_fair_crps(
            pred_grid[:, :, :C_CERRA], x0_grid[:, :C_CERRA], mask=None, ch_weights=cerra_ch_weights
        )
    else:
        gcrps_cerra = loss_cerra.new_zeros(())
    if grad_crps_sat_weight > 0.0:
        gcrps_sat = spatial_gradient_fair_crps(
            pred_grid[:, :, C_CERRA : C_CERRA + C_SAT], x0_grid[:, C_CERRA : C_CERRA + C_SAT], mask=sat_m
        )
    else:
        gcrps_sat = loss_sat.new_zeros(())
    if grad_crps_radar_weight > 0.0:
        gcrps_radar = spatial_gradient_fair_crps(
            pred_grid[:, :, C_CERRA + C_SAT :], x0_grid[:, C_CERRA + C_SAT :], mask=rad_m
        )
    else:
        gcrps_radar = loss_radar.new_zeros(())

    # 4. METAR sparse airport Fair CRPS (6 ch, station-count area-scaled weighted)
    met_m = met_m_tgt.float()
    crps_m, spr_m = fair_crps_components(pred_metar, x0_metar)
    if metar_count_denom > 0:
        area_scale = float(H * W) / float(config.PATCH_SIZE * config.PATCH_SIZE)
        n_i = met_m[:, :1].sum(dim=(1, 2, 3))  # (B,) stations per patch
        count_factor = n_i / (float(metar_count_denom) * area_scale)
        cnt_ic = met_m.sum(dim=(2, 3)).clamp(min=1.0)  # (B, 6)
        patch_mean_ic = (crps_m * met_m).sum(dim=(2, 3)) / cnt_ic
        loss_metar = (patch_mean_ic * count_factor[:, None]).mean()
    else:
        loss_metar = (crps_m * met_m).sum() / met_m.sum().clamp(min=1.0)
    spread_metar = (spr_m * met_m).sum() / met_m.sum().clamp(min=1.0)

    loss_grad_total = (
        float(grad_crps_cerra_weight) * gcrps_cerra
        + float(grad_crps_sat_weight) * gcrps_sat
        + float(grad_crps_radar_weight) * gcrps_radar
    )
    total_loss = (
        loss_cerra
        + float(sat_loss_weight) * loss_sat
        + float(fv_sat_weight) * f_sat
        + float(radar_loss_weight) * loss_radar
        + float(metar_loss_weight) * loss_metar
        + loss_grad_total
    )

    metrics = {
        "loss": float(total_loss.detach().item()),
        "crps_cerra": float(loss_cerra.detach().item()),
        "crps_sat": float(loss_sat.detach().item()),
        "crps_radar": float(loss_radar.detach().item()),
        "crps_metar": float(loss_metar.detach().item()),
        "gcrps_cerra": float(gcrps_cerra.detach().item()),
        "gcrps_sat": float(gcrps_sat.detach().item()),
        "gcrps_radar": float(gcrps_radar.detach().item()),
        "f_sat": float(f_sat.detach().item()),
        "spr_cerra": float(spread_cerra.detach().item()),
        "spr_sat": float(spread_sat.detach().item()),
        "spr_radar": float(spread_radar.detach().item()),
        "spr_metar": float(spread_metar.detach().item()),
    }
    return total_loss, metrics


@torch.no_grad()
def sample_next_step_fgn(
    model: torch.nn.Module,
    grid_prev: torch.Tensor,
    grid_ctx: torch.Tensor,
    metar_prev: torch.Tensor,
    metar_ctx: torch.Tensor,
    sat_mask_prev: torch.Tensor,
    sat_mask_ctx: torch.Tensor,
    sat_mask_tgt: torch.Tensor,
    radar_mask_prev: torch.Tensor,
    radar_mask_ctx: torch.Tensor,
    radar_mask_tgt: torch.Tensor,
    metar_mask_prev: torch.Tensor,
    metar_mask_ctx: torch.Tensor,
    static: torch.Tensor,
    global_cond: torch.Tensor,
    use_residual: bool = True,
    global_noise_dim: int = 32,
    spatial_noise_ch: int = 4,
    spatial_noise_stride: int = 8,
    seed: int | None = None,
    landcover: torch.Tensor | None = None,
    solar_2d: torch.Tensor | None = None,
    cerra_delta_scale: torch.Tensor | None = None,
    metar_delta_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass (`1 NFE`) FGN sampler for a batch of patches."""
    device = grid_ctx.device
    B, _, H, W = grid_ctx.shape
    gen = torch.Generator(device=device)
    if seed is not None:
        gen.manual_seed(seed)

    met_any_prev = metar_mask_prev.bool().any(dim=1, keepdim=True).float()
    met_any_ctx = metar_mask_ctx.bool().any(dim=1, keepdim=True).float()
    frame0 = torch.cat([grid_prev, metar_prev, sat_mask_prev, radar_mask_prev, met_any_prev, static], dim=1)
    frame1 = torch.cat([grid_ctx, metar_ctx, sat_mask_ctx, radar_mask_ctx, met_any_ctx, static], dim=1)
    x_in = torch.stack([frame0, frame1], dim=2)

    z_global = torch.randn((B, global_noise_dim), device=device, dtype=global_cond.dtype, generator=gen)
    z_spatial = (
        sample_smooth_spatial_noise(
            B, spatial_noise_ch, H, W, device=device, dtype=grid_ctx.dtype,
            coarse_stride=spatial_noise_stride, generator=gen,
        )
        if spatial_noise_ch > 0 else None
    )

    x0_g, x0_m = model(
        x_in=x_in,
        global_cond=global_cond,
        z_global=z_global,
        z_spatial=z_spatial,
        ctx_metar=metar_ctx,
        prev_metar=metar_prev,
        ctx_metar_mask=met_any_ctx,
        static=static,
        landcover=landcover,
        solar_2d=solar_2d,
    )
    x0_g = x0_g.float().clone()
    x0_m = x0_m.float()

    # On-manifold zeroing for off-coverage SatWeave & OPERA Radar
    x0_g[:, C_CERRA : C_CERRA + C_SAT] = torch.where(
        sat_mask_tgt > 0.5, x0_g[:, C_CERRA : C_CERRA + C_SAT], torch.zeros_like(x0_g[:, C_CERRA : C_CERRA + C_SAT])
    )
    x0_g[:, C_CERRA + C_SAT :] = torch.where(
        radar_mask_tgt > 0.5, x0_g[:, C_CERRA + C_SAT :], torch.zeros_like(x0_g[:, C_CERRA + C_SAT :])
    )

    x0_g = x0_g.to(grid_ctx.dtype)
    x0_m = x0_m.to(metar_ctx.dtype)
    if use_residual:
        g_rmask = _build_grid_residual_mask(device)
        m_rmask = _build_metar_residual_mask(device)
        g_scale = _expand_grid_delta_scale(cerra_delta_scale, device, x0_g.dtype, unbatched=False)
        m_scale = _expand_metar_delta_scale(metar_delta_scale, device, x0_m.dtype, unbatched=False)
        g_step = x0_g * g_scale if g_scale is not None else x0_g
        m_step = x0_m * m_scale if m_scale is not None else x0_m
        pred_grid = torch.where(g_rmask, g_step + grid_ctx, x0_g)
        pred_metar = torch.where(m_rmask & metar_mask_ctx.bool(), m_step + metar_ctx, x0_m)
    else:
        pred_grid, pred_metar = x0_g, x0_m
    return pred_grid, pred_metar


@torch.no_grad()
def sample_tiled_europe_fgn(
    model: torch.nn.Module,
    grid_prev: torch.Tensor,          # (69, H, W)
    grid_ctx: torch.Tensor,           # (69, H, W)
    metar_prev: torch.Tensor,         # (6, H, W)
    metar_ctx: torch.Tensor,          # (6, H, W)
    sat_mask_prev: torch.Tensor,      # (1, H, W)
    sat_mask_ctx: torch.Tensor,       # (1, H, W)
    sat_mask_tgt: torch.Tensor,       # (1, H, W)
    radar_mask_prev: torch.Tensor,    # (1, H, W)
    radar_mask_ctx: torch.Tensor,     # (1, H, W)
    radar_mask_tgt: torch.Tensor,     # (1, H, W)
    metar_mask_prev: torch.Tensor,    # (6, H, W)
    metar_mask_ctx: torch.Tensor,     # (6, H, W)
    static: torch.Tensor,             # (6, H, W)
    lat: torch.Tensor,                # (H, W)
    lon: torch.Tensor,                # (H, W)
    time_feats: torch.Tensor,         # (4,)
    ctx_unix_s: float,
    tgt_unix_s: float,
    noon_unix_s: float,
    tile_size: int = 256,
    stride: int = 0,
    tile_batch_size: int = 16,
    use_residual: bool = True,
    global_noise_dim: int = 32,
    spatial_noise_ch: int = 4,
    spatial_noise_stride: int = 8,
    seed: int | None = None,
    landcover: torch.Tensor | None = None,
    cerra_delta_scale: torch.Tensor | None = None,
    metar_delta_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass (`1 NFE`) tiled full-Europe FGN inference with raised-cosine blending.

    Uses ONE shared `z_global (32,)` and ONE full-domain smooth `z_spatial (C_s, H, W)` cropped
    identically on overlapping tiles -> zero tile seams at ~20x the speed of Heun-11!
    """
    device = grid_ctx.device
    _, H, W = grid_ctx.shape
    patch_xy = int(getattr(model, "patch_size", (1, 8, 8))[1])
    if stride <= 0:
        stride = default_tile_stride(tile_size, patch_xy)

    gen = torch.Generator(device=device)
    if seed is not None:
        gen.manual_seed(seed)

    # Single coherent stochastic draw for the entire European domain
    z_global_1 = torch.randn((1, global_noise_dim), device=device, dtype=torch.float32, generator=gen)
    z_spatial_full = (
        sample_smooth_spatial_noise(
            1, spatial_noise_ch, H, W, device=device, dtype=torch.float32,
            coarse_stride=spatial_noise_stride, generator=gen,
        ).squeeze(0)
        if spatial_noise_ch > 0 else None
    )

    met_any_prev = metar_mask_prev.bool().any(dim=0, keepdim=True).float()
    met_any_ctx = metar_mask_ctx.bool().any(dim=0, keepdim=True).float()
    frame0_full = torch.cat([grid_prev, metar_prev, sat_mask_prev, radar_mask_prev, met_any_prev, static], dim=0)
    frame1_full = torch.cat([grid_ctx, metar_ctx, sat_mask_ctx, radar_mask_ctx, met_any_ctx, static], dim=0)

    lat_np = lat.detach().cpu().numpy()
    lon_np = lon.detach().cpu().numpy()
    tf_cpu = time_feats.detach().cpu()

    c_solar_2d = int(getattr(model, "c_solar_2d", 0))
    if c_solar_2d > 0:
        cerra_unix_s = float(ctx_unix_s) - 2.0 * 3600.0
        sol_np = solar_step_insolation_2d_from_latlon(
            cerra_unix_s, lat_np, lon_np, step_hours=float(config.STEP_HOURS)
        )
        solar_2d_full: torch.Tensor | None = torch.from_numpy(sol_np).to(device=device, dtype=grid_ctx.dtype)
    else:
        solar_2d_full = None

    ys = _axis_tile_starts(H, 0, H, tile_size, stride, 0)
    xs = _axis_tile_starts(W, 0, W, tile_size, stride, 0)
    coords = [(y0, x0) for y0 in ys for x0 in xs]

    # Smooth 2D raised-cosine window (exact same blending as sample_tiled_europe)
    w1d = 0.5 - 0.5 * torch.cos(
        2.0 * math.pi * (torch.arange(tile_size, device=device, dtype=torch.float32) + 0.5) / tile_size
    )
    w2d = (w1d[:, None] * w1d[None, :]).clamp(min=1e-4)  # (T, T)

    g_conds = []
    for y0, x0 in coords:
        cy, cx = y0 + tile_size // 2, x0 + tile_size // 2
        c_lat = float(lat_np[cy, cx])
        c_lon = float(lon_np[cy, cx])
        sol8 = torch.from_numpy(solar_step_features(ctx_unix_s, tgt_unix_s, noon_unix_s, c_lon, c_lat))
        gc = torch.cat([tf_cpu, torch.tensor([(c_lat - 48.0) / 15.0, (c_lon - 10.0) / 25.0], dtype=torch.float32), sol8])
        g_conds.append(gc)
    g_cond_all = torch.stack(g_conds, dim=0).to(device)  # (N_tiles, 14)

    acc_g = torch.zeros((C_GRID, H, W), device=device, dtype=torch.float32)
    acc_m = torch.zeros((C_METAR, H, W), device=device, dtype=torch.float32)
    acc_w = torch.zeros((1, H, W), device=device, dtype=torch.float32)

    n_tiles = len(coords)
    for start in range(0, n_tiles, tile_batch_size):
        end = min(start + tile_batch_size, n_tiles)
        sub = coords[start:end]
        B_t = len(sub)

        f0_b = torch.stack([frame0_full[:, y : y + tile_size, x : x + tile_size] for y, x in sub], dim=0)
        f1_b = torch.stack([frame1_full[:, y : y + tile_size, x : x + tile_size] for y, x in sub], dim=0)
        x_in_b = torch.stack([f0_b, f1_b], dim=2)
        cm_b = torch.stack([metar_ctx[:, y : y + tile_size, x : x + tile_size] for y, x in sub], dim=0)
        pm_b = torch.stack([metar_prev[:, y : y + tile_size, x : x + tile_size] for y, x in sub], dim=0)
        cmm_b = torch.stack([met_any_ctx[:, y : y + tile_size, x : x + tile_size] for y, x in sub], dim=0)
        st_b = torch.stack([static[:, y : y + tile_size, x : x + tile_size] for y, x in sub], dim=0)
        lc_b = (
            torch.stack([landcover[:, y : y + tile_size, x : x + tile_size] for y, x in sub], dim=0)
            if landcover is not None else None
        )
        sol_b = (
            torch.stack([solar_2d_full[:, y : y + tile_size, x : x + tile_size] for y, x in sub], dim=0)
            if solar_2d_full is not None else None
        )
        zs_b = (
            torch.stack([z_spatial_full[:, y : y + tile_size, x : x + tile_size] for y, x in sub], dim=0)
            if z_spatial_full is not None else None
        )
        zg_b = z_global_1.expand(B_t, -1)
        gc_b = g_cond_all[start:end]

        pg_b, pm_out_b = model(
            x_in=x_in_b,
            global_cond=gc_b,
            z_global=zg_b,
            z_spatial=zs_b,
            ctx_metar=cm_b,
            prev_metar=pm_b,
            ctx_metar_mask=cmm_b,
            static=st_b,
            landcover=lc_b,
            solar_2d=sol_b,
        )
        pg_b = pg_b.float()
        pm_out_b = pm_out_b.float()

        for bi, (y0, x0) in enumerate(sub):
            acc_g[:, y0 : y0 + tile_size, x0 : x0 + tile_size] += pg_b[bi] * w2d
            acc_m[:, y0 : y0 + tile_size, x0 : x0 + tile_size] += pm_out_b[bi] * w2d
            acc_w[:, y0 : y0 + tile_size, x0 : x0 + tile_size] += w2d

    x0_g = acc_g / acc_w.clamp(min=1e-6)
    x0_m = acc_m / acc_w.clamp(min=1e-6)

    # On-manifold zeroing for off-coverage SatWeave & OPERA Radar
    x0_g[C_CERRA : C_CERRA + C_SAT] = torch.where(
        sat_mask_tgt > 0.5, x0_g[C_CERRA : C_CERRA + C_SAT], torch.zeros_like(x0_g[C_CERRA : C_CERRA + C_SAT])
    )
    x0_g[C_CERRA + C_SAT :] = torch.where(
        radar_mask_tgt > 0.5, x0_g[C_CERRA + C_SAT :], torch.zeros_like(x0_g[C_CERRA + C_SAT :])
    )

    if use_residual:
        g_rmask = _build_grid_residual_mask(device).squeeze(0)
        m_rmask = _build_metar_residual_mask(device).squeeze(0)
        g_scale = _expand_grid_delta_scale(cerra_delta_scale, device, torch.float32, unbatched=True)
        m_scale = _expand_metar_delta_scale(metar_delta_scale, device, torch.float32, unbatched=True)
        g_step = x0_g * g_scale if g_scale is not None else x0_g
        m_step = x0_m * m_scale if m_scale is not None else x0_m
        pred_grid = torch.where(g_rmask, g_step + grid_ctx.float(), x0_g)
        pred_metar = torch.where(m_rmask & metar_mask_ctx.bool(), m_step + metar_ctx.float(), x0_m)
    else:
        pred_grid, pred_metar = x0_g, x0_m

    return pred_grid.to(grid_ctx.dtype), pred_metar.to(metar_ctx.dtype)
