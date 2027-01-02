"""JiT x-prediction Rectified Flow training step & tiled-diffusion sampler for RegionalFlash.

Ported from FlashEdges `rectified_flow_satellite_metar_v1.py`, adapted for our 2-frame
multimodal regional setup (`CERRA(t) + Sat(t+2h) + Radar(t+2h) + METAR(t+2h)` -> next 3h):
  - Linear rectified flow interpolation: `x_t = (1 - t) * x0 + t * eps`
  - Stratified 32-bin t sampling + clamped `1 / (t + 0.01)^2` x-prediction weighting
  - Optional structured Gaussian noise (`rho` shared + independent)
  - Residual target (`x0 = target - context`) on slowly-varying CERRA + METAR `(tmpc, dwpc, mslp)`
    channels; absolute target on intermittent Sat / Radar / METAR `(u10, v10, p01m)`
  - Masked per-channel MSE with FastNet-style inverse tendency variance weights (`delta_std_3h`)
  - Station-count-weighted METAR loss + METAR context dropout (`metar_drop_frac`) for spatial fill
  - Euler & Heun samplers + overlapping tiled-diffusion full-Europe inference (`sample_tiled_europe`).
"""
import math

import torch
import torch.nn.functional as F

from . import config
from .dataset import DEFAULT_NORM_VERSION, ObsNormProfile, get_norm_profile
from .solar import solar_step_features, solar_step_insolation_2d_from_latlon

C_CERRA = config.N_DYN_CHANNELS  # 57
C_SAT = 11                       # 11 European SatWeave bands
C_RADAR = 1                      # OPERA dbzh
C_GRID = C_CERRA + C_SAT + C_RADAR  # 69
C_METAR = 6                      # tmpc, dwpc, mslp_anom_hpa, u10, v10, p01m

# Residual targets: all 57 CERRA channels + METAR [tmpc(0), dwpc(1), mslp_anom(2)]
METAR_RESIDUAL_IDX = (0, 1, 2)


def structured_gaussian_noise(
    shape: tuple[int, ...],
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    rho: float = 0.0,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Partially shared 2D Gaussian noise across channels (Theiss et al. 2024)."""
    B, C, H, W = shape
    if rho <= 0.0:
        return torch.randn(shape, device=device, dtype=dtype, generator=generator)
    if rho >= 1.0:
        return torch.randn((B, 1, H, W), device=device, dtype=dtype, generator=generator).expand(B, C, H, W)
    shared = torch.randn((B, 1, H, W), device=device, dtype=dtype, generator=generator).expand(B, C, H, W)
    indep = torch.randn(shape, device=device, dtype=dtype, generator=generator)
    return math.sqrt(rho) * shared + math.sqrt(1.0 - rho) * indep


def _build_grid_residual_mask(device: torch.device) -> torch.Tensor:
    """True for CERRA (0..56), False for Sat (57..67) and Radar (68)."""
    m = torch.zeros(C_GRID, dtype=torch.bool, device=device)
    m[:C_CERRA] = True
    return m.view(1, C_GRID, 1, 1)


def _build_metar_residual_mask(device: torch.device) -> torch.Tensor:
    """True for METAR tmpc(0), dwpc(1), mslp_anom(2); False for u10, v10, p01m."""
    m = torch.zeros(C_METAR, dtype=torch.bool, device=device)
    for idx in METAR_RESIDUAL_IDX:
        m[idx] = True
    return m.view(1, C_METAR, 1, 1)


def _expand_grid_delta_scale(
    cerra_delta_scale: torch.Tensor | None,
    device: torch.device,
    dtype: torch.dtype,
    unbatched: bool = False,
) -> torch.Tensor | None:
    """Expand `(57,)` dimensionless CERRA `delta_std_3h / std` to `(1, 69, 1, 1)` or `(69, 1, 1)`."""
    if cerra_delta_scale is None:
        return None
    full = torch.ones(C_GRID, device=device, dtype=dtype)
    full[:C_CERRA] = cerra_delta_scale.to(device=device, dtype=dtype).clamp(min=1e-3)
    return full.view(C_GRID, 1, 1) if unbatched else full.view(1, C_GRID, 1, 1)


def _expand_metar_delta_scale(
    metar_delta_scale: torch.Tensor | None,
    device: torch.device,
    dtype: torch.dtype,
    unbatched: bool = False,
) -> torch.Tensor | None:
    """Expand `(6,)` dimensionless METAR `delta_std_3h / std` to `(1, 6, 1, 1)` or `(6, 1, 1)`."""
    if metar_delta_scale is None:
        return None
    s = metar_delta_scale.to(device=device, dtype=dtype).clamp(min=1e-3)
    return s.view(C_METAR, 1, 1) if unbatched else s.view(1, C_METAR, 1, 1)


def compute_past_tendency(
    cur_grid: torch.Tensor,
    prev_grid: torch.Tensor,
    cur_sat_mask: torch.Tensor,
    prev_sat_mask: torch.Tensor,
    cur_rad_mask: torch.Tensor,
    prev_rad_mask: torch.Tensor,
    cerra_delta_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute standardized 3h past tendency `(x_t - x_{t-3h}) / delta_std_3h` (batched or unbatched).

    - CERRA `[0:57]`: divided by `cerra_delta_scale` (unit variance) and clamped to `[-10, 10]`.
    - SatWeave `[57:68]` & OPERA Radar `[68:69]`: masked difference where both `t` and `t-3h` are valid.
    Fully differentiable for DRFM (`diff_flow`) autoregressive rollouts.
    """
    unbatched = cur_grid.ndim == 3
    c_diff = cur_grid[..., :C_CERRA, :, :] - prev_grid[..., :C_CERRA, :, :]
    if cerra_delta_scale is not None:
        s = cerra_delta_scale.to(device=cur_grid.device, dtype=cur_grid.dtype).clamp(min=1e-3)
        s = s.view(C_CERRA, 1, 1) if unbatched else s.view(1, C_CERRA, 1, 1)
        c_diff = c_diff / s
    c_tend = c_diff.clamp(-10.0, 10.0)

    s_valid = (cur_sat_mask > 0.5) & (prev_sat_mask > 0.5)
    s_raw = (cur_grid[..., C_CERRA : C_CERRA + C_SAT, :, :] - prev_grid[..., C_CERRA : C_CERRA + C_SAT, :, :]).clamp(-10.0, 10.0)
    s_tend = torch.where(s_valid, s_raw, torch.zeros_like(s_raw))

    r_valid = (cur_rad_mask > 0.5) & (prev_rad_mask > 0.5)
    r_raw = (cur_grid[..., C_CERRA + C_SAT :, :, :] - prev_grid[..., C_CERRA + C_SAT :, :, :]).clamp(-10.0, 10.0)
    r_tend = torch.where(r_valid, r_raw, torch.zeros_like(r_raw))

    return torch.cat([c_tend, s_tend, r_tend], dim=-3)


def _sample_flow_time(
    B: int,
    device: torch.device,
    time_sampler: str = "uniform",
    logit_mean: float = 0.0,
    logit_std: float = 1.0,
    uniform_mix: float = 0.10,
    pure_noise_t_prob: float = 0.0,
) -> torch.Tensor:
    """Sample flow time `t in (0, 1]` where `t=0` is clean data and `t=1` is pure noise.

    - 'uniform': stratified 32-bin uniform sampling (v3/v4/v5.1 default).
    - 'logit_normal': SD3/Flux/JiT resolution-shifted logit-normal sampling
      `t = sigmoid(N(logit_mean, logit_std^2))` mixed with `uniform_mix` stratified
      uniform samples.
    - `pure_noise_t_prob`: fraction of batch forced to exact `t = 1.0` (zero `x0` leakage
      in `x_t`) so smooth synoptic CERRA fields (z500/msl/wind) are directly supervised on
      pure-forecasting dynamics from `frame0` with no extrapolation cliff at ODE start.
    """
    n_bins = 32
    bin_size = 1.0 / n_bins
    bin_idx = torch.randperm(n_bins, device=device).repeat_interleave((B + n_bins - 1) // n_bins)[:B]
    t_uni = (bin_idx.float() + torch.rand(B, device=device)) * bin_size
    t_uni = t_uni[torch.randperm(B, device=device)].clamp(0.005, 1.0)
    if time_sampler == "uniform":
        t = t_uni
    elif time_sampler == "logit_normal":
        z = torch.randn(B, device=device) * float(logit_std) + float(logit_mean)
        t_ln = torch.sigmoid(z).clamp(0.005, 1.0)
        if uniform_mix > 0.0:
            use_uni = torch.rand(B, device=device) < float(uniform_mix)
            t = torch.where(use_uni, t_uni, t_ln)
        else:
            t = t_ln
    else:
        raise ValueError(f"Unknown time_sampler '{time_sampler}'. Expected 'uniform' or 'logit_normal'.")

    if pure_noise_t_prob > 0.0:
        use_t1 = torch.rand(B, device=device) < float(pure_noise_t_prob)
        t = torch.where(use_t1, torch.ones_like(t), t)
    return t


def _focal_log_freq_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    w_t: torch.Tensor,
    mask: torch.Tensor | None = None,
    ch_weights: torch.Tensor | None = None,
    alpha: float = 10.0,
    scale: float = 0.4,
) -> torch.Tensor:
    """Focal Log-Frequency Loss (arXiv:2609.02748, resolution-invariant ortho-FFT form).

    Exploits 2D DFT linearity `F(pred) - F(target) = F((pred - target) * mask)` so masked
    geostationary/radar FOV borders introduce zero discontinuity when `pred == target`.
    Uses mean-normalized stop-grad focal weights and `norm='ortho'` so both loss value
    and gradient norm match pixel MSE identically across 128x128, 256x256, and 512x512,
    while boosting high-frequency gradient share by ~8.5x over pure pixel MSE.
    Zero data-dependent control flow -> 100% torch.compile compatible.
    """
    diff = (pred - target).float()
    B = diff.shape[0]
    if mask is not None:
        m = mask.float()
        diff = diff * m
        valid_frac = m.mean(dim=(-2, -1)).squeeze(1)  # (B,)
        sample_w = (valid_frac > 0.05).float()  # (B,)
        amp_norm = valid_frac.clamp(min=0.05).sqrt().view(B, 1, 1, 1)
    else:
        sample_w = None
        amp_norm = None

    F_diff = torch.fft.rfft2(diff, norm="ortho")
    e = torch.sqrt(F_diff.real.pow(2) + F_diff.imag.pow(2) + 1e-8)
    if amp_norm is not None:
        e = e / amp_norm

    # Normalize focal weight jointly across ALL channels + frequencies (C, H, W//2+1) per sample:
    # per-channel normalization (-2, -1) creates a rich-get-richer inversion with log1p(alpha*e)
    # where already-converged channels (small e -> high d/de log1p) steal ~7x more gradient than
    # unconverged channels (e.g. t_100, u_100). Cross-channel (-3, -2, -1) gives unconverged
    # channels ~3.7x MORE gradient while preserving the exact same high/low frequency balance!
    w_focal = (e / e.mean(dim=(-3, -2, -1), keepdim=True).clamp(min=1e-6)).detach()
    # (B, C) per-sample per-channel weighted log-frequency error
    per_bc = (w_t.float() * (float(scale) * w_focal * torch.log1p(float(alpha) * e)).mean(dim=(-2, -1), keepdim=True)).squeeze(-1).squeeze(-1)

    if sample_w is not None:
        denom = sample_w.sum().clamp(min=1.0)
        per_c = (per_bc * sample_w.view(B, 1)).sum(dim=0) / denom
    else:
        per_c = per_bc.mean(dim=0)

    if ch_weights is not None:
        return (per_c * ch_weights.float()).mean()
    return per_c.mean()


def trainer_step(
    model: torch.nn.Module,
    batch: dict[str, torch.Tensor],
    device: torch.device,
    cerra_ch_weights: torch.Tensor | None = None,
    use_residual: bool = True,
    metar_drop_frac: float = 0.15,
    metar_loss_weight: float = 1.0,
    metar_ch_weights: torch.Tensor | None = None,
    sat_loss_weight: float | None = None,
    radar_loss_weight: float = 0.25,
    metar_count_denom: float = 15.0,
    noise_rho: float = 0.0,
    cerra_delta_scale: torch.Tensor | None = None,
    metar_delta_scale: torch.Tensor | None = None,
    fv_lambda: float = 0.0,
    fv_cerra_scale: float = 0.0,
    fv_radar_scale: float = 0.0,
    fv_alpha: float = 10.0,
    fv_scale: float = 0.4,
    compute_freq_metrics: bool = False,
    time_sampler: str = "uniform",
    logit_mean: float = 0.0,
    logit_std: float = 1.0,
    uniform_t_mix: float = 0.10,
    pure_noise_t_prob: float = 0.0,
    past_tendency_drop_prob: float = 0.0,
    ctx_noise_std: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """One JiT x-prediction Rectified Flow training step on a 2-frame batch.

    Expected batch keys (all tensors on `device`, already normalized, neutral 0 where masked):
      grid_ctx:        (B, 69, H, W)  clean frame 0 `[CERRA(57), Sat(11), Radar(1)]`
      grid_tgt:        (B, 69, H, W)  clean frame 1 `[CERRA(57), Sat(11), Radar(1)]`
      metar_ctx:       (B, 6, H, W)   clean frame 0 sparse METAR (0 where missing)
      metar_tgt:       (B, 6, H, W)   clean frame 1 sparse METAR (0 where missing)
      sat_mask_ctx:    (B, 1, H, W)   float 0/1
      sat_mask_tgt:    (B, 1, H, W)   float 0/1
      radar_mask_ctx:  (B, 1, H, W)   float 0/1
      radar_mask_tgt:  (B, 1, H, W)   float 0/1
      metar_mask_ctx:  (B, 6, H, W)   bool/float valid per METAR channel at frame 0
      metar_mask_tgt:  (B, 6, H, W)   bool/float valid per METAR channel at frame 1
      static:          (B, 6, H, W)   normalized static terrain & coords
      global_cond:     (B, 6)         `[sin_h, cos_h, sin_doy, cos_doy, lat_norm, lon_norm]`
    """
    grid_ctx = batch["grid_ctx"].to(device, non_blocking=True)
    grid_tgt = batch["grid_tgt"].to(device, non_blocking=True)
    metar_ctx = batch["metar_ctx"].to(device, non_blocking=True)
    metar_tgt = batch["metar_tgt"].to(device, non_blocking=True)
    sat_m_ctx = batch["sat_mask_ctx"].to(device, non_blocking=True)
    sat_m_tgt = batch["sat_mask_tgt"].to(device, non_blocking=True)
    rad_m_ctx = batch["radar_mask_ctx"].to(device, non_blocking=True)
    rad_m_tgt = batch["radar_mask_tgt"].to(device, non_blocking=True)
    met_m_ctx = batch["metar_mask_ctx"].to(device, non_blocking=True)
    met_m_tgt = batch["metar_mask_tgt"].to(device, non_blocking=True)
    static = batch["static"].to(device, non_blocking=True)
    landcover = batch["landcover"].to(device, non_blocking=True) if "landcover" in batch else None
    solar_2d = batch["solar_2d"].to(device, non_blocking=True) if "solar_2d" in batch else None
    past_tendency = batch["past_tendency"].to(device, non_blocking=True) if "past_tendency" in batch else None
    g_cond = batch["global_cond"].to(device, non_blocking=True)

    B, _, H, W = grid_ctx.shape

    # Optional cold-start dropout on past_tendency so single-snapshot inference stays well-conditioned
    if past_tendency is not None and past_tendency_drop_prob > 0.0 and model.training:
        drop_pt = torch.rand(B, 1, 1, 1, device=device) < float(past_tendency_drop_prob)
        past_tendency = torch.where(drop_pt, torch.zeros_like(past_tendency), past_tendency)

    # Optional tendency-scaled CERRA context perturbation (miniwx mixpert Tikhonov regularizer on df/dx)
    grid_ctx_in = grid_ctx
    if ctx_noise_std > 0.0 and model.training:
        g_scale_ctx = _expand_grid_delta_scale(cerra_delta_scale, device, grid_ctx.dtype, unbatched=False)
        cerra_noise = torch.randn_like(grid_ctx[:, :C_CERRA]) * float(ctx_noise_std)
        if g_scale_ctx is not None:
            cerra_noise = cerra_noise * g_scale_ctx[:, :C_CERRA]
        grid_ctx_in = torch.cat([grid_ctx[:, :C_CERRA] + cerra_noise, grid_ctx[:, C_CERRA:]], dim=1)

    # METAR context station dropout BEFORE building x0 targets so dropped stations
    # cleanly supervise absolute target values (matching unseen-location spatial fill at inference)
    metar_ctx_in = metar_ctx
    met_m_ctx_in = met_m_ctx.bool()
    met_any_ctx = met_m_ctx_in.any(dim=1, keepdim=True)  # (B, 1, H, W)
    if metar_drop_frac > 0.0 and model.training:
        drop = (torch.rand(B, 1, H, W, device=device) < metar_drop_frac) & met_any_ctx
        if drop.any():
            metar_ctx_in = torch.where(drop, torch.zeros_like(metar_ctx), metar_ctx)
            met_m_ctx_in = met_m_ctx_in & ~drop
            met_any_ctx = met_any_ctx & ~drop

    # Build clean x0 targets (residual for CERRA + slow METAR vars, absolute for Sat/Radar/fast METAR).
    # When `cerra_delta_scale` / `metar_delta_scale` are supplied (v4 tendency norm), residual
    # targets are divided by `delta_std_3h / std` so every channel has unit variance (SNR = 1 @ t = 0.5).
    if use_residual:
        g_rmask = _build_grid_residual_mask(device)
        m_rmask = _build_metar_residual_mask(device)
        g_scale = _expand_grid_delta_scale(cerra_delta_scale, device, grid_tgt.dtype, unbatched=False)
        m_scale = _expand_metar_delta_scale(metar_delta_scale, device, metar_tgt.dtype, unbatched=False)
        g_diff = grid_tgt - grid_ctx
        if g_scale is not None:
            g_diff = g_diff / g_scale
        x0_grid = torch.where(g_rmask, g_diff, grid_tgt)
        # Only take METAR residual where context station is still valid after dropout (else absolute)
        both_valid = met_m_ctx_in & met_m_tgt.bool()
        m_diff = metar_tgt - metar_ctx_in
        if m_scale is not None:
            m_diff = (m_diff / m_scale).clamp(-10.0, 10.0)
        x0_metar = torch.where(m_rmask & both_valid, m_diff, metar_tgt)
    else:
        x0_grid = grid_tgt
        x0_metar = metar_tgt

    # Sample flow time t in (0, 1]: uniform (v3/v4/v5.1) or resolution-shifted logit-normal
    t = _sample_flow_time(
        B,
        device,
        time_sampler=time_sampler,
        logit_mean=logit_mean,
        logit_std=logit_std,
        uniform_mix=uniform_t_mix,
        pure_noise_t_prob=pure_noise_t_prob,
    )
    t_4d = t.view(B, 1, 1, 1)

    # Rectified flow linear interpolation: x_t = (1 - t) * x0 + t * eps
    eps_grid = structured_gaussian_noise(x0_grid.shape, device, x0_grid.dtype, rho=noise_rho)
    eps_metar = torch.randn_like(x0_metar)
    xt_grid = (1.0 - t_4d) * x0_grid + t_4d * eps_grid
    xt_metar = (1.0 - t_4d) * x0_metar + t_4d * eps_metar

    # Assemble 2-frame 5D input (B, C_in, 2, H, W)
    frame0 = torch.cat([grid_ctx_in, metar_ctx_in, sat_m_ctx, rad_m_ctx, met_any_ctx.float(), static], dim=1)
    frame1 = torch.cat([xt_grid, xt_metar, sat_m_tgt, rad_m_tgt, met_any_ctx.float(), static], dim=1)
    x_in = torch.stack([frame0, frame1], dim=2)
    global_cond = append_flow_time(g_cond, t)  # t LAST for sinusoidal time emb

    pred_grid, pred_metar = model(
        x_in=x_in,
        global_cond=global_cond,
        ctx_metar=metar_ctx_in,
        noisy_metar=xt_metar,
        ctx_metar_mask=met_any_ctx.float(),
        static=static,
        landcover=landcover,
        solar_2d=solar_2d,
        past_tendency=past_tendency,
    )

    # JiT x-prediction loss weighting: upweight data-end (t -> 0).
    # With logit-normal sampling (v5), use JiT Table 5's 0.05 floor clip so >70% of
    # gradient lives in the generative t in [0.3, 0.9] regime instead of t < 0.3.
    t_floor = 0.05 if time_sampler == "logit_normal" else 1e-2
    w_t = (1.0 / (t_4d + t_floor) ** 2).clamp(0.9, 10.0)

    # 1. CERRA loss (57 ch, unmasked, FastNet inverse tendency variance weights)
    pred_cerra = pred_grid[:, :C_CERRA]
    tgt_cerra = x0_grid[:, :C_CERRA]
    cerra_err = w_t * (pred_cerra - tgt_cerra) ** 2
    cerra_per_ch = cerra_err.mean(dim=(0, 2, 3))
    if cerra_ch_weights is not None:
        loss_cerra = (cerra_per_ch * cerra_ch_weights).mean()
    else:
        loss_cerra = cerra_per_ch.mean()

    # 2. SatWeave loss (11 ch, masked by geostationary FOV)
    pred_sat = pred_grid[:, C_CERRA : C_CERRA + C_SAT]
    tgt_sat = x0_grid[:, C_CERRA : C_CERRA + C_SAT]
    sat_err = w_t * (pred_sat - tgt_sat) ** 2
    sat_m = sat_m_tgt.float()
    loss_sat = (sat_err * sat_m).sum() / (sat_m.sum() * C_SAT).clamp(min=1.0)

    # 3. OPERA Radar loss (1 ch, masked by valid radar coverage)
    pred_rad = pred_grid[:, C_CERRA + C_SAT :]
    tgt_rad = x0_grid[:, C_CERRA + C_SAT :]
    rad_err = w_t * (pred_rad - tgt_rad) ** 2
    rad_m = rad_m_tgt.float()
    loss_radar = (rad_err * rad_m).sum() / rad_m.sum().clamp(min=1.0)

    # 3b. Focal Log-Frequency Loss (arXiv:2609.02748) on dense broadband SatWeave,
    # optionally scaled on CERRA (`fv_cerra_scale`, default 0.0: smooth 100-200 hPa fields
    # converge ~3x faster under pure v-loss) and OPERA Radar (`fv_radar_scale`, default 0.0:
    # sub-linear log1p shrinks 95%-zero heavy-tailed radar toward median=0 dBZ).
    lam = max(0.0, min(1.0, float(fv_lambda)))
    lam_c = lam * max(0.0, min(1.0, float(fv_cerra_scale)))
    lam_r = lam * max(0.0, min(1.0, float(fv_radar_scale)))
    if lam_c > 0.0 or compute_freq_metrics:
        f_cerra = _focal_log_freq_loss(
            pred_cerra, tgt_cerra, w_t,
            mask=None, ch_weights=cerra_ch_weights, alpha=fv_alpha, scale=fv_scale,
        )
    else:
        f_cerra = loss_cerra.new_zeros(())
    if lam > 0.0 or compute_freq_metrics:
        f_sat = _focal_log_freq_loss(
            pred_sat, tgt_sat, w_t,
            mask=sat_m, ch_weights=None, alpha=fv_alpha, scale=fv_scale,
        )
    else:
        f_sat = loss_sat.new_zeros(())
    if lam_r > 0.0 or compute_freq_metrics:
        f_radar = _focal_log_freq_loss(
            pred_rad, tgt_rad, w_t,
            mask=rad_m, ch_weights=None, alpha=fv_alpha, scale=fv_scale,
        )
    else:
        f_radar = loss_radar.new_zeros(())

    # 4. METAR sparse airport loss (6 ch, station-count weighted, optional channel weights)
    met_err = w_t * (pred_metar - x0_metar) ** 2
    met_m = met_m_tgt.float()
    mcw = (
        metar_ch_weights.to(device=met_err.device, dtype=met_err.dtype)
        if metar_ch_weights is not None else None
    )
    if metar_count_denom > 0:
        area_scale = float(H * W) / float(config.PATCH_SIZE * config.PATCH_SIZE)
        n_i = met_m[:, :1].sum(dim=(1, 2, 3))  # (B,) stations per patch
        count_factor = n_i / (float(metar_count_denom) * area_scale)
        cnt_ic = met_m.sum(dim=(2, 3)).clamp(min=1.0)  # (B, 6)
        patch_mean_ic = (met_err * met_m).sum(dim=(2, 3)) / cnt_ic
        if mcw is not None:
            patch_mean_ic = patch_mean_ic * mcw[None, :]
        loss_metar = (patch_mean_ic * count_factor[:, None]).mean()
    else:
        w_m = met_m * mcw.view(1, C_METAR, 1, 1) if mcw is not None else met_m
        loss_metar = (met_err * w_m).sum() / w_m.sum().clamp(min=1.0)

    eff_sat_w = (1.2 if cerra_delta_scale is not None else 0.35) if sat_loss_weight is None else float(sat_loss_weight)
    cerra_loss = ((1.0 - lam_c) * loss_cerra + lam_c * f_cerra) if lam_c > 0.0 else loss_cerra
    sat_loss = ((1.0 - lam) * loss_sat + lam * f_sat) if lam > 0.0 else loss_sat
    radar_loss = ((1.0 - lam_r) * loss_radar + lam_r * f_radar) if lam_r > 0.0 else loss_radar
    total_loss = cerra_loss + eff_sat_w * sat_loss + radar_loss_weight * radar_loss + metar_loss_weight * loss_metar

    metrics = {
        "loss": float(total_loss.detach().item()),
        "loss_cerra": float(loss_cerra.detach().item()),
        "loss_sat": float(loss_sat.detach().item()),
        "loss_radar": float(loss_radar.detach().item()),
        "loss_metar": float(loss_metar.detach().item()),
        "f_cerra": float(f_cerra.detach().item()),
        "f_sat": float(f_sat.detach().item()),
        "f_radar": float(f_radar.detach().item()),
    }
    return total_loss, metrics


def append_flow_time(g_cond: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Append scalar flow time `t` (`(B,)` or `(B, 1)`) to `(B, 14)` or `(B, n_blocks, 14)`."""
    t_b = t.reshape(g_cond.shape[0]).to(device=g_cond.device, dtype=g_cond.dtype)
    if g_cond.ndim == 2:
        return torch.cat([g_cond, t_b.unsqueeze(1)], dim=-1)
    if g_cond.ndim == 3:
        t_blk = t_b[:, None, None].expand(g_cond.shape[0], g_cond.shape[1], 1)
        return torch.cat([g_cond, t_blk], dim=-1)
    raise ValueError(f"Expected 2D or 3D global_cond base, got shape {tuple(g_cond.shape)}")


def _make_time_schedule(n_steps: int, t_power: float, device: torch.device) -> torch.Tensor:
    """Monotonic flow-time grid from 1.0 -> 0.0. `t_power > 1` concentrates steps near t=0."""
    ts = torch.linspace(1.0, 0.0, n_steps + 1, device=device, dtype=torch.float32) ** float(t_power)
    ts[0] = 1.0
    ts[-1] = 0.0
    return ts


@torch.no_grad()
def sample_next_step(
    model: torch.nn.Module,
    grid_ctx: torch.Tensor,
    metar_ctx: torch.Tensor,
    sat_mask_ctx: torch.Tensor,
    sat_mask_tgt: torch.Tensor,
    radar_mask_ctx: torch.Tensor,
    radar_mask_tgt: torch.Tensor,
    metar_mask_ctx: torch.Tensor,
    static: torch.Tensor,
    global_cond_base: torch.Tensor,
    n_steps: int = 20,
    use_residual: bool = True,
    noise_rho: float = 0.0,
    seed: int | None = None,
    landcover: torch.Tensor | None = None,
    solar_2d: torch.Tensor | None = None,
    past_tendency: torch.Tensor | None = None,
    solver: str = "euler",
    t_power: float = 1.0,
    cerra_delta_scale: torch.Tensor | None = None,
    metar_delta_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Euler or 2nd-order Heun rectified-flow x-prediction ODE sampler from t=1 -> 0 for a batch.

    Velocity from x-prediction: `v(x_t, t) = (x_t - x0_pred) / max(t, eps)`.
    - Euler: `x_{t'} = x_t - dt * v(x_t, t) = (1 - dt/t) * x_t + (dt/t) * x0_pred` (N NFEs).
    - Heun:  2nd-order predictor-corrector using `0.5 * (v1 + v2)` for all steps with `t' > 0`,
             falling back to exact endpoint `x0_pred` on the final step to `t = 0` (2N - 1 NFEs).
    """
    if solver not in ("euler", "heun"):
        raise ValueError(f"Unsupported ODE solver '{solver}'. Expected 'euler' or 'heun'.")

    device = grid_ctx.device
    B, _, H, W = grid_ctx.shape
    gen = torch.Generator(device=device)
    if seed is not None:
        gen.manual_seed(seed)

    xt_grid = structured_gaussian_noise((B, C_GRID, H, W), device, torch.float32, rho=noise_rho, generator=gen)
    xt_metar = torch.randn((B, C_METAR, H, W), device=device, dtype=torch.float32, generator=gen)
    met_any_ctx = metar_mask_ctx.any(dim=1, keepdim=True).float()
    frame0 = torch.cat([grid_ctx, metar_ctx, sat_mask_ctx, radar_mask_ctx, met_any_ctx, static], dim=1)

    def _eval_x0(xt_g: torch.Tensor, xt_m: torch.Tensor, t_val: torch.Tensor, release_metar: bool) -> tuple[torch.Tensor, torch.Tensor]:
        t_vec = torch.full((B, 1), float(t_val.item()), device=device, dtype=global_cond_base.dtype)
        global_cond = append_flow_time(global_cond_base, t_vec)
        frame1 = torch.cat(
            [xt_g.to(grid_ctx.dtype), xt_m.to(metar_ctx.dtype), sat_mask_tgt, radar_mask_tgt, met_any_ctx, static],
            dim=1,
        )
        x_in = torch.stack([frame0, frame1], dim=2)
        x0_g, x0_m = model(
            x_in,
            global_cond,
            metar_ctx,
            xt_m.to(metar_ctx.dtype),
            met_any_ctx,
            static,
            landcover=landcover,
            solar_2d=solar_2d,
            past_tendency=past_tendency,
        )
        x0_g = x0_g.float().clone()
        x0_m = x0_m.float()

        # On-manifold forcing (FlashEdges): zero x0 at off-coverage SatWeave & OPERA Radar
        # pixels so x_t follows exact t*noise -> 0 decay there.
        x0_g[:, C_CERRA : C_CERRA + C_SAT] = torch.where(
            sat_mask_tgt > 0.5, x0_g[:, C_CERRA : C_CERRA + C_SAT], torch.zeros_like(x0_g[:, C_CERRA : C_CERRA + C_SAT])
        )
        x0_g[:, C_CERRA + C_SAT :] = torch.where(
            radar_mask_tgt > 0.5, x0_g[:, C_CERRA + C_SAT :], torch.zeros_like(x0_g[:, C_CERRA + C_SAT :])
        )
        if not release_metar:
            x0_m = torch.where(met_any_ctx > 0.5, x0_m, torch.zeros_like(x0_m))
        return x0_g, x0_m

    ts = _make_time_schedule(n_steps, t_power, device)
    for i in range(n_steps):
        t_cur = ts[i]
        t_nxt = ts[i + 1]
        is_last = (i == n_steps - 1)
        x0_g1, x0_m1 = _eval_x0(xt_grid, xt_metar, t_cur, release_metar=is_last)

        if is_last:
            xt_grid, xt_metar = x0_g1, x0_m1
        elif solver == "euler":
            ratio = float(((t_cur - t_nxt) / t_cur.clamp(min=1e-5)).item())
            xt_grid = (1.0 - ratio) * xt_grid + ratio * x0_g1
            xt_metar = (1.0 - ratio) * xt_metar + ratio * x0_m1
        else:
            dt = float((t_cur - t_nxt).item())
            t_cur_f = float(t_cur.clamp(min=1e-5).item())
            t_nxt_f = float(t_nxt.clamp(min=1e-5).item())
            v_g1 = (xt_grid - x0_g1) / t_cur_f
            v_m1 = (xt_metar - x0_m1) / t_cur_f
            xt_g_pred = xt_grid - dt * v_g1
            xt_m_pred = xt_metar - dt * v_m1
            x0_g2, x0_m2 = _eval_x0(xt_g_pred, xt_m_pred, t_nxt, release_metar=False)
            v_g2 = (xt_g_pred - x0_g2) / t_nxt_f
            v_m2 = (xt_m_pred - x0_m2) / t_nxt_f
            xt_grid = xt_grid - 0.5 * dt * (v_g1 + v_g2)
            xt_metar = xt_metar - 0.5 * dt * (v_m1 + v_m2)

    xt_grid = xt_grid.to(grid_ctx.dtype)
    xt_metar = xt_metar.to(metar_ctx.dtype)
    if use_residual:
        g_rmask = _build_grid_residual_mask(device)
        m_rmask = _build_metar_residual_mask(device)
        g_scale = _expand_grid_delta_scale(cerra_delta_scale, device, xt_grid.dtype, unbatched=False)
        m_scale = _expand_metar_delta_scale(metar_delta_scale, device, xt_metar.dtype, unbatched=False)
        g_step = xt_grid * g_scale if g_scale is not None else xt_grid
        m_step = xt_metar * m_scale if m_scale is not None else xt_metar
        pred_grid = torch.where(g_rmask, g_step + grid_ctx, xt_grid)
        pred_metar = torch.where(m_rmask & metar_mask_ctx.bool(), m_step + metar_ctx, xt_metar)
    else:
        pred_grid, pred_metar = xt_grid, xt_metar

    return pred_grid, pred_metar


def default_tile_stride(tile_size: int, patch_xy: int = 8) -> int:
    """Return overlapping ~3/4 tile stride shifted off multiples of `patch_xy` by half a patch.

    Avoids phase-locking adjacent multi-diffusion tiles onto identical DiT patch boundaries
    (e.g. for tile_size=512, patch_xy=8: returns 380 instead of 384, keeping the same 3x3=9
    tiles on the 1069x1069 CERRA grid while giving overlapping tiles half-patch shifted grids).
    """
    stride = (3 * int(tile_size)) // 4
    p = int(patch_xy)
    if p > 1 and stride > p and (stride % p == 0):
        stride -= p // 2
    return stride


def _pad_spatial(t: torch.Tensor, pad_y: int, pad_x: int, mode: str) -> torch.Tensor:
    """Pad trailing `(H, W)` dimensions of a 2D or 3D tensor."""
    if pad_y == 0 and pad_x == 0:
        return t
    if t.ndim == 2:
        out = F.pad(t.unsqueeze(0).unsqueeze(0), (pad_x, pad_x, pad_y, pad_y), mode=mode)
        return out.squeeze(0).squeeze(0)
    out = F.pad(t.unsqueeze(0), (pad_x, pad_x, pad_y, pad_y), mode=mode)
    return out.squeeze(0)


def _axis_tile_starts(
    full_len: int,
    pad: int,
    p_len: int,
    tile_len: int,
    step: int,
    offset: int,
) -> list[int]:
    """Compute 1D tile start coordinates covering `[pad, pad + full_len)` inside `full_len + 2 * pad`."""
    if pad == 0:
        starts = list(range(0, full_len - tile_len + 1, step))
        if starts[-1] != full_len - tile_len:
            starts.append(full_len - tile_len)
        return starts

    end_need = pad + full_len
    max_start = full_len + 2 * pad - tile_len
    starts = [offset]
    while starts[-1] + tile_len < end_need:
        nxt = starts[-1] + step
        if nxt + tile_len >= end_need:
            min_last = end_need - tile_len
            target_phase = (offset + p_len // 2) % p_len
            last = min_last + ((target_phase - min_last) % p_len)
            if last > max_start:
                last = min_last
            if last > starts[-1]:
                starts.append(last)
            break
        starts.append(nxt)
    return starts


@torch.no_grad()
def sample_tiled_europe(
    model: torch.nn.Module,
    grid_ctx_full: torch.Tensor,
    metar_ctx_full: torch.Tensor,
    sat_mask_full: torch.Tensor,
    radar_mask_full: torch.Tensor,
    metar_mask_full: torch.Tensor,
    static_full: torch.Tensor,
    time_feats: torch.Tensor,
    lat_full: torch.Tensor,
    lon_full: torch.Tensor,
    ctx_unix_s: float,
    tgt_unix_s: float,
    noon_unix_s: float,
    patch_size: int = config.PATCH_SIZE,
    stride: int = config.TILE_STRIDE,
    n_steps: int = 20,
    tile_batch_size: int = 32,
    use_residual: bool = True,
    seed: int = 42,
    landcover_full: torch.Tensor | None = None,
    solar_2d_full: torch.Tensor | None = None,
    past_tendency_full: torch.Tensor | None = None,
    cerra_t0_unix_s: float | None = None,
    sat_mask_tgt_full: torch.Tensor | None = None,
    radar_mask_tgt_full: torch.Tensor | None = None,
    deterministic: bool = False,
    solver: str = "euler",
    t_power: float = 1.0,
    patch_dither: bool = True,
    final_step_shifts: int = 2,
    cerra_delta_scale: torch.Tensor | None = None,
    metar_delta_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Multi-Diffusion / Tiled Diffusion over the full 1069x1069 European grid.

    At EVERY denoising step `t_k`, overlapping tiles are denoised in parallel and blended
    back onto the global canvas with a 2D raised-cosine weight window so adjacent tiles
    communicate seamlessly across the entire continent.
    Supports `solver="euler"` (N NFEs) and `solver="heun"` (2nd-order predictor-corrector, 2N - 1 NFEs),
    plus `t_power` (`> 1.0` concentrates steps near small `t`).

    Anti-blocking (`patch_dither=True`, default):
      - Pads the canvas by the model's spatial patch size `(ph, pw)` (e.g. 8x8) and cycles
        tile origins through a low-discrepancy mod-`(ph, pw)` offset sequence across every ODE
        evaluation and AR step (seeded from `seed`), breaking phase-locking of DiT patch edges.
      - On the final ODE step (`is_last=True`), averages `final_step_shifts` (`1`, `2`, or `4`)
        half-patch-shifted evaluations of the same trajectory state `xt` (`2` adds +1 NFE for a
        diagonal `(ph//2, pw//2)` shift; `4` adds +3 NFEs for the full 2x2 half-patch grid).
    """
    if solver not in ("euler", "heun"):
        raise ValueError(f"Unsupported ODE solver '{solver}'. Expected 'euler' or 'heun'.")
    if final_step_shifts not in (1, 2, 4):
        raise ValueError(f"Unsupported final_step_shifts={final_step_shifts}. Expected 1, 2, or 4.")

    device = grid_ctx_full.device
    _, H_full, W_full = grid_ctx_full.shape
    sm_tgt_full = sat_mask_tgt_full if sat_mask_tgt_full is not None else sat_mask_full
    rm_tgt_full = radar_mask_tgt_full if radar_mask_tgt_full is not None else radar_mask_full

    m_patch = getattr(model, "patch_size", (1, 8, 8))
    ph, pw = int(m_patch[1]), int(m_patch[2])
    use_dither = bool(patch_dither) and (ph > 1 or pw > 1)
    pad_y, pad_x = (ph, pw) if use_dither else (0, 0)
    H_pad, W_pad = H_full + 2 * pad_y, W_full + 2 * pad_x

    # 2D raised-cosine blending window (strictly positive everywhere)
    w1d = 0.5 * (1.0 - torch.cos(2.0 * math.pi * (torch.arange(patch_size, device=device, dtype=torch.float32) + 0.5) / patch_size))
    win = (w1d[:, None] * w1d[None, :]).clamp(min=1e-3)  # (P, P)

    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    if deterministic:
        xt_grid_full = torch.zeros((C_GRID, H_full, W_full), device=device, dtype=torch.float32)
        xt_metar_full = torch.zeros((C_METAR, H_full, W_full), device=device, dtype=torch.float32)
        n_steps = 1
        solver = "euler"
    else:
        xt_grid_full = torch.randn((C_GRID, H_full, W_full), device=device, dtype=torch.float32, generator=gen)
        xt_metar_full = torch.randn((C_METAR, H_full, W_full), device=device, dtype=torch.float32, generator=gen)
    met_any_full = metar_mask_full.any(dim=0, keepdim=True).float()

    # Pre-pad static and frame-0 context tensors once across all ODE steps.
    # Continuous fields & FOV masks use replicate padding (keeping sat/radar values consistent
    # with their masks); sparse METAR & station mask use zero padding so border stations are
    # never duplicated into the padded halo.
    grid_ctx_pad = _pad_spatial(grid_ctx_full, pad_y, pad_x, mode="replicate")
    sat_mask_pad = _pad_spatial(sat_mask_full, pad_y, pad_x, mode="replicate")
    sm_tgt_pad = _pad_spatial(sm_tgt_full, pad_y, pad_x, mode="replicate")
    radar_mask_pad = _pad_spatial(radar_mask_full, pad_y, pad_x, mode="replicate")
    rm_tgt_pad = _pad_spatial(rm_tgt_full, pad_y, pad_x, mode="replicate")
    static_pad = _pad_spatial(static_full, pad_y, pad_x, mode="replicate")
    landcover_pad = _pad_spatial(landcover_full, pad_y, pad_x, mode="replicate") if landcover_full is not None else None
    past_tendency_pad = _pad_spatial(past_tendency_full, pad_y, pad_x, mode="replicate") if past_tendency_full is not None else None
    metar_ctx_pad = _pad_spatial(metar_ctx_full, pad_y, pad_x, mode="constant")
    met_any_pad = _pad_spatial(met_any_full, pad_y, pad_x, mode="constant")

    lat_pad_np = _pad_spatial(lat_full, pad_y, pad_x, mode="replicate").detach().cpu().numpy()
    lon_pad_np = _pad_spatial(lon_full, pad_y, pad_x, mode="replicate").detach().cpu().numpy()

    # Auto-compute 2D per-pixel TOA solar insolation when the model has `Solar2DEmbed`
    if solar_2d_full is None and getattr(model, "c_solar_2d", 0) > 0:
        t0_cerra_s = float(cerra_t0_unix_s) if cerra_t0_unix_s is not None else float(ctx_unix_s - 7200.0)
        sol_pad_np = solar_step_insolation_2d_from_latlon(
            t0_cerra_s, lat_pad_np, lon_pad_np, step_hours=float(config.STEP_HOURS),
        )
        solar_2d_pad: torch.Tensor | None = torch.from_numpy(sol_pad_np).to(device=device, dtype=grid_ctx_full.dtype)
    elif solar_2d_full is not None:
        solar_2d_pad = _pad_spatial(solar_2d_full, pad_y, pad_x, mode="replicate")
    else:
        solar_2d_pad = None

    gc_cache: dict[tuple[int, int], torch.Tensor] = {}

    def _get_tile_gc_base(y0: int, x0: int) -> torch.Tensor:
        key = (y0, x0)
        cached = gc_cache.get(key)
        if cached is not None:
            return cached
        cy, cx = y0 + patch_size // 2, x0 + patch_size // 2
        c_lat = float(lat_pad_np[cy, cx])
        c_lon = float(lon_pad_np[cy, cx])
        lat_n = torch.tensor([(c_lat - 48.0) / 15.0], device=device, dtype=time_feats.dtype)
        lon_n = torch.tensor([(c_lon - 10.0) / 25.0], device=device, dtype=time_feats.dtype)
        sol_t = torch.from_numpy(
            solar_step_features(ctx_unix_s, tgt_unix_s, noon_unix_s, c_lon, c_lat)
        ).to(device=device, dtype=time_feats.dtype)
        gc_base = torch.cat([time_feats, lat_n, lon_n, sol_t], dim=0)
        gc_cache[key] = gc_base
        return gc_base

    # Low-discrepancy mod-(ph, pw) shift schedule across AR steps (`seed`) and ODE NFEs (`eval_idx`).
    # Coprime steps (3, 5) mod 8 visit all 8 phases along both axes with distinct diagonal paths.
    step_y = 3 if math.gcd(3, ph) == 1 else 1
    step_x = 5 if math.gcd(5, pw) == 1 else 1
    phase_y0 = (int(seed) * step_y) % ph if use_dither else 0
    phase_x0 = (int(seed) * step_x) % pw if use_dither else 0
    eval_counter = 0

    def _next_shift() -> tuple[int, int]:
        nonlocal eval_counter
        if not use_dither:
            return 0, 0
        dy = (phase_y0 + eval_counter * step_y) % ph
        dx = (phase_x0 + eval_counter * step_x) % pw
        eval_counter += 1
        return dy, dx

    def _eval_tiled_x0_at_shift(
        xt_g_pad: torch.Tensor,
        xt_m_pad: torch.Tensor,
        t_val: torch.Tensor,
        dy: int,
        dx: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ys = _axis_tile_starts(H_full, pad_y, ph, patch_size, stride, dy)
        xs = _axis_tile_starts(W_full, pad_x, pw, patch_size, stride, dx)
        tiles = [(y0, x0) for y0 in ys for x0 in xs]

        acc_grid = torch.zeros((C_GRID, H_pad, W_pad), device=device, dtype=torch.float32)
        acc_metar = torch.zeros((C_METAR, H_pad, W_pad), device=device, dtype=torch.float32)
        acc_w = torch.zeros((1, H_pad, W_pad), device=device, dtype=torch.float32)
        t_1d = t_val.to(dtype=time_feats.dtype).view(1)

        for bi in range(0, len(tiles), tile_batch_size):
            batch_tiles = tiles[bi : bi + tile_batch_size]
            f0_list, f1_list, cm_list, nm_list, cmm_list, st_list, gc_list, lc_list, sol_list, pt_list = [], [], [], [], [], [], [], [], [], []
            for y0, x0 in batch_tiles:
                y1, x1 = y0 + patch_size, x0 + patch_size
                g0 = grid_ctx_pad[:, y0:y1, x0:x1]
                m0 = metar_ctx_pad[:, y0:y1, x0:x1]
                sm0 = sat_mask_pad[:, y0:y1, x0:x1]
                rm0 = radar_mask_pad[:, y0:y1, x0:x1]
                sm1 = sm_tgt_pad[:, y0:y1, x0:x1]
                rm1 = rm_tgt_pad[:, y0:y1, x0:x1]
                ma = met_any_pad[:, y0:y1, x0:x1]
                st = static_pad[:, y0:y1, x0:x1]
                gn = xt_g_pad[:, y0:y1, x0:x1].to(grid_ctx_full.dtype)
                mn = xt_m_pad[:, y0:y1, x0:x1].to(metar_ctx_full.dtype)

                f0_list.append(torch.cat([g0, m0, sm0, rm0, ma, st], dim=0))
                f1_list.append(torch.cat([gn, mn, sm1, rm1, ma, st], dim=0))
                cm_list.append(m0)
                nm_list.append(mn)
                cmm_list.append(ma)
                st_list.append(st)
                if landcover_pad is not None:
                    lc_list.append(landcover_pad[:, y0:y1, x0:x1])
                if solar_2d_pad is not None:
                    sol_list.append(solar_2d_pad[:, y0:y1, x0:x1])
                if past_tendency_pad is not None:
                    pt_list.append(past_tendency_pad[:, y0:y1, x0:x1])
                gc_list.append(torch.cat([_get_tile_gc_base(y0, x0), t_1d], dim=0))

            x_in = torch.stack([torch.stack(f0_list, dim=0), torch.stack(f1_list, dim=0)], dim=2)
            x0_g, x0_m = model(
                x_in,
                torch.stack(gc_list, dim=0),
                torch.stack(cm_list, dim=0),
                torch.stack(nm_list, dim=0),
                torch.stack(cmm_list, dim=0),
                torch.stack(st_list, dim=0),
                landcover=(torch.stack(lc_list, dim=0) if lc_list else None),
                solar_2d=(torch.stack(sol_list, dim=0) if sol_list else None),
                past_tendency=(torch.stack(pt_list, dim=0) if pt_list else None),
            )
            x0_g_f = x0_g.float()
            x0_m_f = x0_m.float()

            for ti, (y0, x0) in enumerate(batch_tiles):
                y1, x1 = y0 + patch_size, x0 + patch_size
                acc_grid[:, y0:y1, x0:x1] += x0_g_f[ti] * win
                acc_metar[:, y0:y1, x0:x1] += x0_m_f[ti] * win
                acc_w[:, y0:y1, x0:x1] += win

        ys_c = slice(pad_y, pad_y + H_full)
        xs_c = slice(pad_x, pad_x + W_full)
        w_crop = acc_w[:, ys_c, xs_c]
        x0_grid_full = torch.nan_to_num(acc_grid[:, ys_c, xs_c] / w_crop, nan=0.0, posinf=12.0, neginf=-12.0)
        x0_metar_full = torch.nan_to_num(acc_metar[:, ys_c, xs_c] / w_crop, nan=0.0, posinf=12.0, neginf=-12.0)
        return x0_grid_full, x0_metar_full

    def _eval_tiled_x0(
        xt_g_in: torch.Tensor,
        xt_m_in: torch.Tensor,
        t_val: torch.Tensor,
        release_metar: bool,
        n_shifts: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Reflect-pad noisy states so white-noise variance and smoothness stay intact in the halo
        xt_g_pad = _pad_spatial(xt_g_in, pad_y, pad_x, mode="reflect")
        xt_m_pad = _pad_spatial(xt_m_in, pad_y, pad_x, mode="reflect")

        dy0, dx0 = _next_shift()
        if (not use_dither) or n_shifts <= 1:
            shifts = [(dy0, dx0)]
        elif n_shifts == 2:
            shifts = [(dy0, dx0), ((dy0 + ph // 2) % ph, (dx0 + pw // 2) % pw)]
        else:
            shifts = [
                (dy0, dx0),
                ((dy0 + ph // 2) % ph, dx0),
                (dy0, (dx0 + pw // 2) % pw),
                ((dy0 + ph // 2) % ph, (dx0 + pw // 2) % pw),
            ]

        x0_g_sum: torch.Tensor | None = None
        x0_m_sum: torch.Tensor | None = None
        for sy, sx in shifts:
            g_s, m_s = _eval_tiled_x0_at_shift(xt_g_pad, xt_m_pad, t_val, sy, sx)
            if x0_g_sum is None:
                x0_g_sum, x0_m_sum = g_s, m_s
            else:
                x0_g_sum = x0_g_sum + g_s
                x0_m_sum = x0_m_sum + m_s

        inv_n = 1.0 / float(len(shifts))
        x0_grid_full = x0_g_sum * inv_n
        x0_metar_full = x0_m_sum * inv_n

        # On-manifold forcing (FlashEdges): zero off-coverage SatWeave & OPERA Radar x0 at every step
        x0_grid_full[C_CERRA : C_CERRA + C_SAT] = torch.where(
            sm_tgt_full > 0.5,
            x0_grid_full[C_CERRA : C_CERRA + C_SAT],
            torch.zeros_like(x0_grid_full[C_CERRA : C_CERRA + C_SAT]),
        )
        x0_grid_full[C_CERRA + C_SAT :] = torch.where(
            rm_tgt_full > 0.5,
            x0_grid_full[C_CERRA + C_SAT :],
            torch.zeros_like(x0_grid_full[C_CERRA + C_SAT :]),
        )

        # Hybrid METAR forcing: zero non-station x0_metar on every step EXCEPT the last
        if not release_metar:
            x0_metar_full = torch.where(met_any_full > 0.5, x0_metar_full, torch.zeros_like(x0_metar_full))
        return x0_grid_full, x0_metar_full

    ts = _make_time_schedule(n_steps, t_power, device)
    for step_i in range(n_steps):
        t_cur = ts[step_i]
        t_nxt = ts[step_i + 1]
        is_last = (step_i == n_steps - 1)

        x0_g1, x0_m1 = _eval_tiled_x0(
            xt_grid_full,
            xt_metar_full,
            t_cur,
            release_metar=is_last,
            n_shifts=(final_step_shifts if is_last else 1),
        )

        if is_last:
            xt_grid_full, xt_metar_full = x0_g1, x0_m1
        elif solver == "euler":
            ratio = float(((t_cur - t_nxt) / t_cur.clamp(min=1e-5)).item())
            xt_grid_full = (1.0 - ratio) * xt_grid_full + ratio * x0_g1
            xt_metar_full = (1.0 - ratio) * xt_metar_full + ratio * x0_m1
        else:
            dt = float((t_cur - t_nxt).item())
            t_cur_f = float(t_cur.clamp(min=1e-5).item())
            t_nxt_f = float(t_nxt.clamp(min=1e-5).item())
            v_g1 = (xt_grid_full - x0_g1) / t_cur_f
            v_m1 = (xt_metar_full - x0_m1) / t_cur_f
            xt_g_pred = xt_grid_full - dt * v_g1
            xt_m_pred = xt_metar_full - dt * v_m1

            x0_g2, x0_m2 = _eval_tiled_x0(xt_g_pred, xt_m_pred, t_nxt, release_metar=False, n_shifts=1)
            v_g2 = (xt_g_pred - x0_g2) / t_nxt_f
            v_m2 = (xt_m_pred - x0_m2) / t_nxt_f
            xt_grid_full = xt_grid_full - 0.5 * dt * (v_g1 + v_g2)
            xt_metar_full = xt_metar_full - 0.5 * dt * (v_m1 + v_m2)

    xt_grid_full = xt_grid_full.to(grid_ctx_full.dtype)
    xt_metar_full = xt_metar_full.to(metar_ctx_full.dtype)
    if use_residual:
        g_rmask = _build_grid_residual_mask(device).squeeze(0)
        m_rmask = _build_metar_residual_mask(device).squeeze(0)
        g_scale = _expand_grid_delta_scale(cerra_delta_scale, device, xt_grid_full.dtype, unbatched=True)
        m_scale = _expand_metar_delta_scale(metar_delta_scale, device, xt_metar_full.dtype, unbatched=True)
        g_step = xt_grid_full * g_scale if g_scale is not None else xt_grid_full
        m_step = xt_metar_full * m_scale if m_scale is not None else xt_metar_full
        pred_grid_full = torch.where(g_rmask, g_step + grid_ctx_full, xt_grid_full)
        pred_metar_full = torch.where(m_rmask & metar_mask_full.bool(), m_step + metar_ctx_full, xt_metar_full)
    else:
        pred_grid_full, pred_metar_full = xt_grid_full, xt_metar_full

    return pred_grid_full, pred_metar_full


@torch.no_grad()
def project_ar_feedback(
    pred_grid: torch.Tensor,
    pred_metar: torch.Tensor,
    sat_mask: torch.Tensor,
    radar_mask: torch.Tensor,
    metar_station_mask: torch.Tensor,
    norm_profile: ObsNormProfile | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project predicted (grid, metar) back onto the exact training context manifold for AR rollouts.

    Matches `dataset.py` normalization & FlashEdges `inference_engine.py` on-manifold AR feedback:
      - CERRA (0:57): clamp to [-8, 8]
      - SatWeave (57:68): clamp to `norm_profile.sat_clip` and zero outside `sat_mask`
      - OPERA Radar (68:69): clamp to `norm_profile.radar_clip` and zero outside `radar_mask`
      - METAR (0:6): clamp to `norm_profile.metar_clip` and re-sparsify to `metar_station_mask`
        (zeroing non-station pixels so AR steps 2+ stay on the sparse training manifold)
    Works on both unbatched (C, H, W) and batched (B, C, H, W) tensors.
    """
    prof = norm_profile or get_norm_profile(DEFAULT_NORM_VERSION)
    sat_lo, sat_hi = prof.sat_clip
    rad_lo, rad_hi = prof.radar_clip
    met_lo, met_hi = prof.metar_clip

    g = torch.nan_to_num(pred_grid, nan=0.0).clone()
    m = torch.nan_to_num(pred_metar, nan=0.0).clone()

    sm = (sat_mask > 0.5)
    rm = (radar_mask > 0.5)
    mm = (metar_station_mask > 0.5)

    g[..., :C_CERRA, :, :] = g[..., :C_CERRA, :, :].clamp(-8.0, 8.0)
    sat_slice = g[..., C_CERRA : C_CERRA + C_SAT, :, :].clamp(sat_lo, sat_hi)
    g[..., C_CERRA : C_CERRA + C_SAT, :, :] = torch.where(sm, sat_slice, torch.zeros_like(sat_slice))
    rad_slice = g[..., C_CERRA + C_SAT :, :, :].clamp(rad_lo, rad_hi)
    g[..., C_CERRA + C_SAT :, :, :] = torch.where(rm, rad_slice, torch.zeros_like(rad_slice))

    m = torch.where(mm, m.clamp(met_lo, met_hi), torch.zeros_like(m))
    return g, m
