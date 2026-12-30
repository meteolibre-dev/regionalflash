"""Autoregressive Multi-Diffusion rollout & visualization for an Épisode Cévenol.

Supports both regional crops (e.g. 384x384) and the FULL 1069x1069 pan-European grid!
Compares predicted vs observed across +3h .. +24h:
  - OPERA Radar reflectivity (dBZ) + Cévennes CSI at 20 / 35 dBZ
  - SatWeave IR 11.2 um cloud-top signal
  - CERRA 2m temperature (°C)
  - METAR airport 2m temperature (°C)
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from regionalflash import config
from regionalflash.dataset import (
    ObsNormProfile,
    RegionalFlashMultimodalDataset,
    get_norm_profile,
    load_cerra_delta_scale,
)
from regionalflash.flow import compute_past_tendency, default_tile_stride, project_ar_feedback, sample_tiled_europe
from regionalflash.local_domain import LocalDomainRegionalFlash, sample_full_europe_local
from regionalflash.model import (
    RegionalFlashJiT3D,
    infer_air_attn_heads,
    infer_fused_swiglu,
    infer_metar_head_type,
    infer_past_tendency_channels,
    infer_solar_2d_channels,
    infer_use_q_gain,
)

log = logging.getLogger(__name__)


def _read_region_frame(
    ds: RegionalFlashMultimodalDataset,
    t_idx: int,
    y0: int,
    x0: int,
    H: int,
    W: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Read normalized (grid, metar, sat_mask, radar_mask, metar_mask) for a (H, W) region at t_idx."""
    per = str(ds.periods_by_t[t_idx])
    li = int(ds.local_idx_by_t[t_idx])

    raw_c = np.asarray(ds.cerra_arrays[per][li, y0 : y0 + H, x0 : x0 + W, :], dtype=np.float32)
    c = np.clip((np.transpose(raw_c, (2, 0, 1)) - ds.cerra_mean) / ds.cerra_std, -8.0, 8.0)

    if per in ds.sat_arrays:
        raw_s = np.asarray(ds.sat_arrays[per][li, y0 : y0 + H, x0 : x0 + W, :], dtype=np.float32)
        vals_s = np.transpose(raw_s[..., :11], (2, 0, 1))
        sm = (raw_s[..., 11:12] > 0.5).transpose(2, 0, 1).astype(np.float32)
        s = ds.norm_profile.normalize_sat(vals_s, sm)
    else:
        s = np.zeros((11, H, W), dtype=np.float32)
        sm = np.zeros((1, H, W), dtype=np.float32)

    if ds.radar_arr is not None:
        raw_r = np.asarray(ds.radar_arr[t_idx, y0 : y0 + H, x0 : x0 + W, :], dtype=np.float32)
        rm = (raw_r[..., 1:2] > 0.5).transpose(2, 0, 1).astype(np.float32)
        r = ds.norm_profile.normalize_radar(raw_r[..., 0:1].transpose(2, 0, 1), rm)
    else:
        r = np.zeros((1, H, W), dtype=np.float32)
        rm = np.zeros((1, H, W), dtype=np.float32)

    if ds.metar_idx is not None:
        m, mm = ds.metar_idx.rasterize_patch(t_idx, y0, x0, H)
    else:
        m = np.zeros((6, H, W), dtype=np.float32)
        mm = np.zeros((6, H, W), dtype=bool)

    grid = np.concatenate([c, s, r], axis=0).astype(np.float32)
    return grid, m.astype(np.float32), sm.astype(np.float32), rm.astype(np.float32), mm.astype(np.float32)


def _csi(pred_dbz: np.ndarray, true_dbz: np.ndarray, thresh: float) -> float:
    p = pred_dbz >= thresh
    t = true_dbz >= thresh
    hits = int((p & t).sum())
    denom = int((p | t).sum())
    return hits / denom if denom > 0 else float("nan")


def _plot_grid(
    out_png: Path,
    title: str,
    gt_grids: list[np.ndarray],
    pred_grids: np.ndarray,
    gt_s_masks: list[np.ndarray],
    lsm: np.ndarray,
    orog: np.ndarray,
    ts_df: pd.DataFrame,
    start_idx: int,
    show_steps: list[int],
    yslice: slice,
    xslice: slice,
    rad_i: int,
    ir11_i: int,
    norm_profile: ObsNormProfile,
) -> None:
    h_span = (yslice.stop or lsm.shape[0]) - (yslice.start or 0)
    pstep = 2 if h_span > 512 else 1
    ys = slice(yslice.start, yslice.stop, pstep)
    xs = slice(xslice.start, xslice.stop, pstep)
    lsm_z = lsm[ys, xs]
    orog_z = orog[ys, xs]

    # Auto-calibrate IR11 colormap from observed valid pixels
    ref_ir = norm_profile.denormalize_sat(gt_grids[1][ir11_i], band_idx=8)[ys, xs]
    ref_sm = gt_s_masks[1][0][ys, xs] > 0.5
    if ref_sm.any():
        ir_vmin, ir_vmax = np.percentile(ref_ir[ref_sm], [1, 99])
    else:
        ir_vmin, ir_vmax = float(ref_ir.min()), float(ref_ir.max())

    fig, axes = plt.subplots(4, len(show_steps), figsize=(3.8 * len(show_steps), 14.0), constrained_layout=True)
    for col, step in enumerate(show_steps):
        lead_h = 3 * (step + 1)
        t_str = str(ts_df.loc[start_idx + step + 1, "timestamp_utc"])[5:16]
        gt_dbz = norm_profile.denormalize_radar(gt_grids[step + 1][rad_i])[ys, xs]
        pr_dbz = norm_profile.denormalize_radar(pred_grids[step, rad_i])[ys, xs]
        gt_ir = norm_profile.denormalize_sat(gt_grids[step + 1][ir11_i], band_idx=8)[ys, xs]
        pr_ir = norm_profile.denormalize_sat(pred_grids[step, ir11_i], band_idx=8)[ys, xs]

        for r_i, (arr, stitle) in enumerate([
            (gt_dbz, f"+{lead_h}h ({t_str})\nOBS Radar (dBZ)"),
            (pr_dbz, "Forecast Radar (dBZ)"),
        ]):
            axes[r_i, col].set_facecolor("#11161f")
            im_rad = axes[r_i, col].imshow(np.ma.masked_less(arr, 5.0), origin="lower", cmap="turbo", vmin=5, vmax=55)
            axes[r_i, col].contour(lsm_z, levels=[0.5], colors=["white"], linewidths=0.55, alpha=0.8)
            axes[r_i, col].contour(orog_z, levels=[0.8, 1.8], colors=["#cccccc"], linewidths=0.35, alpha=0.4)
            axes[r_i, col].set_title(stitle, fontsize=10)

        for r_i, (arr, stitle) in enumerate([
            (gt_ir, "OBS SatWeave IR 11.2µm"),
            (pr_ir, "Forecast SatWeave IR 11.2µm"),
        ], start=2):
            axes[r_i, col].imshow(arr, origin="lower", cmap="gray_r", vmin=ir_vmin, vmax=ir_vmax)
            axes[r_i, col].contour(lsm_z, levels=[0.5], colors=["cyan"], linewidths=0.5, alpha=0.7)
            axes[r_i, col].set_title(stitle, fontsize=10)

        for r_i in range(4):
            axes[r_i, col].set_xticks([])
            axes[r_i, col].set_yticks([])

    fig.colorbar(im_rad, ax=axes[:2, :], shrink=0.7, label="OPERA Radar Reflectivity (dBZ)")
    fig.suptitle(title, fontsize=13)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    log.info("Saved figure -> %s", out_png)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(description="Evaluate RegionalFlash on an Épisode Cévenol")
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, default=config.PROCESSED_DIR)
    p.add_argument("--out-dir", type=Path, default=Path("eval_cevenol"))
    p.add_argument("--start-idx", type=int, default=-1, help="Starting time_idx (-1 = auto-lookup 2022-03-12 18:00 UTC)")
    p.add_argument("--lead-steps", type=int, default=8, help="Number of 3h autoregressive steps (8 = 24h)")
    p.add_argument("--n-members", type=int, default=1, help="Ensemble members")
    p.add_argument("--ode-steps", type=int, default=20)
    p.add_argument("--solver", choices=["euler", "heun"], default="euler", help="ODE solver (euler or 2nd-order heun)")
    p.add_argument("--t-power", type=float, default=1.0, help="Time schedule power (>1 concentrates steps near t=0)")
    p.add_argument("--domain-size", type=int, default=1069, help="Domain size (1069 = full Europe!)")
    p.add_argument("--stride", type=int, default=0, help="Tile stride (0 = auto non-mod-8 ~3/4 of model img_size)")
    p.add_argument("--no-patch-dither", action="store_true", help="Disable mod-8 tile dithering (legacy fixed tile grid)")
    p.add_argument("--final-step-shifts", type=int, choices=[1, 2, 4], default=2, help="Half-patch shift passes averaged on final ODE step")
    p.add_argument("--tile-batch-size", type=int, default=16)
    p.add_argument("--local-single-pass", action=argparse.BooleanOptionalAction, default=None, help="Use zero-tiling single-pass flex_attention (auto for v7 local ckpts)")
    p.add_argument("--window-radius", type=int, default=-1, help="Local self-attention window radius (-1 = inherit from ckpt)")
    p.add_argument("--deterministic", action="store_true", help="1-step STRATA deterministic mode (t=1.0, xt=0)")
    p.add_argument("--no-plot", action="store_true", help="Skip saving matplotlib figures")
    p.add_argument("--tag", type=str, default="", help="Optional filename suffix tag for outputs")
    p.add_argument("--split", default="val", choices=["val", "test"])
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    c_args = ckpt.get("args", {})
    v7_meta = ckpt.get("v7_local") or {}
    ema_sd = ckpt["ema"]
    lc_w = ema_sd.get("landcover_embed.soft_emb.0.weight")
    c_landcover = int(lc_w.shape[1]) if lc_w is not None else 0
    c_solar_2d = infer_solar_2d_channels(ema_sd)
    c_past_tendency = infer_past_tendency_channels(ema_sd)
    air_attn_heads = infer_air_attn_heads(ema_sd)
    use_q_gain = infer_use_q_gain(ema_sd)
    fused_swiglu = infer_fused_swiglu(ema_sd)
    use_xsa = bool(c_args.get("xsa", False))
    fp32_head = bool(c_args.get("fp32_head", True))
    use_local = bool(v7_meta.get("local_window", False)) if args.local_single_pass is None else bool(args.local_single_pass)
    window_radius = args.window_radius if args.window_radius > 0 else int(v7_meta.get("window_radius", c_args.get("window_radius", 8)))
    norm_version = str(c_args.get("norm_version", "v3"))
    norm_profile = get_norm_profile(norm_version)
    tile_size = int(c_args.get("img_size", config.PATCH_SIZE))
    patch_xy = int(c_args.get("patch_xy", 8))
    stride = args.stride if args.stride > 0 else default_tile_stride(tile_size, patch_xy)
    model = RegionalFlashJiT3D(
        img_size=(tile_size, tile_size),
        patch_size=(1, patch_xy, patch_xy),
        embed_dim=c_args.get("embed_dim", 1024),
        depth=c_args.get("depth", 12),
        num_heads=c_args.get("num_heads", 16),
        kv_ctx_noise=0.0,
        metar_head_type=infer_metar_head_type(ema_sd),
        metar_head_layers=c_args.get("metar_head_layers", 2),
        c_landcover=c_landcover,
        c_solar_2d=c_solar_2d,
        c_past_tendency=c_past_tendency,
        air_attn_heads=air_attn_heads,
        use_xsa=use_xsa,
        use_q_gain=use_q_gain,
        fused_swiglu=fused_swiglu,
        fp32_head=fp32_head,
    ).to(device)
    model.load_state_dict(ema_sd)
    model.eval()
    local_wrap = (
        LocalDomainRegionalFlash(model, window_radius=window_radius, backend="auto", compile_flex=(device.type == "cuda")).eval()
        if use_local else None
    )
    cerra_delta_scale = (
        torch.from_numpy(load_cerra_delta_scale(args.data_dir)).to(device)
        if norm_profile.tendency_norm else None
    )
    metar_delta_scale = (
        torch.from_numpy(norm_profile.metar_residual_scale).to(device)
        if norm_profile.tendency_norm else None
    )
    log.info(
        "Loaded EMA checkpoint %s (epoch=%s, best_val=%.4f, local_single_pass=%s(r=%d), tile=%d, stride=%d, "
        "xsa=%s, q_gain=%s, fused_swiglu=%s, past_tend=%d, landcover=%d, solar_2d=%d, norm=%s)",
        args.ckpt, ckpt.get("epoch"), ckpt.get("best_val", float("nan")), use_local, window_radius,
        tile_size, stride, use_xsa, use_q_gain, fused_swiglu, c_past_tendency, c_landcover, c_solar_2d, norm_profile.version,
    )

    ds = RegionalFlashMultimodalDataset(args.data_dir, split=args.split, random_crop=False, norm_version=norm_version)
    if c_landcover > 0 and ds.landcover is None:
        raise FileNotFoundError(f"Checkpoint expects c_landcover={c_landcover}, but landcover_5km.zarr was not found in {args.data_dir}")
    ts_df = pd.read_parquet(Path(args.data_dir) / "timestamps.parquet")
    if args.start_idx < 0:
        ts_utc = pd.to_datetime(ts_df["timestamp_utc"], utc=True)
        matches = ts_df.index[ts_utc == pd.Timestamp("2022-03-12 18:00:00", tz="UTC")]
        if len(matches) == 0:
            raise ValueError("Could not find 2022-03-12 18:00 UTC in timestamps.parquet; pass --start-idx explicitly.")
        args.start_idx = int(ts_df.loc[matches[0], "time_idx"])

    cy, cx = 418, 474
    S = min(args.domain_size, ds.ny, ds.nx)
    y0 = 0 if S == ds.ny else max(0, min(ds.ny - S, cy - S // 2))
    x0 = 0 if S == ds.nx else max(0, min(ds.nx - S, cx - S // 2))
    log.info(
        "Rollout domain: y=[%d:%d], x=[%d:%d] (%dx%d = ~%dkm square)",
        y0, y0 + S, x0, x0 + S, S, S, int(S * 5.5),
    )

    static_sub = torch.from_numpy(ds.static[:, y0 : y0 + S, x0 : x0 + S]).to(device)
    landcover_sub = (
        torch.from_numpy(ds.landcover[:, y0 : y0 + S, x0 : x0 + S]).to(device)
        if c_landcover > 0 and ds.landcover is not None
        else None
    )
    lat_sub = torch.from_numpy(ds.lat[y0 : y0 + S, x0 : x0 + S]).to(device)
    lon_sub = torch.from_numpy(ds.lon[y0 : y0 + S, x0 : x0 + S]).to(device)
    lsm_sub = ds.static[1, y0 : y0 + S, x0 : x0 + S]
    orog_sub = ds.static[0, y0 : y0 + S, x0 : x0 + S]

    lat_np = ds.lat[y0 : y0 + S, x0 : x0 + S]
    lon_np = ds.lon[y0 : y0 + S, x0 : x0 + S]
    cev_mask = (lat_np >= 43.2) & (lat_np <= 45.0) & (lon_np >= 2.8) & (lon_np <= 5.0)

    gt_grids, gt_metars, gt_s_masks, gt_r_masks, gt_m_masks = [], [], [], [], []
    for k in range(args.lead_steps + 1):
        g, m, sm, rm, mm = _read_region_frame(ds, args.start_idx + k, y0, x0, S, S)
        gt_grids.append(g)
        gt_metars.append(m)
        gt_s_masks.append(sm)
        gt_r_masks.append(rm)
        gt_m_masks.append(mm)

    init_past_tend_t: torch.Tensor | None = None
    if c_past_tendency > 0 and args.start_idx > 0:
        g_prev, _, sm_prev, rm_prev, _ = _read_region_frame(ds, args.start_idx - 1, y0, x0, S, S)
        init_past_tend_t = compute_past_tendency(
            torch.from_numpy(gt_grids[0]).to(device),
            torch.from_numpy(g_prev).to(device),
            torch.from_numpy(gt_s_masks[0]).to(device),
            torch.from_numpy(sm_prev).to(device),
            torch.from_numpy(gt_r_masks[0]).to(device),
            torch.from_numpy(rm_prev).to(device),
            cerra_delta_scale=cerra_delta_scale,
        )

    t0_str = str(ts_df.loc[args.start_idx, "timestamp_utc"])
    log.info(
        "Initial condition t0=%d (%s), rolling out %d steps (%dh) with %d member(s)...",
        args.start_idx, t0_str, args.lead_steps, 3 * args.lead_steps, args.n_members,
    )

    ens_grids = np.zeros((args.n_members, args.lead_steps, 69, S, S), dtype=np.float32)
    ens_metars = np.zeros((args.n_members, args.lead_steps, 6, S, S), dtype=np.float32)

    t0_rollout = time.perf_counter()
    for mem in range(args.n_members):
        cur_g = torch.from_numpy(gt_grids[0]).to(device)
        cur_m = torch.from_numpy(gt_metars[0]).to(device)
        cur_mm = torch.from_numpy(gt_m_masks[0]).to(device)
        cur_pt = init_past_tend_t
        for step in range(args.lead_steps):
            t_cur = args.start_idx + step
            sm_t = torch.from_numpy(gt_s_masks[step]).to(device)
            rm_t = torch.from_numpy(gt_r_masks[step]).to(device)
            sm_next = torch.from_numpy(gt_s_masks[step + 1]).to(device)
            rm_next = torch.from_numpy(gt_r_masks[step + 1]).to(device)
            tf = torch.from_numpy(ds.time_feats[t_cur]).to(device)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                if local_wrap is not None:
                    pred_g, pred_m = sample_full_europe_local(
                        local_wrap,
                        cur_g,
                        cur_m,
                        sm_t,
                        rm_t,
                        cur_mm,
                        static_sub,
                        tf,
                        lat_sub,
                        lon_sub,
                        ctx_unix_s=float(ds.ctx_unix_s[t_cur]),
                        tgt_unix_s=float(ds.tgt_unix_s[t_cur]),
                        noon_unix_s=float(ds.noon_unix_s[t_cur]),
                        n_steps=args.ode_steps,
                        solver=args.solver,
                        t_power=args.t_power,
                        use_residual=True,
                        seed=1000 + mem * 100 + step,
                        landcover_full=landcover_sub,
                        past_tendency_full=cur_pt,
                        sat_mask_tgt_full=sm_next,
                        radar_mask_tgt_full=rm_next,
                        deterministic=args.deterministic,
                        cerra_delta_scale=cerra_delta_scale,
                        metar_delta_scale=metar_delta_scale,
                    )
                else:
                    pred_g, pred_m = sample_tiled_europe(
                        model,
                        cur_g,
                        cur_m,
                        sm_t,
                        rm_t,
                        cur_mm,
                        static_sub,
                        tf,
                        lat_sub,
                        lon_sub,
                        ctx_unix_s=float(ds.ctx_unix_s[t_cur]),
                        tgt_unix_s=float(ds.tgt_unix_s[t_cur]),
                        noon_unix_s=float(ds.noon_unix_s[t_cur]),
                        patch_size=tile_size,
                        stride=stride,
                        n_steps=args.ode_steps,
                        tile_batch_size=args.tile_batch_size,
                        use_residual=True,
                        seed=1000 + mem * 100 + step,
                        landcover_full=landcover_sub,
                        past_tendency_full=cur_pt,
                        sat_mask_tgt_full=sm_next,
                        radar_mask_tgt_full=rm_next,
                        deterministic=args.deterministic,
                        solver=args.solver,
                        t_power=args.t_power,
                        patch_dither=(not args.no_patch_dither),
                        final_step_shifts=args.final_step_shifts,
                        cerra_delta_scale=cerra_delta_scale,
                        metar_delta_scale=metar_delta_scale,
                    )
            pred_g_f = pred_g.float()
            pred_m_f = pred_m.float()
            ens_grids[mem, step] = pred_g_f.cpu().numpy()
            ens_metars[mem, step] = pred_m_f.cpu().numpy()
            # On-manifold AR feedback (ported from FlashEdges):
            # clamp CERRA/Sat/Radar/METAR, zero off-coverage sat & radar, and
            # re-sparsify METAR back to station pixels so steps 2+ stay on-manifold.
            prev_g = cur_g
            cur_g, cur_m = project_ar_feedback(
                pred_g_f, pred_m_f, sm_next, rm_next, cur_mm, norm_profile=norm_profile,
            )
            if c_past_tendency > 0:
                cur_pt = compute_past_tendency(cur_g, prev_g, sm_next, sm_t, rm_next, rm_t, cerra_delta_scale)
            log.info("  member %d/%d | step %d/%d (+%02dh) done", mem + 1, args.n_members, step + 1, args.lead_steps, 3 * (step + 1))

    if device.type == "cuda":
        torch.cuda.synchronize()
    rollout_sec = time.perf_counter() - t0_rollout
    nfe_per_step = 1 if args.deterministic else (args.ode_steps if args.solver == "euler" else 2 * args.ode_steps - 1)

    t2m_i = config.DYN_CHANNELS.index("t2m")
    z500_i = config.DYN_CHANNELS.index("z_500")
    msl_i = config.DYN_CHANNELS.index("msl_anom_hpa")
    u10_i = config.DYN_CHANNELS.index("u10")
    v10_i = config.DYN_CHANNELS.index("v10")
    t2m_mean, t2m_std = float(ds.cerra_mean[t2m_i, 0, 0]), float(ds.cerra_std[t2m_i, 0, 0])
    z500_mean, z500_std = float(ds.cerra_mean[z500_i, 0, 0]), float(ds.cerra_std[z500_i, 0, 0])
    msl_mean, msl_std = float(ds.cerra_mean[msl_i, 0, 0]), float(ds.cerra_std[msl_i, 0, 0])
    u10_mean, u10_std = float(ds.cerra_mean[u10_i, 0, 0]), float(ds.cerra_std[u10_i, 0, 0])
    v10_mean, v10_std = float(ds.cerra_mean[v10_i, 0, 0]), float(ds.cerra_std[v10_i, 0, 0])
    ir11_i = 57 + 8
    rad_i = 68
    met_t2m_std = float(norm_profile.metar_std[0])

    mean_grids = ens_grids.mean(axis=0)
    mean_metars = ens_metars.mean(axis=0)

    log.info(
        "=== %dh Verification (Domain %dx%d | solver=%s steps=%d nfe=%d t_power=%.2f | %.1fs) ===",
        3 * args.lead_steps, S, S, args.solver, args.ode_steps, nfe_per_step, args.t_power, rollout_sec,
    )
    records = []
    for step in range(args.lead_steps):
        lead_h = 3 * (step + 1)
        gt_g = gt_grids[step + 1]
        rm = gt_r_masks[step + 1][0] > 0.5
        sm = gt_s_masks[step + 1][0] > 0.5

        gt_t2m = gt_g[t2m_i] * t2m_std + t2m_mean
        pr_t2m = mean_grids[step, t2m_i] * t2m_std + t2m_mean
        t2m_mae = float(np.abs(pr_t2m - gt_t2m).mean())
        t2m_rmse = float(np.sqrt(np.mean((pr_t2m - gt_t2m) ** 2)))
        t2m_bias = float((pr_t2m - gt_t2m).mean())

        gt_z500 = gt_g[z500_i] * z500_std + z500_mean
        pr_z500 = mean_grids[step, z500_i] * z500_std + z500_mean
        z500_mae = float(np.abs(pr_z500 - gt_z500).mean())
        z500_rmse = float(np.sqrt(np.mean((pr_z500 - gt_z500) ** 2)))

        gt_msl = gt_g[msl_i] * msl_std + msl_mean
        pr_msl = mean_grids[step, msl_i] * msl_std + msl_mean
        msl_mae = float(np.abs(pr_msl - gt_msl).mean())

        gt_u10 = gt_g[u10_i] * u10_std + u10_mean
        pr_u10 = mean_grids[step, u10_i] * u10_std + u10_mean
        gt_v10 = gt_g[v10_i] * v10_std + v10_mean
        pr_v10 = mean_grids[step, v10_i] * v10_std + v10_mean
        wind10_mae = float(np.sqrt((pr_u10 - gt_u10) ** 2 + (pr_v10 - gt_v10) ** 2).mean())

        gt_ir = norm_profile.denormalize_sat(gt_g[ir11_i], band_idx=8)
        pr_ir = norm_profile.denormalize_sat(mean_grids[step, ir11_i], band_idx=8)
        ir11_mae = float(np.abs(pr_ir[sm] - gt_ir[sm]).mean()) if sm.any() else float("nan")

        # Mean normalized CERRA MSE across all 57 channels (overall synoptic/state error)
        cerra_all_rmse = float(np.sqrt(np.mean((mean_grids[step, :57] - gt_g[:57]) ** 2)))

        gt_dbz = norm_profile.denormalize_radar(gt_g[rad_i])
        pr_dbz = norm_profile.denormalize_radar(ens_grids[0, step, rad_i])

        cev_valid = cev_mask & rm
        csi20 = _csi(pr_dbz[cev_valid], gt_dbz[cev_valid], 20.0)
        csi35 = _csi(pr_dbz[cev_valid], gt_dbz[cev_valid], 35.0)
        eu_csi20 = _csi(pr_dbz[rm], gt_dbz[rm], 20.0)
        gt_max_cev = float(gt_dbz[cev_valid].max())
        pr_max_cev = float(pr_dbz[cev_valid].max())

        mm = gt_m_masks[step + 1][0] > 0.5
        met_mae = (
            float(np.abs(mean_metars[step, 0][mm] - gt_metars[step + 1][0][mm]).mean()) * met_t2m_std
            if mm.any() else float("nan")
        )
        t_str = str(ts_df.loc[args.start_idx + step + 1, "timestamp_utc"])[:16]
        log.info(
            "+%02dh (%s) | CERRA57=%.3f T2m=%.2f°C(b=%+.2f) Z500=%.2fdam MSL=%.2fhPa W10=%.2fm/s | "
            "IR11=%.2f°C METAR=%.2f°C | EU_CSI20=%.2f | Cév: max(gt=%.1f,pr=%.1f) CSI20=%.2f CSI35=%.2f",
            lead_h, t_str, cerra_all_rmse, t2m_mae, t2m_bias, z500_mae, msl_mae, wind10_mae,
            ir11_mae, met_mae, eu_csi20, gt_max_cev, pr_max_cev, csi20, csi35,
        )
        records.append({
            "lead_h": lead_h,
            "timestamp": t_str,
            "cerra57_rmse_norm": cerra_all_rmse,
            "t2m_mae": t2m_mae,
            "t2m_rmse": t2m_rmse,
            "t2m_bias": t2m_bias,
            "z500_mae": z500_mae,
            "z500_rmse": z500_rmse,
            "msl_mae": msl_mae,
            "wind10_mae": wind10_mae,
            "ir11_mae": ir11_mae,
            "metar_t2m_mae": met_mae,
            "eu_csi20": eu_csi20,
            "cev_csi20": csi20,
            "cev_csi35": csi35,
            "cev_gt_max_dbz": gt_max_cev,
            "cev_pr_max_dbz": pr_max_cev,
        })

    args.out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_{args.tag}" if args.tag else f"_{args.solver}_s{args.ode_steps}_p{args.t_power:g}"
    summary = {
        "ckpt": str(args.ckpt),
        "start_idx": args.start_idx,
        "t0_utc": t0_str,
        "domain_size": S,
        "tile_size": tile_size,
        "stride": stride,
        "solver": args.solver,
        "ode_steps": args.ode_steps,
        "nfe_per_step": nfe_per_step,
        "t_power": args.t_power,
        "n_members": args.n_members,
        "rollout_sec": rollout_sec,
        "steps": records,
    }
    (args.out_dir / f"metrics{suffix}.json").write_text(json.dumps(summary, indent=2))
    log.info("Saved metrics -> %s", args.out_dir / f"metrics{suffix}.json")

    if not args.no_plot:
        show_steps = [s for s in [0, 1, 3, 5, 7] if s < args.lead_steps]

        # 1. Full-domain pan-European view
        _plot_grid(
            args.out_dir / f"cevenol_full_{S}_t{args.start_idx}{suffix}.png",
            f"RegionalFlash ({args.solver} s={args.ode_steps} p={args.t_power:g}) — Pan-EU {S}x{S} (init {t0_str[:16]} UTC)",
            gt_grids, ens_grids[0], gt_s_masks, lsm_sub, orog_sub, ts_df, args.start_idx, show_steps,
            slice(0, S), slice(0, S), rad_i, ir11_i, norm_profile,
        )

        # 2. Zoomed Cévennes / France view from the exact same full-Europe rollout
        if S >= 512:
            zy0, zy1 = max(0, (cy - y0) - 128), min(S, (cy - y0) + 128)
            zx0, zx1 = max(0, (cx - x0) - 128), min(S, (cx - x0) + 128)
            _plot_grid(
                args.out_dir / f"cevenol_full_{S}_zoom_t{args.start_idx}{suffix}.png",
                f"RegionalFlash ({args.solver} s={args.ode_steps} p={args.t_power:g}) — Cévennes Zoom (init {t0_str[:16]} UTC)",
                gt_grids, ens_grids[0], gt_s_masks, lsm_sub, orog_sub, ts_df, args.start_idx, show_steps,
                slice(zy0, zy1), slice(zx0, zx1), rad_i, ir11_i, norm_profile,
            )


if __name__ == "__main__":
    main()
