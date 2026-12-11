"""Unified Real-Time Pan-European Forecast Pipeline for RegionalFlash.

Ingests:
  1. DWD `ICON-EU (6.5 km)` + `ICON-Global (13 km)` 57-ch atmospheric state at `t0`
     (with hydrostatic mountain terrain adjustment onto CERRA's 5.5 km grid)
  2. Live EUMETNET OPERA Radar (`DBZH`) at `t0 + 2h`
  3. Live European METAR airports (IEM ASOS) at `t0 + 2h`
  4. Optional live 11-band Meteosat SEVIRI (`EUMETSAT_CONSUMER_KEY`/`SECRET`) at `t0 + 2h`
     (or clean `sat_mask_ctx=0` fallback with analytical Meteosat FOV target mask)

Runs full `1069x1069` pan-European multi-diffusion rollout using 2nd-order **Heun** ODE
sampling (`--solver heun --ode-steps 11`) and renders publication-ready pan-European &
Western-Europe forecast strips (`+3h .. +24h`).
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import time

from huggingface_hub import hf_hub_download, snapshot_download
import numpy as np
import pandas as pd
import zarr

from . import config
from .dataset import (
    DEFAULT_NORM_VERSION,
    ObsNormProfile,
    get_norm_profile,
    load_cerra_delta_scale,
    renormalize_obs_arrays,
)
from .live_icon import fetch_icon_57ch
from .live_obs import _make_session, fetch_live_metar, fetch_live_opera_radar, fetch_live_satellite

log = logging.getLogger("regionalflash.live_infer")


def ensure_static_assets(data_dir: Path, repo_id: str = config.HF_REPO_ID) -> None:
    """Auto-download `static_5km.zarr`, `landcover_5km.zarr`, and `norm_stats.json` if missing."""
    needed = ["static_5km.zarr", "landcover_5km.zarr", "norm_stats.json"]
    missing = [n for n in needed if not (data_dir / n).exists()]
    if not missing:
        return
    log.info("Downloading missing static assets %s from hf://datasets/%s -> %s", missing, repo_id, data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    patterns = [f"{n}/**" if n.endswith(".zarr") else n for n in missing]
    snapshot_download(repo_id=repo_id, repo_type="dataset", local_dir=str(data_dir), allow_patterns=patterns)


def _time_and_solar_scalars(t_cerra_utc: pd.Timestamp) -> tuple[np.ndarray, float, float, float]:
    """Build `(time_feats (4,), ctx_unix_s, tgt_unix_s, noon_unix_s)` matching `dataset.py` exactly."""
    hour_rad = 2.0 * np.pi * float(t_cerra_utc.hour) / 24.0
    doy_rad = 2.0 * np.pi * float(t_cerra_utc.dayofyear - 1) / 365.25
    time_feats = np.array(
        [np.sin(hour_rad), np.cos(hour_rad), np.sin(doy_rad), np.cos(doy_rad)],
        dtype=np.float32,
    )
    epoch = pd.Timestamp("1970-01-01", tz="UTC")
    ts_ctx_sensor = t_cerra_utc + pd.Timedelta(hours=2)
    ts_tgt_sensor = t_cerra_utc + pd.Timedelta(hours=5)
    ts_noon = ts_ctx_sensor.normalize() + pd.Timedelta(hours=12)
    return (
        time_feats,
        float((ts_ctx_sensor - epoch).total_seconds()),
        float((ts_tgt_sensor - epoch).total_seconds()),
        float((ts_noon - epoch).total_seconds()),
    )


def _plot_live_inputs(
    out_png: Path,
    t0_utc: pd.Timestamp,
    phys_57: np.ndarray,
    sat_norm: np.ndarray,
    sat_mask: np.ndarray,
    radar_phys: np.ndarray,
    metar_norm: np.ndarray,
    metar_mask: np.ndarray,
    lsm: np.ndarray,
    norm_profile: ObsNormProfile | None = None,
) -> None:
    """Save a 5-panel summary of the ingested live initial conditions (ICON + SatWeave + OPERA + METAR)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        log.warning("matplotlib not installed; skipping input summary plot %s", out_png)
        return
    prof = norm_profile or get_norm_profile(DEFAULT_NORM_VERSION)
    t2m = phys_57[config.DYN_CHANNELS.index("t2m")]
    msl = phys_57[config.DYN_CHANNELS.index("msl_anom_hpa")] + 1013.25
    z500 = phys_57[config.DYN_CHANNELS.index("z_500")]
    dbz = radar_phys[0]
    ir11 = prof.denormalize_sat(sat_norm[8], band_idx=8)
    ts_obs_str = (t0_utc + pd.Timedelta(hours=2)).strftime("%Y-%m-%d %H:%M UTC")

    step = 2
    fig, axes = plt.subplots(1, 5, figsize=(24, 5.0), constrained_layout=True)

    im0 = axes[0].imshow(t2m[::step, ::step], origin="lower", cmap="turbo", vmin=-15, vmax=25)
    axes[0].contour(lsm[::step, ::step], levels=[0.5], colors=["black"], linewidths=0.45, alpha=0.7)
    axes[0].set_title(f"ICON T2m (°C)\n{t0_utc.strftime('%Y-%m-%d %H:%M UTC')}")
    fig.colorbar(im0, ax=axes[0], shrink=0.75)

    im1 = axes[1].imshow(msl[::step, ::step], origin="lower", cmap="coolwarm", vmin=980, vmax=1040)
    axes[1].contour(z500[::step, ::step], levels=np.arange(500, 596, 6), colors=["black"], linewidths=0.5, alpha=0.7)
    axes[1].contour(lsm[::step, ::step], levels=[0.5], colors=["white"], linewidths=0.45, alpha=0.6)
    axes[1].set_title("ICON MSLP (hPa) & Z500 (dam)")
    fig.colorbar(im1, ax=axes[1], shrink=0.75)

    im2 = axes[2].imshow(np.where(sat_mask[0, ::step, ::step] > 0.5, ir11[::step, ::step], np.nan), origin="lower", cmap="gray_r", vmin=-65, vmax=20)
    axes[2].contour(lsm[::step, ::step], levels=[0.5], colors=["cyan"], linewidths=0.45, alpha=0.75)
    axes[2].set_title(f"Live SatWeave IR 11.2µm (°C)\n{ts_obs_str}")
    fig.colorbar(im2, ax=axes[2], shrink=0.75)

    axes[3].set_facecolor("#11161f")
    im3 = axes[3].imshow(np.ma.masked_less(dbz[::step, ::step], 5.0), origin="lower", cmap="turbo", vmin=5, vmax=55)
    axes[3].contour(lsm[::step, ::step], levels=[0.5], colors=["white"], linewidths=0.5, alpha=0.8)
    axes[3].set_title(f"Live OPERA Radar (dBZ)\n{ts_obs_str}")
    fig.colorbar(im3, ax=axes[3], shrink=0.75)

    axes[4].set_facecolor("#1a1f29")
    axes[4].contour(lsm[::step, ::step], levels=[0.5], colors=["#bbbbbb"], linewidths=0.5, alpha=0.8)
    ys, xs = np.nonzero(metar_mask[0])
    met_t2m_c = prof.denormalize_metar(metar_norm[0, ys, xs], ch_idx=0)
    sc = axes[4].scatter(xs / step, ys / step, c=met_t2m_c, cmap="turbo", vmin=-15, vmax=25, s=4, alpha=0.9)
    axes[4].set_xlim(0, config.GRID_NX / step)
    axes[4].set_ylim(0, config.GRID_NY / step)
    axes[4].set_title(f"Live METAR T2m (°C)\n({len(ys)} airports @ +2h)")
    fig.colorbar(sc, ax=axes[4], shrink=0.75)

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"RegionalFlash Live Initial Conditions — ICON {t0_utc.strftime('%Y-%m-%d %H:%M UTC')} + SatWeave/OPERA/METAR (+2h)", fontsize=13)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    log.info("Saved live input summary -> %s", out_png)


def _plot_live_forecast(
    out_png: Path,
    title: str,
    t0_utc: pd.Timestamp,
    preds_grid: np.ndarray,
    cerra_mean: np.ndarray,
    cerra_std: np.ndarray,
    lsm: np.ndarray,
    orog: np.ndarray,
    show_steps: list[int],
    yslice: slice,
    xslice: slice,
    norm_profile: ObsNormProfile | None = None,
) -> None:
    """Render 4-row live forecast strip: Radar (dBZ), IR11 (°C), T2m (°C), MSLP + Wind10m."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    prof = norm_profile or get_norm_profile(DEFAULT_NORM_VERSION)
    h_span = (yslice.stop or lsm.shape[0]) - (yslice.start or 0)
    pstep = 2 if h_span > 512 else 1
    ys = slice(yslice.start, yslice.stop, pstep)
    xs = slice(xslice.start, xslice.stop, pstep)
    lsm_z = lsm[ys, xs]
    orog_z = orog[ys, xs]

    t2m_i = config.DYN_CHANNELS.index("t2m")
    msl_i = config.DYN_CHANNELS.index("msl_anom_hpa")
    u10_i = config.DYN_CHANNELS.index("u10")
    v10_i = config.DYN_CHANNELS.index("v10")
    ir11_i = 57 + 8
    rad_i = 68

    t2m_m, t2m_s = float(cerra_mean[t2m_i, 0, 0]), float(cerra_std[t2m_i, 0, 0])
    msl_m, msl_s = float(cerra_mean[msl_i, 0, 0]), float(cerra_std[msl_i, 0, 0])
    u10_m, u10_s = float(cerra_mean[u10_i, 0, 0]), float(cerra_std[u10_i, 0, 0])
    v10_m, v10_s = float(cerra_mean[v10_i, 0, 0]), float(cerra_std[v10_i, 0, 0])

    fig, axes = plt.subplots(4, len(show_steps), figsize=(3.9 * len(show_steps), 14.5), constrained_layout=True)
    if len(show_steps) == 1:
        axes = axes[:, None]

    for col, step in enumerate(show_steps):
        lead_h = 3 * (step + 1)
        t_cerra_valid = t0_utc + pd.Timedelta(hours=lead_h)
        t_obs_valid = t0_utc + pd.Timedelta(hours=lead_h + 2)

        pr_dbz = prof.denormalize_radar(preds_grid[step, rad_i])[ys, xs]
        pr_ir = prof.denormalize_sat(preds_grid[step, ir11_i], band_idx=8)[ys, xs]
        pr_t2m = (preds_grid[step, t2m_i] * t2m_s + t2m_m)[ys, xs]
        pr_msl = (preds_grid[step, msl_i] * msl_s + msl_m + 1013.25)[ys, xs]
        pr_u10 = (preds_grid[step, u10_i] * u10_s + u10_m)[ys, xs]
        pr_v10 = (preds_grid[step, v10_i] * v10_s + v10_m)[ys, xs]
        pr_wspd = np.sqrt(pr_u10**2 + pr_v10**2)

        # Row 0: Radar dBZ
        axes[0, col].set_facecolor("#11161f")
        im_rad = axes[0, col].imshow(np.ma.masked_less(pr_dbz, 5.0), origin="lower", cmap="turbo", vmin=5, vmax=55)
        axes[0, col].contour(lsm_z, levels=[0.5], colors=["white"], linewidths=0.55, alpha=0.8)
        axes[0, col].contour(orog_z, levels=[0.8, 1.8], colors=["#cccccc"], linewidths=0.35, alpha=0.35)
        axes[0, col].set_title(f"+{lead_h}h (Obs {t_obs_valid.strftime('%m-%d %H:%M')}Z)\nRadar (dBZ)", fontsize=10)

        # Row 1: IR 11.2 um
        im_ir = axes[1, col].imshow(pr_ir, origin="lower", cmap="gray_r", vmin=-65, vmax=20)
        axes[1, col].contour(lsm_z, levels=[0.5], colors=["cyan"], linewidths=0.5, alpha=0.7)
        axes[1, col].set_title("SatWeave IR 11.2µm (°C)", fontsize=10)

        # Row 2: T2m
        im_t2m = axes[2, col].imshow(pr_t2m, origin="lower", cmap="turbo", vmin=-15, vmax=25)
        axes[2, col].contour(lsm_z, levels=[0.5], colors=["black"], linewidths=0.5, alpha=0.7)
        axes[2, col].set_title(f"2m Temp (°C) [{t_cerra_valid.strftime('%H:%M')}Z]", fontsize=10)

        # Row 3: 10m Wind Speed + MSLP isobars
        im_w = axes[3, col].imshow(pr_wspd, origin="lower", cmap="viridis", vmin=0, vmax=25)
        axes[3, col].contour(pr_msl, levels=np.arange(960, 1052, 4), colors=["white"], linewidths=0.55, alpha=0.85)
        axes[3, col].contour(lsm_z, levels=[0.5], colors=["#ffcc66"], linewidths=0.45, alpha=0.7)
        axes[3, col].set_title("10m Wind (m/s) & MSLP (4 hPa)", fontsize=10)

        for r_i in range(4):
            axes[r_i, col].set_xticks([])
            axes[r_i, col].set_yticks([])

    fig.colorbar(im_rad, ax=axes[0, :], shrink=0.8, label="dBZ")
    fig.colorbar(im_ir, ax=axes[1, :], shrink=0.8, label="IR11 (°C)")
    fig.colorbar(im_t2m, ax=axes[2, :], shrink=0.8, label="T2m (°C)")
    fig.colorbar(im_w, ax=axes[3, :], shrink=0.8, label="Wind10m (m/s)")
    fig.suptitle(title, fontsize=13)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    log.info("Saved live forecast figure -> %s", out_png)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(description="Real-time pan-European forecast using ICON-EU/Global + Live OPERA/METAR/Sat")
    p.add_argument("--ckpt", type=Path, default=None, help="Local model checkpoint (.pt)")
    p.add_argument("--hf-ckpt", type=str, default="jit3d_W1024_D12_LC_512_ep16_best.pt", help="HF model filename if --ckpt omitted")
    p.add_argument("--data-dir", type=Path, default=config.PROCESSED_DIR, help="Dir with static_5km.zarr, landcover_5km.zarr, norm_stats.json")
    p.add_argument("--cache-dir", type=Path, default=config.DATA_DIR / "live_cache")
    p.add_argument("--out-dir", type=Path, default=Path("live_forecast"))
    p.add_argument("--valid-utc", type=str, default="latest", help="ICON 3-hourly valid UTC timestamp or 'latest'")
    p.add_argument("--lead-steps", type=int, default=8, help="Number of 3h AR steps (8 = 24h, 16 = 48h)")
    p.add_argument("--solver", choices=["euler", "heun"], default="heun")
    p.add_argument("--ode-steps", type=int, default=11, help="ODE steps (11 Heun = 21 NFE)")
    p.add_argument("--t-power", type=float, default=1.0)
    p.add_argument("--stride", type=int, default=0, help="Tile stride (0 = auto non-mod-8 ~3/4 of model img_size)")
    p.add_argument("--no-patch-dither", action="store_true", help="Disable mod-8 tile dithering (legacy fixed tile grid)")
    p.add_argument("--final-step-shifts", type=int, choices=[1, 2, 4], default=2, help="Half-patch shift passes averaged on final ODE step")
    p.add_argument("--tile-batch-size", type=int, default=9)
    p.add_argument("--workers", type=int, default=12, help="Concurrent DWD download threads")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-orog-corr", action="store_true", help="Disable hydrostatic mountain terrain correction")
    p.add_argument("--dry-run-ingest", action="store_true", help="Run live data ingest + input plots only (no GPU/model required)")
    args = p.parse_args()

    ensure_static_assets(args.data_dir)
    static_zarr = args.data_dir / "static_5km.zarr"
    landcover_zarr = args.data_dir / "landcover_5km.zarr"
    norm_stats_json = args.data_dir / "norm_stats.json"

    # 1. Ingest live ICON-EU + ICON-Global 57-ch state at t0
    phys_57, norm_57, icon_meta = fetch_icon_57ch(
        static_zarr=static_zarr,
        norm_stats_json=norm_stats_json,
        cache_dir=args.cache_dir,
        target_valid_utc=args.valid_utc,
        workers=args.workers,
        correct_orography=not args.no_orog_corr,
    )
    t0_utc = pd.Timestamp(icon_meta["valid_time_utc"])
    ts_sensor = t0_utc + pd.Timedelta(hours=2)

    # 2. Ingest live t0 + 2h observations (OPERA Radar + METAR + Live SatWeave)
    obs_sess = _make_session()
    radar_phys, radar_norm, radar_mask, radar_meta = fetch_live_opera_radar(ts_sensor, static_zarr, args.cache_dir, session=obs_sess)
    metar_norm, metar_mask, metar_meta = fetch_live_metar(ts_sensor, static_zarr, session=obs_sess)
    sat_norm, sat_mask_ctx, sat_mask_fov, sat_meta = fetch_live_satellite(ts_sensor, static_zarr, args.cache_dir, session=obs_sess)

    # 3. Load static & landcover grids
    s_root = zarr.open_group(str(static_zarr), mode="r")
    static_raw = np.asarray(s_root["static"], dtype=np.float32)
    lat_np = np.asarray(s_root["latitude"], dtype=np.float32)
    lon_np = np.asarray(s_root["longitude"], dtype=np.float32)
    stats = json.loads(norm_stats_json.read_text())
    cerra_mean = np.asarray(stats["mean"], dtype=np.float32)[:, None, None]
    cerra_std = np.asarray(stats["std"], dtype=np.float32)[:, None, None]
    s_mean = np.asarray(stats["static_mean"], dtype=np.float32)[:, None, None]
    s_std = np.asarray(stats["static_std"], dtype=np.float32)[:, None, None]
    static_norm = (static_raw - s_mean) / s_std
    landcover_np = (
        np.asarray(zarr.open_group(str(landcover_zarr), mode="r")["landcover"], dtype=np.float32)
        if landcover_zarr.exists() else None
    )

    run_tag = t0_utc.strftime("%Y%m%d_%H%MZ")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    _plot_live_inputs(
        args.out_dir / f"live_inputs_{run_tag}.png",
        t0_utc, phys_57, sat_norm, sat_mask_ctx, radar_phys, metar_norm, metar_mask, static_raw[1],
    )

    ingest_summary = {
        "t0_utc": t0_utc.isoformat(),
        "sensor_utc": ts_sensor.isoformat(),
        "icon": icon_meta,
        "radar": radar_meta,
        "metar": metar_meta,
        "sat": sat_meta,
    }
    (args.out_dir / f"live_ingest_{run_tag}.json").write_text(json.dumps(ingest_summary, indent=2))
    log.info("Live ingest summary saved -> %s", args.out_dir / f"live_ingest_{run_tag}.json")

    if args.dry_run_ingest:
        log.info("Dry-run ingest complete (--dry-run-ingest set). Skipping GPU model rollout.")
        return

    import torch
    from .flow import default_tile_stride, project_ar_feedback, sample_tiled_europe
    from .model import RegionalFlashJiT3D, infer_air_attn_heads, infer_metar_head_type, infer_solar_2d_channels

    # 4. Load pretrained checkpoint
    ckpt_path = args.ckpt
    if ckpt_path is None:
        log.info("Downloading checkpoint %s from hf://%s ...", args.hf_ckpt, config.HF_REPO_ID)
        ckpt_path = Path(hf_hub_download(repo_id=config.HF_REPO_ID, repo_type="model", filename=args.hf_ckpt, local_dir=str(args.cache_dir / "models")))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    c_args = ckpt.get("args", {})
    ema_sd = ckpt["ema"]
    lc_w = ema_sd.get("landcover_embed.soft_emb.0.weight")
    c_landcover = int(lc_w.shape[1]) if lc_w is not None else 0
    c_solar_2d = infer_solar_2d_channels(ema_sd)
    air_attn_heads = infer_air_attn_heads(ema_sd)
    norm_version = str(c_args.get("norm_version", "v3"))
    norm_profile = get_norm_profile(norm_version)
    ingest_profile = get_norm_profile(DEFAULT_NORM_VERSION)
    sat_norm, radar_norm, metar_norm = renormalize_obs_arrays(
        sat_norm, sat_mask_ctx, radar_norm, radar_mask, metar_norm, metar_mask.astype(np.float32),
        ingest_profile, norm_profile,
    )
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
        air_attn_heads=air_attn_heads,
    ).to(device)
    model.load_state_dict(ema_sd)
    model.eval()
    cerra_delta_scale = (
        torch.from_numpy(load_cerra_delta_scale(args.data_dir)).to(device)
        if norm_profile.tendency_norm else None
    )
    metar_delta_scale = (
        torch.from_numpy(norm_profile.metar_residual_scale).to(device)
        if norm_profile.tendency_norm else None
    )
    log.info(
        "Loaded model %s (tile=%d, stride=%d, solar_2d=%d, norm=%s, solver=%s, steps=%d, device=%s)",
        ckpt_path.name, tile_size, stride, c_solar_2d, norm_profile.version, args.solver, args.ode_steps, device,
    )

    # 5. Autoregressive full-Europe rollout
    grid_ctx0 = np.concatenate([norm_57, sat_norm, radar_norm], axis=0)  # (69, 1069, 1069)
    cur_g = torch.from_numpy(grid_ctx0).to(device)
    cur_m = torch.from_numpy(metar_norm).to(device)
    cur_mm = torch.from_numpy(metar_mask.astype(np.float32)).to(device)
    sm_cur = torch.from_numpy(sat_mask_ctx).to(device)
    sm_tgt = torch.from_numpy(sat_mask_fov).to(device)
    rm_cur = torch.from_numpy(radar_mask).to(device)
    rm_tgt = rm_cur
    static_t = torch.from_numpy(static_norm).to(device)
    landcover_t = torch.from_numpy(landcover_np).to(device) if (c_landcover > 0 and landcover_np is not None) else None
    lat_t = torch.from_numpy(lat_np).to(device)
    lon_t = torch.from_numpy(lon_np).to(device)

    preds_grid = np.zeros((args.lead_steps, 69, config.GRID_NY, config.GRID_NX), dtype=np.float32)
    preds_metar = np.zeros((args.lead_steps, 6, config.GRID_NY, config.GRID_NX), dtype=np.float32)

    t0_roll = time.perf_counter()
    for step in range(args.lead_steps):
        t_step_utc = t0_utc + pd.Timedelta(hours=3 * step)
        tf_np, ctx_s, tgt_s, noon_s = _time_and_solar_scalars(t_step_utc)
        tf = torch.from_numpy(tf_np).to(device)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            pred_g, pred_m = sample_tiled_europe(
                model,
                cur_g,
                cur_m,
                sm_cur,
                rm_cur,
                cur_mm,
                static_t,
                tf,
                lat_t,
                lon_t,
                ctx_unix_s=ctx_s,
                tgt_unix_s=tgt_s,
                noon_unix_s=noon_s,
                patch_size=tile_size,
                stride=stride,
                n_steps=args.ode_steps,
                tile_batch_size=args.tile_batch_size,
                use_residual=True,
                seed=args.seed + step,
                landcover_full=landcover_t,
                sat_mask_tgt_full=sm_tgt,
                radar_mask_tgt_full=rm_tgt,
                solver=args.solver,
                t_power=args.t_power,
                patch_dither=(not args.no_patch_dither),
                final_step_shifts=args.final_step_shifts,
                cerra_delta_scale=cerra_delta_scale,
                metar_delta_scale=metar_delta_scale,
            )

        pred_g_f = pred_g.float()
        pred_m_f = pred_m.float()
        preds_grid[step] = pred_g_f.cpu().numpy()
        preds_metar[step] = pred_m_f.cpu().numpy()

        # After step 0, carry predicted satellite clouds under the Meteosat FOV mask
        sm_cur = sm_tgt
        cur_g, cur_m = project_ar_feedback(pred_g_f, pred_m_f, sm_cur, rm_cur, cur_mm, norm_profile=norm_profile)
        log.info("Live rollout step %d/%d (+%02dh valid %s) done", step + 1, args.lead_steps, 3 * (step + 1), (t0_utc + pd.Timedelta(hours=3 * (step + 1))).strftime("%m-%d %H:%MZ"))

    if device.type == "cuda":
        torch.cuda.synchronize()
    roll_sec = time.perf_counter() - t0_roll
    log.info("Full %dh pan-European live rollout completed in %.1fs!", 3 * args.lead_steps, roll_sec)

    # 6. Render pan-European & Western-Europe zoom forecast visuals
    show_steps = [s for s in [0, 1, 3, 5, 7] if s < args.lead_steps]
    _plot_live_forecast(
        args.out_dir / f"live_forecast_eu_{run_tag}.png",
        f"RegionalFlash LIVE ({args.solver} s={args.ode_steps}) — Pan-EU 1069x1069 (ICON {t0_utc.strftime('%Y-%m-%d %H:%MZ')} + Obs +2h)",
        t0_utc, preds_grid, cerra_mean, cerra_std, static_raw[1], static_norm[0],
        show_steps, slice(0, config.GRID_NY), slice(0, config.GRID_NX), norm_profile=norm_profile,
    )
    # Western Europe / France zoom (centered around France/Alps/UK)
    _plot_live_forecast(
        args.out_dir / f"live_forecast_weu_{run_tag}.png",
        f"RegionalFlash LIVE ({args.solver} s={args.ode_steps}) — Western Europe Zoom (ICON {t0_utc.strftime('%Y-%m-%d %H:%MZ')} + Obs +2h)",
        t0_utc, preds_grid, cerra_mean, cerra_std, static_raw[1], static_norm[0],
        show_steps, slice(320, 680), slice(310, 670), norm_profile=norm_profile,
    )

    # Save key physical forecast fields for downstream apps/verification
    t2m_i = config.DYN_CHANNELS.index("t2m")
    msl_i = config.DYN_CHANNELS.index("msl_anom_hpa")
    z500_i = config.DYN_CHANNELS.index("z_500")
    u10_i = config.DYN_CHANNELS.index("u10")
    v10_i = config.DYN_CHANNELS.index("v10")
    np.savez_compressed(
        args.out_dir / f"live_forecast_{run_tag}.npz",
        t2m_c=(preds_grid[:, t2m_i] * cerra_std[t2m_i, 0, 0] + cerra_mean[t2m_i, 0, 0]).astype(np.float16),
        msl_hpa=(preds_grid[:, msl_i] * cerra_std[msl_i, 0, 0] + cerra_mean[msl_i, 0, 0] + 1013.25).astype(np.float16),
        z500_dam=(preds_grid[:, z500_i] * cerra_std[z500_i, 0, 0] + cerra_mean[z500_i, 0, 0]).astype(np.float16),
        u10_ms=(preds_grid[:, u10_i] * cerra_std[u10_i, 0, 0] + cerra_mean[u10_i, 0, 0]).astype(np.float16),
        v10_ms=(preds_grid[:, v10_i] * cerra_std[v10_i, 0, 0] + cerra_mean[v10_i, 0, 0]).astype(np.float16),
        radar_dbz=norm_profile.denormalize_radar(preds_grid[:, 68]).astype(np.float16),
        ir11_c=norm_profile.denormalize_sat(preds_grid[:, 57 + 8], band_idx=8).astype(np.float16),
        metar_t2m_c=norm_profile.denormalize_metar(preds_metar[:, 0], ch_idx=0).astype(np.float16),
        meta_json=json.dumps({**ingest_summary, "rollout_sec": round(roll_sec, 2), "solver": args.solver, "ode_steps": args.ode_steps, "norm_version": norm_profile.version}),
    )
    log.info("Saved forecast fields -> %s", args.out_dir / f"live_forecast_{run_tag}.npz")


if __name__ == "__main__":
    main()
