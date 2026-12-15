"""Full-Europe 24h/48h Épisode Cévenol verification & ensemble eval for RegionalFlash v6 FGN.

Evaluates M independent 1-step FGN autoregressive trajectories (`1 NFE/step`, ~20x faster than
Heun-11!) on the exact same unseen Cévenol event (`2022-03-12 18:00 UTC`, `t0=23942`, using
`t0-1=23941` as frame 0 and `t0=23942` as frame 1), reporting:
  - Member 1 single-trajectory sharp metrics (direct apples-to-apples vs v5.1 Heun-11)
  - Ensemble-mean CERRA57 / T2m / Z500 / MSL / W10 / IR11 + Spread/Skill Ratio (SSR)
  - Pan-Europe 1069x1069 & Cévennes Zoom plots (Member 1 for true sharp clouds & radar).
"""
from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from . import config
from .dataset import RegionalFlashMultimodalDataset, get_norm_profile, load_cerra_delta_scale
from .eval_cevenol import _csi, _plot_grid, _read_region_frame
from .fgn import sample_tiled_europe_fgn
from .flow import default_tile_stride, project_ar_feedback
from .model import (
    RegionalFlashFGN3D,
    infer_air_attn_heads,
    infer_conv_refiner_dim,
    infer_metar_head_type,
    infer_solar_2d_channels,
)

log = logging.getLogger("regionalflash.eval_cevenol_fgn")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(description="Evaluate RegionalFlash v6 FGN ensemble on unseen Épisode Cévenol")
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, default=config.PROCESSED_DIR)
    p.add_argument("--out-dir", type=Path, default=Path("eval_cevenol_v6"))
    p.add_argument("--event-utc", type=str, default="2022-03-12 18:00:00")
    p.add_argument("--lead-steps", type=int, default=16, help="Number of 3h steps (8=24h, 16=48h)")
    p.add_argument("--domain-size", type=int, default=1069)
    p.add_argument("--tile-size", type=int, default=0)
    p.add_argument("--stride", type=int, default=0)
    p.add_argument("--tile-batch-size", type=int, default=16)
    p.add_argument("--n-members", type=int, default=4, help="Number of independent FGN ensemble members")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tag", type=str, default="v6_fgn")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    c_args = ckpt.get("args", {})
    ema_sd = {k.replace("_orig_mod.", ""): v for k, v in ckpt["ema"].items()}

    tile_size = args.tile_size if args.tile_size > 0 else int(c_args.get("img_size", config.PATCH_SIZE))
    patch_xy = int(c_args.get("patch_xy", 8))
    stride = args.stride if args.stride > 0 else default_tile_stride(tile_size, patch_xy)
    lc_w = ema_sd.get("landcover_embed.soft_emb.0.weight")
    c_landcover = int(lc_w.shape[1]) if lc_w is not None else 0
    c_solar_2d = infer_solar_2d_channels(ema_sd)
    air_attn_heads = infer_air_attn_heads(ema_sd)
    conv_refiner_dim = infer_conv_refiner_dim(ema_sd)
    global_noise_dim = int(c_args.get("global_noise_dim", 32))
    spatial_noise_ch = int(c_args.get("spatial_noise_ch", 0))
    spatial_noise_stride = int(c_args.get("spatial_noise_stride", 8))
    norm_version = str(c_args.get("norm_version", "v4"))
    norm_profile = get_norm_profile(norm_version)

    model = RegionalFlashFGN3D(
        img_size=(tile_size, tile_size),
        patch_size=(1, patch_xy, patch_xy),
        embed_dim=int(c_args.get("embed_dim", 1024)),
        depth=int(c_args.get("depth", 12)),
        num_heads=int(c_args.get("num_heads", 16)),
        global_noise_dim=global_noise_dim,
        spatial_noise_ch=spatial_noise_ch,
        metar_head_type=infer_metar_head_type(ema_sd),
        metar_head_layers=int(c_args.get("metar_head_layers", 2)),
        c_landcover=c_landcover,
        c_solar_2d=c_solar_2d,
        air_attn_heads=air_attn_heads,
        conv_refiner_dim=conv_refiner_dim,
    ).to(device)
    model.load_state_dict(ema_sd, strict=True)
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
        "Loaded FGN EMA %s (epoch=%s, best_val=%.4f, tile=%d, stride=%d, z_g=%d, z_s=%d@s%d, refiner=%d, air_heads=%d, norm=%s)",
        args.ckpt, ckpt.get("epoch"), ckpt.get("best_val", float("nan")),
        tile_size, stride, global_noise_dim, spatial_noise_ch, spatial_noise_stride, conv_refiner_dim, air_attn_heads, norm_profile.version,
    )

    ds = RegionalFlashMultimodalDataset(
        args.data_dir, split="val", patch_size=tile_size, random_crop=False, norm_version=norm_version, history_frames=2
    )
    ts_df = pd.read_parquet(args.data_dir / "timestamps.parquet")
    ts_utc = pd.to_datetime(ts_df["timestamp_utc"], utc=True)
    target_ts = pd.Timestamp(args.event_utc, tz="UTC")
    start_idx = int((ts_utc - target_ts).abs().idxmin())
    assert start_idx >= 1, "Need t0 - 1 available for 2-frame history"

    H = W = min(args.domain_size, ds.ny, ds.nx)
    y0, x0 = (ds.ny - H) // 2, (ds.nx - W) // 2
    log.info("Rollout domain: y=[%d:%d], x=[%d:%d] (%dx%d)", y0, y0 + H, x0, x0 + W, H, W)

    # Load t0-1, t0, ..., t0+lead_steps (index 0 = t0-1, index 1 = t0, index 2 = +3h, ...)
    gt_grids, gt_metars, gt_s_masks, gt_r_masks, gt_m_masks = [], [], [], [], []
    for k in range(-1, args.lead_steps + 1):
        g, m, sm, rm, mm = _read_region_frame(ds, start_idx + k, y0, x0, H, W)
        gt_grids.append(g)
        gt_metars.append(m)
        gt_s_masks.append(sm)
        gt_r_masks.append(rm)
        gt_m_masks.append(mm)

    static_t = torch.from_numpy(ds.static[:, y0 : y0 + H, x0 : x0 + W]).to(device)
    landcover_t = (
        torch.from_numpy(ds.landcover[:, y0 : y0 + H, x0 : x0 + W]).to(device)
        if (ds.landcover is not None and c_landcover > 0) else None
    )
    lat_t = torch.from_numpy(ds.lat[y0 : y0 + H, x0 : x0 + W]).to(device)
    lon_t = torch.from_numpy(ds.lon[y0 : y0 + H, x0 : x0 + W]).to(device)
    sat_fov_mask = np.maximum.reduce(gt_s_masks[1:]).astype(np.float32)

    n_members = max(1, int(args.n_members))
    log.info(
        "Initial condition t0=%d (%s), rolling out %d steps (%dh) x %d FGN member(s) [1 NFE/step]...",
        start_idx, ts_utc.iloc[start_idx], args.lead_steps, 3 * args.lead_steps, n_members,
    )

    t0_wall = time.time()
    all_pred_grids = np.zeros((n_members, args.lead_steps, 69, H, W), dtype=np.float32)
    all_pred_metars = np.zeros((n_members, args.lead_steps, 6, H, W), dtype=np.float32)

    for m_idx in range(n_members):
        prev_g = torch.from_numpy(gt_grids[0]).to(device)
        cur_g = torch.from_numpy(gt_grids[1]).to(device)
        prev_m = torch.from_numpy(gt_metars[0]).to(device)
        cur_m = torch.from_numpy(gt_metars[1]).to(device)
        sm_prev = torch.from_numpy(gt_s_masks[0]).to(device)
        sm_cur = torch.from_numpy(gt_s_masks[1]).to(device)
        rm_prev = torch.from_numpy(gt_r_masks[0]).to(device)
        rm_cur = torch.from_numpy(gt_r_masks[1]).to(device)
        mm_prev = torch.from_numpy(gt_m_masks[0]).to(device)
        mm_cur = torch.from_numpy(gt_m_masks[1]).to(device)
        sm_fov_t = torch.from_numpy(sat_fov_mask).to(device)

        for step in range(args.lead_steps):
            t_cur = start_idx + step
            sm_next = torch.from_numpy(gt_s_masks[step + 2]).to(device)
            rm_next = torch.from_numpy(gt_r_masks[step + 2]).to(device)
            tf = torch.from_numpy(ds.time_feats[t_cur]).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                pred_g, pred_m = sample_tiled_europe_fgn(
                    model,
                    prev_g, cur_g, prev_m, cur_m,
                    sm_prev, sm_cur, sm_next,
                    rm_prev, rm_cur, rm_next,
                    mm_prev, mm_cur,
                    static_t, lat_t, lon_t, tf,
                    ctx_unix_s=float(ds.ctx_unix_s[t_cur]),
                    tgt_unix_s=float(ds.tgt_unix_s[t_cur]),
                    noon_unix_s=float(ds.noon_unix_s[t_cur]),
                    tile_size=tile_size,
                    stride=stride,
                    tile_batch_size=args.tile_batch_size,
                    use_residual=True,
                    global_noise_dim=global_noise_dim,
                    spatial_noise_ch=spatial_noise_ch,
                    spatial_noise_stride=spatial_noise_stride,
                    seed=args.seed + 1000 * m_idx + step,
                    landcover=landcover_t,
                    cerra_delta_scale=cerra_delta_scale,
                    metar_delta_scale=metar_delta_scale,
                )
            pred_g, pred_m = project_ar_feedback(
                pred_g, pred_m, sm_next, rm_next, mm_cur, norm_profile=norm_profile
            )
            all_pred_grids[m_idx, step] = pred_g.float().cpu().numpy()
            all_pred_metars[m_idx, step] = pred_m.float().cpu().numpy()

            # Shift 2-frame history window: (t-3h, t) <- (t, t+3h)
            prev_g, cur_g = cur_g, pred_g
            prev_m, cur_m = cur_m, pred_m
            sm_prev, sm_cur = sm_cur, sm_next
            rm_prev, rm_cur = rm_cur, rm_next
            mm_prev = mm_cur

        log.info("  member %d/%d (%dh) done (%.1fs elapsed)", m_idx + 1, n_members, 3 * args.lead_steps, time.time() - t0_wall)

    rollout_sec = time.time() - t0_wall
    t2m_i = config.DYN_CHANNELS.index("t2m")
    z500_i = config.DYN_CHANNELS.index("z_500")
    msl_i = config.DYN_CHANNELS.index("msl_anom_hpa")
    u10_i = config.DYN_CHANNELS.index("u10")
    v10_i = config.DYN_CHANNELS.index("v10")
    ir11_i = 57 + 8
    rad_i = 68

    t2m_std = float(ds.cerra_std[t2m_i, 0, 0])
    z500_std = float(ds.cerra_std[z500_i, 0, 0])
    msl_std = float(ds.cerra_std[msl_i, 0, 0])
    u10_mean, u10_std = float(ds.cerra_mean[u10_i, 0, 0]), float(ds.cerra_std[u10_i, 0, 0])
    v10_mean, v10_std = float(ds.cerra_mean[v10_i, 0, 0]), float(ds.cerra_std[v10_i, 0, 0])
    ir11_std = float(norm_profile.sat_std[8])
    met_t2m_std = float(norm_profile.metar_std[0])

    # Cévennes mask & zoom box (identical to eval_cevenol.py)
    lat_np = ds.lat[y0 : y0 + H, x0 : x0 + W]
    lon_np = ds.lon[y0 : y0 + H, x0 : x0 + W]
    cev_mask = (lat_np >= 43.2) & (lat_np <= 45.0) & (lon_np >= 2.8) & (lon_np <= 5.0)
    cy, cx = 418, 474
    zy0, zy1 = max(0, (cy - y0) - 128), min(H, (cy - y0) + 128)
    zx0, zx1 = max(0, (cx - x0) - 128), min(W, (cx - x0) + 128)

    pred_m1 = all_pred_grids[0]
    pred_em = all_pred_grids.mean(axis=0)
    met_m1 = all_pred_metars[0]
    met_em = all_pred_metars.mean(axis=0)

    log.info(
        "=== %dh FGN Verification (Domain %dx%d | 1 NFE/step | M=%d | %.1fs total = %.1fs/member) ===",
        3 * args.lead_steps, H, W, n_members, rollout_sec, rollout_sec / n_members,
    )
    records = []
    for step in range(args.lead_steps):
        lead_h = 3 * (step + 1)
        gt_g = gt_grids[step + 2]
        gt_m = gt_metars[step + 2]
        gt_sm = gt_s_masks[step + 2][0] > 0.5
        gt_rm = gt_r_masks[step + 2][0] > 0.5
        gt_mm0 = gt_m_masks[step + 2][0] > 0.5

        # Member 1 metrics (apples-to-apples vs v5.1 single-member Heun-11) & Ensemble Mean
        c57_m1 = float(np.sqrt(np.mean((pred_m1[step, :57] - gt_g[:57]) ** 2)))
        c57_em = float(np.sqrt(np.mean((pred_em[step, :57] - gt_g[:57]) ** 2)))
        ssr = float("nan")
        if n_members >= 2:
            spr = float(np.sqrt(np.mean(np.var(all_pred_grids[:, step, :57], axis=0, ddof=1))))
            ssr = math.sqrt((n_members + 1.0) / n_members) * spr / max(c57_em, 1e-6)

        t2m_m1 = float(np.mean(np.abs(pred_m1[step, t2m_i] - gt_g[t2m_i])) * t2m_std)
        t2m_em = float(np.mean(np.abs(pred_em[step, t2m_i] - gt_g[t2m_i])) * t2m_std)
        z500_m1 = float(np.mean(np.abs(pred_m1[step, z500_i] - gt_g[z500_i])) * z500_std)
        z500_em = float(np.mean(np.abs(pred_em[step, z500_i] - gt_g[z500_i])) * z500_std)
        msl_m1 = float(np.mean(np.abs(pred_m1[step, msl_i] - gt_g[msl_i])) * msl_std)
        msl_em = float(np.mean(np.abs(pred_em[step, msl_i] - gt_g[msl_i])) * msl_std)

        gt_u10 = gt_g[u10_i] * u10_std + u10_mean
        gt_v10 = gt_g[v10_i] * v10_std + v10_mean
        pr_u10_m1 = pred_m1[step, u10_i] * u10_std + u10_mean
        pr_v10_m1 = pred_m1[step, v10_i] * v10_std + v10_mean
        pr_u10_em = pred_em[step, u10_i] * u10_std + u10_mean
        pr_v10_em = pred_em[step, v10_i] * v10_std + v10_mean
        w10_m1 = float(np.sqrt((pr_u10_m1 - gt_u10) ** 2 + (pr_v10_m1 - gt_v10) ** 2).mean())
        w10_em = float(np.sqrt((pr_u10_em - gt_u10) ** 2 + (pr_v10_em - gt_v10) ** 2).mean())

        gt_ir = norm_profile.denormalize_sat(gt_g[ir11_i], band_idx=8)
        pr_ir_m1 = norm_profile.denormalize_sat(pred_m1[step, ir11_i], band_idx=8)
        pr_ir_em = norm_profile.denormalize_sat(pred_em[step, ir11_i], band_idx=8)
        ir11_m1 = float(np.abs(pr_ir_m1[gt_sm] - gt_ir[gt_sm]).mean()) if gt_sm.any() else float("nan")
        ir11_em = float(np.abs(pr_ir_em[gt_sm] - gt_ir[gt_sm]).mean()) if gt_sm.any() else float("nan")
        met_mae_m1 = float(np.mean(np.abs(met_m1[step, 0][gt_mm0] - gt_m[0][gt_mm0])) * met_t2m_std) if gt_mm0.any() else float("nan")
        met_mae_em = float(np.mean(np.abs(met_em[step, 0][gt_mm0] - gt_m[0][gt_mm0])) * met_t2m_std) if gt_mm0.any() else float("nan")

        gt_dbz = norm_profile.denormalize_radar(gt_g[rad_i])
        pr_dbz = norm_profile.denormalize_radar(pred_m1[step, rad_i])
        eu_csi20 = _csi(pr_dbz[gt_rm], gt_dbz[gt_rm], 20.0) if gt_rm.any() else float("nan")
        cev_valid = cev_mask & gt_rm
        cev_csi20 = _csi(pr_dbz[cev_valid], gt_dbz[cev_valid], 20.0) if cev_valid.any() else float("nan")
        cev_csi35 = _csi(pr_dbz[cev_valid], gt_dbz[cev_valid], 35.0) if cev_valid.any() else float("nan")

        t_str = str(ts_df.loc[start_idx + step + 1, "timestamp_utc"])[:16]
        log.info(
            "+%02dh (%s) | C57=%.3f/%.3f(SSR=%.2f) T2m=%.2f/%.2f°C Z500=%.2f/%.2fdam MSL=%.2f/%.2fhPa W10=%.2f/%.2fm/s | "
            "IR11=%.2f/%.2f°C MET=%.2f/%.2f°C | EU20=%.2f Cév: max(gt=%.1f,pr=%.1f) CSI20=%.2f CSI35=%.2f",
            lead_h, t_str, c57_m1, c57_em, ssr, t2m_m1, t2m_em, z500_m1, z500_em, msl_m1, msl_em, w10_m1, w10_em,
            ir11_m1, ir11_em, met_mae_m1, met_mae_em, eu_csi20,
            float(gt_dbz[cev_valid].max()) if cev_valid.any() else 0.0,
            float(pr_dbz[cev_valid].max()) if cev_valid.any() else 0.0,
            cev_csi20, cev_csi35,
        )
        records.append({
            "lead_h": lead_h,
            "timestamp": t_str,
            "cerra57_rmse_norm": c57_m1,
            "cerra57_em_rmse_norm": c57_em,
            "cerra57_ssr": ssr,
            "t2m_mae": t2m_m1,
            "t2m_em_mae": t2m_em,
            "z500_mae": z500_m1,
            "z500_em_mae": z500_em,
            "msl_mae": msl_m1,
            "msl_em_mae": msl_em,
            "wind10_mae": w10_m1,
            "wind10_em_mae": w10_em,
            "ir11_mae": ir11_m1,
            "ir11_em_mae": ir11_em,
            "metar_t2m_mae": met_mae_m1,
            "metar_em_t2m_mae": met_mae_em,
            "eu_csi20": eu_csi20,
            "cev_csi20": cev_csi20,
            "cev_csi35": cev_csi35,
        })

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.out_dir / f"metrics_{args.tag}.json"
    out_json.write_text(json.dumps({
        "ckpt": str(args.ckpt),
        "model_type": "fgn",
        "n_members": n_members,
        "tile_size": tile_size,
        "stride": stride,
        "rollout_sec_total": round(rollout_sec, 2),
        "rollout_sec_per_member": round(rollout_sec / n_members, 2),
        "steps": records,
    }, indent=2))
    log.info("Saved metrics -> %s", out_json)

    # Plot Member 1 full-Europe & Cévennes Zoom (shift gt_grids[1:] so index 0 == t0 matching _plot_grid)
    show_steps = [s for s in [0, 1, 3, 5, 7] if s < args.lead_steps]
    lsm = ds.static[1, y0 : y0 + H, x0 : x0 + W]
    orog = ds.static[0, y0 : y0 + H, x0 : x0 + W]
    full_png = args.out_dir / f"cevenol_full_{H}_t{start_idx}_{args.tag}.png"
    zoom_png = args.out_dir / f"cevenol_full_{H}_zoom_t{start_idx}_{args.tag}.png"
    _plot_grid(
        full_png,
        f"RegionalFlash v6 FGN (1-step, member 1/{n_members}) — Pan-EU {H}x{W} (init {str(ts_utc.iloc[start_idx])[:16]} UTC)",
        gt_grids[1:], pred_m1, gt_s_masks[1:], lsm, orog, ts_df, start_idx, show_steps,
        slice(0, H), slice(0, W), rad_i, ir11_i, norm_profile,
    )
    _plot_grid(
        zoom_png,
        f"RegionalFlash v6 FGN (1-step, member 1/{n_members}) — Cévennes Zoom (init {str(ts_utc.iloc[start_idx])[:16]} UTC)",
        gt_grids[1:], pred_m1, gt_s_masks[1:], lsm, orog, ts_df, start_idx, show_steps,
        slice(zy0, zy1), slice(zx0, zx1), rad_i, ir11_i, norm_profile,
    )
    log.info("Saved figures -> %s, %s", full_png, zoom_png)


if __name__ == "__main__":
    main()
