"""Training loop for RegionalFlash v6 — 1-Step Functional Generative Network (FGN + Fair CRPS).

Supports progressive resolution training (`128x128 -> 256x256 -> 512x512`) with 2-frame history
`[(t - 3h), (t)] -> (t + 3h)`, dual global (32-d AdaLN) + low-res 2D spatial noise injection,
unbiased ensemble Fair CRPS loss, bfloat16 AMP, EMA, cosine LR, and per-epoch 4-member ensemble
validation metrics (C57, T2m, METAR, IR11, Rad mean dBZ, and Spread/Skill calibration).
"""
from __future__ import annotations

import argparse
import copy
import logging
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from . import config
from .dataset import (
    DEFAULT_NORM_VERSION,
    ObsNormProfile,
    RegionalFlashMultimodalDataset,
    get_norm_profile,
    load_cerra_delta_scale,
    seed_worker,
)
from .fgn import fgn_trainer_step, sample_next_step_fgn
from .model import RegionalFlashFGN3D
from .solar import N_SOLAR_2D_CHANNELS
from .train import _disable_thp_linux, build_cerra_channel_weights, download_from_hf, update_ema

log = logging.getLogger("regionalflash.train_fgn")


@torch.no_grad()
def evaluate_fgn(
    model: torch.nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    cerra_ch_weights: torch.Tensor,
    t2m_std: float,
    max_batches: int = 0,
    sample_batches: int = 8,
    n_eval_members: int = 4,
    global_noise_dim: int = 32,
    spatial_noise_ch: int = 4,
    spatial_noise_stride: int = 8,
    cerra_delta_scale: torch.Tensor | None = None,
    metar_delta_scale: torch.Tensor | None = None,
    norm_profile: ObsNormProfile | None = None,
    sat_loss_weight: float = 0.6,
    radar_loss_weight: float = 0.5,
    grad_crps_cerra_weight: float = 0.0,
    grad_crps_sat_weight: float = 0.0,
    grad_crps_radar_weight: float = 0.0,
) -> dict[str, float]:
    model.eval()
    sums: dict[str, float] = {}
    n_b = 0

    prof = norm_profile or get_norm_profile(DEFAULT_NORM_VERSION)
    cerra_t2m_idx = config.DYN_CHANNELS.index("t2m")
    metar_t2m_std = float(prof.metar_std[0])
    ir11_idx = config.N_DYN_CHANNELS + 8
    ir11_std = float(prof.sat_std[8])
    rad_idx = config.N_DYN_CHANNELS + 11

    c57_m1_sq, c57_em_sq, c57_var_sum, c57_cnt = 0.0, 0.0, 0.0, 0
    t2m_m1_sum, t2m_em_sum, t2m_cnt = 0.0, 0.0, 0
    metar_m1_sum, metar_cnt = 0.0, 0
    ir11_m1_sum, ir11_cnt = 0.0, 0
    rad_pr_sum, rad_gt_sum, rad_cnt = 0.0, 0.0, 0

    for bi, batch in enumerate(val_loader):
        if max_batches > 0 and bi >= max_batches:
            break
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            _, metrics = fgn_trainer_step(
                model,
                batch,
                device,
                cerra_ch_weights=cerra_ch_weights,
                use_residual=True,
                n_ensemble=2,
                global_noise_dim=global_noise_dim,
                spatial_noise_ch=spatial_noise_ch,
                spatial_noise_stride=spatial_noise_stride,
                metar_drop_frac=0.0,
                sat_loss_weight=sat_loss_weight,
                radar_loss_weight=radar_loss_weight,
                cerra_delta_scale=cerra_delta_scale,
                metar_delta_scale=metar_delta_scale,
                fv_sat_weight=0.0,
                grad_crps_cerra_weight=grad_crps_cerra_weight,
                grad_crps_sat_weight=grad_crps_sat_weight,
                grad_crps_radar_weight=grad_crps_radar_weight,
            )
        for k, v in metrics.items():
            sums[k] = sums.get(k, 0.0) + v
        n_b += 1

        # 1-step 4-member ensemble physical verification (4 NFEs total -> very fast!)
        if bi < sample_batches:
            gp = batch["grid_prev"].to(device)
            gc = batch["grid_ctx"].to(device)
            mp = batch["metar_prev"].to(device)
            mc = batch["metar_ctx"].to(device)
            smp = batch["sat_mask_prev"].to(device)
            smc = batch["sat_mask_ctx"].to(device)
            smt = batch["sat_mask_tgt"].to(device)
            rmp = batch["radar_mask_prev"].to(device)
            rmc = batch["radar_mask_ctx"].to(device)
            rmt = batch["radar_mask_tgt"].to(device)
            mmp = batch["metar_mask_prev"].to(device)
            mmc = batch["metar_mask_ctx"].to(device)
            st = batch["static"].to(device)
            gcond = batch["global_cond"].to(device)
            lc = batch["landcover"].to(device) if "landcover" in batch else None
            sol = batch["solar_2d"].to(device) if "solar_2d" in batch else None

            ens_g = []
            pm0 = None
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                for mi in range(n_eval_members):
                    pg, pm = sample_next_step_fgn(
                        model, gp, gc, mp, mc, smp, smc, smt, rmp, rmc, rmt, mmp, mmc,
                        st, gcond, use_residual=True,
                        global_noise_dim=global_noise_dim,
                        spatial_noise_ch=spatial_noise_ch,
                        spatial_noise_stride=spatial_noise_stride,
                        seed=1000 * mi + 100 + bi,
                        landcover=lc, solar_2d=sol,
                        cerra_delta_scale=cerra_delta_scale,
                        metar_delta_scale=metar_delta_scale,
                    )
                    ens_g.append(pg.float())
                    if mi == 0:
                        pm0 = pm.float()

            ens_stack = torch.stack(ens_g, dim=0)  # (M, B, 69, H, W)
            pg0 = ens_stack[0]
            pg_mean = ens_stack.mean(dim=0)
            gt_cerra = batch["grid_tgt"][:, : config.N_DYN_CHANNELS].to(device).float()

            c_m1 = pg0[:, : config.N_DYN_CHANNELS]
            c_em = pg_mean[:, : config.N_DYN_CHANNELS]
            c_var = ens_stack[:, :, : config.N_DYN_CHANNELS].var(dim=0, unbiased=True)
            c57_m1_sq += float((c_m1 - gt_cerra).pow(2).sum().item())
            c57_em_sq += float((c_em - gt_cerra).pow(2).sum().item())
            c57_var_sum += float(c_var.sum().item())
            c57_cnt += gt_cerra.numel()

            gt_t2m = gt_cerra[:, cerra_t2m_idx]
            t2m_m1_sum += float((c_m1[:, cerra_t2m_idx] - gt_t2m).abs().sum().item()) * t2m_std
            t2m_em_sum += float((c_em[:, cerra_t2m_idx] - gt_t2m).abs().sum().item()) * t2m_std
            t2m_cnt += gt_t2m.numel()

            mm = batch["metar_mask_tgt"][:, 0].to(device).bool()
            if mm.any() and pm0 is not None:
                gt_m = batch["metar_tgt"][:, 0].to(device).float()[mm]
                metar_m1_sum += float((pm0[:, 0][mm] - gt_m).abs().sum().item()) * metar_t2m_std
                metar_cnt += int(mm.sum().item())

            sm = smt[:, 0] > 0.5
            if sm.any():
                gt_ir = batch["grid_tgt"][:, ir11_idx].to(device).float()[sm]
                ir11_m1_sum += float((pg0[:, ir11_idx][sm] - gt_ir).abs().sum().item()) * ir11_std
                ir11_cnt += int(sm.sum().item())

            rm = rmt[:, 0] > 0.5
            if rm.any():
                gt_r = prof.denormalize_radar(batch["grid_tgt"][:, rad_idx].to(device).float()[rm].cpu().numpy())
                pr_r = prof.denormalize_radar(pg0[:, rad_idx][rm].cpu().numpy())
                rad_gt_sum += float(gt_r.sum())
                rad_pr_sum += float(pr_r.sum())
                rad_cnt += int(rm.sum().item())

    out = {k: v / max(n_b, 1) for k, v in sums.items()}
    if c57_cnt > 0:
        m1_rmse = math.sqrt(c57_m1_sq / c57_cnt)
        em_rmse = math.sqrt(c57_em_sq / c57_cnt)
        spread = math.sqrt(c57_var_sum / c57_cnt)
        # Finite-ensemble spread-skill ratio: sqrt((M+1)/M) * spread / em_rmse (ideal = 1.0)
        ssr = math.sqrt((n_eval_members + 1.0) / n_eval_members) * spread / max(em_rmse, 1e-6)
        out["val_c57_m1_rmse"] = m1_rmse
        out["val_c57_em_rmse"] = em_rmse
        out["val_c57_ssr"] = ssr
    if t2m_cnt > 0:
        out["val_t2m_m1_mae_c"] = t2m_m1_sum / t2m_cnt
        out["val_t2m_em_mae_c"] = t2m_em_sum / t2m_cnt
    if metar_cnt > 0:
        out["val_metar_m1_mae_c"] = metar_m1_sum / metar_cnt
    if ir11_cnt > 0:
        out["val_ir11_m1_mae_c"] = ir11_m1_sum / ir11_cnt
    if rad_cnt > 0:
        out["val_rad_pr_mean_dbz"] = rad_pr_sum / rad_cnt
        out["val_rad_gt_mean_dbz"] = rad_gt_sum / rad_cnt
    model.train()
    return out


def main() -> None:
    _disable_thp_linux()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(description="Train RegionalFlash v6 1-step FGN (Fair CRPS + 2-frame history)")
    p.add_argument("--data-dir", type=Path, default=config.PROCESSED_DIR)
    p.add_argument("--out-dir", type=Path, default=Path("runs/v6_fgn"))
    p.add_argument("--hf-download", action="store_true")
    p.add_argument("--hf-periods", nargs="+", default=None)
    p.add_argument("--repo-id", type=str, default=config.HF_REPO_ID)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--batch-size", type=int, default=32, help="Number of unique samples B per microbatch (GPU sees B * n_ensemble)")
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--train-samples-per-epoch", type=int, default=32768)
    p.add_argument("--val-samples", type=int, default=1024)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--min-lr", type=float, default=1e-5)
    p.add_argument("--warmup-steps", type=int, default=1600)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--img-size", type=int, default=config.PATCH_SIZE)
    p.add_argument("--embed-dim", type=int, default=1024)
    p.add_argument("--depth", type=int, default=12)
    p.add_argument("--num-heads", type=int, default=16)
    p.add_argument("--air-attn-heads", type=int, default=8)
    p.add_argument("--patch-xy", type=int, default=8)
    p.add_argument("--global-noise-dim", type=int, default=32)
    p.add_argument("--spatial-noise-ch", type=int, default=0)
    p.add_argument("--spatial-noise-stride", type=int, default=8)
    p.add_argument("--conv-refiner-dim", type=int, default=128, help="Hidden width of 3x3 pixel Conv refiner after unpatchify (0=off)")
    p.add_argument("--n-ensemble", type=int, default=2, help="Ensemble draws M per sample for unbiased Fair CRPS")
    p.add_argument("--metar-head-type", choices=["convgru", "conv"], default="convgru")
    p.add_argument("--metar-head-layers", type=int, default=2)
    p.add_argument("--metar-trunk-grad-scale", type=float, default=0.0)
    p.add_argument("--metar-drop-frac", type=float, default=0.15)
    p.add_argument("--no-solar-2d", action="store_true")
    p.add_argument("--norm-version", choices=["v3", "v4"], default=DEFAULT_NORM_VERSION)
    p.add_argument("--sat-loss-weight", type=float, default=0.6)
    p.add_argument("--radar-loss-weight", type=float, default=0.5)
    p.add_argument("--t2m-loss-weight", type=float, default=1.0)
    p.add_argument("--grad-crps-cerra-weight", type=float, default=0.25, help="Spatial-gradient Fair CRPS weight on CERRA")
    p.add_argument("--grad-crps-sat-weight", type=float, default=0.40, help="Spatial-gradient Fair CRPS weight on SatWeave")
    p.add_argument("--grad-crps-radar-weight", type=float, default=0.30, help="Spatial-gradient Fair CRPS weight on OPERA Radar")
    p.add_argument("--fv-sat-weight", type=float, default=0.0, help="Optional Sat-only ortho-FFT sharpness weight (0.0 = pure Fair CRPS)")
    p.add_argument("--num-workers", type=int, default=12)
    p.add_argument("--prefetch-factor", type=int, default=1)
    p.add_argument("--mp-context", type=str, default="spawn")
    p.add_argument("--shard-reuse", type=int, default=8)
    p.add_argument("--seed", type=int, default=6642)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--init-from", type=Path, default=None)
    args = p.parse_args()

    if args.hf_download:
        download_from_hf(args.data_dir, args.hf_periods, repo_id=args.repo_id)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    norm_profile = get_norm_profile(args.norm_version)
    train_ds = RegionalFlashMultimodalDataset(
        args.data_dir,
        split="train",
        patch_size=args.img_size,
        random_crop=True,
        samples_per_epoch=args.train_samples_per_epoch,
        shard_reuse=args.shard_reuse,
        norm_version=args.norm_version,
        history_frames=2,
    )
    val_ds = RegionalFlashMultimodalDataset(
        args.data_dir,
        split="val",
        patch_size=args.img_size,
        random_crop=True,
        samples_per_epoch=args.val_samples,
        seed=123,
        norm_version=args.norm_version,
        history_frames=2,
    )
    log.info(
        "Loaded 2-frame-history RegionalFlash dataset (norm=%s, tendency_norm=%s): %d train anchors, %d val anchors",
        norm_profile.version, norm_profile.tendency_norm, len(train_ds.anchors), len(val_ds.anchors),
    )

    mp_ctx = args.mp_context if (args.mp_context and args.num_workers > 0) else None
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
        multiprocessing_context=mp_ctx,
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
        multiprocessing_context=(args.mp_context if (args.mp_context and val_workers > 0) else None),
    )

    c_landcover = int(train_ds.landcover.shape[0]) if train_ds.landcover is not None else 0
    c_solar_2d = 0 if args.no_solar_2d else N_SOLAR_2D_CHANNELS
    model = RegionalFlashFGN3D(
        img_size=(args.img_size, args.img_size),
        patch_size=(1, args.patch_xy, args.patch_xy),
        embed_dim=args.embed_dim,
        depth=args.depth,
        num_heads=args.num_heads,
        global_noise_dim=args.global_noise_dim,
        spatial_noise_ch=args.spatial_noise_ch,
        metar_head_type=args.metar_head_type,
        metar_head_layers=args.metar_head_layers,
        metar_trunk_grad_scale=args.metar_trunk_grad_scale,
        c_landcover=c_landcover,
        c_solar_2d=c_solar_2d,
        air_attn_heads=args.air_attn_heads,
        conv_refiner_dim=args.conv_refiner_dim,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    log.info(
        "RegionalFlashFGN3D: %.2fM params (img=%d, dim=%d, depth=%d, heads=%d, air_heads=%d, z_global=%d, z_spatial=%d@s%d, refiner=%d, M=%d, landcover=%d, solar_2d=%d, metar=%s/%dL, s=%.2f)",
        n_params, args.img_size, args.embed_dim, args.depth, args.num_heads, args.air_attn_heads,
        args.global_noise_dim, args.spatial_noise_ch, args.spatial_noise_stride, args.conv_refiner_dim, args.n_ensemble,
        c_landcover, c_solar_2d, args.metar_head_type, args.metar_head_layers, model.metar_trunk_grad_scale,
    )

    ema_model = copy.deepcopy(model).eval()
    for p_ema in ema_model.parameters():
        p_ema.requires_grad_(False)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95))

    start_epoch = 0
    global_step = 0
    best_val = float("inf")
    if args.init_from and args.init_from.exists():
        ckpt = torch.load(args.init_from, map_location=device, weights_only=False)
        miss_m, unexp_m = model.load_state_dict(ckpt["ema"], strict=False)
        ema_model.load_state_dict(model.state_dict())
        log.info("Warm-started FGN model+EMA from %s (missing=%s, unexpected=%s)", args.init_from, miss_m, unexp_m)
    elif args.resume and args.resume.exists():
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        ema_model.load_state_dict(ckpt["ema"])
        opt.load_state_dict(ckpt["opt"])
        start_epoch = int(ckpt["epoch"]) + 1
        global_step = int(ckpt["global_step"])
        best_val = float(ckpt.get("best_val", float("inf")))
        log.info("Resumed FGN from %s (epoch=%d, step=%d)", args.resume, start_epoch, global_step)

    train_seed = int(args.seed) + int(args.img_size) * 1000 + int(start_epoch) * 100
    train_ds.seed = train_seed
    train_ds.rng = np.random.default_rng(train_seed)
    log.info("Training dataset RNG seed=%d (val seed=123)", train_seed)

    train_model = torch.compile(model) if args.compile else model
    cerra_ch_weights = build_cerra_channel_weights(
        args.data_dir, device, tendency_norm=norm_profile.tendency_norm, t2m_weight=args.t2m_loss_weight,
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
        "Fair CRPS weights: cerra=1.00 (t2m_w=%.2f, g=%.2f), sat=%.2f (g=%.2f, fv=%.2f), radar=%.2f (g=%.2f), metar=1.00",
        args.t2m_loss_weight, args.grad_crps_cerra_weight, args.sat_loss_weight, args.grad_crps_sat_weight,
        args.fv_sat_weight, args.radar_loss_weight, args.grad_crps_radar_weight,
    )
    t2m_std = float(train_ds.cerra_std[config.DYN_CHANNELS.index("t2m"), 0, 0])

    grad_accum = max(1, int(args.grad_accum))
    n_batches = len(train_loader)
    opt_steps_per_epoch = math.ceil(n_batches / grad_accum)
    total_steps = args.epochs * opt_steps_per_epoch
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(start_epoch, args.epochs):
        train_model.train()
        t0_ep = time.time()
        running: dict[str, float] = {}
        opt.zero_grad(set_to_none=True)

        for step_i, batch in enumerate(train_loader, 1):
            if global_step < args.warmup_steps:
                lr = args.lr * (global_step + 1) / max(args.warmup_steps, 1)
            else:
                prog = (global_step - args.warmup_steps) / max(total_steps - args.warmup_steps, 1)
                lr = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * min(prog, 1.0)))

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                loss, metrics = fgn_trainer_step(
                    train_model,
                    batch,
                    device,
                    cerra_ch_weights=cerra_ch_weights,
                    use_residual=True,
                    n_ensemble=args.n_ensemble,
                    global_noise_dim=args.global_noise_dim,
                    spatial_noise_ch=args.spatial_noise_ch,
                    spatial_noise_stride=args.spatial_noise_stride,
                    metar_drop_frac=args.metar_drop_frac,
                    sat_loss_weight=args.sat_loss_weight,
                    radar_loss_weight=args.radar_loss_weight,
                    cerra_delta_scale=cerra_delta_scale,
                    metar_delta_scale=metar_delta_scale,
                    fv_sat_weight=args.fv_sat_weight,
                    grad_crps_cerra_weight=args.grad_crps_cerra_weight,
                    grad_crps_sat_weight=args.grad_crps_sat_weight,
                    grad_crps_radar_weight=args.grad_crps_radar_weight,
                )

            window_size = grad_accum if (step_i <= (n_batches // grad_accum) * grad_accum) else (n_batches % grad_accum)
            (loss / window_size).backward()

            if step_i % grad_accum == 0 or step_i == n_batches:
                for pg in opt.param_groups:
                    pg["lr"] = lr
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                update_ema(ema_model, model, args.ema_decay)
                global_step += 1

            for k, v in metrics.items():
                running[k] = running.get(k, 0.0) + v

            if step_i in (1, 10) or step_i % 100 == 0 or step_i == n_batches:
                avg = {k: v / step_i for k, v in running.items()}
                log.info(
                    "Ep %02d [%d/%d] lr=%.2e | CRPS=%.4f (cerra=%.4f sat=%.4f rad=%.4f metar=%.4f) | spr=(c=%.3f s=%.3f r=%.3f)",
                    epoch + 1, step_i, n_batches, lr,
                    avg["loss"], avg["crps_cerra"], avg["crps_sat"], avg["crps_radar"], avg["crps_metar"],
                    avg["spr_cerra"], avg["spr_sat"], avg["spr_radar"],
                )

        val_metrics = evaluate_fgn(
            ema_model,
            val_loader,
            device,
            cerra_ch_weights,
            t2m_std,
            global_noise_dim=args.global_noise_dim,
            spatial_noise_ch=args.spatial_noise_ch,
            spatial_noise_stride=args.spatial_noise_stride,
            cerra_delta_scale=cerra_delta_scale,
            metar_delta_scale=metar_delta_scale,
            norm_profile=norm_profile,
            sat_loss_weight=args.sat_loss_weight,
            radar_loss_weight=args.radar_loss_weight,
            grad_crps_cerra_weight=args.grad_crps_cerra_weight,
            grad_crps_sat_weight=args.grad_crps_sat_weight,
            grad_crps_radar_weight=args.grad_crps_radar_weight,
        )
        log.info(
            "Ep %02d DONE (%.1fs) | VAL CRPS=%.4f (cerra=%.4f sat=%.4f rad=%.4f metar=%.4f | gc=%.3f gs=%.3f gr=%.3f) | "
            "ENS4: C57=%.3f/%.3f(SSR=%.2f) T2m=%.2f/%.2f°C METAR=%.2f°C IR11=%.2f°C Rad=%.2f/%.2fdBZ",
            epoch + 1,
            time.time() - t0_ep,
            val_metrics["loss"],
            val_metrics["crps_cerra"],
            val_metrics["crps_sat"],
            val_metrics["crps_radar"],
            val_metrics["crps_metar"],
            val_metrics.get("gcrps_cerra", 0.0),
            val_metrics.get("gcrps_sat", 0.0),
            val_metrics.get("gcrps_radar", 0.0),
            val_metrics.get("val_c57_m1_rmse", float("nan")),
            val_metrics.get("val_c57_em_rmse", float("nan")),
            val_metrics.get("val_c57_ssr", float("nan")),
            val_metrics.get("val_t2m_m1_mae_c", float("nan")),
            val_metrics.get("val_t2m_em_mae_c", float("nan")),
            val_metrics.get("val_metar_m1_mae_c", float("nan")),
            val_metrics.get("val_ir11_m1_mae_c", float("nan")),
            val_metrics.get("val_rad_pr_mean_dbz", float("nan")),
            val_metrics.get("val_rad_gt_mean_dbz", float("nan")),
        )

        ckpt = {
            "epoch": epoch,
            "global_step": global_step,
            "model_type": "fgn",
            "model": model.state_dict(),
            "ema": ema_model.state_dict(),
            "opt": opt.state_dict(),
            "best_val": min(best_val, val_metrics["loss"]),
            "args": vars(args),
            "val_metrics": val_metrics,
        }
        torch.save(ckpt, args.out_dir / "last.pt")
        if val_metrics["loss"] < best_val:
            best_val = val_metrics["loss"]
            torch.save(ckpt, args.out_dir / "best.pt")
            log.info("New best FGN checkpoint -> %s (val_crps=%.4f)", args.out_dir / "best.pt", best_val)


if __name__ == "__main__":
    main()
