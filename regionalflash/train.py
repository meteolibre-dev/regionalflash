"""Training script for RegionalFlash JiT-3D DiT (x-prediction Rectified Flow).

Features:
  - Optional `--hf-download` to pull selected periods (e.g. `2018_H1` + `2022_H1`) plus
    radar, METAR, static, and metadata from `meteolibre-dev/regionalflash`
  - FastNet-style inverse 3h-tendency variance channel weights (`norm_stats.json`)
  - bfloat16 AMP, AdamW, cosine LR schedule with linear warmup, gradient clipping, EMA weights
  - Validation loop tracking flow loss AND actual 10-step ODE sampled physical metrics
    (CERRA T2m MAE in degC & METAR airport T2m MAE in degC!)
"""
import argparse
import copy
import ctypes
import json
import logging
import math
from pathlib import Path
import sys
import time

from huggingface_hub import snapshot_download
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
from .flow import sample_next_step, trainer_step
from .model import RegionalFlashJiT3D
from .solar import N_SOLAR_2D_CHANNELS

log = logging.getLogger("regionalflash.train")


def download_from_hf(
    data_dir: Path,
    periods: list[str],
    repo_id: str = config.HF_REPO_ID,
    include_sat: bool = True,
) -> None:
    patterns = [
        "static_5km.zarr/**",
        "landcover_5km.zarr/**",
        "radar_5km_plus2h.zarr/**",
        "metar_stations.parquet",
        "metar_obs_plus2h.parquet",
        "timestamps.parquet",
        "norm_stats.json",
    ]
    for per in periods:
        patterns.append(f"cerra_5km_{per}.zarr/**")
        if include_sat and int(per[:4]) >= 2016:
            patterns.append(f"sat_5km_{per}_plus2h.zarr/**")
    log.info("Downloading periods %s from hf://datasets/%s -> %s ...", periods, repo_id, data_dir)
    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        local_dir=str(data_dir),
        allow_patterns=patterns,
    )


def build_cerra_channel_weights(
    data_dir: Path,
    device: torch.device,
    tendency_norm: bool = False,
    t2m_weight: float = 1.0,
) -> torch.Tensor:
    """Per-channel CERRA loss weights (mean = 1).

    When `tendency_norm=True` (v4/v5), every CERRA residual target `x0` is already divided by
    `delta_std_3h / std` to exact unit variance, so uniform `1.0` weights balance all 57 channels
    without clamping distortion. Optional `t2m_weight > 1.0` (e.g. 3.0) upweights surface `t2m`
    (from 1.75% to ~5.1% of CERRA loss) and re-normalizes to mean 1.0.
    """
    if tendency_norm:
        w_t = torch.ones(config.N_DYN_CHANNELS, dtype=torch.float32, device=device)
    else:
        stats = json.loads((data_dir / "norm_stats.json").read_text())
        std = np.asarray(stats["std"], dtype=np.float64)
        dstd = np.asarray(stats["delta_std_3h"], dtype=np.float64)
        # Tendency std in normalized space
        norm_dvar = np.maximum((dstd / np.maximum(std, 1e-6)) ** 2, 1e-3)
        w = 1.0 / norm_dvar
        w = np.clip(w / np.mean(w), 0.2, 5.0)
        w = w / np.mean(w)
        w_t = torch.tensor(w, dtype=torch.float32, device=device)
    if float(t2m_weight) != 1.0:
        w_t[config.DYN_CHANNELS.index("t2m")] *= float(t2m_weight)
        w_t = w_t / w_t.mean()
    return w_t


@torch.no_grad()
def update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.lerp_(p.detach(), 1.0 - decay)


def compute_fv_lambda(
    step: int,
    total_steps: int,
    lam_start: float,
    lam_end: float,
    midpoint: float = 0.50,
    steepness: float = 8.0,
) -> float:
    """Smooth sigmoid decay from `lam_start` (early frequency focus) to `lam_end` (late pixel refinement)."""
    if lam_start <= 0.0 and lam_end <= 0.0:
        return 0.0
    if abs(lam_start - lam_end) < 1e-9 or total_steps <= 1:
        return float(lam_start)
    prog = min(max(float(step) / float(max(total_steps - 1, 1)), 0.0), 1.0)
    s0 = 1.0 / (1.0 + math.exp(-steepness * midpoint))
    s1 = 1.0 / (1.0 + math.exp(steepness * (1.0 - midpoint)))
    s = 1.0 / (1.0 + math.exp(steepness * (prog - midpoint)))
    frac = (s - s1) / max(s0 - s1, 1e-8)
    return float(lam_end + (lam_start - lam_end) * min(max(frac, 0.0), 1.0))


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    cerra_ch_weights: torch.Tensor,
    t2m_std: float,
    max_batches: int = 32,
    sample_batches: int = 4,
    sample_steps: int = 12,
    use_residual: bool = True,
    cerra_delta_scale: torch.Tensor | None = None,
    metar_delta_scale: torch.Tensor | None = None,
    norm_profile: ObsNormProfile | None = None,
    sat_loss_weight: float | None = None,
    compute_freq_metrics: bool = False,
    fv_alpha: float = 10.0,
    fv_scale: float = 0.4,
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

    cerra_t2m_err_sum, cerra_t2m_cnt = 0.0, 0
    metar_t2m_err_sum, metar_t2m_cnt = 0.0, 0
    ir11_err_sum, ir11_cnt = 0.0, 0
    cerra57_sq_sum, cerra57_cnt = 0.0, 0
    rad_pr_dbz_sum, rad_gt_dbz_sum, rad_cnt = 0.0, 0.0, 0

    for bi, batch in enumerate(val_loader):
        if max_batches > 0 and bi >= max_batches:
            break
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            _, metrics = trainer_step(
                model,
                batch,
                device,
                cerra_ch_weights=cerra_ch_weights,
                use_residual=use_residual,
                metar_drop_frac=0.0,
                sat_loss_weight=sat_loss_weight,
                cerra_delta_scale=cerra_delta_scale,
                metar_delta_scale=metar_delta_scale,
                fv_lambda=0.0,
                fv_alpha=fv_alpha,
                fv_scale=fv_scale,
                compute_freq_metrics=compute_freq_metrics,
                time_sampler="uniform",
            )
        for k, v in metrics.items():
            sums[k] = sums.get(k, 0.0) + v
        n_b += 1

        # Run actual ODE sampling on first `sample_batches` to measure physical T2m & IR11 MAE (degC)
        if bi < sample_batches:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                pg, pm = sample_next_step(
                    model,
                    grid_ctx=batch["grid_ctx"].to(device),
                    metar_ctx=batch["metar_ctx"].to(device),
                    sat_mask_ctx=batch["sat_mask_ctx"].to(device),
                    sat_mask_tgt=batch["sat_mask_tgt"].to(device),
                    radar_mask_ctx=batch["radar_mask_ctx"].to(device),
                    radar_mask_tgt=batch["radar_mask_tgt"].to(device),
                    metar_mask_ctx=batch["metar_mask_ctx"].to(device),
                    static=batch["static"].to(device),
                    global_cond_base=batch["global_cond"].to(device),
                    n_steps=sample_steps,
                    use_residual=use_residual,
                    seed=100 + bi,
                    landcover=(batch["landcover"].to(device) if "landcover" in batch else None),
                    solar_2d=(batch["solar_2d"].to(device) if "solar_2d" in batch else None),
                    cerra_delta_scale=cerra_delta_scale,
                    metar_delta_scale=metar_delta_scale,
                )
            gt_cerra = batch["grid_tgt"][:, : config.N_DYN_CHANNELS].to(device)
            pr_cerra = pg[:, : config.N_DYN_CHANNELS]
            cerra57_sq_sum += float((pr_cerra - gt_cerra).float().pow(2).sum().item())
            cerra57_cnt += gt_cerra.numel()

            gt_t2m = gt_cerra[:, cerra_t2m_idx]
            pr_t2m = pr_cerra[:, cerra_t2m_idx]
            cerra_t2m_err_sum += float((pr_t2m - gt_t2m).abs().sum().item()) * t2m_std
            cerra_t2m_cnt += gt_t2m.numel()

            mm = batch["metar_mask_tgt"][:, 0].to(device).bool()
            if mm.any():
                gt_m = batch["metar_tgt"][:, 0].to(device)[mm]
                pr_m = pm[:, 0][mm]
                metar_t2m_err_sum += float((pr_m - gt_m).abs().sum().item()) * metar_t2m_std
                metar_t2m_cnt += int(mm.sum().item())

            sm = batch["sat_mask_tgt"][:, 0].to(device) > 0.5
            if sm.any():
                gt_ir = batch["grid_tgt"][:, ir11_idx].to(device)[sm]
                pr_ir = pg[:, ir11_idx][sm]
                ir11_err_sum += float((pr_ir - gt_ir).abs().sum().item()) * ir11_std
                ir11_cnt += int(sm.sum().item())

            rm = batch["radar_mask_tgt"][:, 0].to(device) > 0.5
            if rm.any():
                gt_r = prof.denormalize_radar(batch["grid_tgt"][:, rad_idx].to(device)[rm].float().cpu().numpy())
                pr_r = prof.denormalize_radar(pg[:, rad_idx][rm].float().cpu().numpy())
                rad_gt_dbz_sum += float(gt_r.sum())
                rad_pr_dbz_sum += float(pr_r.sum())
                rad_cnt += int(rm.sum().item())

    out = {k: v / max(n_b, 1) for k, v in sums.items()}
    if cerra57_cnt > 0:
        out["val_cerra57_ode_rmse"] = math.sqrt(cerra57_sq_sum / cerra57_cnt)
    if cerra_t2m_cnt > 0:
        out["val_cerra_t2m_mae_c"] = cerra_t2m_err_sum / cerra_t2m_cnt
    if metar_t2m_cnt > 0:
        out["val_metar_t2m_mae_c"] = metar_t2m_err_sum / metar_t2m_cnt
    if ir11_cnt > 0:
        out["val_ir11_mae_c"] = ir11_err_sum / ir11_cnt
    if rad_cnt > 0:
        out["val_rad_pr_mean_dbz"] = rad_pr_dbz_sum / rad_cnt
        out["val_rad_gt_mean_dbz"] = rad_gt_dbz_sum / rad_cnt
    model.train()
    return out


def _disable_thp_linux() -> None:
    """Disable Transparent Huge Pages for this process tree (inherited by DataLoader workers).

    Prevents severe multi-minute Linux kernel synchronous compaction stalls (`compact_stall`)
    on hosts configured with `transparent_hugepage/defrag = [madvise]` when large OS page cache
    coexists with big DataLoader tensor allocations.
    """
    if sys.platform != "linux":
        return
    try:
        libc = ctypes.CDLL(None)
        libc.prctl(41, 1, 0, 0, 0)  # PR_SET_THP_DISABLE = 41
    except Exception:
        pass


def main() -> None:
    _disable_thp_linux()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(description="Train RegionalFlash JiT-3D Rectified Flow model")
    p.add_argument("--data-dir", type=Path, default=config.PROCESSED_DIR)
    p.add_argument("--out-dir", type=Path, default=config.ROOT_DIR / "runs" / "jit3d_v1")
    p.add_argument("--hf-download", action="store_true", help="Download periods from Hugging Face before training")
    p.add_argument("--hf-periods", nargs="+", default=["2018_H1", "2022_H1"], help="Periods to fetch if --hf-download")
    p.add_argument("--repo-id", default=config.HF_REPO_ID)

    # Model size
    p.add_argument("--img-size", type=int, default=config.PATCH_SIZE, help="Spatial crop size (e.g. 128 or 256)")
    p.add_argument("--embed-dim", type=int, default=768)
    p.add_argument("--depth", type=int, default=12)
    p.add_argument("--num-heads", type=int, default=12)
    p.add_argument("--patch-xy", type=int, default=8)
    p.add_argument("--kv-ctx-noise", type=float, default=0.0)
    p.add_argument("--metar-head-type", choices=["convgru", "conv"], default="convgru")
    p.add_argument("--metar-head-layers", type=int, default=2)
    p.add_argument(
        "--metar-trunk-grad-scale",
        type=float,
        default=0.0,
        help="Scale of METAR loss gradient flowing into DiT trunk (0.0=detached, 0.15=soft joint fine-tune, 1.0=full)",
    )
    p.add_argument("--no-solar-2d", action="store_true", help="Disable 2D per-pixel TOA solar insolation embedding")
    p.add_argument(
        "--air-attn-heads",
        type=int,
        default=1,
        help="Vertical attention pooling heads over L=10 pressure levels (1=legacy softmax, 8=multi-head + 0.25/L floor)",
    )
    p.add_argument(
        "--norm-version",
        choices=["v4", "v3"],
        default=DEFAULT_NORM_VERSION,
        help="Normalization profile: 'v4' (delta_std_3h tendency norm + empirical Sat/Radar/METAR) or legacy 'v3'",
    )

    # Training recipe
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--grad-accum", type=int, default=1, help="Gradient accumulation micro-steps per optimizer step")
    p.add_argument("--train-samples-per-epoch", type=int, default=16384)
    p.add_argument("--val-samples", type=int, default=1024)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--min-lr", type=float, default=1e-5)
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--metar-drop-frac", type=float, default=0.15)
    p.add_argument(
        "--sat-loss-weight",
        type=float,
        default=-1.0,
        help="SatWeave loss weight (<0 = auto: 1.2 for v4 tendency norm, 0.35 for legacy v3)",
    )
    p.add_argument(
        "--t2m-loss-weight",
        type=float,
        default=1.0,
        help="Relative multiplier on CERRA t2m channel weight (e.g. 3.0 -> ~5.1%% of CERRA loss, mean re-normalized to 1.0)",
    )
    # v5 Focal Log-Frequency Loss (arXiv:2609.02748) & Resolution-Shifted Logit-Normal Time Sampling
    p.add_argument("--fv-lambda-start", type=float, default=0.0, help="Initial fv-loss frequency weight lambda (e.g. 0.85 for Stage 1)")
    p.add_argument("--fv-lambda-end", type=float, default=0.0, help="Final fv-loss frequency weight lambda (e.g. 0.15 for Stage 1)")
    p.add_argument("--fv-cerra-scale", type=float, default=0.0, help="Multiplier on fv_lambda for CERRA (0.0 = pure v-loss on CERRA)")
    p.add_argument("--fv-radar-scale", type=float, default=0.0, help="Multiplier on fv_lambda for OPERA Radar (0.0 = pure v-loss on Radar, preserves convective mean)")
    p.add_argument("--fv-midpoint", type=float, default=0.50, help="Sigmoid transition midpoint in [0, 1] for fv-loss schedule")
    p.add_argument("--fv-steepness", type=float, default=8.0, help="Sigmoid transition steepness for fv-loss schedule")
    p.add_argument("--fv-alpha", type=float, default=10.0, help="Log compression factor in log1p(alpha * e) for f-loss")
    p.add_argument("--fv-scale", type=float, default=0.4, help="Gradient-matched scaling factor for f-loss vs pixel v-loss")
    p.add_argument(
        "--time-sampler",
        choices=["uniform", "logit_normal"],
        default="uniform",
        help="Flow time sampler: 'uniform' (v3/v4/v5.1) or resolution-shifted 'logit_normal'",
    )
    p.add_argument("--logit-mean", type=float, default=0.0, help="Logit-normal mean (t=0 data, t=1 noise; higher shifts toward generative t)")
    p.add_argument("--logit-std", type=float, default=1.0, help="Logit-normal std")
    p.add_argument("--uniform-t-mix", type=float, default=0.10, help="Fraction of stratified uniform t mixed into logit-normal sampling")
    p.add_argument("--pure-noise-t-prob", type=float, default=0.0, help="Fraction of batch forced to exact t=1.0 (pure forecasting from frame0, zero x_t leakage)")
    p.add_argument("--noise-rho", type=float, default=0.0)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--prefetch-factor", type=int, default=1)
    p.add_argument("--mp-context", type=str, default="", help="DataLoader multiprocessing_context (e.g. 'spawn')")
    p.add_argument("--shard-reuse", type=int, default=1, help="Reuse a 16-step Zarr temporal shard N times per worker for faster 256x256 I/O")
    p.add_argument("--seed", type=int, default=42, help="Base RNG seed for training crops (auto-offset by img_size and start_epoch)")
    p.add_argument("--compile", action="store_true", help="Use torch.compile on model")
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--init-from", type=Path, default=None, help="Warm-start model+EMA weights (strict=False) with fresh optimizer")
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
    )
    val_ds = RegionalFlashMultimodalDataset(
        args.data_dir,
        split="val",
        patch_size=args.img_size,
        random_crop=True,
        samples_per_epoch=args.val_samples,
        seed=123,
        norm_version=args.norm_version,
    )
    log.info(
        "Loaded RegionalFlash dataset (norm=%s, tendency_norm=%s): %d train anchors, %d val anchors",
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
    model = RegionalFlashJiT3D(
        img_size=(args.img_size, args.img_size),
        patch_size=(1, args.patch_xy, args.patch_xy),
        embed_dim=args.embed_dim,
        depth=args.depth,
        num_heads=args.num_heads,
        kv_ctx_noise=args.kv_ctx_noise,
        metar_head_type=args.metar_head_type,
        metar_head_layers=args.metar_head_layers,
        metar_trunk_grad_scale=args.metar_trunk_grad_scale,
        c_landcover=c_landcover,
        c_solar_2d=c_solar_2d,
        air_attn_heads=args.air_attn_heads,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    log.info(
        "RegionalFlashJiT3D: %.2fM params (img=%d, dim=%d, depth=%d, heads=%d, air_heads=%d, patch=(1,%d,%d), landcover=%d, solar_2d=%d, metar_head=%s/%dL, metar_trunk_grad_scale=%.3f)",
        n_params, args.img_size, args.embed_dim, args.depth, args.num_heads, args.air_attn_heads, args.patch_xy, args.patch_xy, c_landcover, c_solar_2d,
        args.metar_head_type, args.metar_head_layers, model.metar_trunk_grad_scale,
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
        log.info("Warm-started model+EMA from %s (missing=%s, unexpected=%s)", args.init_from, miss_m, unexp_m)
    elif args.resume and args.resume.exists():
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        ema_model.load_state_dict(ckpt["ema"])
        opt.load_state_dict(ckpt["opt"])
        start_epoch = int(ckpt["epoch"]) + 1
        global_step = int(ckpt["global_step"])
        best_val = float(ckpt.get("best_val", float("inf")))
        log.info("Resumed from %s (epoch=%d, step=%d)", args.resume, start_epoch, global_step)

    # Distinct training crop seed per stage resolution & resume epoch (val_ds stays fixed at seed=123)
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
    sat_loss_weight = (
        (1.2 if norm_profile.tendency_norm else 0.35)
        if args.sat_loss_weight < 0
        else float(args.sat_loss_weight)
    )
    log.info("Loss weights: cerra=1.00 (t2m_w=%.2f), sat=%.2f, radar=0.25, metar=1.00", args.t2m_loss_weight, sat_loss_weight)
    t2m_std = float(train_ds.cerra_std[config.DYN_CHANNELS.index("t2m"), 0, 0])

    grad_accum = max(1, int(args.grad_accum))
    n_batches = len(train_loader)
    opt_steps_per_epoch = math.ceil(n_batches / grad_accum)
    total_steps = args.epochs * opt_steps_per_epoch
    args.out_dir.mkdir(parents=True, exist_ok=True)

    fv_enabled = (args.fv_lambda_start > 0.0) or (args.fv_lambda_end > 0.0)
    log.info(
        "v5 Objective: fv_loss=%s (lambda=%.2f->%.2f cerra_scale=%.2f radar_scale=%.2f mid=%.2f k=%.1f alpha=%.1f scale=%.2f) | "
        "time_sampler=%s (mu=%.2f sigma=%.2f uni_mix=%.2f p_t1=%.2f)",
        fv_enabled, args.fv_lambda_start, args.fv_lambda_end, args.fv_cerra_scale, args.fv_radar_scale,
        args.fv_midpoint, args.fv_steepness, args.fv_alpha, args.fv_scale,
        args.time_sampler, args.logit_mean, args.logit_std, args.uniform_t_mix, args.pure_noise_t_prob,
    )

    for epoch in range(start_epoch, args.epochs):
        train_model.train()
        t0_ep = time.time()
        running: dict[str, float] = {}
        opt.zero_grad(set_to_none=True)

        for step_i, batch in enumerate(train_loader, 1):
            # Cosine LR schedule with linear warmup (stepped per optimizer update)
            if global_step < args.warmup_steps:
                lr = args.lr * (global_step + 1) / max(args.warmup_steps, 1)
            else:
                prog = (global_step - args.warmup_steps) / max(total_steps - args.warmup_steps, 1)
                lr = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * min(prog, 1.0)))

            fv_lam = compute_fv_lambda(
                global_step,
                total_steps,
                args.fv_lambda_start,
                args.fv_lambda_end,
                midpoint=args.fv_midpoint,
                steepness=args.fv_steepness,
            )

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                loss, metrics = trainer_step(
                    train_model,
                    batch,
                    device,
                    cerra_ch_weights=cerra_ch_weights,
                    use_residual=True,
                    metar_drop_frac=args.metar_drop_frac,
                    sat_loss_weight=sat_loss_weight,
                    noise_rho=args.noise_rho,
                    cerra_delta_scale=cerra_delta_scale,
                    metar_delta_scale=metar_delta_scale,
                    fv_lambda=fv_lam,
                    fv_cerra_scale=args.fv_cerra_scale,
                    fv_radar_scale=args.fv_radar_scale,
                    fv_alpha=args.fv_alpha,
                    fv_scale=args.fv_scale,
                    time_sampler=args.time_sampler,
                    logit_mean=args.logit_mean,
                    logit_std=args.logit_std,
                    uniform_t_mix=args.uniform_t_mix,
                    pure_noise_t_prob=args.pure_noise_t_prob,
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

            if step_i in (1, 10) or step_i % 50 == 0 or step_i == n_batches:
                avg = {k: v / step_i for k, v in running.items()}
                fv_str = f" lam={fv_lam:.2f} fc={avg['f_cerra']:.3f} fs={avg['f_sat']:.3f}" if fv_enabled else ""
                log.info(
                    "Ep %02d [%d/%d] lr=%.2e%s | loss=%.4f (cerra=%.4f sat=%.4f rad=%.4f metar=%.4f)",
                    epoch + 1, step_i, n_batches, lr, fv_str,
                    avg["loss"], avg["loss_cerra"], avg["loss_sat"], avg["loss_radar"], avg["loss_metar"],
                )

        val_metrics = evaluate(
            ema_model,
            val_loader,
            device,
            cerra_ch_weights,
            t2m_std,
            cerra_delta_scale=cerra_delta_scale,
            metar_delta_scale=metar_delta_scale,
            norm_profile=norm_profile,
            sat_loss_weight=sat_loss_weight,
            compute_freq_metrics=fv_enabled,
            fv_alpha=args.fv_alpha,
            fv_scale=args.fv_scale,
        )
        vfv_str = f" fc={val_metrics['f_cerra']:.3f} fs={val_metrics['f_sat']:.3f}" if fv_enabled else ""
        log.info(
            "Ep %02d DONE (%.1fs) | VAL loss=%.4f (cerra=%.4f sat=%.4f rad=%.4f metar=%.4f%s) | "
            "ODE: C57=%.3f T2m=%.2f°C METAR=%.2f°C IR11=%.2f°C Rad=%.2f/%.2fdBZ",
            epoch + 1,
            time.time() - t0_ep,
            val_metrics["loss"],
            val_metrics["loss_cerra"],
            val_metrics["loss_sat"],
            val_metrics["loss_radar"],
            val_metrics["loss_metar"],
            vfv_str,
            val_metrics.get("val_cerra57_ode_rmse", float("nan")),
            val_metrics.get("val_cerra_t2m_mae_c", float("nan")),
            val_metrics.get("val_metar_t2m_mae_c", float("nan")),
            val_metrics.get("val_ir11_mae_c", float("nan")),
            val_metrics.get("val_rad_pr_mean_dbz", float("nan")),
            val_metrics.get("val_rad_gt_mean_dbz", float("nan")),
        )

        ckpt = {
            "epoch": epoch,
            "global_step": global_step,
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
            log.info("New best checkpoint -> %s (val_loss=%.4f)", args.out_dir / "best.pt", best_val)


if __name__ == "__main__":
    main()
