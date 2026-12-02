"""Zero-data synthetic GPU training benchmark for RegionalFlashJiT3D.

Measures exact `iter/s`, `samples/s`, peak VRAM, and estimated epoch time using the real
`RegionalFlashJiT3D` (dim=1024, depth=12, heads=16, landcover=7), `trainer_step`,
`AdamW`, `EMA`, `bfloat16` AMP, and optional `torch.compile` — with zero dataset download.
"""
from __future__ import annotations

import argparse
import copy
import gc
import subprocess
import time

import torch

from .flow import C_CERRA, C_GRID, C_METAR, trainer_step
from .model import RegionalFlashJiT3D


@torch.no_grad()
def _update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float = 0.999) -> None:
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.lerp_(p.detach(), 1.0 - decay)


def _make_synthetic_batch(
    batch_size: int,
    img_size: int,
    c_landcover: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    B, H, W = batch_size, img_size, img_size
    batch = {
        "grid_ctx": torch.randn((B, C_GRID, H, W), device=device, dtype=torch.float32),
        "grid_tgt": torch.randn((B, C_GRID, H, W), device=device, dtype=torch.float32),
        "metar_ctx": torch.randn((B, C_METAR, H, W), device=device, dtype=torch.float32),
        "metar_tgt": torch.randn((B, C_METAR, H, W), device=device, dtype=torch.float32),
        "sat_mask_ctx": torch.ones((B, 1, H, W), device=device, dtype=torch.float32),
        "sat_mask_tgt": torch.ones((B, 1, H, W), device=device, dtype=torch.float32),
        "radar_mask_ctx": torch.ones((B, 1, H, W), device=device, dtype=torch.float32),
        "radar_mask_tgt": torch.ones((B, 1, H, W), device=device, dtype=torch.float32),
        "metar_mask_ctx": (torch.rand((B, C_METAR, H, W), device=device) < 0.005),
        "metar_mask_tgt": (torch.rand((B, C_METAR, H, W), device=device) < 0.005),
        "static": torch.randn((B, 6, H, W), device=device, dtype=torch.float32),
        "global_cond": torch.randn((B, 14), device=device, dtype=torch.float32),
    }
    if c_landcover > 0:
        batch["landcover"] = torch.randn((B, c_landcover, H, W), device=device, dtype=torch.float32)
    return batch


def bench_one(
    img_size: int,
    batch_size: int,
    embed_dim: int = 1024,
    depth: int = 12,
    num_heads: int = 16,
    patch_xy: int = 8,
    c_landcover: int = 7,
    use_compile: bool = True,
    warmup_steps: int = 5,
    measure_steps: int = 20,
) -> dict[str, float | str]:
    device = torch.device("cuda")
    torch.cuda.empty_cache()
    gc.collect()
    torch.cuda.reset_peak_memory_stats(device)

    try:
        model = RegionalFlashJiT3D(
            img_size=(img_size, img_size),
            patch_size=(1, patch_xy, patch_xy),
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            c_landcover=c_landcover,
        ).to(device)
        ema_model = copy.deepcopy(model).eval()
        for p in ema_model.parameters():
            p.requires_grad_(False)

        opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-2, betas=(0.9, 0.95))
        train_model = torch.compile(model) if use_compile else model
        ch_weights = torch.ones(C_CERRA, device=device, dtype=torch.float32)
        batch = _make_synthetic_batch(batch_size, img_size, c_landcover, device)

        def _step() -> None:
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss, _ = trainer_step(
                    train_model,
                    batch,
                    device,
                    cerra_ch_weights=ch_weights,
                    use_residual=True,
                    metar_drop_frac=0.15,
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            _update_ema(ema_model, model, 0.999)

        # Warmup (includes torch.compile compilation on step 0)
        t_w0 = time.perf_counter()
        for _ in range(warmup_steps):
            _step()
        torch.cuda.synchronize()
        warmup_s = time.perf_counter() - t_w0

        torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        for _ in range(measure_steps):
            _step()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0

        iter_s = measure_steps / dt
        samples_s = iter_s * batch_size
        peak_alloc_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
        peak_res_gb = torch.cuda.max_memory_reserved(device) / (1024**3)
        ep_16k_min = (16384.0 / samples_s) / 60.0

        res: dict[str, float | str] = {
            "status": "OK",
            "img": img_size,
            "bs": batch_size,
            "iter_s": iter_s,
            "samples_s": samples_s,
            "ep_16k_min": ep_16k_min,
            "peak_alloc_gb": peak_alloc_gb,
            "peak_res_gb": peak_res_gb,
            "warmup_s": warmup_s,
        }
    except torch.cuda.OutOfMemoryError:
        res = {"status": "OOM", "img": img_size, "bs": batch_size}
    finally:
        for name in ("model", "ema_model", "train_model", "opt", "batch"):
            if name in locals():
                del locals()[name]
        gc.collect()
        torch.cuda.empty_cache()

    return res


def main() -> None:
    p = argparse.ArgumentParser(description="Synthetic GPU benchmark for RegionalFlashJiT3D")
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument(
        "--cases",
        nargs="+",
        default=["128x32", "128x64", "256x16", "256x32", "512x4", "512x8"],
        help="List of {img_size}x{batch_size} cases",
    )
    args = p.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"GPU: {gpu_name} ({vram_gb:.1f} GB) | torch={torch.__version__} | cuda={torch.version.cuda} | compile={not args.no_compile}")
    try:
        smi = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,power.limit,clocks.max.sm,memory.total", "--format=csv,noheader"],
            text=True,
        ).strip()
        print(f"nvidia-smi: {smi}")
    except Exception:
        pass

    print(f"\n{'Case':<10} {'Status':<6} {'iter/s':>8} {'samples/s':>10} {'16k-ep(min)':>12} {'VRAM alloc':>11} {'VRAM res':>10}")
    print("-" * 74)
    for c in args.cases:
        img_s, bs_s = c.lower().split("x")
        r = bench_one(
            img_size=int(img_s),
            batch_size=int(bs_s),
            use_compile=not args.no_compile,
            warmup_steps=args.warmup,
            measure_steps=args.steps,
        )
        if r["status"] == "OK":
            print(
                f"{c:<10} {'OK':<6} {r['iter_s']:>8.2f} {r['samples_s']:>10.1f} "
                f"{r['ep_16k_min']:>12.2f} {r['peak_alloc_gb']:>9.1f}GB {r['peak_res_gb']:>8.1f}GB",
                flush=True,
            )
        else:
            print(f"{c:<10} {'OOM':<6}", flush=True)


if __name__ == "__main__":
    main()
