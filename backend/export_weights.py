"""Export compact EMA-only bf16 `.safetensors` weights (~352 MB vs 2.81 GB `.pt`)
and bundle static assets (`static_5km.zarr`, `landcover_5km.zarr`, `norm_stats.json`)
to `gs://eumetsat_mtg_preprocess/regionalflash/assets/` for fast Cloud Run GPU cold starts.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import tarfile

from huggingface_hub import hf_hub_download, snapshot_download
from safetensors.torch import save_file
import torch

from regionalflash import config as rf_config
from regionalflash.dataset import get_norm_profile
from regionalflash.model import infer_air_attn_heads, infer_metar_head_type, infer_solar_2d_channels

log = logging.getLogger("regionalflash.backend.export_weights")


def export_ema_safetensors(
    ckpt_path: Path,
    out_safetensors: Path,
    out_config_json: Path,
    dtype: str = "bfloat16",
) -> tuple[Path, Path]:
    """Strip training/optimizer state from a RegionalFlash `.pt` checkpoint into EMA-only safetensors."""
    torch_dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[dtype]
    log.info("Loading checkpoint %s ...", ckpt_path)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ema_sd: dict[str, torch.Tensor] = ckpt["ema"]
    c_args = ckpt.get("args", {})

    lc_w = ema_sd.get("landcover_embed.soft_emb.0.weight")
    c_landcover = int(lc_w.shape[1]) if lc_w is not None else 0
    c_solar_2d = infer_solar_2d_channels(ema_sd)
    air_attn_heads = infer_air_attn_heads(ema_sd)
    norm_version = str(c_args.get("norm_version", "v3"))
    norm_prof = get_norm_profile(norm_version)

    clean_sd = {
        k: v.detach().to(dtype=torch_dtype).contiguous()
        for k, v in ema_sd.items()
    }
    out_safetensors.parent.mkdir(parents=True, exist_ok=True)
    save_file(clean_sd, str(out_safetensors))

    model_cfg = {
        "source_ckpt": ckpt_path.name,
        "epoch": ckpt.get("epoch"),
        "best_val": ckpt.get("best_val"),
        "dtype": dtype,
        "img_size": int(c_args.get("img_size", rf_config.PATCH_SIZE)),
        "patch_xy": int(c_args.get("patch_xy", 8)),
        "embed_dim": int(c_args.get("embed_dim", 1024)),
        "depth": int(c_args.get("depth", 12)),
        "num_heads": int(c_args.get("num_heads", 16)),
        "c_landcover": c_landcover,
        "c_solar_2d": c_solar_2d,
        "air_attn_heads": air_attn_heads,
        "norm_version": norm_prof.version,
        "tendency_norm": norm_prof.tendency_norm,
        "metar_head_type": infer_metar_head_type(ema_sd),
        "metar_head_layers": int(c_args.get("metar_head_layers", 2)),
    }
    out_config_json.write_text(json.dumps(model_cfg, indent=2))
    log.info(
        "Exported EMA weights -> %s (%.1f MB, %s) + %s",
        out_safetensors, out_safetensors.stat().st_size / 1e6, dtype, out_config_json,
    )
    return out_safetensors, out_config_json


def _tar_dir(src_dir: Path, out_tgz: Path) -> Path:
    out_tgz.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out_tgz, "w:gz") as tf:
        tf.add(src_dir, arcname=src_dir.name)
    log.info("Packed %s -> %s (%.1f MB)", src_dir.name, out_tgz, out_tgz.stat().st_size / 1e6)
    return out_tgz


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(description="Export compact bf16 EMA safetensors & upload RegionalFlash assets to GCS")
    p.add_argument("--ckpt", type=Path, default=None, help="Local .pt checkpoint (downloads from HF if omitted)")
    p.add_argument("--hf-ckpt", type=str, default="jit3d_W1024_D12_LC_v3_8yr_convgru_512_joint_ep12_last.pt")
    p.add_argument("--data-dir", type=Path, default=rf_config.PROCESSED_DIR)
    p.add_argument("--out-dir", type=Path, default=rf_config.DATA_DIR / "exported_assets")
    p.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    p.add_argument("--upload-gcs", action="store_true", help="Upload exported weights + static assets to GCS")
    p.add_argument("--gcs-bucket", type=str, default="eumetsat_mtg_preprocess")
    p.add_argument("--gcs-prefix", type=str, default="regionalflash/assets")
    args = p.parse_args()

    ckpt_path = args.ckpt
    if ckpt_path is None:
        ckpt_path = Path(
            hf_hub_download(
                repo_id=rf_config.HF_REPO_ID,
                repo_type="model",
                filename=args.hf_ckpt,
                local_dir=str(args.out_dir / "hf_raw"),
            )
        )

    stem = ckpt_path.stem.replace("_best", "")
    suffix = {"bfloat16": "bf16", "float16": "fp16", "float32": "fp32"}[args.dtype]
    out_st = args.out_dir / f"{stem}_ema_{suffix}.safetensors"
    out_cfg = args.out_dir / f"{stem}_config.json"
    export_ema_safetensors(ckpt_path, out_st, out_cfg, dtype=args.dtype)

    # Ensure static_5km.zarr, landcover_5km.zarr, norm_stats.json exist locally
    needed = ["static_5km.zarr", "landcover_5km.zarr", "norm_stats.json"]
    missing = [n for n in needed if not (args.data_dir / n).exists()]
    if missing:
        snapshot_download(
            repo_id=rf_config.HF_REPO_ID,
            repo_type="dataset",
            local_dir=str(args.data_dir),
            allow_patterns=[f"{n}/**" if n.endswith(".zarr") else n for n in missing],
        )

    static_tgz = _tar_dir(args.data_dir / "static_5km.zarr", args.out_dir / "static_5km.zarr.tar.gz")
    lc_tgz = _tar_dir(args.data_dir / "landcover_5km.zarr", args.out_dir / "landcover_5km.zarr.tar.gz")
    norm_json = args.data_dir / "norm_stats.json"

    if args.upload_gcs:
        from .gcp_client import GCPStorageClient

        gcs = GCPStorageClient()
        pfx = args.gcs_prefix.rstrip("/")
        for local_f in (out_st, out_cfg, static_tgz, lc_tgz, norm_json):
            gcs.upload_file(local_f, f"{pfx}/{local_f.name}", bucket_name=args.gcs_bucket)
        log.info("All production assets uploaded to gs://%s/%s/", args.gcs_bucket, pfx)


if __name__ == "__main__":
    main()
