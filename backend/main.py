"""RegionalFlash Cloud Run GPU Job CLI & optional FastAPI health entrypoint.

Usage:
    python3 -m backend.main --mode=cli
    python3 -m backend.main --mode=cli --date="2026-11-30"
    python3 -m backend.main --mode=cli --input-gcs="gs://eumetsat_mtg_preprocess/regionalflash/inputs/2026-11-30_06-00_regionalflash.h5"
"""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
import sys

os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"

from .config import get_config
from .gcp_client import GCPStorageClient
from .inference_engine import RegionalFlashInferenceEngine

logging.basicConfig(
    level=getattr(logging, os.getenv("LOG_LEVEL", "INFO").upper(), logging.INFO),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("regionalflash.backend.main")


def run_cli(date_prefix: str | None = None, input_gcs: str | None = None, local_h5: Path | None = None, no_upload: bool = False) -> None:
    cfg = get_config()
    gcs = None if (local_h5 is not None and no_upload) else GCPStorageClient(cfg.gcp)
    cache_dir = Path(cfg.cache.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    if local_h5 is not None:
        h5_path = local_h5
    else:
        assert gcs is not None
        if input_gcs:
            fname = os.path.basename(input_gcs)
            h5_path = gcs.download_uri(input_gcs, cache_dir / "inputs" / fname)
        else:
            info = gcs.get_latest_input(date_prefix=date_prefix)
            if info is None and date_prefix is not None:
                logger.warning("No input H5 for date prefix %s; falling back to latest available.", date_prefix)
                info = gcs.get_latest_input()
            if info is None:
                raise FileNotFoundError(
                    f"No .h5 input files found in gs://{cfg.gcp.source_bucket}/{cfg.gcp.source_prefix}/"
                )
            h5_path = gcs.download_uri(info.gcs_uri, cache_dir / "inputs" / info.name)

    engine = RegionalFlashInferenceEngine(cfg=cfg, gcs=gcs)
    summary = engine.run_from_h5(
        h5_path=h5_path,
        output_dir=cache_dir / "output",
        upload_to_gcs=(not no_upload and gcs is not None),
    )
    logger.info(
        "DONE run_id=%s | t0=%s | %d COGs | rollout=%.1fs total=%.1fs | manifest=%s",
        summary.run_id, summary.t0_utc, summary.n_cogs,
        summary.rollout_sec, summary.total_sec, summary.manifest_uri,
    )


def main() -> None:
    p = argparse.ArgumentParser(description="RegionalFlash Cloud Run GPU Inference Pipeline")
    p.add_argument("--mode", choices=["cli", "web"], default=os.getenv("MODE", "cli"))
    p.add_argument("--date", type=str, default=None, help="Optional date prefix filter (YYYY-MM-DD or YYYY-MM-DD_HH-MM)")
    p.add_argument("--input-gcs", type=str, default=None, help="Explicit gs:// URI to input H5")
    p.add_argument("--local-h5", type=Path, default=None, help="Local input H5 path (for local testing)")
    p.add_argument("--no-upload", action="store_true", help="Write COGs locally only (skip GCS upload)")
    p.add_argument("--port", type=int, default=int(os.getenv("PORT", "8080")))
    args = p.parse_args()

    if args.mode == "cli":
        run_cli(date_prefix=args.date, input_gcs=args.input_gcs, local_h5=args.local_h5, no_upload=args.no_upload)
    else:
        from fastapi import FastAPI
        import uvicorn

        app = FastAPI(title="RegionalFlash Backend")

        @app.get("/")
        def root():
            return {"status": "ok", "service": "regionalflash-backend"}

        @app.get("/health")
        def health():
            return {"status": "healthy"}

        uvicorn.run(app, host="0.0.0.0", port=args.port)


if __name__ == "__main__":
    main()
