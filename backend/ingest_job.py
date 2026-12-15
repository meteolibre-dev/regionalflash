"""Stage-1 CPU Ingest Job for RegionalFlash (runs every 6h on `instance-jeanzay`).

Gathers live inputs for the latest 3-hourly ICON cycle (`t0`) + `+2h` live observations
(`Google SatWeave 11-band`, `EUMETNET OPERA Radar`, `IEM METAR`), packs them into a single
compressed HDF5 file (`YYYY-MM-DD_HH-MM_regionalflash.h5`), and uploads to:
    gs://eumetsat_mtg_preprocess/regionalflash/inputs/

Exit codes (matching FlashNet's cron wrapper convention):
  0 -> New input H5 uploaded to GCS; caller should trigger the GPU Cloud Run Job.
  3 -> Latest cycle already exists in GCS (or inputs incomplete); skip GPU job cleanly.
  1 -> Unexpected error.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
import sys
import tarfile
import time

import h5py
import numpy as np
import pandas as pd

from regionalflash import config as rf_config
from regionalflash.dataset import DEFAULT_NORM_VERSION
from regionalflash.live_icon import _make_session as _make_icon_session
from regionalflash.live_icon import fetch_icon_57ch, resolve_icon_cycle
from regionalflash.live_obs import (
    _make_session as _make_obs_session,
    fetch_live_metar,
    fetch_live_opera_radar,
    fetch_live_satellite,
)

from .config import get_config
from .gcp_client import GCPStorageClient

os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"

log = logging.getLogger("regionalflash.backend.ingest")
EXIT_SKIP = 3


def ensure_static_assets_from_gcs_or_hf(data_dir: Path, gcs: GCPStorageClient | None) -> None:
    """Ensure `static_5km.zarr` and `norm_stats.json` exist locally (prefer GCS assets, fallback HF)."""
    data_dir.mkdir(parents=True, exist_ok=True)
    need_static = not (data_dir / "static_5km.zarr").exists()
    need_norm = not (data_dir / "norm_stats.json").exists()
    if not need_static and not need_norm:
        return

    if gcs is not None:
        cfg = get_config()
        assets_base = f"gs://{cfg.gcp.source_bucket}/{cfg.gcp.assets_prefix.rstrip('/')}"
        try:
            if need_norm:
                gcs.download_uri(f"{assets_base}/norm_stats.json", data_dir / "norm_stats.json")
                need_norm = False
            if need_static:
                tgz = data_dir / "static_5km.zarr.tar.gz"
                gcs.download_uri(f"{assets_base}/static_5km.zarr.tar.gz", tgz)
                with tarfile.open(tgz, "r:gz") as tf:
                    tf.extractall(data_dir)
                tgz.unlink(missing_ok=True)
                need_static = False
        except Exception as e:
            log.warning("GCS asset fetch failed (%s); falling back to Hugging Face", e)

    if need_static or need_norm:
        from huggingface_hub import snapshot_download

        patterns = []
        if need_static:
            patterns.append("static_5km.zarr/**")
        if need_norm:
            patterns.append("norm_stats.json")
        snapshot_download(
            repo_id=rf_config.HF_REPO_ID,
            repo_type="dataset",
            local_dir=str(data_dir),
            allow_patterns=patterns,
        )


def write_input_h5(
    out_path: Path,
    t0_utc: pd.Timestamp,
    ts_sensor: pd.Timestamp,
    norm_57: np.ndarray,
    sat_norm: np.ndarray,
    sat_mask_ctx: np.ndarray,
    sat_mask_fov: np.ndarray,
    radar_norm: np.ndarray,
    radar_mask: np.ndarray,
    metar_norm: np.ndarray,
    metar_mask: np.ndarray,
    meta: dict,
) -> Path:
    """Write normalized multimodal initial state atomically (`.part` + rename) to HDF5."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".part")

    with h5py.File(tmp_path, "w") as hf:
        # float16 + fast gzip level 1 keeps input H5 compact (~100-130 MB) & fast on 2-vCPU cron VMs
        hf.create_dataset("cerra_norm", data=norm_57.astype(np.float16), compression="gzip", compression_opts=1)
        hf.create_dataset("sat_norm", data=sat_norm.astype(np.float16), compression="gzip", compression_opts=1)
        hf.create_dataset("sat_mask_ctx", data=(sat_mask_ctx > 0.5).astype(np.uint8), compression="gzip", compression_opts=1)
        hf.create_dataset("sat_mask_fov", data=(sat_mask_fov > 0.5).astype(np.uint8), compression="gzip", compression_opts=1)
        hf.create_dataset("radar_norm", data=radar_norm.astype(np.float16), compression="gzip", compression_opts=1)
        hf.create_dataset("radar_mask", data=(radar_mask > 0.5).astype(np.uint8), compression="gzip", compression_opts=1)
        hf.create_dataset("metar_norm", data=metar_norm.astype(np.float16), compression="gzip", compression_opts=1)
        hf.create_dataset("metar_mask", data=metar_mask.astype(np.uint8), compression="gzip", compression_opts=1)

        hf.attrs["t0_utc"] = t0_utc.isoformat()
        hf.attrs["sensor_utc"] = ts_sensor.isoformat()
        hf.attrs["meta_json"] = json.dumps(meta)
        hf.attrs["grid_ny"] = int(rf_config.GRID_NY)
        hf.attrs["grid_nx"] = int(rf_config.GRID_NX)
        hf.attrs["norm_version"] = DEFAULT_NORM_VERSION

    tmp_path.replace(out_path)
    log.info("Wrote input H5 -> %s (%.1f MB)", out_path, out_path.stat().st_size / 1e6)
    return out_path


def run_ingest(
    data_dir: Path,
    cache_dir: Path,
    valid_utc: str = "latest",
    workers: int = 12,
    upload_gcs: bool = True,
    force: bool = False,
    require_satweave: bool = False,
    keep_local: bool = False,
) -> int:
    t_wall = time.time()
    cfg = get_config()
    gcs = GCPStorageClient(cfg.gcp) if upload_gcs else None
    ensure_static_assets_from_gcs_or_hf(data_dir, gcs)

    # 1. Resolve latest available ICON cycle FIRST so we can skip cleanly before downloading 114 GRIBs!
    icon_sess = _make_icon_session(pool_size=max(16, workers * 2))
    try:
        spec = resolve_icon_cycle(icon_sess, target_valid_utc=valid_utc, allow_forecast_fallback=True)
    except Exception as e:
        log.warning("Could not resolve complete ICON cycle (%s); exiting with skip code %d", e, EXIT_SKIP)
        return EXIT_SKIP

    t0_utc = spec.valid_time_utc
    ts_sensor = t0_utc + pd.Timedelta(hours=2)
    h5_name = f"{t0_utc.strftime('%Y-%m-%d_%H-%M')}_regionalflash.h5"
    dest_blob = f"{cfg.gcp.source_prefix.rstrip('/')}/{h5_name}"

    if gcs is not None and not force:
        if gcs.blob_exists(dest_blob, bucket_name=cfg.gcp.source_bucket):
            log.info(
                "Input gs://%s/%s already exists; skipping duplicate ingest (exit %d).",
                cfg.gcp.source_bucket, dest_blob, EXIT_SKIP,
            )
            return EXIT_SKIP

    # 2. Fetch ICON-EU + ICON-Global 57-channel state at t0
    static_zarr = data_dir / "static_5km.zarr"
    norm_stats_json = data_dir / "norm_stats.json"
    _, norm_57, icon_meta = fetch_icon_57ch(
        static_zarr=static_zarr,
        norm_stats_json=norm_stats_json,
        cache_dir=cache_dir,
        target_valid_utc=t0_utc,
        workers=workers,
        correct_orography=True,
        allow_forecast_fallback=True,
    )

    # 3. Fetch live t0 + 2h observations (OPERA Radar + IEM METAR + Live SatWeave)
    obs_sess = _make_obs_session()
    _, radar_norm, radar_mask, radar_meta = fetch_live_opera_radar(ts_sensor, static_zarr, cache_dir, session=obs_sess)
    metar_norm, metar_mask, metar_meta = fetch_live_metar(ts_sensor, static_zarr, session=obs_sess)
    sat_norm, sat_mask_ctx, sat_mask_fov, sat_meta = fetch_live_satellite(
        ts_sensor, static_zarr, cache_dir, session=obs_sess
    )

    if require_satweave and sat_meta.get("source") not in ("satweave_live_gcs", "satweave_archive_gcs", "eumetsat_hrseviri"):
        log.warning("Live satellite unavailable (%s) and --require-satweave set; skipping (exit %d)", sat_meta, EXIT_SKIP)
        return EXIT_SKIP

    meta = {
        "t0_utc": t0_utc.isoformat(),
        "sensor_utc": ts_sensor.isoformat(),
        "icon": icon_meta,
        "radar": radar_meta,
        "metar": metar_meta,
        "sat": sat_meta,
        "ingest_total_sec": round(time.time() - t_wall, 2),
    }

    local_h5 = cache_dir / "staging" / h5_name
    write_input_h5(
        local_h5,
        t0_utc=t0_utc,
        ts_sensor=ts_sensor,
        norm_57=norm_57,
        sat_norm=sat_norm,
        sat_mask_ctx=sat_mask_ctx,
        sat_mask_fov=sat_mask_fov,
        radar_norm=radar_norm,
        radar_mask=radar_mask,
        metar_norm=metar_norm,
        metar_mask=metar_mask,
        meta=meta,
    )

    if gcs is not None:
        gcs_uri = gcs.upload_file(
            local_h5,
            dest_blob=dest_blob,
            bucket_name=cfg.gcp.source_bucket,
            content_type="application/x-hdf5",
        )
        log.info("Uploaded live input H5 -> %s (total %.1fs)", gcs_uri, time.time() - t_wall)
        if not keep_local:
            local_h5.unlink(missing_ok=True)

    return 0


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(description="RegionalFlash Stage-1 CPU Live Ingest -> GCS H5")
    p.add_argument("--data-dir", type=Path, default=rf_config.PROCESSED_DIR)
    p.add_argument("--cache-dir", type=Path, default=rf_config.DATA_DIR / "live_cache")
    p.add_argument("--valid-utc", type=str, default="latest", help="Target 3-hourly UTC slot or 'latest'")
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--no-upload", action="store_true", help="Write local H5 only (skip GCS upload)")
    p.add_argument("--force", action="store_true", help="Re-ingest & overwrite even if GCS H5 already exists")
    p.add_argument("--require-satweave", action="store_true", help="Exit 3 if live SatWeave/satellite is not ready yet")
    p.add_argument("--keep-local", action="store_true", help="Keep local staged H5 after GCS upload")
    args = p.parse_args()

    rc = run_ingest(
        data_dir=args.data_dir,
        cache_dir=args.cache_dir,
        valid_utc=args.valid_utc,
        workers=args.workers,
        upload_gcs=not args.no_upload,
        force=args.force,
        require_satweave=args.require_satweave,
        keep_local=args.keep_local,
    )
    sys.exit(rc)


if __name__ == "__main__":
    main()
