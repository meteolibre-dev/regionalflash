"""Stage-2 GPU Inference Engine for RegionalFlash Cloud Run Jobs (RTX PRO 6000 / L4).

Loads EMA-only `bf16` `.safetensors` weights + static CERRA/WorldCover assets from GCS,
reads an ingested `.h5` multimodal snapshot, runs full `1069x1069` pan-European 11-step Heun
multi-diffusion rollout, and concurrently warps & uploads `EPSG:4326` Cloud-Optimized GeoTIFFs
(`radar`, `sat_ir11`, `t2m`, `wind_speed`) with explicit valid UTC timestamps to GCS.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import tarfile
import time
from typing import Callable, Optional

import h5py
import numpy as np
import pandas as pd
from safetensors.torch import load_file
import torch
import zarr

from regionalflash import config as rf_config
from regionalflash.dataset import (
    get_norm_profile,
    load_cerra_delta_scale,
    renormalize_obs_arrays,
)
from regionalflash.flow import default_tile_stride, project_ar_feedback, sample_tiled_europe
from regionalflash.model import RegionalFlashJiT3D, infer_air_attn_heads, infer_metar_head_type, infer_solar_2d_channels

from .cog_writer import CerraToEpsg4326COGWriter
from .config import Config, get_config
from .gcp_client import GCPStorageClient

logger = logging.getLogger("regionalflash.backend.engine")


@dataclass
class RunSummary:
    run_id: str
    t0_utc: str
    sensor_utc: str
    output_prefix: str
    n_cogs: int
    rollout_sec: float
    total_sec: float
    manifest_uri: Optional[str] = None


def _time_and_solar_scalars(t_cerra_utc: pd.Timestamp) -> tuple[np.ndarray, float, float, float]:
    hour_rad = 2.0 * np.pi * float(t_cerra_utc.hour) / 24.0
    doy_rad = 2.0 * np.pi * float(t_cerra_utc.day_of_year - 1) / 365.25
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


class RegionalFlashInferenceEngine:
    """End-to-end GPU rollout engine streaming EPSG:4326 COGs to GCS."""

    def __init__(
        self,
        cfg: Optional[Config] = None,
        gcs: Optional[GCPStorageClient] = None,
        device: Optional[str] = None,
    ) -> None:
        self.cfg = cfg or get_config()
        self.gcs = gcs
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.cache_dir = Path(self.cfg.cache.cache_dir)
        self.assets_dir = self.cache_dir / "assets"
        self.assets_dir.mkdir(parents=True, exist_ok=True)

        self._ensure_assets()
        self._load_static()
        self._load_model()
        self.cog_writer = CerraToEpsg4326COGWriter(
            static_zarr=self.assets_dir / "static_5km.zarr",
            lon_min=self.cfg.cog.lon_min,
            lon_max=self.cfg.cog.lon_max,
            lat_min=self.cfg.cog.lat_min,
            lat_max=self.cfg.cog.lat_max,
            res_deg=self.cfg.cog.res_deg,
        )

    def _ensure_assets(self) -> None:
        """Download compact EMA safetensors, config, and static/landcover/norm_stats from GCS."""
        model_path = Path(self.cfg.model.model_path)
        cfg_path = Path(self.cfg.model.model_config_path)

        if self.gcs is not None:
            if not model_path.exists():
                self.gcs.download_uri(self.cfg.model.model_gcs_path, model_path)
            if not cfg_path.exists():
                self.gcs.download_uri(self.cfg.model.model_config_gcs_path, cfg_path)

            assets_base = f"gs://{self.cfg.gcp.source_bucket}/{self.cfg.gcp.assets_prefix.rstrip('/')}"
            if not (self.assets_dir / "norm_stats.json").exists():
                self.gcs.download_uri(f"{assets_base}/norm_stats.json", self.assets_dir / "norm_stats.json")
            for zname in ("static_5km.zarr", "landcover_5km.zarr"):
                if not (self.assets_dir / zname).exists():
                    tgz = self.assets_dir / f"{zname}.tar.gz"
                    self.gcs.download_uri(f"{assets_base}/{zname}.tar.gz", tgz)
                    with tarfile.open(tgz, "r:gz") as tf:
                        tf.extractall(self.assets_dir)
                    tgz.unlink(missing_ok=True)

    def _load_static(self) -> None:
        s_root = zarr.open_group(str(self.assets_dir / "static_5km.zarr"), mode="r")
        static_raw = np.asarray(s_root["static"], dtype=np.float32)
        self.lat_t = torch.from_numpy(np.asarray(s_root["latitude"], dtype=np.float32)).to(self.device)
        self.lon_t = torch.from_numpy(np.asarray(s_root["longitude"], dtype=np.float32)).to(self.device)

        stats = json.loads((self.assets_dir / "norm_stats.json").read_text())
        self.cerra_mean = np.asarray(stats["mean"], dtype=np.float32)
        self.cerra_std = np.asarray(stats["std"], dtype=np.float32)
        s_mean = np.asarray(stats["static_mean"], dtype=np.float32)[:, None, None]
        s_std = np.asarray(stats["static_std"], dtype=np.float32)[:, None, None]
        self.static_t = torch.from_numpy((static_raw - s_mean) / s_std).to(self.device)

        lc_path = self.assets_dir / "landcover_5km.zarr"
        self.landcover_t: Optional[torch.Tensor] = (
            torch.from_numpy(np.asarray(zarr.open_group(str(lc_path), mode="r")["landcover"], dtype=np.float32)).to(self.device)
            if lc_path.exists() else None
        )

    def _load_model(self) -> None:
        model_path = Path(self.cfg.model.model_path)
        cfg_path = Path(self.cfg.model.model_config_path)

        if model_path.suffix == ".safetensors":
            sd = load_file(str(model_path), device=str(self.device))
            m_cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
            self.tile_size = int(m_cfg.get("img_size", 512))
            patch_xy = int(m_cfg.get("patch_xy", 8))
            embed_dim = int(m_cfg.get("embed_dim", 1024))
            depth = int(m_cfg.get("depth", 12))
            num_heads = int(m_cfg.get("num_heads", 16))
            lc_w = sd.get("landcover_embed.soft_emb.0.weight")
            c_landcover = int(m_cfg.get("c_landcover", int(lc_w.shape[1]) if lc_w is not None else 0))
            c_solar_2d = int(m_cfg.get("c_solar_2d", infer_solar_2d_channels(sd)))
            air_attn_heads = int(m_cfg.get("air_attn_heads", infer_air_attn_heads(sd)))
            norm_version = str(m_cfg.get("norm_version", "v3"))
            metar_head_type = str(m_cfg.get("metar_head_type") or infer_metar_head_type(sd))
            metar_head_layers = int(m_cfg.get("metar_head_layers", 2))
        else:
            ckpt = torch.load(model_path, map_location=self.device, weights_only=False)
            c_args = ckpt.get("args", {})
            sd = ckpt["ema"]
            lc_w = sd.get("landcover_embed.soft_emb.0.weight")
            c_landcover = int(lc_w.shape[1]) if lc_w is not None else 0
            c_solar_2d = infer_solar_2d_channels(sd)
            air_attn_heads = infer_air_attn_heads(sd)
            norm_version = str(c_args.get("norm_version", "v3"))
            self.tile_size = int(c_args.get("img_size", rf_config.PATCH_SIZE))
            patch_xy = int(c_args.get("patch_xy", 8))
            embed_dim = int(c_args.get("embed_dim", 1024))
            depth = int(c_args.get("depth", 12))
            num_heads = int(c_args.get("num_heads", 16))
            metar_head_type = infer_metar_head_type(sd)
            metar_head_layers = int(c_args.get("metar_head_layers", 2))

        self.norm_profile = get_norm_profile(norm_version)
        self.cerra_delta_scale_t: Optional[torch.Tensor] = (
            torch.from_numpy(load_cerra_delta_scale(self.assets_dir)).to(self.device)
            if self.norm_profile.tendency_norm else None
        )
        self.metar_delta_scale_t: Optional[torch.Tensor] = (
            torch.from_numpy(self.norm_profile.metar_residual_scale).to(self.device)
            if self.norm_profile.tendency_norm else None
        )
        self.stride = (
            self.cfg.model.stride
            if self.cfg.model.stride > 0
            else default_tile_stride(self.tile_size, patch_xy)
        )
        self.model = RegionalFlashJiT3D(
            img_size=(self.tile_size, self.tile_size),
            patch_size=(1, patch_xy, patch_xy),
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            kv_ctx_noise=0.0,
            metar_head_type=metar_head_type,
            metar_head_layers=metar_head_layers,
            c_landcover=c_landcover,
            c_solar_2d=c_solar_2d,
            air_attn_heads=air_attn_heads,
        ).to(self.device)
        self.model.load_state_dict(sd, strict=True)
        self.model.eval()
        if c_landcover == 0:
            self.landcover_t = None
        logger.info(
            "Loaded RegionalFlashJiT3D from %s (tile=%d, stride=%d, dither=%s/%dx, landcover=%d, solar_2d=%d, norm=%s, metar_head=%s, device=%s)",
            model_path.name, self.tile_size, self.stride,
            self.cfg.model.patch_dither, self.cfg.model.final_step_shifts,
            c_landcover, c_solar_2d, self.norm_profile.version, metar_head_type, self.device,
        )

    def _export_step_cogs(
        self,
        pred_grid_np: np.ndarray,
        sat_mask_np: np.ndarray,
        radar_mask_np: np.ndarray,
        cerra_valid_utc: pd.Timestamp,
        obs_valid_utc: pd.Timestamp,
        lead_h: int,
        output_dir: Path,
        upload_fn: Optional[Callable[[Path], str]] = None,
    ) -> dict:
        """Warp one forecast step to EPSG:4326 COGs (`radar`, `sat_ir11`, `t2m`, `wind_speed`) & upload."""
        t2m_i = rf_config.DYN_CHANNELS.index("t2m")
        u10_i = rf_config.DYN_CHANNELS.index("u10")
        v10_i = rf_config.DYN_CHANNELS.index("v10")
        ir11_i = 57 + 8
        rad_i = 68

        t2m_c = pred_grid_np[t2m_i] * self.cerra_std[t2m_i] + self.cerra_mean[t2m_i]
        u10_ms = pred_grid_np[u10_i] * self.cerra_std[u10_i] + self.cerra_mean[u10_i]
        v10_ms = pred_grid_np[v10_i] * self.cerra_std[v10_i] + self.cerra_mean[v10_i]
        wind_ms = np.sqrt(u10_ms**2 + v10_ms**2)
        ir11_c = self.norm_profile.denormalize_sat(pred_grid_np[ir11_i], band_idx=8)
        radar_dbz = self.norm_profile.denormalize_radar(pred_grid_np[rad_i])

        cerra_tag = cerra_valid_utc.strftime("%Y%m%d%H%M")
        obs_tag = obs_valid_utc.strftime("%Y%m%d%H%M")

        items = [
            (
                "radar",
                f"forecast_{obs_tag}_radar.tiff",
                radar_dbz,
                radar_mask_np,
                None,
                {"variable": "radar_dbzh", "units": "dBZ", "valid_utc": obs_valid_utc.isoformat(), "lead_hours_from_obs": str(lead_h)},
            ),
            (
                "sat_ir11",
                f"forecast_{obs_tag}_sat_ir11.tiff",
                ir11_c,
                sat_mask_np,
                None,
                {"variable": "sat_ir_11_2um", "units": "degC", "valid_utc": obs_valid_utc.isoformat(), "lead_hours_from_obs": str(lead_h)},
            ),
            (
                "t2m",
                f"forecast_{cerra_tag}_t2m.tiff",
                t2m_c,
                None,
                None,
                {"variable": "t2m", "units": "degC", "valid_utc": cerra_valid_utc.isoformat(), "lead_hours_from_t0": str(lead_h)},
            ),
            (
                "wind_speed",
                f"forecast_{cerra_tag}_wind_speed.tiff",
                wind_ms,
                None,
                None,
                {"variable": "wind_speed_10m", "units": "m/s", "valid_utc": cerra_valid_utc.isoformat(), "lead_hours_from_t0": str(lead_h)},
            ),
        ]

        step_files: dict[str, dict] = {}
        for var_key, fname, arr, mask, min_v, tags in items:
            out_path = output_dir / fname
            self.cog_writer.write_cog(arr, out_path, valid_mask_cerra=mask, min_keep_value=min_v, tags=tags)
            uri = upload_fn(out_path) if upload_fn else str(out_path)
            step_files[var_key] = {
                "filename": fname,
                "uri": uri,
                "valid_utc": tags["valid_utc"],
                "units": tags["units"],
            }
            if upload_fn:
                out_path.unlink(missing_ok=True)

        logger.info(
            "Exported +%02dh COGs (CERRA %s, Obs %s): radar, sat_ir11, t2m, wind_speed",
            lead_h, cerra_tag, obs_tag,
        )
        return {
            "step": lead_h // 3,
            "lead_hours": lead_h,
            "cerra_valid_utc": cerra_valid_utc.isoformat(),
            "obs_valid_utc": obs_valid_utc.isoformat(),
            "files": step_files,
        }

    def run_from_h5(
        self,
        h5_path: str | Path,
        output_dir: str | Path,
        upload_to_gcs: bool = True,
    ) -> RunSummary:
        t_start = time.perf_counter()
        h5_file = Path(h5_path)
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        with h5py.File(h5_file, "r") as hf:
            cerra_norm = hf["cerra_norm"][:].astype(np.float32)
            sat_norm = hf["sat_norm"][:].astype(np.float32)
            sat_mask_ctx = hf["sat_mask_ctx"][:].astype(np.float32)
            sat_mask_fov = hf["sat_mask_fov"][:].astype(np.float32)
            radar_norm = hf["radar_norm"][:].astype(np.float32)
            radar_mask = hf["radar_mask"][:].astype(np.float32)
            metar_norm = hf["metar_norm"][:].astype(np.float32)
            metar_mask = hf["metar_mask"][:].astype(np.float32)
            t0_utc = pd.Timestamp(str(hf.attrs["t0_utc"]))
            sensor_utc = pd.Timestamp(str(hf.attrs["sensor_utc"]))
            input_meta = json.loads(str(hf.attrs.get("meta_json", "{}")))
            h5_norm_version = str(hf.attrs.get("norm_version", "v3"))

        h5_profile = get_norm_profile(h5_norm_version)
        if h5_profile.version != self.norm_profile.version:
            logger.info(
                "Converting input H5 observations from norm=%s -> model norm=%s",
                h5_profile.version, self.norm_profile.version,
            )
            sat_norm, radar_norm, metar_norm = renormalize_obs_arrays(
                sat_norm, sat_mask_ctx, radar_norm, radar_mask, metar_norm, metar_mask,
                h5_profile, self.norm_profile,
            )

        t0_utc = t0_utc.tz_localize("UTC") if t0_utc.tzinfo is None else t0_utc.tz_convert("UTC")
        sensor_utc = sensor_utc.tz_localize("UTC") if sensor_utc.tzinfo is None else sensor_utc.tz_convert("UTC")

        date_folder = t0_utc.strftime("%Y-%m-%d")
        run_id = t0_utc.strftime("%Y-%m-%d_%H-%M")
        dest_prefix = f"{self.cfg.gcp.dest_prefix.rstrip('/')}/{date_folder}/{run_id}"

        upload_fn: Optional[Callable[[Path], str]] = None
        if upload_to_gcs and self.gcs is not None:
            def upload_fn(p: Path) -> str:
                return self.gcs.upload_file(
                    p,
                    dest_blob=f"{dest_prefix}/{p.name}",
                    bucket_name=self.cfg.gcp.dest_bucket,
                    content_type="image/tiff",
                )

        grid_ctx0 = np.concatenate([cerra_norm, sat_norm, radar_norm], axis=0)
        cur_g = torch.from_numpy(grid_ctx0).to(self.device)
        cur_m = torch.from_numpy(metar_norm).to(self.device)
        cur_mm = torch.from_numpy(metar_mask).to(self.device)
        sm_cur = torch.from_numpy(sat_mask_ctx).to(self.device)
        sm_tgt = torch.from_numpy(sat_mask_fov).to(self.device)
        rm_cur = torch.from_numpy(radar_mask).to(self.device)

        sat_mask_np = sat_mask_fov[0]
        radar_mask_np = radar_mask[0]

        lead_steps = self.cfg.model.lead_steps
        pending: list[Future] = []
        t0_roll = time.perf_counter()

        with ThreadPoolExecutor(max_workers=2) as io_pool:
            for step in range(lead_steps):
                t_step_utc = t0_utc + pd.Timedelta(hours=3 * step)
                lead_h = 3 * (step + 1)
                cerra_valid = t0_utc + pd.Timedelta(hours=lead_h)
                obs_valid = t0_utc + pd.Timedelta(hours=lead_h + 2)

                tf_np, ctx_s, tgt_s, noon_s = _time_and_solar_scalars(t_step_utc)
                tf = torch.from_numpy(tf_np).to(self.device)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
                    pred_g, pred_m = sample_tiled_europe(
                        self.model,
                        cur_g,
                        cur_m,
                        sm_cur,
                        rm_cur,
                        cur_mm,
                        self.static_t,
                        tf,
                        self.lat_t,
                        self.lon_t,
                        ctx_unix_s=ctx_s,
                        tgt_unix_s=tgt_s,
                        noon_unix_s=noon_s,
                        patch_size=self.tile_size,
                        stride=self.stride,
                        n_steps=self.cfg.model.ode_steps,
                        tile_batch_size=self.cfg.model.tile_batch_size,
                        use_residual=True,
                        seed=self.cfg.model.seed + step,
                        landcover_full=self.landcover_t,
                        sat_mask_tgt_full=sm_tgt,
                        radar_mask_tgt_full=rm_cur,
                        solver=self.cfg.model.solver,
                        t_power=self.cfg.model.t_power,
                        patch_dither=self.cfg.model.patch_dither,
                        final_step_shifts=self.cfg.model.final_step_shifts,
                        cerra_delta_scale=self.cerra_delta_scale_t,
                        metar_delta_scale=self.metar_delta_scale_t,
                    )

                pred_g_f = pred_g.float()
                pred_m_f = pred_m.float()
                pred_g_cpu = pred_g_f.cpu().numpy()

                # Dispatch COG warp + deflate + GCS upload concurrently with next GPU rollout step
                pending.append(
                    io_pool.submit(
                        self._export_step_cogs,
                        pred_g_cpu,
                        sat_mask_np,
                        radar_mask_np,
                        cerra_valid,
                        obs_valid,
                        lead_h,
                        out_dir,
                        upload_fn,
                    )
                )

                sm_cur = sm_tgt
                cur_g, cur_m = project_ar_feedback(
                    pred_g_f, pred_m_f, sm_cur, rm_cur, cur_mm, norm_profile=self.norm_profile,
                )
                logger.info("GPU rollout step %d/%d (+%02dh) done", step + 1, lead_steps, lead_h)

            if self.device.type == "cuda":
                torch.cuda.synchronize()
            rollout_sec = time.perf_counter() - t0_roll
            step_records = [fut.result() for fut in pending]

        total_sec = time.perf_counter() - t_start
        manifest = {
            "model": "RegionalFlashJiT3D",
            "run_id": run_id,
            "t0_utc": t0_utc.isoformat(),
            "sensor_utc": sensor_utc.isoformat(),
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "solver": self.cfg.model.solver,
            "ode_steps": self.cfg.model.ode_steps,
            "t_power": self.cfg.model.t_power,
            "tile_size": self.tile_size,
            "stride": self.stride,
            "patch_dither": self.cfg.model.patch_dither,
            "final_step_shifts": self.cfg.model.final_step_shifts,
            "norm_version": self.norm_profile.version,
            "cog_grid": {
                "crs": self.cog_writer.crs,
                "lon_min": self.cog_writer.lon_min,
                "lon_max": self.cog_writer.lon_max,
                "lat_min": self.cog_writer.lat_min,
                "lat_max": self.cog_writer.lat_max,
                "res_deg": self.cog_writer.res_deg,
                "width": self.cog_writer.width,
                "height": self.cog_writer.height,
            },
            "variables": ["radar", "sat_ir11", "t2m", "wind_speed"],
            "rollout_sec": round(rollout_sec, 2),
            "total_sec": round(total_sec, 2),
            "input_meta": input_meta,
            "steps": step_records,
        }
        manifest_text = json.dumps(manifest, indent=2)
        (out_dir / "manifest.json").write_text(manifest_text)

        manifest_uri = None
        if upload_to_gcs and self.gcs is not None:
            manifest_uri = self.gcs.upload_text(
                manifest_text,
                dest_blob=f"{dest_prefix}/manifest.json",
                bucket_name=self.cfg.gcp.dest_bucket,
            )
            # Atomic latest pointer for frontend/tile-server discovery
            self.gcs.upload_text(
                manifest_text,
                dest_blob=f"{self.cfg.gcp.dest_prefix.rstrip('/')}/latest.json",
                bucket_name=self.cfg.gcp.dest_bucket,
            )

        n_cogs = sum(len(s["files"]) for s in step_records)
        logger.info(
            "RegionalFlash GPU job finished: %d COGs in %.1fs (rollout=%.1fs) -> gs://%s/%s/",
            n_cogs, total_sec, rollout_sec, self.cfg.gcp.dest_bucket, dest_prefix,
        )
        return RunSummary(
            run_id=run_id,
            t0_utc=t0_utc.isoformat(),
            sensor_utc=sensor_utc.isoformat(),
            output_prefix=dest_prefix,
            n_cogs=n_cogs,
            rollout_sec=rollout_sec,
            total_sec=total_sec,
            manifest_uri=manifest_uri,
        )
