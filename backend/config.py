"""Configuration for RegionalFlash GCP production ingest & Cloud Run GPU inference."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from pydantic import BaseModel

_env_path = Path(__file__).parent / ".env"
if _env_path.exists():
    load_dotenv(_env_path)


class GCPConfig(BaseModel):
    project_id: Optional[str] = "meteoforecast"
    source_bucket: str = "eumetsat_mtg_preprocess"
    source_prefix: str = "regionalflash/inputs"
    assets_prefix: str = "regionalflash/assets"
    dest_bucket: str = "inference_result_flashedges_forecast"
    dest_prefix: str = "forecasts"
    credentials_path: Optional[str] = None


class ModelConfig(BaseModel):
    model_gcs_path: str = (
        "gs://eumetsat_mtg_preprocess/regionalflash/assets/"
        "jit3d_W1024_D12_LC_v3_8yr_convgru_512_joint_ep12_last_ema_bf16.safetensors"
    )
    model_config_gcs_path: str = (
        "gs://eumetsat_mtg_preprocess/regionalflash/assets/"
        "jit3d_W1024_D12_LC_v3_8yr_convgru_512_joint_ep12_last_config.json"
    )
    model_path: str = "/tmp/regionalflash_cache/model_ema_bf16.safetensors"
    model_config_path: str = "/tmp/regionalflash_cache/model_config.json"
    solver: str = "heun"
    ode_steps: int = 11
    t_power: float = 1.0
    lead_steps: int = 16  # 16 x 3h = 48h
    tile_batch_size: int = 9
    stride: int = 0  # 0 = auto (~3/4 of tile_size shifted off multiples of patch_xy)
    patch_dither: bool = True
    final_step_shifts: int = 2  # 1, 2 (+1 NFE diagonal half-patch), or 4 (+3 NFEs 2x2)
    seed: int = 42


class COGConfig(BaseModel):
    """Regular EPSG:4326 full-CERRA output grid for Cloud-Optimized GeoTIFFs."""
    lon_min: float = -58.5
    lon_max: float = 74.5
    lat_min: float = 20.0
    lat_max: float = 75.5
    res_deg: float = 0.05  # ~5.5 km at mid-latitudes (1110 x 2660 px)


class CacheConfig(BaseModel):
    cache_dir: str = "/tmp/regionalflash_cache"


class Config(BaseModel):
    gcp: GCPConfig = GCPConfig()
    model: ModelConfig = ModelConfig()
    cog: COGConfig = COGConfig()
    cache: CacheConfig = CacheConfig()
    log_level: str = "INFO"

    @classmethod
    def from_env(cls) -> "Config":
        return cls(
            gcp=GCPConfig(
                project_id=os.getenv("GCP_PROJECT_ID", "meteoforecast"),
                source_bucket=os.getenv("GCP_SOURCE_BUCKET", "eumetsat_mtg_preprocess"),
                source_prefix=os.getenv("GCP_SOURCE_PREFIX", "regionalflash/inputs"),
                assets_prefix=os.getenv("GCP_ASSETS_PREFIX", "regionalflash/assets"),
                dest_bucket=os.getenv("GCP_DEST_BUCKET", "inference_result_flashedges_forecast"),
                dest_prefix=os.getenv("GCP_DEST_PREFIX", "forecasts"),
                credentials_path=os.getenv("GCP_CREDENTIALS_PATH"),
            ),
            model=ModelConfig(
                model_gcs_path=os.getenv(
                    "MODEL_GCS_PATH",
                    "gs://eumetsat_mtg_preprocess/regionalflash/assets/"
                    "jit3d_W1024_D12_LC_v3_8yr_convgru_512_joint_ep12_last_ema_bf16.safetensors",
                ),
                model_config_gcs_path=os.getenv(
                    "MODEL_CONFIG_GCS_PATH",
                    "gs://eumetsat_mtg_preprocess/regionalflash/assets/"
                    "jit3d_W1024_D12_LC_v3_8yr_convgru_512_joint_ep12_last_config.json",
                ),
                model_path=os.getenv("MODEL_PATH", "/tmp/regionalflash_cache/model_ema_bf16.safetensors"),
                model_config_path=os.getenv("MODEL_CONFIG_PATH", "/tmp/regionalflash_cache/model_config.json"),
                solver=os.getenv("SOLVER", "heun"),
                ode_steps=int(os.getenv("ODE_STEPS", "11")),
                t_power=float(os.getenv("T_POWER", "1.0")),
                lead_steps=int(os.getenv("LEAD_STEPS", "16")),
                tile_batch_size=int(os.getenv("TILE_BATCH_SIZE", "9")),
                stride=int(os.getenv("TILE_STRIDE", "0")),
                patch_dither=os.getenv("PATCH_DITHER", "true").strip().lower() not in ("0", "false", "no"),
                final_step_shifts=int(os.getenv("FINAL_STEP_SHIFTS", "2")),
                seed=int(os.getenv("SEED", "42")),
            ),
            cog=COGConfig(
                lon_min=float(os.getenv("COG_LON_MIN", "-58.5")),
                lon_max=float(os.getenv("COG_LON_MAX", "74.5")),
                lat_min=float(os.getenv("COG_LAT_MIN", "20.0")),
                lat_max=float(os.getenv("COG_LAT_MAX", "75.5")),
                res_deg=float(os.getenv("COG_RES_DEG", "0.05")),
            ),
            cache=CacheConfig(
                cache_dir=os.getenv("CACHE_DIR", "/tmp/regionalflash_cache"),
            ),
            log_level=os.getenv("LOG_LEVEL", "INFO"),
        )


_config: Optional[Config] = None


def get_config() -> Config:
    global _config
    if _config is None:
        _config = Config.from_env()
    return _config
