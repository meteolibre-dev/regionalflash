"""Fast CERRA LCC (1069x1069) -> Regular EPSG:4326 Cloud-Optimized GeoTIFF (COG) exporter.

Reprojects RegionalFlash 5.5 km outputs from CERRA's native Lambert Conformal Conic grid
onto a clean regular `EPSG:4326` grid (matching FlashNet's tile-server & frontend CRS)
using exact analytical projection coordinates, then translates to deflate-compressed COGs
via `rio-cogeo`.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
import tempfile

import numpy as np
from pyproj import Transformer
import rasterio
from rasterio.transform import from_origin
from scipy.ndimage import map_coordinates
import zarr

from regionalflash import config as rf_config

try:
    from rio_cogeo.cogeo import cog_translate
    from rio_cogeo.profiles import cog_profiles
    COG_AVAILABLE = True
except ImportError:
    COG_AVAILABLE = False

logger = logging.getLogger("regionalflash.backend.cog")

# Exact CERRA 5.5 km spherical Lambert Conformal Conic CRS
CERRA_PROJ4 = (
    "+proj=lcc +lat_1=50 +lat_2=50 +lat_0=50 +lon_0=8 "
    "+x_0=0 +y_0=0 +a=6371229 +b=6371229 +units=m +no_defs"
)


class CerraToEpsg4326COGWriter:
    """Precomputes exact `(row, col)` mapping from regular `EPSG:4326` into CERRA LCC `(1069, 1069)`."""

    def __init__(
        self,
        static_zarr: Path,
        lon_min: float = -25.0,
        lon_max: float = 48.0,
        lat_min: float = 28.0,
        lat_max: float = 72.0,
        res_deg: float = 0.05,
    ) -> None:
        self.lon_min = float(lon_min)
        self.lon_max = float(lon_max)
        self.lat_min = float(lat_min)
        self.lat_max = float(lat_max)
        self.res_deg = float(res_deg)

        self.width = int(round((self.lon_max - self.lon_min) / self.res_deg))
        self.height = int(round((self.lat_max - self.lat_min) / self.res_deg))
        # Rasterio north-up affine transform: row 0 = lat_max, col 0 = lon_min
        self.transform = from_origin(self.lon_min, self.lat_max, self.res_deg, self.res_deg)
        self.crs = "EPSG:4326"

        # Derive exact CERRA LCC grid origin & spacing directly from static_5km.zarr corners
        s_root = zarr.open_group(str(static_zarr), mode="r")
        c_lat = np.asarray(s_root["latitude"], dtype=np.float64)
        c_lon = np.asarray(s_root["longitude"], dtype=np.float64)

        tr = Transformer.from_crs("EPSG:4326", CERRA_PROJ4, always_xy=True)
        cx00, cy00 = tr.transform(float(c_lon[0, 0]), float(c_lat[0, 0]))
        cx01, cy01 = tr.transform(float(c_lon[0, -1]), float(c_lat[0, -1]))
        cx10, cy10 = tr.transform(float(c_lon[-1, 0]), float(c_lat[-1, 0]))

        dx = (cx01 - cx00) / float(rf_config.GRID_NX - 1)
        dy = (cy10 - cy00) / float(rf_config.GRID_NY - 1)

        # Target pixel centers in EPSG:4326 (north-up: row 0 is top / lat_max)
        lons_1d = self.lon_min + (np.arange(self.width, dtype=np.float64) + 0.5) * self.res_deg
        lats_1d = self.lat_max - (np.arange(self.height, dtype=np.float64) + 0.5) * self.res_deg
        lon2d, lat2d = np.meshgrid(lons_1d, lats_1d)

        gx, gy = tr.transform(lon2d, lat2d)
        cols = (gx - cx00) / dx
        rows = (gy - cy00) / dy

        self.in_bounds = (
            (rows >= 0.0) & (rows <= rf_config.GRID_NY - 1.0) &
            (cols >= 0.0) & (cols <= rf_config.GRID_NX - 1.0)
        )
        self.coords = np.stack([rows.astype(np.float32), cols.astype(np.float32)], axis=0)
        logger.info(
            "Initialized CERRA LCC -> EPSG:4326 COG reprojector: %dx%d (%.3f°), in-bounds=%.1f%%, dx=%.1fm, dy=%.1fm",
            self.width, self.height, self.res_deg, 100.0 * float(self.in_bounds.mean()), dx, dy,
        )

    def warp_to_epsg4326(
        self,
        field_cerra: np.ndarray,
        valid_mask_cerra: np.ndarray | None = None,
        order: int = 1,
    ) -> np.ndarray:
        """Warp `(1069, 1069)` CERRA LCC field -> `(height, width)` north-up `EPSG:4326` float32."""
        arr = np.asarray(field_cerra, dtype=np.float32)
        if valid_mask_cerra is not None:
            m_src = (np.asarray(valid_mask_cerra) > 0.5).astype(np.float32)
            # Fill invalid source pixels with local valid mean before bilinear warp to prevent NaN/zero edge bleed
            valid_src = (m_src > 0.5) & np.isfinite(arr)
            fill_v = float(arr[valid_src].mean()) if valid_src.any() else 0.0
            arr_clean = np.where(valid_src, arr, fill_v).astype(np.float32)
            warped = map_coordinates(arr_clean, self.coords, order=order, mode="nearest").astype(np.float32)
            m_dst = map_coordinates(m_src, self.coords, order=0, mode="constant", cval=0.0) > 0.5
            keep = self.in_bounds & m_dst
            warped = np.where(keep, warped, np.nan).astype(np.float32)
        else:
            fin = np.isfinite(arr)
            fill_v = float(arr[fin].mean()) if fin.any() else 0.0
            arr_clean = np.where(fin, arr, fill_v).astype(np.float32)
            warped = map_coordinates(arr_clean, self.coords, order=order, mode="nearest").astype(np.float32)
            warped = np.where(self.in_bounds, warped, np.nan).astype(np.float32)
        return warped

    def write_cog(
        self,
        field_cerra: np.ndarray,
        out_path: str | Path,
        valid_mask_cerra: np.ndarray | None = None,
        min_keep_value: float | None = None,
        tags: dict[str, str] | None = None,
    ) -> Path:
        """Warp CERRA field to `EPSG:4326`, write GeoTIFF, and convert to Cloud-Optimized GeoTIFF."""
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)

        grid = self.warp_to_epsg4326(field_cerra, valid_mask_cerra=valid_mask_cerra, order=1)
        if min_keep_value is not None:
            grid = np.where(np.isfinite(grid) & (grid >= min_keep_value), grid, np.nan).astype(np.float32)

        raw_tif = out.with_name(out.name + ".raw.tif")
        with rasterio.open(
            raw_tif,
            "w",
            driver="GTiff",
            height=self.height,
            width=self.width,
            count=1,
            dtype="float32",
            crs=self.crs,
            transform=self.transform,
            nodata=np.nan,
            compress="deflate",
            tiled=True,
            blockxsize=256,
            blockysize=256,
        ) as dst:
            dst.write(grid, 1)
            if tags:
                dst.update_tags(**tags)

        if COG_AVAILABLE:
            tmp_cog = Path(tempfile.gettempdir()) / f"cog_{os.getpid()}_{out.name}"
            try:
                profile = cog_profiles.get("deflate")
                profile.update({"blockxsize": 256, "blockysize": 256, "predictor": 3})
                gdal_cfg = {
                    "GDAL_NUM_THREADS": "ALL_CPUS",
                    "GDAL_TIFF_INTERNAL_MASK": "YES",
                    "COMPRESS_OVERVIEW": "DEFLATE",
                }
                cog_translate(
                    str(raw_tif),
                    str(tmp_cog),
                    profile,
                    config=gdal_cfg,
                    resampling="bilinear",
                    quiet=True,
                )
                raw_tif.unlink(missing_ok=True)
                tmp_cog.replace(out)
            except Exception:
                logger.exception("COG translation failed for %s; keeping tiled GeoTIFF", out.name)
                tmp_cog.unlink(missing_ok=True)
                raw_tif.replace(out)
        else:
            raw_tif.replace(out)

        return out
