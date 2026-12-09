"""Live `t0 + 2h` European observation ingester for RegionalFlash production inference.

Fetches & projects live observations onto the exact 5.5 km CERRA (1069x1069) grid in
canonical normalized & masked format matching `regionalflash/dataset.py`:
  1. **EUMETNET OPERA Radar (`DBZH`)**: live 1 km European composite from the official
     EUMETNET Open Radar Data (ORD) 24h S3 store (no auth required), with fallback to
     nearby 5-min slots and the CloudFerro historical archive.
  2. **European METAR Airports**: live reports from Iowa Environmental Mesonet (IEM ASOS)
     snapped within `[-35 min, +10 min]` of `t_sensor = t0 + 2h` and mapped to CERRA pixels
     via cached `cKDTree`.
  3. **Meteosat 11-Band Satellite (optional EUMETSAT Data Store via `eumdac` + `satpy`)**:
     if EUMETSAT credentials (`EUMETSAT_CONSUMER_KEY` / `EUMETSAT_CONSUMER_SECRET`) and
     `eumdac`/`satpy` are available, fetches live SEVIRI HRIT/NetCDF; otherwise cleanly
     returns neutral zeros with `sat_mask_ctx = 0` alongside the analytical Meteosat 0°E
     geostationary FOV mask (`sat_mask_fov`) so the model still generates full 11-band
     satellite forecasts on rollout steps.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import io
import logging
import os
from pathlib import Path
import time

import h5py
import numcodecs
import numpy as np
import pandas as pd
from pyproj import Transformer
import requests
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
import zarr

from . import config
from .dataset import DEFAULT_NORM_VERSION, get_norm_profile
from .metar import IEM_ASOS_URL, IEM_FIELDS, _latlon_to_xyz, _parse_iem_text

log = logging.getLogger("regionalflash.live_obs")

OPERA_LIVE_S3_BASE = "https://object-store.os-api.cci1.ecmwf.int/openradar-24h-backup"
OPERA_ARCHIVE_S3_BASE = "https://s3.waw3-1.cloudferro.com/openradar-archive"
SATWEAVE_LIVE_BASE = "https://storage.googleapis.com/satweave_1/zarr/2026_to_present"
SATWEAVE_ARCHIVE_BASE = "https://storage.googleapis.com/satweave_1/zarr/2016_to_2025/mosaic.zarr"
SATWEAVE_EPOCH = pd.Timestamp("2016-01-01 00:00:00", tz="UTC")
REFLECTANCE_BANDS = ["mosaic_640_nm", "mosaic_863_nm", "mosaic_1610_nm"]
IR_BANDS = [
    "mosaic_3830_nm", "mosaic_6200_nm", "mosaic_7330_nm", "mosaic_8590_nm",
    "mosaic_9620_nm", "mosaic_11200_nm", "mosaic_12400_nm", "mosaic_13300_nm",
]
SAT_BANDS = REFLECTANCE_BANDS + IR_BANDS
EARTH_RADIUS_KM = 6371.0088
_ZSTD = numcodecs.Zstd()


def _build_satweave_to_cerra_coords(static_zarr: Path) -> np.ndarray:
    s = zarr.open_group(str(static_zarr), mode="r")
    lat = np.asarray(s["latitude"], dtype=np.float64)
    lon = np.asarray(s["longitude"], dtype=np.float64) % 360.0
    rows = ((90.0 - lat) * 10.0).astype(np.float32)
    cols = (lon * 10.0).astype(np.float32)
    return np.stack([rows, cols], axis=0)


def _warp_band(grid_2d: np.ndarray, coords: np.ndarray, order: int = 1) -> np.ndarray:
    padded = np.concatenate([grid_2d, grid_2d[:, :1]], axis=1)
    return map_coordinates(padded, coords, order=order, mode="nearest")


def _make_session(pool_size: int = 16) -> requests.Session:
    s = requests.Session()
    adapter = requests.adapters.HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size)
    s.mount("https://", adapter)
    s.headers.update({"User-Agent": "RegionalFlash-LiveObs/1.0"})
    return s


def meteosat_fov_mask(static_zarr: Path, max_zenith_deg: float = 80.0) -> np.ndarray:
    """Analytical Meteosat 0°E geostationary field-of-view mask `(1, 1069, 1069)` float32."""
    s = zarr.open_group(str(static_zarr), mode="r")
    lat = np.deg2rad(np.asarray(s["latitude"], dtype=np.float64))
    lon = np.deg2rad(np.asarray(s["longitude"], dtype=np.float64))

    # Satellite at (lat=0, lon=0, altitude ~35786 km, R_e ~6371 km -> r_ratio = 6.616)
    r_ratio = 42164.0 / 6371.0
    cos_gamma = np.cos(lat) * np.cos(lon)
    # Viewing zenith angle at surface point
    sin_gamma = np.sqrt(np.clip(1.0 - cos_gamma**2, 0.0, 1.0))
    # tan(zenith) = sin(gamma) / (cos(gamma) - 1/r_ratio)
    denom = cos_gamma - (1.0 / r_ratio)
    zen_deg = np.where(denom > 0.0, np.rad2deg(np.arctan2(sin_gamma, denom)), 90.0)
    mask = (zen_deg <= max_zenith_deg).astype(np.float32)
    return mask[None, :, :]


# ==============================================================================
# 1. Live EUMETNET OPERA Radar (`DBZH`) -> CERRA 5.5 km (1069x1069)
# ==============================================================================

def _opera_live_url(ts: pd.Timestamp) -> str:
    y, m, d, hhmm = ts.strftime("%Y"), ts.strftime("%m"), ts.strftime("%d"), ts.strftime("%H%M")
    return f"{OPERA_LIVE_S3_BASE}/{y}/{m}/{d}/OPERA/COMP/OPERA@{y}{m}{d}T{hhmm}@0@DBZH.h5"


def _opera_archive_url(ts: pd.Timestamp) -> str:
    y, m, d, hhmm = ts.strftime("%Y"), ts.strftime("%m"), ts.strftime("%d"), ts.strftime("%H%M")
    return f"{OPERA_ARCHIVE_S3_BASE}/{y}/{m}/{d}/OPERA/COMP/OPERA@{y}{m}{d}T{hhmm}@0@DBZH_QIND.h5"


def _fetch_opera_h5_bytes(session: requests.Session, ts_sensor: pd.Timestamp) -> tuple[bytes | None, pd.Timestamp | None, str]:
    """Fetch live OPERA composite HDF5 near `ts_sensor` (checks live 24h S3 first, then archive)."""
    for delta_min in (0, -5, 5, -10, 10, -15, 15, -20, -30):
        t_try = ts_sensor + pd.Timedelta(minutes=delta_min)
        for src_name, url in (("ord_live", _opera_live_url(t_try)), ("cloudferro_archive", _opera_archive_url(t_try))):
            try:
                r = session.get(url, timeout=25)
                if r.status_code == 200 and len(r.content) > 4096:
                    return r.content, t_try, src_name
            except Exception:
                continue
    return None, None, "missing"


def _build_or_load_opera_coords(
    where_attrs: dict,
    static_zarr: Path,
    cache_dir: Path,
) -> np.ndarray:
    """Compute or load cached `(2, 1069, 1069)` floating-point `(row, col)` into OPERA grid."""
    projdef = where_attrs["projdef"].decode() if isinstance(where_attrs["projdef"], bytes) else str(where_attrs["projdef"])
    xscale = float(where_attrs["xscale"])
    yscale = float(where_attrs["yscale"])
    ul_lat = float(where_attrs["UL_lat"])
    ul_lon = float(where_attrs["UL_lon"])
    xsize = int(where_attrs.get("xsize", 0))
    ysize = int(where_attrs.get("ysize", 0))

    cache_key = f"opera_coords_{ysize}x{xsize}_{int(xscale)}m.npz"
    cache_path = cache_dir / cache_key
    if cache_path.exists():
        z = np.load(cache_path)
        if str(z["projdef"]) == projdef and abs(float(z["ul_lat"]) - ul_lat) < 1e-4 and abs(float(z["ul_lon"]) - ul_lon) < 1e-4:
            return z["coords"]

    s = zarr.open_group(str(static_zarr), mode="r")
    lat = np.asarray(s["latitude"], dtype=np.float64)
    lon = np.asarray(s["longitude"], dtype=np.float64)

    tr = Transformer.from_crs("EPSG:4326", projdef, always_xy=True)
    ul_x, ul_y = tr.transform(ul_lon, ul_lat)
    gx, gy = tr.transform(lon, lat)
    cols = ((gx - ul_x) / xscale).astype(np.float32)
    rows = ((ul_y - gy) / yscale).astype(np.float32)
    coords = np.stack([rows, cols], axis=0)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, coords=coords, projdef=projdef, ul_lat=ul_lat, ul_lon=ul_lon)
    return coords


def fetch_live_opera_radar(
    ts_sensor_utc: pd.Timestamp,
    static_zarr: Path,
    cache_dir: Path,
    session: requests.Session | None = None,
    norm_version: str = DEFAULT_NORM_VERSION,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Fetch live OPERA European radar at `ts_sensor_utc` and project to CERRA `(1, 1069, 1069)`.

    Returns `(radar_phys_dbz, radar_norm, radar_mask, meta)`.
    """
    t0 = time.time()
    sess = session or _make_session()
    raw_bytes, matched_ts, source = _fetch_opera_h5_bytes(sess, ts_sensor_utc)

    if raw_bytes is None:
        log.warning("No OPERA radar file found near %s; returning zero radar + empty mask", ts_sensor_utc)
        z = np.zeros((1, config.GRID_NY, config.GRID_NX), dtype=np.float32)
        return z, z, z, {"source": "missing", "matched_utc": None, "valid_frac": 0.0, "sec": round(time.time() - t0, 2)}

    with h5py.File(io.BytesIO(raw_bytes), "r") as f:
        where_attrs = dict(f["where"].attrs)
        dbz = f["dataset1/data1/data"][...]
        # Live CIRRUS HDF5 stores nodata/undetect in dataset1/data1/what; archive used dataset1/what
        what_d = dict(f["dataset1/data1/what"].attrs) if "what" in f["dataset1/data1"] else {}
        what_g = dict(f["dataset1/what"].attrs) if "what" in f["dataset1"] else {}
        nodata = float(what_d.get("nodata", what_g.get("nodata", -9999000.0)))
        undetect = float(what_d.get("undetect", what_g.get("undetect", -8888000.0)))
        gain = float(what_d.get("gain", what_g.get("gain", 1.0)))
        offset = float(what_d.get("offset", what_g.get("offset", 0.0)))

    coords = _build_or_load_opera_coords(where_attrs, static_zarr, cache_dir)

    valid = (dbz != nodata) & np.isfinite(dbz)
    dbz_phys = dbz * gain + offset
    dbz_clean = np.where(~valid, 0.0, np.where(dbz == undetect, 0.0, np.clip(dbz_phys, 0.0, 75.0))).astype(np.float32)
    mask_clean = valid.astype(np.float32)

    dbz_5km = map_coordinates(dbz_clean, coords, order=1, mode="constant", cval=0.0).astype(np.float32)
    mask_5km = (map_coordinates(mask_clean, coords, order=0, mode="constant", cval=0.0) > 0.5).astype(np.float32)
    dbz_5km = np.where(mask_5km > 0.5, np.clip(dbz_5km, 0.0, 75.0), 0.0).astype(np.float32)

    radar_phys = dbz_5km[None, :, :]
    radar_mask = mask_5km[None, :, :]
    norm_prof = get_norm_profile(norm_version)
    radar_norm = norm_prof.normalize_radar(radar_phys, radar_mask)

    valid_bool = mask_5km > 0.5
    echo_bool = valid_bool & (dbz_5km >= 5.0)
    meta = {
        "source": source,
        "requested_utc": ts_sensor_utc.isoformat(),
        "matched_utc": matched_ts.isoformat() if matched_ts is not None else None,
        "valid_frac": round(float(valid_bool.mean()), 4),
        "echo_gt5dbz_frac": round(float(echo_bool.mean()), 4),
        "max_dbz": round(float(dbz_5km[valid_bool].max()), 2) if valid_bool.any() else 0.0,
        "sec": round(time.time() - t0, 2),
    }
    log.info(
        "Ingested live OPERA radar (%s @ %s) in %.1fs | valid=%.1f%%, echo>=5dBZ=%.2f%%, max=%.1f dBZ",
        source, matched_ts.strftime("%Y-%m-%d %H:%M UTC") if matched_ts else "None",
        meta["sec"], 100.0 * meta["valid_frac"], 100.0 * meta["echo_gt5dbz_frac"], meta["max_dbz"],
    )
    return radar_phys, radar_norm, radar_mask, meta


# ==============================================================================
# 2. Live European METAR (IEM ASOS) -> CERRA 5.5 km (6, 1069, 1069)
# ==============================================================================

def _build_cerra_tree(static_zarr: Path) -> tuple[cKDTree, float, float, float, float]:
    s = zarr.open_group(str(static_zarr), mode="r")
    lat = np.asarray(s["latitude"], dtype=np.float64)
    lon = np.asarray(s["longitude"], dtype=np.float64)
    tree = cKDTree(_latlon_to_xyz(lat.ravel(), lon.ravel()))
    return tree, float(lat.min()), float(lat.max()), float(lon.min()), float(lon.max())


def fetch_live_metar(
    ts_sensor_utc: pd.Timestamp,
    static_zarr: Path,
    session: requests.Session | None = None,
    window_before_min: int = 35,
    window_after_min: int = 10,
    norm_version: str = DEFAULT_NORM_VERSION,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Fetch live European METAR reports near `ts_sensor_utc` and rasterize to `(6, 1069, 1069)`.

    Returns `(metar_norm, metar_mask, meta)` matching `dataset._MetarIndex.rasterize_patch` exactly.
    """
    t0 = time.time()
    sess = session or _make_session()
    tree, lat_min, lat_max, lon_min, lon_max = _build_cerra_tree(static_zarr)

    t_start = ts_sensor_utc - pd.Timedelta(minutes=window_before_min)
    t_end = ts_sensor_utc + pd.Timedelta(minutes=window_after_min)
    params = [
        ("tz", "UTC"),
        ("year1", str(t_start.year)), ("month1", str(t_start.month)), ("day1", str(t_start.day)),
        ("hour1", str(t_start.hour)), ("minute1", str(t_start.minute)),
        ("year2", str(t_end.year)), ("month2", str(t_end.month)), ("day2", str(t_end.day)),
        ("hour2", str(t_end.hour)), ("minute2", str(t_end.minute)),
        ("format", "comma"), ("latlon", "yes"), ("direct", "no"),
        ("report_type", "1"), ("report_type", "2"),
    ] + [("data", f) for f in IEM_FIELDS]

    out = np.zeros((6, config.GRID_NY, config.GRID_NX), dtype=np.float32)
    mask = np.zeros((6, config.GRID_NY, config.GRID_NX), dtype=bool)

    text = None
    for attempt in range(1, 5):
        try:
            r = sess.get(IEM_ASOS_URL, params=params, timeout=45)
            r.raise_for_status()
            text = r.text
            break
        except Exception as e:
            log.warning("IEM METAR fetch retry %d (%s)", attempt, e)
            time.sleep(2 * attempt)

    if not text:
        log.warning("Live METAR fetch failed; returning empty METAR grid")
        return out, mask, {"source": "missing", "n_stations": 0, "sec": round(time.time() - t0, 2)}

    df = _parse_iem_text(text, lat_min, lat_max, lon_min, lon_max)
    if df.empty:
        log.warning("Live METAR returned 0 stations in CERRA bbox for %s", ts_sensor_utc)
        return out, mask, {"source": "iem_asos", "n_stations": 0, "sec": round(time.time() - t0, 2)}

    # Keep latest report per station within the snap window
    df = df.sort_values("valid_utc").drop_duplicates(subset=["station"], keep="last").reset_index(drop=True)

    st_xyz = _latlon_to_xyz(df["lat"].to_numpy(dtype=np.float64), df["lon"].to_numpy(dtype=np.float64))
    dists, flat_idx = tree.query(st_xyz, workers=-1)
    in_grid = (dists * EARTH_RADIUS_KM) <= 5.5
    df = df[in_grid].reset_index(drop=True)
    flat_idx = flat_idx[in_grid]

    ys = (flat_idx // config.GRID_NX).astype(np.int32)
    xs = (flat_idx % config.GRID_NX).astype(np.int32)

    mslp_anom = df["mslp"].to_numpy(dtype=np.float32) - 1013.25
    p01_raw = df["p01m"].to_numpy(dtype=np.float32)
    p01_log = np.where(np.isfinite(p01_raw), np.log1p(np.clip(p01_raw, 0.0, 100.0)), np.nan).astype(np.float32)

    vals = np.stack(
        [
            df["tmpc"].to_numpy(dtype=np.float32),
            df["dwpc"].to_numpy(dtype=np.float32),
            mslp_anom,
            df["u10"].to_numpy(dtype=np.float32),
            df["v10"].to_numpy(dtype=np.float32),
            p01_log,
        ],
        axis=-1,
    )  # (N_st, 6)
    fin = np.isfinite(vals)
    norm_prof = get_norm_profile(norm_version)
    v_norm = norm_prof.normalize_metar(vals)

    for c in range(6):
        mc = fin[:, c]
        if np.any(mc):
            out[c, ys[mc], xs[mc]] = v_norm[mc, c]
            mask[c, ys[mc], xs[mc]] = True

    n_any = int(mask.any(axis=0).sum())
    n_t2m = int(mask[0].sum())
    meta = {
        "source": "iem_asos",
        "requested_utc": ts_sensor_utc.isoformat(),
        "window_utc": [t_start.isoformat(), t_end.isoformat()],
        "n_stations_grid": n_any,
        "n_stations_t2m": n_t2m,
        "n_stations_wind": int(mask[3].sum()),
        "n_stations_mslp": int(mask[2].sum()),
        "sec": round(time.time() - t0, 2),
    }
    log.info(
        "Ingested live METAR (IEM @ %s) in %.1fs | %d airport pixels (T2m=%d, wind=%d, MSLP=%d)",
        ts_sensor_utc.strftime("%Y-%m-%d %H:%M UTC"), meta["sec"],
        n_any, n_t2m, meta["n_stations_wind"], meta["n_stations_mslp"],
    )
    return out, mask, meta


# ==============================================================================
# 3. Live 11-Band Satellite: Google SatWeave Live GCS (Primary, No Auth!)
#    + Optional EUMETSAT SEVIRI & Zero-Context Fallbacks
# ==============================================================================

def _fetch_satweave_live_band(session: requests.Session, base_url: str, band: str, chunk_suffix: str) -> np.ndarray | None:
    url = f"{base_url}/{band}/{chunk_suffix}"
    for attempt in range(1, 5):
        try:
            r = session.get(url, timeout=45)
            if r.status_code == 200:
                buf = _ZSTD.decode(r.content)
                return np.frombuffer(buf, dtype="<f4").reshape(1801, 3600)
            if r.status_code == 404:
                return None
        except Exception:
            if attempt < 4:
                time.sleep(1.5 * attempt)
    return None


def _try_fetch_satweave(
    ts_sensor_utc: pd.Timestamp,
    static_zarr: Path,
    session: requests.Session,
    norm_version: str = DEFAULT_NORM_VERSION,
) -> tuple[np.ndarray, np.ndarray, dict] | None:
    """Fetch exact 11-band SatWeave frame from `gs://satweave_1/zarr/2026_to_present/` (or 2016_to_2025)."""
    t0 = time.time()
    matched_ts: pd.Timestamp | None = None
    base_url: str | None = None
    chunk_suffix: str | None = None
    source = ""

    if ts_sensor_utc.year >= 2026:
        # Hourly operational stream (`YYYYMMDDTHHMMSS/mosaic.zarr/{band}/c/0/0/0`) with atomic `success` marker
        for dh in (0, -1, 1, -2):
            t_try = ts_sensor_utc.floor("h") + pd.Timedelta(hours=dh)
            stamp = t_try.strftime("%Y%m%dT%H%M%S")
            try:
                r = session.head(f"{SATWEAVE_LIVE_BASE}/{stamp}/success", timeout=10)
                if r.status_code == 200:
                    matched_ts = t_try
                    base_url = f"{SATWEAVE_LIVE_BASE}/{stamp}/mosaic.zarr"
                    chunk_suffix = "c/0/0/0"
                    source = "satweave_live_gcs"
                    break
            except Exception:
                continue
    else:
        t_idx = int((ts_sensor_utc - SATWEAVE_EPOCH).total_seconds() // 1800)
        matched_ts = ts_sensor_utc
        base_url = SATWEAVE_ARCHIVE_BASE
        chunk_suffix = f"c/{t_idx}/0/0"
        source = "satweave_archive_gcs"

    if base_url is None or chunk_suffix is None or matched_ts is None:
        return None

    coords = _build_satweave_to_cerra_coords(static_zarr)

    def _dl(band: str) -> tuple[str, np.ndarray | None]:
        return band, _fetch_satweave_live_band(session, base_url, band, chunk_suffix)

    with ThreadPoolExecutor(max_workers=len(SAT_BANDS)) as ex:
        raw_map = dict(ex.map(_dl, SAT_BANDS))

    ir11 = raw_map.get("mosaic_11200_nm")
    if ir11 is None:
        return None

    valid_global = np.isfinite(ir11).astype(np.float32)
    valid_5km = _warp_band(valid_global, coords, order=0) > 0.5
    sat_mask = valid_5km.astype(np.float32)[None, :, :]
    sat_phys = np.zeros((len(SAT_BANDS), config.GRID_NY, config.GRID_NX), dtype=np.float32)

    for bi, band in enumerate(SAT_BANDS):
        raw = raw_map.get(band)
        if raw is None:
            continue
        if band in REFLECTANCE_BANDS:
            clean = np.where(np.isfinite(raw), np.clip(raw, 0.0, 120.0), 0.0).astype(np.float32)
            warped = _warp_band(clean, coords, order=1)
            sat_phys[bi] = np.where(valid_5km, np.clip(warped, 0.0, 120.0), 0.0)
        else:
            fin = np.isfinite(raw)
            fill_v = float(raw[fin].mean()) if fin.any() else 260.0
            clean = np.where(fin, raw - 273.15, fill_v - 273.15).astype(np.float32)
            warped = _warp_band(clean, coords, order=1)
            sat_phys[bi] = np.where(valid_5km, np.clip(warped, -120.0, 80.0), 0.0)

    norm_prof = get_norm_profile(norm_version)
    sat_norm = norm_prof.normalize_sat(sat_phys, sat_mask)

    ir11_c = sat_phys[8][valid_5km]
    meta = {
        "source": source,
        "requested_utc": ts_sensor_utc.isoformat(),
        "matched_utc": matched_ts.isoformat(),
        "valid_frac": round(float(valid_5km.mean()), 4),
        "ir11_min_c": round(float(ir11_c.min()), 1) if ir11_c.size else None,
        "ir11_mean_c": round(float(ir11_c.mean()), 1) if ir11_c.size else None,
        "ir11_max_c": round(float(ir11_c.max()), 1) if ir11_c.size else None,
        "sec": round(time.time() - t0, 2),
    }
    log.info(
        "Ingested live SatWeave 11-band (%s @ %s) in %.1fs | valid=%.1f%%, IR11=[%.1f..%.1f]°C (mean=%.1f°C)",
        source, matched_ts.strftime("%Y-%m-%d %H:%M UTC"), meta["sec"],
        100.0 * meta["valid_frac"], meta["ir11_min_c"] or 0.0, meta["ir11_max_c"] or 0.0, meta["ir11_mean_c"] or 0.0,
    )
    return sat_norm, sat_mask, meta


def fetch_live_satellite(
    ts_sensor_utc: pd.Timestamp,
    static_zarr: Path,
    cache_dir: Path,
    eumetsat_key: str | None = None,
    eumetsat_secret: str | None = None,
    session: requests.Session | None = None,
    norm_version: str = DEFAULT_NORM_VERSION,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Fetch live 11-band satellite directly from Google SatWeave (`gs://satweave_1/zarr/2026_to_present/`).

    Falls back to EUMETSAT Data Store HRSEVIRI (if credentials + `eumdac`/`satpy` are available),
    or neutral zeros (`sat_mask_ctx = 0`) + analytical Meteosat FOV mask if both are unavailable.

    Returns `(sat_norm (11,H,W), sat_mask_ctx (1,H,W), sat_mask_fov (1,H,W), meta)`.
    """
    t0 = time.time()
    sess = session or _make_session()

    sw = _try_fetch_satweave(ts_sensor_utc, static_zarr, sess, norm_version=norm_version)
    if sw is not None:
        sat_norm, sat_mask, meta = sw
        return sat_norm, sat_mask, sat_mask, meta

    fov_mask = meteosat_fov_mask(static_zarr)
    sat_zero = np.zeros((11, config.GRID_NY, config.GRID_NX), dtype=np.float32)
    mask_zero = np.zeros((1, config.GRID_NY, config.GRID_NX), dtype=np.float32)

    key = eumetsat_key or os.environ.get("EUMETSAT_CONSUMER_KEY")
    secret = eumetsat_secret or os.environ.get("EUMETSAT_CONSUMER_SECRET")
    if not key or not secret:
        log.warning(
            "SatWeave live frame unavailable for %s and no EUMETSAT credentials set; "
            "falling back to sat_mask_ctx=0 with analytical FOV (%.1f%%).",
            ts_sensor_utc, 100.0 * float(fov_mask.mean()),
        )
        return sat_zero, mask_zero, fov_mask, {
            "source": "none_zero_ctx",
            "fov_frac": round(float(fov_mask.mean()), 4),
            "sec": round(time.time() - t0, 2),
        }

    try:
        import eumdac  # type: ignore
        from pyresample import geometry  # type: ignore
        from satpy import Scene  # type: ignore
        import zipfile
    except ImportError as e:
        log.warning(
            "EUMETSAT credentials set but optional deps (`eumdac`, `satpy`, `pyresample`) not installed (%s); "
            "falling back to sat_mask_ctx=0.",
            e,
        )
        return sat_zero, mask_zero, fov_mask, {
            "source": "missing_deps_fallback",
            "fov_frac": round(float(fov_mask.mean()), 4),
            "sec": round(time.time() - t0, 2),
        }

    # Exact 1-to-1 Meteosat SEVIRI band mapping matching `sat_satweave.py`
    seviri_bands = [
        ("VIS006", True), ("VIS008", True), ("IR_016", True),
        ("IR_039", False), ("WV_062", False), ("WV_073", False),
        ("IR_087", False), ("IR_097", False), ("IR_108", False),
        ("IR_120", False), ("IR_134", False),
    ]

    token = eumdac.AccessToken((key, secret))
    ds_api = eumdac.DataStore(token)
    col = ds_api.get_collection("EO:EUM:DAT:MSG:HRSEVIRI")
    dt_start = (ts_sensor_utc - pd.Timedelta(minutes=20)).to_pydatetime()
    dt_end = (ts_sensor_utc + pd.Timedelta(minutes=10)).to_pydatetime()
    products = list(col.search(dtstart=dt_start, dtend=dt_end))
    if not products:
        log.warning("No EUMETSAT HRSEVIRI product found near %s; falling back to sat_mask_ctx=0", ts_sensor_utc)
        return sat_zero, mask_zero, fov_mask, {"source": "eumetsat_not_found", "sec": round(time.time() - t0, 2)}

    prod = products[0]
    tmp_dir = cache_dir / "eumetsat_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    zip_path = tmp_dir / f"{prod._id}.zip"
    with prod.open() as fsrc, open(zip_path, "wb") as fdst:
        fdst.write(fsrc.read())

    nat_files: list[str] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for name in zf.namelist():
            if name.endswith(".nat"):
                zf.extract(name, tmp_dir)
                nat_files.append(str(tmp_dir / name))

    s_root = zarr.open_group(str(static_zarr), mode="r")
    cerra_lat = np.asarray(s_root["latitude"], dtype=np.float64)
    cerra_lon = np.asarray(s_root["longitude"], dtype=np.float64)
    cerra_swath = geometry.SwathDefinition(lons=cerra_lon, lats=cerra_lat)

    scn = Scene(reader="seviri_l1b_native", filenames=nat_files)
    band_names = [b for b, _ in seviri_bands]
    scn.load(band_names)
    scn_res = scn.resample(cerra_swath, resampler="nearest", radius_of_influence=20000)

    sat_phys = np.zeros((11, config.GRID_NY, config.GRID_NX), dtype=np.float32)
    ir108 = np.asarray(scn_res["IR_108"].values, dtype=np.float32)
    valid_mask = np.isfinite(ir108).astype(np.float32)[None, :, :]

    for bi, (bname, is_refl) in enumerate(seviri_bands):
        arr = np.asarray(scn_res[bname].values, dtype=np.float32)
        if is_refl:
            arr = np.where(np.isfinite(arr) & (valid_mask[0] > 0.5), np.clip(arr, 0.0, 120.0), 0.0)
        else:
            arr = np.where(np.isfinite(arr) & (valid_mask[0] > 0.5), arr - 273.15, 0.0)
        sat_phys[bi] = arr

    norm_prof = get_norm_profile(norm_version)
    sat_norm = norm_prof.normalize_sat(sat_phys, valid_mask)

    meta = {
        "source": "eumetsat_hrseviri",
        "product_id": str(prod._id),
        "valid_frac": round(float(valid_mask.mean()), 4),
        "sec": round(time.time() - t0, 2),
    }
    log.info("Ingested live Meteosat SEVIRI (%s) in %.1fs | valid=%.1f%%", prod._id, meta["sec"], 100.0 * meta["valid_frac"])
    return sat_norm, valid_mask, valid_mask, meta


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(description="Test live t0+2h observation ingest (OPERA radar + IEM METAR + optional Meteosat)")
    p.add_argument("--data-dir", type=Path, default=config.PROCESSED_DIR)
    p.add_argument("--cache-dir", type=Path, default=config.DATA_DIR / "live_cache")
    p.add_argument("--sensor-utc", type=str, required=True, help="Sensor UTC timestamp (t0 + 2h, e.g. '2026-11-28T14:00Z')")
    args = p.parse_args()

    ts_sensor = pd.Timestamp(args.sensor_utc)
    ts_sensor = ts_sensor.tz_localize("UTC") if ts_sensor.tzinfo is None else ts_sensor.tz_convert("UTC")
    static_zarr = args.data_dir / "static_5km.zarr"
    sess = _make_session()

    fetch_live_opera_radar(ts_sensor, static_zarr, args.cache_dir, session=sess)
    fetch_live_metar(ts_sensor, static_zarr, session=sess)
    fetch_live_satellite(ts_sensor, static_zarr, args.cache_dir)


if __name__ == "__main__":
    main()
