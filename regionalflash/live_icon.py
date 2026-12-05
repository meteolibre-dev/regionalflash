"""Live DWD ICON-EU + ICON-Global ingester & regridder onto the CERRA 5.5 km (1069x1069) grid.

Produces the exact 57-channel atmospheric column (`config.DYN_CHANNELS`) expected by
RegionalFlash at real-time inference (`t0`), ready to be paired with live SatWeave/SEVIRI,
OPERA radar, and METAR observations at `t0 + 2h`:

  1. Downloads DWD `ICON-EU` (~6.5 km native icosahedral, 8 cycles/day: 00/03/.../21 UTC)
     from DWD's `/weather/nwp/v1/m/icon-eu/` Open Data tree.
  2. Composites DWD `ICON-Global` (~13 km native icosahedral, 4 cycles/day: 00/06/12/18 UTC,
     using step `003` for intermediate 03/09/15/21 UTC slots) across the outer CERRA LCC
     corners outside ICON-EU's footprint with a smooth 1.0-degree cosine feathering rim.
  3. Applies an orography-matched hydrostatic adjustment to surface pressure (`sp_anom_hpa`)
     and 2m temperature (`t2m`) using `dz = orog_cerra - orog_icon` so mountainous terrain
     (Alps, Pyrenees, Norway, Cevennes) matches CERRA's `static_5km.zarr` topography.
  4. Supports automatic latency fallback: if `step 000` for `t0` is not yet complete on
     `opendata.dwd.de`, optionally falls back to `(t0 - 3h)`'s `step 003` forecast.
"""

from __future__ import annotations

import argparse
import bz2
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import logging
from pathlib import Path
import tempfile
import time

import cfgrib
import numpy as np
import pandas as pd
import requests
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree
import zarr

from . import config

log = logging.getLogger("regionalflash.live_icon")

DWD_NWP_V1_BASE = "https://opendata.dwd.de/weather/nwp/v1/m"
DWD_ICON_EU_BASE = f"{DWD_NWP_V1_BASE}/icon-eu/p"
DWD_ICON_GL_BASE = f"{DWD_NWP_V1_BASE}/icon/p"

# Native ICON-EU icosahedral cell spacing is ~4-6.3 km; CERRA pixels within 10 km of
# an ICON-EU cell center lie inside the ICON-EU footprint.
EARTH_RADIUS_KM = 6371.0088
ICON_EU_INSIDE_MAX_KM = 10.0

# Mapping from canonical CERRA channel specs to DWD v1 uppercase parameter names
PL_VAR_TO_DWD: list[tuple[str, str]] = [
    ("t", "T"),
    ("u", "U"),
    ("v", "V"),
    ("r", "RELHUM"),
    ("z", "FI"),
]

SL_VAR_TO_DWD: list[tuple[str, str]] = [
    ("t2m", "T_2M"),
    ("r2", "RELHUM_2M"),
    ("u10", "U_10M"),
    ("v10", "V_10M"),
    ("msl_anom_hpa", "PMSL"),
    ("sp_anom_hpa", "PS"),
    ("tcc", "CLCT"),
]

G_ACCEL = 9.80665
R_DRY_AIR = 287.05
STD_LAPSE_K_PER_M = 0.0065


@dataclass(frozen=True)
class IconRunSpec:
    valid_time_utc: pd.Timestamp
    eu_run_utc: pd.Timestamp
    eu_step_h: int
    gl_run_utc: pd.Timestamp
    gl_step_h: int


def _make_session(pool_size: int = 24) -> requests.Session:
    s = requests.Session()
    adapter = requests.adapters.HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size)
    s.mount("https://", adapter)
    s.headers.update({"User-Agent": "RegionalFlash-LiveIngest/1.0"})
    return s


def _dwd_v1_url(
    base: str,
    run_utc: pd.Timestamp,
    step_h: int,
    dwd_param: str,
    level_hpa: int | None = None,
) -> str:
    run_tok = run_utc.strftime("%Y-%m-%dT%H%%3A00")
    step_tok = f"PT{step_h:03d}H00M.grib2"
    if level_hpa is not None:
        return f"{base}/{dwd_param}/lvt1/100/lv1/{level_hpa * 100}/r/{run_tok}/s/{step_tok}"
    return f"{base}/{dwd_param}/r/{run_tok}/s/{step_tok}"


def _icon_eu_url(run_utc: pd.Timestamp, step_h: int, dwd_param: str, level_hpa: int | None = None) -> str:
    return _dwd_v1_url(DWD_ICON_EU_BASE, run_utc, step_h, dwd_param, level_hpa=level_hpa)


def _icon_eu_invariant_url(run_utc: pd.Timestamp, dwd_param: str) -> str:
    return _dwd_v1_url(DWD_ICON_EU_BASE, run_utc, 0, dwd_param, level_hpa=None)


def _icon_gl_url(run_utc: pd.Timestamp, step_h: int, dwd_param: str, level_hpa: int | None = None) -> str:
    return _dwd_v1_url(DWD_ICON_GL_BASE, run_utc, step_h, dwd_param, level_hpa=level_hpa)


def _icon_gl_invariant_url(run_utc: pd.Timestamp, dwd_param: str) -> str:
    return _dwd_v1_url(DWD_ICON_GL_BASE, run_utc, 0, dwd_param, level_hpa=None)


def _download_grib_array(session: requests.Session, url: str, retries: int = 4) -> np.ndarray:
    """Download a `.grib2` (or `.grib2.bz2`) file from DWD and decode its single field as float32."""
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            r = session.get(url, timeout=45)
            r.raise_for_status()
            raw = bz2.decompress(r.content) if r.content[:3] == b"BZh" else r.content
            with tempfile.NamedTemporaryFile(suffix=".grib2") as tf:
                tf.write(raw)
                tf.flush()
                ds = cfgrib.open_dataset(tf.name, backend_kwargs={"indexpath": ""})
                try:
                    vname = next(iter(ds.data_vars))
                    arr = np.asarray(ds[vname].to_numpy(), dtype=np.float32)
                finally:
                    ds.close()
            return arr
        except Exception as e:
            last_err = e
            if attempt < retries:
                time.sleep(1.5 * attempt)
    raise RuntimeError(f"Failed to download/decode {url}: {last_err}")


def _all_icon_eu_urls(run_utc: pd.Timestamp, step_h: int) -> list[str]:
    urls = [
        _icon_eu_url(run_utc, step_h, dwd_param, level_hpa=lvl)
        for _, dwd_param in PL_VAR_TO_DWD
        for lvl in config.PRESSURE_LEVELS_HPA
    ]
    urls += [_icon_eu_url(run_utc, step_h, dwd_param, level_hpa=None) for _, dwd_param in SL_VAR_TO_DWD]
    return urls


def _all_icon_gl_urls(run_utc: pd.Timestamp, step_h: int) -> list[str]:
    urls = [
        _icon_gl_url(run_utc, step_h, dwd_param, level_hpa=lvl)
        for _, dwd_param in PL_VAR_TO_DWD
        for lvl in config.PRESSURE_LEVELS_HPA
    ]
    urls += [_icon_gl_url(run_utc, step_h, dwd_param, level_hpa=None) for _, dwd_param in SL_VAR_TO_DWD]
    return urls


def _urls_exist_head(
    session: requests.Session,
    urls: list[str],
    workers: int = 16,
    last_failure: list[str] | None = None,
) -> bool:
    """Fast completeness check via concurrent HTTP HEAD (avoids downloading multi-MB DWD index pages)."""
    # Probe first + last URL synchronously to fail fast on unpublished cycles
    for probe in (urls[0], urls[-1]):
        try:
            resp = session.head(probe, timeout=15)
            if resp.status_code != 200:
                if last_failure is not None:
                    last_failure[:] = [f"HTTP {resp.status_code} for {probe}"]
                return False
        except Exception as e:
            if last_failure is not None:
                last_failure[:] = [f"{type(e).__name__}: {e} for {probe}"]
            return False

    def _ok(u: str) -> tuple[bool, str]:
        try:
            resp = session.head(u, timeout=15)
            if resp.status_code == 200:
                return True, ""
            return False, f"HTTP {resp.status_code} for {u}"
        except Exception as e:
            return False, f"{type(e).__name__}: {e} for {u}"

    with ThreadPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(_ok, urls[1:-1]))
    for ok, msg in results:
        if not ok:
            if last_failure is not None:
                last_failure[:] = [msg]
            return False
    return True


def _check_icon_eu_ready(
    session: requests.Session,
    run_utc: pd.Timestamp,
    step_h: int,
    last_failure: list[str] | None = None,
) -> bool:
    """Verify all 57 ICON-EU files exist for `(run_utc, step_h)` via fast concurrent HTTP HEAD."""
    return _urls_exist_head(session, _all_icon_eu_urls(run_utc, step_h), last_failure=last_failure)


def _check_icon_gl_ready(
    session: requests.Session,
    run_utc: pd.Timestamp,
    step_h: int,
    last_failure: list[str] | None = None,
) -> bool:
    """Verify all 57 ICON-Global files exist for `(run_utc, step_h)` via fast concurrent HTTP HEAD."""
    return _urls_exist_head(session, _all_icon_gl_urls(run_utc, step_h), last_failure=last_failure)


def resolve_icon_cycle(
    session: requests.Session,
    target_valid_utc: str | pd.Timestamp | None = None,
    sensor_offset_hours: int = 2,
    allow_forecast_fallback: bool = True,
) -> IconRunSpec:
    """Resolve the exact `(ICON-EU, ICON-Global)` runs/steps for a 3-hourly `valid_time_utc`.

    If `target_valid_utc` is None or `"latest"`, probes backward from the newest 3-hourly slot
    with `t0 + sensor_offset_hours <= now_utc` until a complete ICON-EU + ICON-Global pair is found.
    """
    now_utc = pd.Timestamp.now(tz="UTC")
    if target_valid_utc is None or str(target_valid_utc).lower() == "latest":
        latest_t0 = (now_utc - pd.Timedelta(hours=sensor_offset_hours)).floor("3h")
        candidates = [latest_t0 - pd.Timedelta(hours=3 * k) for k in range(8)]
    else:
        t0 = pd.Timestamp(target_valid_utc)
        t0 = t0.tz_localize("UTC") if t0.tzinfo is None else t0.tz_convert("UTC")
        if t0.minute != 0 or t0.second != 0 or (t0.hour % 3 != 0):
            raise ValueError(f"target_valid_utc must lie on a 3-hourly UTC slot (00..21), got {t0}")
        candidates = [t0]

    last_failure: list[str] = []
    for t0 in candidates:
        # 1. Resolve ICON-EU (prefer step 000 analysis; optional fallback to (t0-3h) step 003)
        eu_candidates = [(t0, 0)]
        if allow_forecast_fallback:
            eu_candidates.append((t0 - pd.Timedelta(hours=3), 3))

        eu_match: tuple[pd.Timestamp, int] | None = None
        for eu_run, eu_step in eu_candidates:
            if _check_icon_eu_ready(session, eu_run, eu_step, last_failure=last_failure):
                eu_match = (eu_run, eu_step)
                break
        if eu_match is None:
            continue

        # 2. Resolve ICON-Global (6-hourly cycles: 00/06/12/18 UTC)
        # Main 6h slot -> try step 000 then (t0-6h) step 006; intermediate 3h slot -> (t0-3h) step 003 then (t0-9h) step 009
        if t0.hour % 6 == 0:
            gl_candidates = [(t0, 0), (t0 - pd.Timedelta(hours=6), 6)]
        else:
            gl_candidates = [(t0 - pd.Timedelta(hours=3), 3), (t0 - pd.Timedelta(hours=9), 9)]

        gl_match: tuple[pd.Timestamp, int] | None = None
        for gl_run, gl_step in gl_candidates:
            if _check_icon_gl_ready(session, gl_run, gl_step, last_failure=last_failure):
                gl_match = (gl_run, gl_step)
                break
        if gl_match is None:
            continue

        return IconRunSpec(
            valid_time_utc=t0,
            eu_run_utc=eu_match[0],
            eu_step_h=eu_match[1],
            gl_run_utc=gl_match[0],
            gl_step_h=gl_match[1],
        )

    detail = f"; last probe failure: {last_failure[0]}" if last_failure else ""
    raise RuntimeError(
        f"No complete ICON-EU + ICON-Global cycle found on DWD for candidates {[str(c) for c in candidates]}{detail}"
    )


def _latlon_to_unit_xyz(lat_deg: np.ndarray, lon_deg: np.ndarray) -> np.ndarray:
    lat = np.deg2rad(lat_deg)
    lon = np.deg2rad(lon_deg)
    cl = np.cos(lat)
    return np.stack([cl * np.cos(lon), cl * np.sin(lon), np.sin(lat)], axis=-1)


class IconToCerraRegridder:
    """Fast cached regridder compositing native icosahedral ICON-EU (6.5 km) + ICON-Global (13 km) onto CERRA (1069x1069)."""

    def __init__(
        self,
        static_zarr: Path,
        cache_dir: Path,
        blend_deg: float = 1.0,
        gl_k_neighbors: int = 4,
    ) -> None:
        self.static_zarr = Path(static_zarr)
        self.cache_dir = Path(cache_dir)
        self.blend_deg = float(blend_deg)
        self.gl_k_neighbors = int(gl_k_neighbors)

        s_root = zarr.open_group(str(self.static_zarr), mode="r")
        self.cerra_lat = np.asarray(s_root["latitude"], dtype=np.float64)
        self.cerra_lon = np.asarray(s_root["longitude"], dtype=np.float64)
        self.cerra_orog = np.asarray(s_root["static"][0], dtype=np.float32)  # meters

        self.w_eu: np.ndarray | None = None
        self.need_eu_mask: np.ndarray | None = None
        self.need_eu_ys: np.ndarray | None = None
        self.need_eu_xs: np.ndarray | None = None
        self.need_gl_mask: np.ndarray | None = None
        self.need_gl_ys: np.ndarray | None = None
        self.need_gl_xs: np.ndarray | None = None

        self._eu_idx: np.ndarray | None = None
        self._eu_weights: np.ndarray | None = None
        self._gl_idx: np.ndarray | None = None
        self._gl_weights: np.ndarray | None = None
        self._eu_ncells: int = 0
        self._gl_ncells: int = 0
        self._icon_orog_cerra: np.ndarray | None = None

    def _cache_path(self) -> Path:
        return self.cache_dir / f"icon_v1_ico_regrid_cache_b{self.blend_deg:g}_k{self.gl_k_neighbors}.npz"

    def _set_masks_from_weights(self, w_eu: np.ndarray) -> None:
        self.w_eu = w_eu.astype(np.float32, copy=False)
        self.need_eu_mask = self.w_eu > 0.0
        self.need_eu_ys, self.need_eu_xs = np.nonzero(self.need_eu_mask)
        self.need_gl_mask = self.w_eu < 1.0
        self.need_gl_ys, self.need_gl_xs = np.nonzero(self.need_gl_mask)

    def ensure_initialized(self, session: requests.Session, spec: IconRunSpec) -> None:
        """Load or build cached native icosahedral ICON-EU + ICON-Global kNN weights & composite HSURF."""
        if self._eu_idx is not None and self._gl_idx is not None and self._icon_orog_cerra is not None:
            return

        cache_path = self._cache_path()
        if cache_path.exists():
            z = np.load(cache_path)
            self._set_masks_from_weights(z["w_eu"])
            self._eu_idx = z["eu_idx"]
            self._eu_weights = z["eu_weights"]
            self._gl_idx = z["gl_idx"]
            self._gl_weights = z["gl_weights"]
            self._eu_ncells = int(z["eu_ncells"])
            self._gl_ncells = int(z["gl_ncells"])
            self._icon_orog_cerra = z["icon_orog_cerra"]
            assert self.w_eu is not None and self.need_gl_mask is not None
            log.info(
                "Loaded ICON->CERRA regrid cache from %s (%.1f%% pure ICON-EU, %.1f%% blended/global)",
                cache_path,
                100.0 * float((self.w_eu == 1.0).mean()),
                100.0 * float(self.need_gl_mask.mean()),
            )
            return

        log.info(
            "Building one-time native icosahedral ICON-EU + ICON-Global kNN cache & composite HSURF (saved to %s)...",
            cache_path,
        )
        t0 = time.time()
        eu_clat_url = _icon_eu_invariant_url(spec.eu_run_utc, "CLAT")
        eu_clon_url = _icon_eu_invariant_url(spec.eu_run_utc, "CLON")
        eu_hsurf_url = _icon_eu_invariant_url(spec.eu_run_utc, "HSURF")
        gl_clat_url = _icon_gl_invariant_url(spec.gl_run_utc, "CLAT")
        gl_clon_url = _icon_gl_invariant_url(spec.gl_run_utc, "CLON")
        gl_hsurf_url = _icon_gl_invariant_url(spec.gl_run_utc, "HSURF")

        with ThreadPoolExecutor(max_workers=6) as ex:
            f_eu_lat = ex.submit(_download_grib_array, session, eu_clat_url)
            f_eu_lon = ex.submit(_download_grib_array, session, eu_clon_url)
            f_eu_h = ex.submit(_download_grib_array, session, eu_hsurf_url)
            f_gl_lat = ex.submit(_download_grib_array, session, gl_clat_url)
            f_gl_lon = ex.submit(_download_grib_array, session, gl_clon_url)
            f_gl_h = ex.submit(_download_grib_array, session, gl_hsurf_url)
            eu_clat = f_eu_lat.result().ravel()
            eu_clon = f_eu_lon.result().ravel()
            eu_hsurf = f_eu_h.result().ravel()
            gl_clat = f_gl_lat.result().ravel()
            gl_clon = f_gl_lon.result().ravel()
            gl_hsurf = f_gl_h.result().ravel()

        self._eu_ncells = int(eu_clat.size)
        self._gl_ncells = int(gl_clat.size)

        # 1. Build ICON-EU kNN on native icosahedral mesh and derive smooth cosine feathering mask
        eu_lon_wrap = ((eu_clon + 180.0) % 360.0) - 180.0
        eu_xyz = _latlon_to_unit_xyz(eu_clat, eu_lon_wrap)
        eu_tree = cKDTree(eu_xyz)

        cerra_lon_wrap = ((self.cerra_lon + 180.0) % 360.0) - 180.0
        cerra_xyz = _latlon_to_unit_xyz(self.cerra_lat.ravel(), cerra_lon_wrap.ravel())

        eu_dists_all, eu_nn_all = eu_tree.query(cerra_xyz, k=self.gl_k_neighbors, workers=-1)
        if self.gl_k_neighbors == 1:
            eu_dists_all = eu_dists_all[:, None]
            eu_nn_all = eu_nn_all[:, None]

        # Great-circle distance from nearest ICON-EU cell center identifies true native domain footprint
        d1_km = 2.0 * EARTH_RADIUS_KM * np.arcsin(np.clip(0.5 * eu_dists_all[:, 0], 0.0, 1.0))
        in_eu = (d1_km <= ICON_EU_INSIDE_MAX_KM).reshape(self.cerra_lat.shape)
        dist_in_px = distance_transform_edt(in_eu)
        blend_px = max((self.blend_deg * 111.195) / config.RESOLUTION_KM, 1e-3)
        ramp = np.clip(dist_in_px / blend_px, 0.0, 1.0)
        w_eu = (0.5 * (1.0 - np.cos(np.pi * ramp))).astype(np.float32)
        self._set_masks_from_weights(w_eu)

        assert self.need_eu_mask is not None and self.need_gl_mask is not None
        need_eu_flat = self.need_eu_mask.ravel()
        eu_d_sub = eu_dists_all[need_eu_flat]
        inv_eu_d = 1.0 / np.maximum(eu_d_sub, 1e-7) ** 2
        self._eu_weights = (inv_eu_d / inv_eu_d.sum(axis=1, keepdims=True)).astype(np.float32)
        self._eu_idx = eu_nn_all[need_eu_flat].astype(np.int32)

        # 2. Restrict ICON-Global KD-tree build to cells inside a generous Europe bounding box for speed
        gl_lon_wrap = ((gl_clon + 180.0) % 360.0) - 180.0
        sub_mask = (gl_clat >= 15.0) & (gl_clat <= 82.0) & (gl_lon_wrap >= -70.0) & (gl_lon_wrap <= 90.0)
        sub_orig_idx = np.nonzero(sub_mask)[0].astype(np.int32)

        gl_xyz = _latlon_to_unit_xyz(gl_clat[sub_mask], gl_lon_wrap[sub_mask])
        gl_tree = cKDTree(gl_xyz)

        tgt_xyz = _latlon_to_unit_xyz(self.cerra_lat[self.need_gl_mask], cerra_lon_wrap[self.need_gl_mask])
        gl_dists, local_nn = gl_tree.query(tgt_xyz, k=self.gl_k_neighbors, workers=-1)
        if self.gl_k_neighbors == 1:
            gl_dists = gl_dists[:, None]
            local_nn = local_nn[:, None]

        # Inverse-distance weighting (sharp p=2 power preserves gradients well without ringing)
        inv_gl_d = 1.0 / np.maximum(gl_dists, 1e-7) ** 2
        self._gl_weights = (inv_gl_d / inv_gl_d.sum(axis=1, keepdims=True)).astype(np.float32)
        self._gl_idx = sub_orig_idx[local_nn]  # (N_need_gl, K) int32 global cell indices

        self._icon_orog_cerra = self.composite_field(eu_hsurf, gl_hsurf)

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            cache_path,
            w_eu=self.w_eu,
            eu_idx=self._eu_idx,
            eu_weights=self._eu_weights,
            gl_idx=self._gl_idx,
            gl_weights=self._gl_weights,
            eu_ncells=np.int32(self._eu_ncells),
            gl_ncells=np.int32(self._gl_ncells),
            icon_orog_cerra=self._icon_orog_cerra,
        )
        assert self.need_gl_ys is not None and self.w_eu is not None
        log.info(
            "Built ICON->CERRA cache in %.1fs (%d corner/blend px out of %d; pure ICON-EU=%.1f%%)",
            time.time() - t0,
            len(self.need_gl_ys),
            config.GRID_NY * config.GRID_NX,
            100.0 * float((self.w_eu == 1.0).mean()),
        )

    def composite_field(self, eu_field: np.ndarray, gl_field: np.ndarray) -> np.ndarray:
        """IDW-regrid native icosahedral ICON-EU + ICON-Global corners and cosine-blend onto (1069, 1069)."""
        assert (
            self.w_eu is not None
            and self._eu_idx is not None
            and self._eu_weights is not None
            and self._gl_idx is not None
            and self._gl_weights is not None
            and self.need_eu_ys is not None
            and self.need_eu_xs is not None
            and self.need_gl_ys is not None
            and self.need_gl_xs is not None
        )
        eu_flat = eu_field.ravel()
        gl_flat = gl_field.ravel()
        assert eu_flat.size == self._eu_ncells, f"Unexpected ICON-EU size {eu_flat.size} (expected {self._eu_ncells})"
        assert gl_flat.size == self._gl_ncells, f"Unexpected ICON-Global size {gl_flat.size} (expected {self._gl_ncells})"

        out = np.zeros(self.cerra_lat.shape, dtype=np.float32)
        eu_vals = (eu_flat[self._eu_idx] * self._eu_weights).sum(axis=1, dtype=np.float32)
        out[self.need_eu_ys, self.need_eu_xs] = eu_vals

        gl_vals = (gl_flat[self._gl_idx] * self._gl_weights).sum(axis=1, dtype=np.float32)
        w = self.w_eu[self.need_gl_ys, self.need_gl_xs]
        out[self.need_gl_ys, self.need_gl_xs] = w * out[self.need_gl_ys, self.need_gl_xs] + (1.0 - w) * gl_vals
        return out


def _convert_channel_units(short_name: str, field: np.ndarray) -> np.ndarray:
    """Convert raw DWD GRIB2 physical units to canonical CERRA RegionalFlash units (`config.DYN_CHANNELS`)."""
    if short_name in ("t", "t2m"):
        return field - 273.15
    if short_name == "z":
        return field / 98.0665
    if short_name in ("r", "r2", "tcc"):
        return np.clip(field, 0.0, 100.0)
    if short_name == "msl_anom_hpa":
        return field / 100.0 - 1013.25
    if short_name == "sp_anom_hpa":
        return field / 100.0 - 1000.0
    return field


def apply_orography_correction(
    t2m_c: np.ndarray,
    sp_anom_hpa: np.ndarray,
    cerra_orog_m: np.ndarray,
    icon_orog_m: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Hydrostatically adjust ICON `t2m` and `sp_anom_hpa` from ICON orography to CERRA orography."""
    dz = np.clip(cerra_orog_m - icon_orog_m, -1500.0, 1500.0).astype(np.float32)
    t2m_corr = t2m_c - STD_LAPSE_K_PER_M * dz

    t_mean_k = np.clip(0.5 * (t2m_c + t2m_corr) + 273.15, 200.0, 330.0)
    sp_hpa = np.maximum(sp_anom_hpa + 1000.0, 400.0)
    sp_corr_hpa = sp_hpa * np.exp(-G_ACCEL * dz / (R_DRY_AIR * t_mean_k))
    sp_corr_anom = sp_corr_hpa - 1000.0

    stats = {
        "dz_mae_m": float(np.abs(dz).mean()),
        "dz_p99_m": float(np.percentile(np.abs(dz), 99)),
        "dz_max_m": float(np.abs(dz).max()),
        "sp_delta_p99_hpa": float(np.percentile(np.abs(sp_corr_anom - sp_anom_hpa), 99)),
        "t2m_delta_p99_c": float(np.percentile(np.abs(t2m_corr - t2m_c), 99)),
    }
    return t2m_corr.astype(np.float32), sp_corr_anom.astype(np.float32), stats


def fetch_icon_57ch(
    static_zarr: Path,
    norm_stats_json: Path,
    cache_dir: Path,
    target_valid_utc: str | pd.Timestamp | None = None,
    workers: int = 12,
    blend_deg: float = 1.0,
    correct_orography: bool = True,
    allow_forecast_fallback: bool = True,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Download, composite, and normalize a complete 57-channel ICON state on the CERRA 1069x1069 grid.

    Returns:
      - `phys_57`: `(57, 1069, 1069)` float32 in exact CERRA canonical units
      - `norm_57`: `(57, 1069, 1069)` float32 normalized with `norm_stats.json` and clipped to `[-8, 8]`
      - `meta`:    dictionary with resolved run timestamps, terrain stats, and runtime
    """
    t_start = time.time()
    session = _make_session(pool_size=max(16, workers * 2))
    spec = resolve_icon_cycle(
        session,
        target_valid_utc=target_valid_utc,
        allow_forecast_fallback=allow_forecast_fallback,
    )
    log.info(
        "Resolved ICON cycle for valid=%s | ICON-EU=%s +%03dh | ICON-Global=%s +%03dh",
        spec.valid_time_utc.strftime("%Y-%m-%d %H:%M UTC"),
        spec.eu_run_utc.strftime("%Y-%m-%d %H:%M"), spec.eu_step_h,
        spec.gl_run_utc.strftime("%Y-%m-%d %H:%M"), spec.gl_step_h,
    )

    regridder = IconToCerraRegridder(static_zarr=static_zarr, cache_dir=cache_dir, blend_deg=blend_deg)
    regridder.ensure_initialized(session, spec)

    # Build ordered 57-channel download jobs matching `config.DYN_CHANNELS` exactly
    jobs: list[tuple[int, str, str, str, str]] = []
    ch = 0
    for short, dwd_param in PL_VAR_TO_DWD:
        for lvl in config.PRESSURE_LEVELS_HPA:
            ch_name = f"{short}_{lvl}"
            assert config.DYN_CHANNELS[ch] == ch_name, f"Channel mismatch at {ch}: {config.DYN_CHANNELS[ch]} != {ch_name}"
            jobs.append((
                ch,
                ch_name,
                short,
                _icon_eu_url(spec.eu_run_utc, spec.eu_step_h, dwd_param, level_hpa=lvl),
                _icon_gl_url(spec.gl_run_utc, spec.gl_step_h, dwd_param, level_hpa=lvl),
            ))
            ch += 1

    for ch_name, dwd_param in SL_VAR_TO_DWD:
        assert config.DYN_CHANNELS[ch] == ch_name, f"Channel mismatch at {ch}: {config.DYN_CHANNELS[ch]} != {ch_name}"
        jobs.append((
            ch,
            ch_name,
            ch_name,
            _icon_eu_url(spec.eu_run_utc, spec.eu_step_h, dwd_param, level_hpa=None),
            _icon_gl_url(spec.gl_run_utc, spec.gl_step_h, dwd_param, level_hpa=None),
        ))
        ch += 1
    assert ch == config.N_DYN_CHANNELS

    phys_57 = np.empty((config.N_DYN_CHANNELS, config.GRID_NY, config.GRID_NX), dtype=np.float32)

    def _fetch_one(job: tuple[int, str, str, str, str]) -> tuple[int, np.ndarray]:
        idx, _, short_key, eu_url, gl_url = job
        eu_arr = _download_grib_array(session, eu_url)
        gl_arr = _download_grib_array(session, gl_url)
        comp = regridder.composite_field(eu_arr, gl_arr)
        comp = _convert_channel_units(short_key, comp)
        return idx, comp

    t_dl = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for idx, arr in ex.map(_fetch_one, jobs):
            phys_57[idx] = arr
    dl_sec = time.time() - t_dl

    orog_stats: dict[str, float] = {}
    if correct_orography:
        t2m_i = config.DYN_CHANNELS.index("t2m")
        sp_i = config.DYN_CHANNELS.index("sp_anom_hpa")
        assert regridder._icon_orog_cerra is not None
        phys_57[t2m_i], phys_57[sp_i], orog_stats = apply_orography_correction(
            phys_57[t2m_i],
            phys_57[sp_i],
            cerra_orog_m=regridder.cerra_orog,
            icon_orog_m=regridder._icon_orog_cerra,
        )
        log.info(
            "Applied orography correction: dz_mae=%.1fm (p99=%.1fm), sp_p99=%.2fhPa, t2m_p99=%.2f°C",
            orog_stats["dz_mae_m"], orog_stats["dz_p99_m"],
            orog_stats["sp_delta_p99_hpa"], orog_stats["t2m_delta_p99_c"],
        )

    if not np.isfinite(phys_57).all():
        n_bad = int((~np.isfinite(phys_57)).sum())
        log.warning("Replacing %d non-finite values with 0.0", n_bad)
        phys_57 = np.nan_to_num(phys_57, nan=0.0, posinf=0.0, neginf=0.0)

    stats = json.loads(Path(norm_stats_json).read_text())
    c_mean = np.asarray(stats["mean"], dtype=np.float32)[:, None, None]
    c_std = np.asarray(stats["std"], dtype=np.float32)[:, None, None]
    norm_57 = np.clip((phys_57 - c_mean) / c_std, -8.0, 8.0)

    total_sec = time.time() - t_start
    meta = {
        "valid_time_utc": spec.valid_time_utc.isoformat(),
        "sensor_target_utc": (spec.valid_time_utc + pd.Timedelta(hours=2)).isoformat(),
        "icon_eu_run_utc": spec.eu_run_utc.isoformat(),
        "icon_eu_step_h": spec.eu_step_h,
        "icon_global_run_utc": spec.gl_run_utc.isoformat(),
        "icon_global_step_h": spec.gl_step_h,
        "blend_deg": blend_deg,
        "correct_orography": correct_orography,
        "orog_stats": orog_stats,
        "dl_regrid_sec": round(dl_sec, 2),
        "total_sec": round(total_sec, 2),
    }
    log.info(
        "Ingested 57-ch ICON->CERRA (1069x1069) in %.1fs (dl+regrid=%.1fs) | norm range=[%.2f, %.2f], mean=%.3f, std=%.3f",
        total_sec, dl_sec, float(norm_57.min()), float(norm_57.max()), float(norm_57.mean()), float(norm_57.std()),
    )
    return phys_57, norm_57, meta


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(description="Live DWD ICON-EU + ICON-Global -> CERRA 5.5km 57-channel ingester")
    p.add_argument("--data-dir", type=Path, default=config.PROCESSED_DIR, help="Dir containing static_5km.zarr & norm_stats.json")
    p.add_argument("--cache-dir", type=Path, default=config.DATA_DIR / "live_cache", help="Cache dir for ICON->CERRA weights & HSURF")
    p.add_argument("--valid-utc", type=str, default="latest", help="Target 3-hourly valid UTC timestamp (e.g. '2026-11-28T06:00Z') or 'latest'")
    p.add_argument("--workers", type=int, default=12, help="Concurrent DWD download threads")
    p.add_argument("--blend-deg", type=float, default=1.0, help="Cosine feathering width (deg) between ICON-EU and ICON-Global")
    p.add_argument("--no-orog-corr", action="store_true", help="Disable hydrostatic terrain correction for PS/T2m")
    p.add_argument("--out", type=Path, default=None, help="Optional output `.npz` path to save phys_57, norm_57, meta")
    args = p.parse_args()

    phys_57, norm_57, meta = fetch_icon_57ch(
        static_zarr=args.data_dir / "static_5km.zarr",
        norm_stats_json=args.data_dir / "norm_stats.json",
        cache_dir=args.cache_dir,
        target_valid_utc=args.valid_utc,
        workers=args.workers,
        blend_deg=args.blend_deg,
        correct_orography=not args.no_orog_corr,
    )

    log.info("=== Sample Channel Diagnostics (Physical & CERRA-Normalized) ===")
    for name in ("z_500", "t_850", "u_500", "r_700", "t2m", "r2", "u10", "v10", "msl_anom_hpa", "sp_anom_hpa", "tcc"):
        i = config.DYN_CHANNELS.index(name)
        p_ch, n_ch = phys_57[i], norm_57[i]
        log.info(
            "  %-13s | phys: min=%7.2f mean=%7.2f max=%7.2f | norm: mean=%+6.3f std=%5.3f [%.2f, %.2f]",
            name, float(p_ch.min()), float(p_ch.mean()), float(p_ch.max()),
            float(n_ch.mean()), float(n_ch.std()), float(n_ch.min()), float(n_ch.max()),
        )

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.out, phys_57=phys_57.astype(np.float16), norm_57=norm_57.astype(np.float16), meta_json=json.dumps(meta))
        log.info("Saved live ICON state -> %s", args.out)


if __name__ == "__main__":
    main()
