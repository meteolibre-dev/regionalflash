"""Multimodal 2-frame PyTorch Dataset for RegionalFlash (CERRA + SatWeave + OPERA + METAR).

For each anchor `t0` and `128x128` crop `(y0, x0)` on the `1069x1069` (5.5 km) CERRA grid:
  - Frame 0 (known conditional context):
      CERRA(t0) [57 ch] + SatWeave(t0 + 2h) [11 ch + mask] + OPERA(t0 + 2h) [1 ch + mask]
      + sparse METAR(t0 + 2h) [6 ch + mask] + Static [6 ch]
  - Frame 1 (target to denoise, +3h):
      CERRA(t0 + 3h) [57 ch] + SatWeave(t0 + 5h) [11 ch + mask] + OPERA(t0 + 5h) [1 ch + mask]
      + sparse METAR(t0 + 5h) [6 ch + mask]

Missing/outside-FOV/non-station pixels are strictly set to neutral `0.0` AFTER normalization,
paired with explicit binary validity masks (`sat_mask`, `radar_mask`, `metar_mask`).
"""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd
import zarr

from . import config
from .solar import solar_step_features, solar_step_insolation_2d

METAR_COLS = ["tmpc", "dwpc", "mslp_anom_hpa", "u10", "v10", "p01m"]


@dataclass(frozen=True)
class ObsNormProfile:
    """Versioned observation normalization & tendency-scaling profile (`v3` legacy vs `v4` empirical)."""

    version: str
    sat_mean: np.ndarray            # (11,)
    sat_std: np.ndarray             # (11,)
    sat_clip: tuple[float, float]
    radar_mean: float               # dBZ
    radar_std: float                # dBZ
    radar_clip: tuple[float, float]
    metar_mean: np.ndarray          # (6,)
    metar_std: np.ndarray           # (6,)
    metar_delta_std_3h: np.ndarray  # (6,) physical 3h tendency std for residual ch [0,1,2]; equals metar_std for [3,4,5]
    metar_clip: tuple[float, float]
    tendency_norm: bool

    @property
    def metar_residual_scale(self) -> np.ndarray:
        """Dimensionless multiplier converting unit-variance x0_metar <-> state-normalized residual."""
        if not self.tendency_norm:
            return np.ones(6, dtype=np.float32)
        return (self.metar_delta_std_3h / np.maximum(self.metar_std, 1e-6)).astype(np.float32)

    def normalize_sat(self, phys: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Normalize SatWeave `(..., 11, H, W)` physical values -> masked normalized float32."""
        shape = (1,) * (phys.ndim - 3) + (11, 1, 1)
        m = self.sat_mean.reshape(shape)
        s = self.sat_std.reshape(shape)
        lo, hi = self.sat_clip
        norm = (phys - m) / s
        return np.where(mask > 0.5, np.clip(norm, lo, hi), 0.0).astype(np.float32)

    def denormalize_sat(self, norm: np.ndarray, band_idx: int | None = None) -> np.ndarray:
        if band_idx is not None:
            return norm * float(self.sat_std[band_idx]) + float(self.sat_mean[band_idx])
        shape = (1,) * (norm.ndim - 3) + (11, 1, 1)
        return norm * self.sat_std.reshape(shape) + self.sat_mean.reshape(shape)

    def normalize_radar(self, dbz: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Normalize OPERA radar dBZ `(..., 1, H, W)` -> masked zero-mean unit-variance float32."""
        lo, hi = self.radar_clip
        norm = (np.clip(dbz, 0.0, 75.0) - self.radar_mean) / self.radar_std
        return np.where(mask > 0.5, np.clip(norm, lo, hi), 0.0).astype(np.float32)

    def denormalize_radar(self, norm: np.ndarray) -> np.ndarray:
        return np.clip(norm * self.radar_std + self.radar_mean, 0.0, 75.0)

    def normalize_metar(self, phys_last6: np.ndarray) -> np.ndarray:
        """Normalize METAR `(..., 6)` physical values (with `p01m` already `log1p`-transformed)."""
        lo, hi = self.metar_clip
        fin = np.isfinite(phys_last6)
        return np.where(fin, np.clip((phys_last6 - self.metar_mean) / self.metar_std, lo, hi), 0.0).astype(np.float32)

    def denormalize_metar(self, norm: np.ndarray, ch_idx: int) -> np.ndarray:
        return norm * float(self.metar_std[ch_idx]) + float(self.metar_mean[ch_idx])


# Legacy v1/v2/v3 profile (preserved for backwards-compatible evaluation/inference of older checkpoints)
NORM_PROFILE_V3 = ObsNormProfile(
    version="v3",
    sat_mean=np.array([20.0] * 3 + [-20.0] * 8, dtype=np.float32),
    sat_std=np.array([25.0] * 3 + [25.0] * 8, dtype=np.float32),
    sat_clip=(-5.0, 5.0),
    radar_mean=0.0,
    radar_std=20.0,
    radar_clip=(0.0, 4.0),
    metar_mean=np.array([10.0, 5.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
    metar_std=np.array([10.0, 10.0, 12.0, 6.0, 6.0, 1.0], dtype=np.float32),
    metar_delta_std_3h=np.array([10.0, 10.0, 12.0, 6.0, 6.0, 1.0], dtype=np.float32),
    metar_clip=(-6.0, 10.0),
    tendency_norm=False,
)

# v4 empirical profile:
#   - SatWeave: empirical 4-season per-band mean/std over 1.57M European pixels
#   - OPERA Radar: empirical affine dBZ standardization over 33M valid train pixels (mean=0, std=1)
#   - METAR: empirical train-split mean/std + 99.9%-trimmed 3h tendency std over 20.6M station obs
#   - CERRA & slow METAR residuals scaled by 3h tendency std -> exact unit-variance x0 (SNR=1 @ t=0.5)
NORM_PROFILE_V4 = ObsNormProfile(
    version="v4",
    sat_mean=np.array([7.26, 8.77, 8.32, 1.68, -39.19, -23.43, -3.35, -25.28, -0.59, -1.50, -20.11], dtype=np.float32),
    sat_std=np.array([10.51, 12.33, 12.95, 20.14, 8.38, 12.12, 19.62, 16.37, 20.84, 20.91, 14.09], dtype=np.float32),
    sat_clip=(-6.0, 10.0),
    radar_mean=2.16,
    radar_std=6.35,
    radar_clip=(-0.5, 12.0),
    metar_mean=np.array([12.52, 6.90, 3.41, 0.59, 0.11, 0.00], dtype=np.float32),
    metar_std=np.array([9.37, 7.51, 9.94, 3.52, 3.51, 0.50], dtype=np.float32),
    metar_delta_std_3h=np.array([2.76, 1.69, 1.35, 3.52, 3.51, 0.50], dtype=np.float32),
    metar_clip=(-6.0, 10.0),
    tendency_norm=True,
)

DEFAULT_NORM_VERSION = "v4"
_NORM_PROFILES: dict[str, ObsNormProfile] = {
    "v3": NORM_PROFILE_V3,
    "v4": NORM_PROFILE_V4,
}


def get_norm_profile(version: str = DEFAULT_NORM_VERSION) -> ObsNormProfile:
    v = str(version).lower()
    if v not in _NORM_PROFILES:
        raise ValueError(f"Unknown norm_version '{version}'. Expected one of {sorted(_NORM_PROFILES)}.")
    return _NORM_PROFILES[v]


def load_cerra_delta_scale(data_dir: str | Path) -> np.ndarray:
    """Return dimensionless `(57,)` `delta_std_3h / std` ratio from `norm_stats.json`."""
    stats = json.loads((Path(data_dir) / "norm_stats.json").read_text())
    std = np.asarray(stats["std"], dtype=np.float32)
    dstd = np.asarray(stats["delta_std_3h"], dtype=np.float32)
    return np.maximum(dstd / np.maximum(std, 1e-6), 1e-3).astype(np.float32)


def renormalize_obs_arrays(
    sat_norm: np.ndarray,
    sat_mask: np.ndarray,
    radar_norm: np.ndarray,
    radar_mask: np.ndarray,
    metar_norm: np.ndarray,
    metar_mask: np.ndarray,
    src_profile: ObsNormProfile,
    dst_profile: ObsNormProfile,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert `(sat_norm, radar_norm, metar_norm)` between `src_profile` and `dst_profile`."""
    if src_profile.version == dst_profile.version:
        return sat_norm, radar_norm, metar_norm

    sat_phys = src_profile.denormalize_sat(sat_norm)
    sat_out = dst_profile.normalize_sat(sat_phys, sat_mask)

    rad_phys = src_profile.denormalize_radar(radar_norm)
    rad_out = dst_profile.normalize_radar(rad_phys, radar_mask)

    # metar_norm: (6, H, W), metar_mask: (6, H, W)
    m_src = src_profile.metar_mean[:, None, None]
    s_src = src_profile.metar_std[:, None, None]
    m_dst = dst_profile.metar_mean[:, None, None]
    s_dst = dst_profile.metar_std[:, None, None]
    met_lo, met_hi = dst_profile.metar_clip
    met_phys = metar_norm * s_src + m_src
    met_out = np.where(
        metar_mask > 0.5,
        np.clip((met_phys - m_dst) / s_dst, met_lo, met_hi),
        0.0,
    ).astype(np.float32)
    return sat_out, rad_out, met_out


# Module-level defaults pointing to the active v4 profile
METAR_MEAN = NORM_PROFILE_V4.metar_mean
METAR_STD = NORM_PROFILE_V4.metar_std
METAR_DELTA_STD_3H = NORM_PROFILE_V4.metar_delta_std_3h
SAT_MEAN = NORM_PROFILE_V4.sat_mean
SAT_STD = NORM_PROFILE_V4.sat_std
RADAR_MEAN = NORM_PROFILE_V4.radar_mean
RADAR_STD = NORM_PROFILE_V4.radar_std
RADAR_SCALE = NORM_PROFILE_V4.radar_std  # alias kept for backwards-compatible imports


class _MetarIndex:
    """Compact CSR-like in-memory index for O(1) sparse METAR lookup by `time_idx`."""

    def __init__(self, obs_parquet: Path, n_times: int, norm_profile: ObsNormProfile | None = None) -> None:
        self.norm_profile = norm_profile or get_norm_profile(DEFAULT_NORM_VERSION)
        df = pd.read_parquet(obs_parquet)
        t_idx = df["time_idx"].to_numpy(dtype=np.int32)
        order = np.argsort(t_idx, kind="mergesort")
        t_idx = t_idx[order]

        self.y = df["y"].to_numpy(dtype=np.int16)[order]
        self.x = df["x"].to_numpy(dtype=np.int16)[order]

        vals = np.stack([df[c].to_numpy(dtype=np.float32)[order] for c in METAR_COLS], axis=-1)
        # Compress heavy precipitation tail with log1p(clip(p01m, 0, 100))
        p01 = vals[:, 5]
        vals[:, 5] = np.where(np.isfinite(p01), np.log1p(np.clip(p01, 0.0, 100.0)), np.nan)
        self.vals = vals  # (N_obs, 6) float32, NaN where unreported

        self.offsets = np.searchsorted(t_idx, np.arange(n_times + 1, dtype=np.int32))

    def rasterize_patch(
        self,
        t_idx: int,
        y0: int,
        x0: int,
        patch_size: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return `(metar_norm (6, P, P), metar_mask (6, P, P) bool)` for one patch."""
        out = np.zeros((6, patch_size, patch_size), dtype=np.float32)
        mask = np.zeros((6, patch_size, patch_size), dtype=bool)
        s = int(self.offsets[t_idx])
        e = int(self.offsets[t_idx + 1])
        if s >= e:
            return out, mask

        ys = self.y[s:e]
        xs = self.x[s:e]
        in_box = (ys >= y0) & (ys < y0 + patch_size) & (xs >= x0) & (xs < x0 + patch_size)
        if not np.any(in_box):
            return out, mask

        ly = ys[in_box] - y0
        lx = xs[in_box] - x0
        v = self.vals[s:e][in_box]  # (K, 6)
        fin = np.isfinite(v)
        v_norm = self.norm_profile.normalize_metar(v)

        for c in range(6):
            mc = fin[:, c]
            if np.any(mc):
                out[c, ly[mc], lx[mc]] = v_norm[mc, c]
                mask[c, ly[mc], lx[mc]] = True
        return out, mask


class RegionalFlashMultimodalDataset:
    """On-the-fly 2-frame `128x128` multimodal dataset (`CERRA + SatWeave + OPERA + METAR`)."""

    def __init__(
        self,
        data_dir: str | Path,
        split: str = "train",
        patch_size: int = config.PATCH_SIZE,
        tile_stride: int = config.TILE_STRIDE,
        random_crop: bool | None = None,
        samples_per_epoch: int | None = None,
        seed: int = 42,
        shard_reuse: int = 1,
        norm_version: str = DEFAULT_NORM_VERSION,
        include_past_tendency: bool = False,
        block_global_cond: bool = False,
        block_px: int = 64,
    ) -> None:
        root = Path(data_dir)
        self.norm_profile = get_norm_profile(norm_version)
        self.norm_version = self.norm_profile.version
        self.include_past_tendency = bool(include_past_tendency)
        self.block_global_cond = bool(block_global_cond)
        self.block_px = int(block_px)
        self.patch_size = patch_size
        self.random_crop = (split == "train") if random_crop is None else random_crop
        self.samples_per_epoch = samples_per_epoch
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        self.shard_reuse = max(1, int(shard_reuse))
        self._shard_rem = 0
        self._shard_anchor_lo = 0
        self._shard_anchor_hi = 1

        # 1. Open all available half-year CERRA stores
        self.cerra_arrays: dict[str, zarr.Array] = {}
        for zp in sorted(root.glob("cerra_5km_*_H*.zarr")):
            per = zp.stem.replace("cerra_5km_", "")
            self.cerra_arrays[per] = zarr.open_group(str(zp), mode="r")["X"]
        if not self.cerra_arrays:
            raise FileNotFoundError(f"No cerra_5km_*_H*.zarr stores found in {root}")

        sample_c = next(iter(self.cerra_arrays.values()))
        _, self.ny, self.nx, self.n_cerra = sample_c.shape

        # 2. Open all available half-year SatWeave stores (optional fallback to zeros if period absent)
        self.sat_arrays: dict[str, zarr.Array] = {}
        for zp in sorted(root.glob("sat_5km_*_plus2h.zarr")):
            per = zp.stem.replace("sat_5km_", "").replace("_plus2h", "")
            self.sat_arrays[per] = zarr.open_group(str(zp), mode="r")["X"]

        # 3. Open OPERA radar Zarr (single 5-year store)
        radar_path = root / "radar_5km_plus2h.zarr"
        self.radar_arr = zarr.open_group(str(radar_path), mode="r")["X"] if radar_path.exists() else None

        # 4. Preload static grid & lat/lon (~36 MB total)
        s_root = zarr.open_group(str(root / "static_5km.zarr"), mode="r")
        static_raw = np.asarray(s_root["static"], dtype=np.float32)
        self.lat = np.asarray(s_root["latitude"], dtype=np.float32)
        self.lon = np.asarray(s_root["longitude"], dtype=np.float32)
        lat_rad = np.deg2rad(self.lat)
        lon_rad = np.deg2rad(self.lon)
        self.sin_lat = np.sin(lat_rad).astype(np.float32)
        self.cos_lat = np.cos(lat_rad).astype(np.float32)
        self.sin_lon = np.sin(lon_rad).astype(np.float32)
        self.cos_lon = np.cos(lon_rad).astype(np.float32)

        # 4b. Optional ESA WorldCover fractional land-cover + coast-distance (~32 MB, input-only)
        lc_path = root / "landcover_5km.zarr"
        self.landcover: np.ndarray | None = (
            np.asarray(zarr.open_group(str(lc_path), mode="r")["landcover"], dtype=np.float32)
            if lc_path.exists() else None
        )

        stats = json.loads((root / "norm_stats.json").read_text())
        self.cerra_mean = np.asarray(stats["mean"], dtype=np.float32)[:, None, None]
        self.cerra_std = np.asarray(stats["std"], dtype=np.float32)[:, None, None]
        self.cerra_delta_std = np.asarray(stats["delta_std_3h"], dtype=np.float32)
        self.cerra_delta_scale = np.maximum(
            self.cerra_delta_std / np.maximum(self.cerra_std[:, 0, 0], 1e-6), 1e-3
        ).astype(np.float32)[:, None, None]

        s_mean = np.asarray(stats["static_mean"], dtype=np.float32)[:, None, None]
        s_std = np.asarray(stats["static_std"], dtype=np.float32)[:, None, None]
        self.static = (static_raw - s_mean) / s_std

        # 5. Timestamps & valid 2-frame anchors `(t0, t0 + 1)`
        ts_df = pd.read_parquet(root / "timestamps.parquet")
        ts_df["timestamp_utc"] = pd.to_datetime(ts_df["timestamp_utc"], utc=True)
        half_col = np.where(ts_df["month"] <= 6, "H1", "H2")
        ts_df["period"] = ts_df["year"].astype(str) + "_" + half_col
        ts_df["local_idx"] = ts_df.groupby("period").cumcount()

        self.periods_by_t = ts_df["period"].to_numpy()
        self.local_idx_by_t = ts_df["local_idx"].to_numpy(dtype=np.int64)
        self.n_times = len(ts_df)

        hour_rad = 2.0 * np.pi * ts_df["hour"].to_numpy(dtype=np.float32) / 24.0
        doy_rad = 2.0 * np.pi * (ts_df["timestamp_utc"].dt.dayofyear.to_numpy(dtype=np.float32) - 1.0) / 365.25
        self.time_feats = np.stack(
            [np.sin(hour_rad), np.cos(hour_rad), np.sin(doy_rad), np.cos(doy_rad)],
            axis=-1,
        ).astype(np.float32)

        # Precompute Unix seconds for sensor context (t0+2h), sensor target (t0+5h), and UTC noon
        epoch = pd.Timestamp("1970-01-01", tz="UTC")
        ts_ctx_sensor = ts_df["timestamp_utc"] + pd.Timedelta(hours=2)
        ts_tgt_sensor = ts_df["timestamp_utc"] + pd.Timedelta(hours=5)
        ts_noon = ts_ctx_sensor.dt.normalize() + pd.Timedelta(hours=12)
        self.cerra_unix_s = (ts_df["timestamp_utc"] - epoch).dt.total_seconds().to_numpy(dtype=np.float64)
        self.ctx_unix_s = (ts_ctx_sensor - epoch).dt.total_seconds().to_numpy(dtype=np.float64)
        self.tgt_unix_s = (ts_tgt_sensor - epoch).dt.total_seconds().to_numpy(dtype=np.float64)
        self.noon_unix_s = (ts_noon - epoch).dt.total_seconds().to_numpy(dtype=np.float64)

        # 6. Sparse METAR CSR index
        metar_path = root / "metar_obs_plus2h.parquet"
        self.metar_idx = _MetarIndex(metar_path, self.n_times, norm_profile=self.norm_profile) if metar_path.exists() else None

        split_mask = (
            (ts_df["split_time"] == split).to_numpy()
            if split in ("train", "val", "test")
            else np.ones(self.n_times, dtype=bool)
        )
        avail_mask = ts_df["period"].isin(self.cerra_arrays.keys()).to_numpy()
        valid = split_mask & avail_mask
        if self.include_past_tendency:
            self.anchors = np.asarray(
                [t0 for t0 in range(1, self.n_times - 1) if valid[t0 - 1] and valid[t0] and valid[t0 + 1]],
                dtype=np.int64,
            )
        else:
            self.anchors = np.asarray(
                [t0 for t0 in range(self.n_times - 1) if valid[t0] and valid[t0 + 1]],
                dtype=np.int64,
            )

        # Deterministic tile coordinates for validation
        ys = list(range(0, self.ny - patch_size + 1, tile_stride))
        if ys[-1] != self.ny - patch_size:
            ys.append(self.ny - patch_size)
        xs = list(range(0, self.nx - patch_size + 1, tile_stride))
        if xs[-1] != self.nx - patch_size:
            xs.append(self.nx - patch_size)
        self.tile_coords = [(y0, x0) for y0 in ys for x0 in xs]

    def _read_cerra_pair(self, t0: int, y0: int, x0: int) -> tuple[np.ndarray, np.ndarray]:
        y1, x1 = y0 + self.patch_size, x0 + self.patch_size
        p0, p1 = str(self.periods_by_t[t0]), str(self.periods_by_t[t0 + 1])
        l0, l1 = int(self.local_idx_by_t[t0]), int(self.local_idx_by_t[t0 + 1])
        if p0 == p1:
            seq = np.asarray(self.cerra_arrays[p0][l0 : l0 + 2, y0:y1, x0:x1, :], dtype=np.float32)
            c0, c1 = seq[0], seq[1]
        else:
            c0 = np.asarray(self.cerra_arrays[p0][l0, y0:y1, x0:x1, :], dtype=np.float32)
            c1 = np.asarray(self.cerra_arrays[p1][l1, y0:y1, x0:x1, :], dtype=np.float32)
        c0 = (np.transpose(c0, (2, 0, 1)) - self.cerra_mean) / self.cerra_std
        c1 = (np.transpose(c1, (2, 0, 1)) - self.cerra_mean) / self.cerra_std
        return np.clip(c0, -8.0, 8.0), np.clip(c1, -8.0, 8.0)

    def _read_cerra_triple(self, t0: int, y0: int, x0: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Read `(t0 - 1, t0, t0 + 1)` CERRA frames in one contiguous Zarr slice whenever possible."""
        y1, x1 = y0 + self.patch_size, x0 + self.patch_size
        pm, p0, p1 = str(self.periods_by_t[t0 - 1]), str(self.periods_by_t[t0]), str(self.periods_by_t[t0 + 1])
        lm, l0, l1 = int(self.local_idx_by_t[t0 - 1]), int(self.local_idx_by_t[t0]), int(self.local_idx_by_t[t0 + 1])
        if pm == p1:
            seq = np.asarray(self.cerra_arrays[pm][lm : lm + 3, y0:y1, x0:x1, :], dtype=np.float32)
            cm, c0, c1 = seq[0], seq[1], seq[2]
        else:
            cm = np.asarray(self.cerra_arrays[pm][lm, y0:y1, x0:x1, :], dtype=np.float32)
            c0 = np.asarray(self.cerra_arrays[p0][l0, y0:y1, x0:x1, :], dtype=np.float32)
            c1 = np.asarray(self.cerra_arrays[p1][l1, y0:y1, x0:x1, :], dtype=np.float32)
        cm = np.clip((np.transpose(cm, (2, 0, 1)) - self.cerra_mean) / self.cerra_std, -8.0, 8.0)
        c0 = np.clip((np.transpose(c0, (2, 0, 1)) - self.cerra_mean) / self.cerra_std, -8.0, 8.0)
        c1 = np.clip((np.transpose(c1, (2, 0, 1)) - self.cerra_mean) / self.cerra_std, -8.0, 8.0)
        return cm, c0, c1

    def _build_global_cond(self, t: int, y0: int, x0: int) -> np.ndarray:
        """Build `(14,)` crop-center or `(n_blocks, 14)` per-macro-block global conditioning.

        When `self.block_global_cond=True`, matches `local_domain._compute_block_global_cond_base`
        bit-for-bit using `(block_px x block_px)` macro-block centers (default 64 px = 8x8 patches)
        so training AdaLN solar/lat/lon conditioning matches full-Europe single-pass inference.
        """
        P = self.patch_size
        tf = self.time_feats[t]
        ctx_s = float(self.ctx_unix_s[t])
        tgt_s = float(self.tgt_unix_s[t])
        noon_s = float(self.noon_unix_s[t])
        if not self.block_global_cond:
            cy, cx = y0 + P // 2, x0 + P // 2
            c_lat = float(self.lat[cy, cx])
            c_lon = float(self.lon[cy, cx])
            lat_norm = np.float32((c_lat - 48.0) / 15.0)
            lon_norm = np.float32((c_lon - 10.0) / 25.0)
            solar_8d = solar_step_features(ctx_s, tgt_s, noon_s, c_lon, c_lat)
            return np.concatenate([tf, np.array([lat_norm, lon_norm], dtype=np.float32), solar_8d])

        bpx = self.block_px
        n_by = (P + bpx - 1) // bpx
        n_bx = (P + bpx - 1) // bpx
        out = np.empty((n_by * n_bx, 14), dtype=np.float32)
        bi = 0
        y_max = y0 + P - 1
        x_max = x0 + P - 1
        for by in range(n_by):
            cy = min(y_max, y0 + by * bpx + bpx // 2)
            for bx in range(n_bx):
                cx = min(x_max, x0 + bx * bpx + bpx // 2)
                c_lat = float(self.lat[cy, cx])
                c_lon = float(self.lon[cy, cx])
                out[bi, :4] = tf
                out[bi, 4] = np.float32((c_lat - 48.0) / 15.0)
                out[bi, 5] = np.float32((c_lon - 10.0) / 25.0)
                out[bi, 6:14] = solar_step_features(ctx_s, tgt_s, noon_s, c_lon, c_lat)
                bi += 1
        return out

    def _compute_past_tendency_np(
        self,
        c0: np.ndarray,
        cm: np.ndarray,
        s0: np.ndarray,
        sm0: np.ndarray,
        sm_prev_val: np.ndarray,
        sm_prev: np.ndarray,
        r0: np.ndarray,
        rm0: np.ndarray,
        rm_prev_val: np.ndarray,
        rm_prev: np.ndarray,
    ) -> np.ndarray:
        """Compute standardized `(69, P, P)` past 3h tendency `(x_t0 - x_{t0-3h}) / delta_std_3h`."""
        c_tend = np.clip((c0 - cm) / self.cerra_delta_scale, -10.0, 10.0)
        s_valid = (sm0 > 0.5) & (sm_prev > 0.5)
        s_tend = np.where(s_valid, np.clip(s0 - sm_prev_val, -10.0, 10.0), 0.0)
        r_valid = (rm0 > 0.5) & (rm_prev > 0.5)
        r_tend = np.where(r_valid, np.clip(r0 - rm_prev_val, -10.0, 10.0), 0.0)
        return np.concatenate([c_tend, s_tend, r_tend], axis=0).astype(np.float32)

    def _read_sat_frame(self, t_idx: int, y0: int, x0: int) -> tuple[np.ndarray, np.ndarray]:
        P = self.patch_size
        per = str(self.periods_by_t[t_idx])
        if per not in self.sat_arrays:
            return np.zeros((11, P, P), dtype=np.float32), np.zeros((1, P, P), dtype=np.float32)
        li = int(self.local_idx_by_t[t_idx])
        raw = np.asarray(self.sat_arrays[per][li, y0 : y0 + P, x0 : x0 + P, :], dtype=np.float32)
        vals = np.transpose(raw[..., :11], (2, 0, 1))
        mask = (raw[..., 11:12] > 0.5).transpose(2, 0, 1).astype(np.float32)
        norm = self.norm_profile.normalize_sat(vals, mask)
        return norm, mask

    def _read_radar_pair(self, t0: int, y0: int, x0: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        P = self.patch_size
        if self.radar_arr is None:
            z = np.zeros((1, P, P), dtype=np.float32)
            return z, z, z, z
        seq = np.asarray(self.radar_arr[t0 : t0 + 2, y0 : y0 + P, x0 : x0 + P, :], dtype=np.float32)
        m0 = (seq[0, ..., 1:2] > 0.5).transpose(2, 0, 1).astype(np.float32)
        m1 = (seq[1, ..., 1:2] > 0.5).transpose(2, 0, 1).astype(np.float32)
        r0 = self.norm_profile.normalize_radar(seq[0, ..., 0:1].transpose(2, 0, 1), m0)
        r1 = self.norm_profile.normalize_radar(seq[1, ..., 0:1].transpose(2, 0, 1), m1)
        return r0, m0, r1, m1

    def __len__(self) -> int:
        if self.random_crop:
            return self.samples_per_epoch if self.samples_per_epoch is not None else len(self.anchors)
        return len(self.anchors) * len(self.tile_coords)

    def __getitem__(self, idx: int) -> dict[str, np.ndarray]:
        P = self.patch_size
        if self.random_crop:
            if self.shard_reuse > 1:
                if self._shard_rem <= 0:
                    # Pick a random 16-step Zarr temporal shard block and reuse it `shard_reuse` times
                    # (massive OS page-cache hit rate for 256x256 crops while remaining uniform over the epoch)
                    n_anc = len(self.anchors)
                    ai = int(self.rng.integers(0, n_anc))
                    lo = (ai // 16) * 16
                    hi = min(n_anc, lo + 16)
                    self._shard_anchor_lo = lo
                    self._shard_anchor_hi = hi
                    self._shard_rem = self.shard_reuse
                self._shard_rem -= 1
                t0 = int(self.anchors[int(self.rng.integers(self._shard_anchor_lo, self._shard_anchor_hi))])
            else:
                t0 = int(self.anchors[int(self.rng.integers(0, len(self.anchors)))])
            y0 = int(self.rng.integers(0, self.ny - P + 1))
            x0 = int(self.rng.integers(0, self.nx - P + 1))
        else:
            n_tiles = len(self.tile_coords)
            t0 = int(self.anchors[idx // n_tiles])
            y0, x0 = self.tile_coords[idx % n_tiles]

        if self.include_past_tendency:
            cm, c0, c1 = self._read_cerra_triple(t0, y0, x0)
            sm_val, sm_prev = self._read_sat_frame(t0 - 1, y0, x0)
            s0, sm0 = self._read_sat_frame(t0, y0, x0)
            s1, sm1 = self._read_sat_frame(t0 + 1, y0, x0)
            if self.radar_arr is None:
                z = np.zeros((1, P, P), dtype=np.float32)
                rm_val, rm_prev, r0, rm0, r1, rm1 = z, z, z, z, z, z
            else:
                rseq = np.asarray(self.radar_arr[t0 - 1 : t0 + 2, y0 : y0 + P, x0 : x0 + P, :], dtype=np.float32)
                rm_prev = (rseq[0, ..., 1:2] > 0.5).transpose(2, 0, 1).astype(np.float32)
                rm0 = (rseq[1, ..., 1:2] > 0.5).transpose(2, 0, 1).astype(np.float32)
                rm1 = (rseq[2, ..., 1:2] > 0.5).transpose(2, 0, 1).astype(np.float32)
                rm_val = self.norm_profile.normalize_radar(rseq[0, ..., 0:1].transpose(2, 0, 1), rm_prev)
                r0 = self.norm_profile.normalize_radar(rseq[1, ..., 0:1].transpose(2, 0, 1), rm0)
                r1 = self.norm_profile.normalize_radar(rseq[2, ..., 0:1].transpose(2, 0, 1), rm1)
            past_tendency: np.ndarray | None = self._compute_past_tendency_np(
                c0, cm, s0, sm0, sm_val, sm_prev, r0, rm0, rm_val, rm_prev
            )
        else:
            c0, c1 = self._read_cerra_pair(t0, y0, x0)
            s0, sm0 = self._read_sat_frame(t0, y0, x0)
            s1, sm1 = self._read_sat_frame(t0 + 1, y0, x0)
            r0, rm0, r1, rm1 = self._read_radar_pair(t0, y0, x0)
            past_tendency = None

        if self.metar_idx is not None:
            m0, mm0 = self.metar_idx.rasterize_patch(t0, y0, x0, P)
            m1, mm1 = self.metar_idx.rasterize_patch(t0 + 1, y0, x0, P)
        else:
            m0 = np.zeros((6, P, P), dtype=np.float32)
            mm0 = np.zeros((6, P, P), dtype=bool)
            m1, mm1 = m0, mm0

        grid_ctx = np.concatenate([c0, s0, r0], axis=0)  # (69, P, P)
        grid_tgt = np.concatenate([c1, s1, r1], axis=0)  # (69, P, P)
        static_patch = self.static[:, y0 : y0 + P, x0 : x0 + P]

        global_cond = self._build_global_cond(t0, y0, x0)  # (14,) or (n_blocks, 14) float32

        solar_2d = solar_step_insolation_2d(
            float(self.cerra_unix_s[t0]),
            self.sin_lat[y0 : y0 + P, x0 : x0 + P],
            self.cos_lat[y0 : y0 + P, x0 : x0 + P],
            self.sin_lon[y0 : y0 + P, x0 : x0 + P],
            self.cos_lon[y0 : y0 + P, x0 : x0 + P],
            step_hours=float(config.STEP_HOURS),
        )

        sample = {
            "grid_ctx": grid_ctx,
            "grid_tgt": grid_tgt,
            "metar_ctx": m0,
            "metar_tgt": m1,
            "sat_mask_ctx": sm0,
            "sat_mask_tgt": sm1,
            "radar_mask_ctx": rm0,
            "radar_mask_tgt": rm1,
            "metar_mask_ctx": mm0,
            "metar_mask_tgt": mm1,
            "static": static_patch,
            "solar_2d": solar_2d,
            "global_cond": global_cond,
            "time_idx": np.int64(t0),
            "yx": np.asarray([y0, x0], dtype=np.int64),
        }
        if self.landcover is not None:
            sample["landcover"] = self.landcover[:, y0 : y0 + P, x0 : x0 + P]
        if past_tendency is not None:
            sample["past_tendency"] = past_tendency
        return sample


def seed_worker(worker_id: int) -> None:
    """Give each PyTorch DataLoader worker an independent NumPy RNG stream."""
    import torch

    info = torch.utils.data.get_worker_info()
    if info is not None and hasattr(info.dataset, "rng"):
        base_seed = int(getattr(info.dataset, "seed", 42))
        info.dataset.rng = np.random.default_rng(np.random.SeedSequence([base_seed, int(worker_id)]))


class RegionalFlashSequenceDataset(RegionalFlashMultimodalDataset):
    """Multi-step `(max_steps + 1)`-frame sequence dataset for STRATA-style AR fine-tuning.

    Reads `L = max_steps + 1` consecutive 3-hourly frames (`t0 .. t0 + max_steps`) for a
    `128x128` patch in a single contiguous Zarr slice whenever all frames lie in the same
    half-year store (almost identical I/O cost to 2-frame reads!).
    """

    def __init__(
        self,
        data_dir: str | Path,
        split: str = "train",
        max_steps: int = 4,
        patch_size: int = config.PATCH_SIZE,
        tile_stride: int = config.TILE_STRIDE,
        random_crop: bool | None = None,
        samples_per_epoch: int | None = None,
        seed: int = 42,
        shard_reuse: int = 1,
        norm_version: str = DEFAULT_NORM_VERSION,
        include_past_tendency: bool = False,
        block_global_cond: bool = False,
        block_px: int = 64,
    ) -> None:
        super().__init__(
            data_dir=data_dir,
            split=split,
            patch_size=patch_size,
            tile_stride=tile_stride,
            random_crop=random_crop,
            samples_per_epoch=samples_per_epoch,
            seed=seed,
            shard_reuse=shard_reuse,
            norm_version=norm_version,
            include_past_tendency=include_past_tendency,
            block_global_cond=block_global_cond,
            block_px=block_px,
        )
        self.max_steps = int(max_steps)
        # Filter anchors so all frames t0 .. t0 + max_steps are valid & in-split
        valid_set = set(int(a) for a in self.anchors)
        self.anchors = np.asarray(
            [t0 for t0 in self.anchors if all((int(t0) + k) in valid_set for k in range(self.max_steps))],
            dtype=np.int64,
        )

    def _read_cerra_seq(self, t0: int, L: int, y0: int, x0: int) -> np.ndarray:
        y1, x1 = y0 + self.patch_size, x0 + self.patch_size
        p_first = str(self.periods_by_t[t0])
        p_last = str(self.periods_by_t[t0 + L - 1])
        if p_first == p_last:
            l0 = int(self.local_idx_by_t[t0])
            raw = np.asarray(self.cerra_arrays[p_first][l0 : l0 + L, y0:y1, x0:x1, :], dtype=np.float32)
        else:
            frames = [
                np.asarray(
                    self.cerra_arrays[str(self.periods_by_t[t0 + k])][int(self.local_idx_by_t[t0 + k]), y0:y1, x0:x1, :],
                    dtype=np.float32,
                )
                for k in range(L)
            ]
            raw = np.stack(frames, axis=0)
        # (L, H, W, 57) -> (L, 57, H, W)
        c = (np.transpose(raw, (0, 3, 1, 2)) - self.cerra_mean[None]) / self.cerra_std[None]
        return np.clip(c, -8.0, 8.0)

    def _read_sat_seq(self, t0: int, L: int, y0: int, x0: int) -> tuple[np.ndarray, np.ndarray]:
        P = self.patch_size
        p_first = str(self.periods_by_t[t0])
        p_last = str(self.periods_by_t[t0 + L - 1])
        if p_first == p_last and p_first in self.sat_arrays:
            l0 = int(self.local_idx_by_t[t0])
            raw = np.asarray(self.sat_arrays[p_first][l0 : l0 + L, y0 : y0 + P, x0 : x0 + P, :], dtype=np.float32)
            vals = np.transpose(raw[..., :11], (0, 3, 1, 2))
            mask = (raw[..., 11:12] > 0.5).transpose(0, 3, 1, 2).astype(np.float32)
            norm = self.norm_profile.normalize_sat(vals, mask)
            return norm, mask
        s_list, m_list = [], []
        for k in range(L):
            sk, mk = self._read_sat_frame(t0 + k, y0, x0)
            s_list.append(sk)
            m_list.append(mk)
        return np.stack(s_list, axis=0), np.stack(m_list, axis=0)

    def _read_radar_seq(self, t0: int, L: int, y0: int, x0: int) -> tuple[np.ndarray, np.ndarray]:
        P = self.patch_size
        if self.radar_arr is None:
            z = np.zeros((L, 1, P, P), dtype=np.float32)
            return z, z
        raw = np.asarray(self.radar_arr[t0 : t0 + L, y0 : y0 + P, x0 : x0 + P, :], dtype=np.float32)
        mask = (raw[..., 1:2] > 0.5).transpose(0, 3, 1, 2).astype(np.float32)
        rad = self.norm_profile.normalize_radar(raw[..., 0:1].transpose(0, 3, 1, 2), mask)
        return rad, mask

    def __getitem__(self, idx: int) -> dict[str, np.ndarray]:
        P = self.patch_size
        L = self.max_steps + 1
        if self.random_crop:
            t0 = int(self.anchors[int(self.rng.integers(0, len(self.anchors)))])
            y0 = int(self.rng.integers(0, self.ny - P + 1))
            x0 = int(self.rng.integers(0, self.nx - P + 1))
        else:
            n_tiles = len(self.tile_coords)
            t0 = int(self.anchors[idx // n_tiles])
            y0, x0 = self.tile_coords[idx % n_tiles]

        if self.include_past_tendency:
            c_all = self._read_cerra_seq(t0 - 1, L + 1, y0, x0)
            s_all, sm_all = self._read_sat_seq(t0 - 1, L + 1, y0, x0)
            r_all, rm_all = self._read_radar_seq(t0 - 1, L + 1, y0, x0)
            c_seq = c_all[1:]
            s_seq, sm_seq = s_all[1:], sm_all[1:]
            r_seq, rm_seq = r_all[1:], rm_all[1:]
            past_tendency0: np.ndarray | None = self._compute_past_tendency_np(
                c_all[1], c_all[0], s_all[1], sm_all[1], s_all[0], sm_all[0],
                r_all[1], rm_all[1], r_all[0], rm_all[0],
            )
        else:
            c_seq = self._read_cerra_seq(t0, L, y0, x0)            # (L, 57, P, P)
            s_seq, sm_seq = self._read_sat_seq(t0, L, y0, x0)      # (L, 11, P, P), (L, 1, P, P)
            r_seq, rm_seq = self._read_radar_seq(t0, L, y0, x0)    # (L, 1, P, P), (L, 1, P, P)
            past_tendency0 = None
        grid_seq = np.concatenate([c_seq, s_seq, r_seq], axis=1)  # (L, 69, P, P)

        if self.metar_idx is not None:
            m_list, mm_list = [], []
            for k in range(L):
                mk, mmk = self.metar_idx.rasterize_patch(t0 + k, y0, x0, P)
                m_list.append(mk)
                mm_list.append(mmk)
            metar_seq = np.stack(m_list, axis=0)       # (L, 6, P, P)
            metar_mask_seq = np.stack(mm_list, axis=0)  # (L, 6, P, P) bool
        else:
            metar_seq = np.zeros((L, 6, P, P), dtype=np.float32)
            metar_mask_seq = np.zeros((L, 6, P, P), dtype=bool)

        static_patch = self.static[:, y0 : y0 + P, x0 : x0 + P]

        # Global conditioning for each transition step k = 0 .. max_steps - 1 (t0+k -> t0+k+1)
        g_cond_seq = np.stack(
            [self._build_global_cond(t0 + k, y0, x0) for k in range(self.max_steps)],
            axis=0,
        )  # (max_steps, 14) or (max_steps, n_blocks, 14)

        sl_p = self.sin_lat[y0 : y0 + P, x0 : x0 + P]
        cl_p = self.cos_lat[y0 : y0 + P, x0 : x0 + P]
        sn_p = self.sin_lon[y0 : y0 + P, x0 : x0 + P]
        cn_p = self.cos_lon[y0 : y0 + P, x0 : x0 + P]
        solar_2d_seq = np.stack(
            [
                solar_step_insolation_2d(
                    float(self.cerra_unix_s[t0 + k]),
                    sl_p, cl_p, sn_p, cn_p,
                    step_hours=float(config.STEP_HOURS),
                )
                for k in range(self.max_steps)
            ],
            axis=0,
        )  # (max_steps, 3, P, P)

        sample = {
            "grid_seq": grid_seq,
            "metar_seq": metar_seq,
            "sat_mask_seq": sm_seq,
            "radar_mask_seq": rm_seq,
            "metar_mask_seq": metar_mask_seq,
            "static": static_patch,
            "solar_2d_seq": solar_2d_seq,
            "global_cond_seq": g_cond_seq,
            "time_idx": np.int64(t0),
            "yx": np.asarray([y0, x0], dtype=np.int64),
        }
        if self.landcover is not None:
            sample["landcover"] = self.landcover[:, y0 : y0 + P, x0 : x0 + P]
        if past_tendency0 is not None:
            sample["past_tendency"] = past_tendency0
        return sample
