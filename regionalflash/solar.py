"""Vectorized suncalc solar position features (matching suncalc-py / suncalc.js)."""
from __future__ import annotations

import numpy as np

_RAD = np.pi / 180.0
_DAY_S = 86400.0
_J1970 = 2440588.0
_J2000 = 2451545.0
_OBLIQ = _RAD * 23.4397


def sun_position(
    unix_s: np.ndarray | float,
    lon_deg: np.ndarray | float,
    lat_deg: np.ndarray | float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(azimuth_rad, altitude_rad)` matching `suncalc.get_position`."""
    d = (np.asarray(unix_s, dtype=np.float64) / _DAY_S) - 0.5 + _J1970 - _J2000
    lw = _RAD * (-np.asarray(lon_deg, dtype=np.float64))
    phi = _RAD * np.asarray(lat_deg, dtype=np.float64)

    m = _RAD * (357.5291 + 0.98560028 * d)
    c = _RAD * (1.9148 * np.sin(m) + 0.02 * np.sin(2.0 * m) + 0.0003 * np.sin(3.0 * m))
    l = m + c + _RAD * 102.9372 + np.pi

    dec = np.arcsin(np.sin(_OBLIQ) * np.sin(l))
    ra = np.arctan2(np.sin(l) * np.cos(_OBLIQ), np.cos(l))
    h = _RAD * (280.16 + 360.9856235 * d) - lw - ra

    az = np.arctan2(np.sin(h), np.cos(h) * np.sin(phi) - np.tan(dec) * np.cos(phi))
    alt = np.arcsin(np.sin(phi) * np.sin(dec) + np.cos(phi) * np.cos(dec) * np.cos(h))
    return az, alt


def solar_step_features(
    ctx_unix_s: np.ndarray | float,
    tgt_unix_s: np.ndarray | float,
    noon_unix_s: np.ndarray | float,
    lon_deg: np.ndarray | float,
    lat_deg: np.ndarray | float,
) -> np.ndarray:
    """Return 8D solar geometry features for AdaLN conditioning over a 3h forecast step:
    `[sin(az_ctx), cos(az_ctx), sin(alt_ctx), sin(noon_alt),
      sin(az_tgt), cos(az_tgt), sin(alt_tgt), sin(alt_tgt) - sin(alt_ctx)]`.
    """
    az_c, alt_c = sun_position(ctx_unix_s, lon_deg, lat_deg)
    az_t, alt_t = sun_position(tgt_unix_s, lon_deg, lat_deg)
    _, alt_noon = sun_position(noon_unix_s, lon_deg, lat_deg)

    sin_alt_c = np.sin(alt_c)
    sin_alt_t = np.sin(alt_t)
    feats = np.stack(
        [
            np.sin(az_c),
            np.cos(az_c),
            sin_alt_c,
            np.sin(alt_noon),
            np.sin(az_t),
            np.cos(az_t),
            sin_alt_t,
            sin_alt_t - sin_alt_c,
        ],
        axis=-1,
    )
    return feats.astype(np.float32)


N_SOLAR_2D_CHANNELS = 3  # [insol(t0), insol(t0 + 1.5h), insol(t0 + 3h)]


def _solar_ephemeris_scalar(unix_s: float) -> tuple[float, float, float, float, float]:
    """Return scalar `(sin_dec, cos_dec, sin_gmst_ra, cos_gmst_ra, ecc_factor)` for `unix_s`.

    Matches `sun_position` identically while factoring all time-only trigonometry out of
    2D spatial grid evaluations. `ecc_factor = 1 + 0.0334 * cos(M)` accounts for Earth's
    orbital eccentricity (~±3.3% seasonal TOA irradiance variation).
    """
    d = (float(unix_s) / _DAY_S) - 0.5 + _J1970 - _J2000
    m = _RAD * (357.5291 + 0.98560028 * d)
    c = _RAD * (1.9148 * np.sin(m) + 0.02 * np.sin(2.0 * m) + 0.0003 * np.sin(3.0 * m))
    l = m + c + _RAD * 102.9372 + np.pi

    sin_l = float(np.sin(l))
    cos_l = float(np.cos(l))
    sin_dec = float(np.sin(_OBLIQ)) * sin_l
    cos_dec = float(np.sqrt(max(0.0, 1.0 - sin_dec * sin_dec)))
    ra = float(np.arctan2(sin_l * np.cos(_OBLIQ), cos_l))
    gmst_minus_ra = float(_RAD * (280.16 + 360.9856235 * d) - ra)
    ecc_factor = float(1.0 + 0.0334 * np.cos(m))
    return sin_dec, cos_dec, float(np.sin(gmst_minus_ra)), float(np.cos(gmst_minus_ra)), ecc_factor


def toa_solar_insolation_2d(
    unix_s: float,
    sin_lat: np.ndarray,
    cos_lat: np.ndarray,
    sin_lon: np.ndarray,
    cos_lon: np.ndarray,
) -> np.ndarray:
    """Fast exact 2D per-pixel normalized TOA solar insolation `(H, W)` in `[0, ~1.033]`.

    Computes `max(0, sin(solar_altitude)) * ecc_factor` with zero per-pixel trig calls using
    precomputed `(sin_lat, cos_lat, sin_lon, cos_lon)` arrays.
    """
    sin_dec, cos_dec, sin_g, cos_g, ecc = _solar_ephemeris_scalar(unix_s)
    # h = (gmst - ra) + lon_rad  =>  cos(h) = cos(g)*cos(lon) - sin(g)*sin(lon)
    cos_h = cos_g * cos_lon - sin_g * sin_lon
    sin_alt = sin_lat * sin_dec + cos_lat * cos_dec * cos_h
    return (np.maximum(sin_alt, 0.0) * ecc).astype(np.float32)


def solar_step_insolation_2d(
    cerra_t0_unix_s: float,
    sin_lat: np.ndarray,
    cos_lat: np.ndarray,
    sin_lon: np.ndarray,
    cos_lon: np.ndarray,
    step_hours: float = 3.0,
) -> np.ndarray:
    """Return 3-channel 2D TOA solar insolation `(3, H, W)` for a forecast step `[t0, t0 + step_hours]`:
    `[insol(t0), insol(t0 + 0.5 * step_hours), insol(t0 + step_hours)]`.
    """
    dt_s = float(step_hours) * 3600.0
    i0 = toa_solar_insolation_2d(cerra_t0_unix_s, sin_lat, cos_lat, sin_lon, cos_lon)
    im = toa_solar_insolation_2d(cerra_t0_unix_s + 0.5 * dt_s, sin_lat, cos_lat, sin_lon, cos_lon)
    i1 = toa_solar_insolation_2d(cerra_t0_unix_s + dt_s, sin_lat, cos_lat, sin_lon, cos_lon)
    return np.stack([i0, im, i1], axis=0)


def solar_step_insolation_2d_from_latlon(
    cerra_t0_unix_s: float,
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
    step_hours: float = 3.0,
) -> np.ndarray:
    """Convenience wrapper computing `(3, H, W)` 2D TOA solar insolation directly from degree grids."""
    lat_rad = np.asarray(lat_deg, dtype=np.float32) * np.float32(_RAD)
    lon_rad = np.asarray(lon_deg, dtype=np.float32) * np.float32(_RAD)
    return solar_step_insolation_2d(
        cerra_t0_unix_s,
        np.sin(lat_rad),
        np.cos(lat_rad),
        np.sin(lon_rad),
        np.cos(lon_rad),
        step_hours=step_hours,
    )
