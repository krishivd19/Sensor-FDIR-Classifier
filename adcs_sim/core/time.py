"""UTC time, Julian Date, Julian centuries, and GMST utilities."""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

_J2000_JD: float = 2451545.0
_DAYS_PER_JULIAN_CENTURY: float = 36525.0
_SECONDS_PER_DAY: float = 86400.0
_TWO_PI: float = 2.0 * math.pi
_SEC_TO_RAD_SIDEREAL: float = math.pi / 43200.0

# IAU-1982 GMST polynomial coefficients (seconds of time)
_GMST_C0: float = 67310.54841
_GMST_C1: float = 876600.0 * 3600.0 + 8640184.812866
_GMST_C2: float = 0.093104
_GMST_C3: float = -6.2e-6


def ensure_utc(dt: datetime) -> datetime:
    """Ensure a datetime is timezone-aware UTC."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def datetime_to_jd_parts(dt_utc: datetime) -> tuple[float, float]:
    """Convert UTC datetime to two-part Julian Date (jd_whole_day, jd_frac) for sgp4."""
    utc = ensure_utc(dt_utc)
    year = utc.year
    month = utc.month
    day = utc.day

    if month <= 2:
        year -= 1
        month += 12

    a = year // 100
    b = 2 - a + (a // 4)
    jd_day = float(int(365.25 * (year + 4716)) + int(30.6001 * (month + 1)) + day + b - 1524.5)

    sec_of_day = (
        utc.hour * 3600.0 + utc.minute * 60.0 + utc.second + utc.microsecond * 1.0e-6
    )
    return jd_day, sec_of_day / _SECONDS_PER_DAY


def datetime_to_jd(dt_utc: datetime) -> float:
    """Convert UTC datetime to scalar Julian Date."""
    jd_day, jd_frac = datetime_to_jd_parts(dt_utc)
    return jd_day + jd_frac


def jd_to_datetime(jd_utc: float) -> datetime:
    """Convert scalar Julian Date to timezone-aware UTC datetime."""
    jd_shifted = jd_utc + 0.5
    z = int(math.floor(jd_shifted))
    f = jd_shifted - z
    if z < 2299161:
        a = z
    else:
        alpha = int((z - 1867216.25) / 36524.25)
        a = z + 1 + alpha - (alpha // 4)
    b = a + 1524
    c = int((b - 122.1) / 365.25)
    d = int(365.25 * c)
    e = int((b - d) / 30.6001)

    day_float = b - d - int(30.6001 * e) + f
    day = int(day_float)
    frac_day = day_float - day
    month = e - 1 if e < 14 else e - 13
    year = c - 4716 if month > 2 else c - 4715

    base = datetime(year, month, day, tzinfo=timezone.utc)
    return base + timedelta(seconds=frac_day * _SECONDS_PER_DAY)


def julian_centuries_j2000(jd_utc: float) -> float:
    """Compute Julian centuries elapsed since J2000.0 (2000-01-01T12:00:00Z)."""
    return (jd_utc - _J2000_JD) / _DAYS_PER_JULIAN_CENTURY


def decimal_year_from_datetime(dt_utc: datetime) -> float:
    """Convert UTC datetime to fractional Gregorian year (used by IGRF)."""
    utc = ensure_utc(dt_utc)
    year_start = datetime(utc.year, 1, 1, tzinfo=timezone.utc)
    next_year_start = datetime(utc.year + 1, 1, 1, tzinfo=timezone.utc)
    elapsed = (utc - year_start).total_seconds()
    year_len = (next_year_start - year_start).total_seconds()
    return float(utc.year) + elapsed / year_len


def gmst_rad(jd_utc: float) -> float:
    """Compute Greenwich Mean Sidereal Time (rad in [0, 2*pi)) via IAU-1982 formula."""
    t_ut1 = julian_centuries_j2000(jd_utc)
    gmst_sec = _GMST_C0 + _GMST_C1 * t_ut1 + _GMST_C2 * (t_ut1**2) + _GMST_C3 * (t_ut1**3)
    return (gmst_sec * _SEC_TO_RAD_SIDEREAL) % _TWO_PI


def tle_epoch_to_datetime(epochyr: int, epochdays: float) -> datetime:
    """Convert SGP4 Satrec (epochyr, epochdays) to UTC datetime."""
    full_year = 2000 + epochyr if epochyr < 57 else 1900 + epochyr
    jan1 = datetime(full_year, 1, 1, tzinfo=timezone.utc)
    return jan1 + timedelta(days=float(epochdays) - 1.0)
