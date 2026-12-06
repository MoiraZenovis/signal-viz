"""Loading, cleaning and measuring multichannel voltage recordings."""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal

MIN_SECONDS = 2.0  # the band-pass filter and the spectrogram need at least this much data
MAX_RR_CV = 0.3    # beat-to-beat intervals varying more than this (std / mean) are not a clear rhythm
MIN_SNR = 6.0      # beats must stand this far above the channel's robust noise level
WIDE_PEAK = 2.0    # a peak more than this many times wider than the narrow ones may be a T wave
T_WINDOW_S = 0.45  # ... if it also comes this soon after the previous kept beat and is lower than it


def _check_fs(fs) -> float:
    if isinstance(fs, bool) or not isinstance(fs, (int, float, np.integer, np.floating)):
        raise ValueError(f"sampling rate must be a number, got {fs!r}")
    if not math.isfinite(fs) or fs <= 0:
        raise ValueError(f"sampling rate must be a positive number of Hz, got {fs}")
    return float(fs)


def load_csv(path: str | Path, time_col: str = "time_s", fs: float | None = None) -> tuple[pd.DataFrame, float]:
    """Read a CSV with one column per channel. Returns (frame, sampling rate in Hz).

    If there is no time column, pass ``fs`` and one is added. Non-numeric or
    infinite channel values are rejected; gaps (NaN) are filled by linear
    interpolation. A warning is issued if rows seem to be missing (uneven time steps).
    """
    if fs is not None:
        fs = _check_fs(fs)
    df = pd.read_csv(path)
    if time_col not in df.columns:
        if fs is None:
            raise ValueError(f"no '{time_col}' column: give the sampling rate (--fs on the command line, fs= in Python)")
        df.insert(0, time_col, np.arange(len(df)) / fs)
    chans = [c for c in df.columns if c != time_col]
    if not chans:
        raise ValueError("no channel columns found")
    bad = [c for c in chans if not pd.api.types.is_numeric_dtype(df[c])]
    if bad:
        raise ValueError(f"non-numeric channel columns: {bad}")
    empty = [c for c in chans if df[c].isna().all()]
    if empty:
        raise ValueError(f"channel columns with no values: {empty}")
    infinite = [c for c in chans if np.isinf(df[c].to_numpy(dtype=float)).any()]
    if infinite:
        raise ValueError(f"channel columns with infinite values: {infinite}")
    if len(df) < 2:
        raise ValueError("need at least two samples")
    t = pd.to_numeric(df[time_col], errors="coerce")
    if t.isna().any():
        rows = (np.flatnonzero(t.isna().to_numpy()) + 2).tolist()[:5]
        raise ValueError(f"time column has blank or non-numeric values (CSV lines {rows})")
    if np.isinf(t.to_numpy()).any():
        rows = (np.flatnonzero(np.isinf(t.to_numpy())) + 2).tolist()[:5]
        raise ValueError(f"time column has infinite values (CSV lines {rows})")
    df[time_col] = t
    dt = np.diff(t.to_numpy())
    if np.any(dt <= 0):
        raise ValueError("time column must be strictly increasing")
    med = float(np.median(dt))
    if fs is None:
        fs = round(1.0 / med, 6)
    if dt.max() > 1.5 * med:
        warnings.warn(f"uneven time steps (largest {dt.max():.4g} s, typical {med:.4g} s): rows may be missing, "
                      "and the filters assume even sampling", stacklevel=2)
    df[chans] = df[chans].interpolate(limit_direction="both")
    return df.rename(columns={time_col: "time_s"}), float(fs)


def clean(df: pd.DataFrame, fs: float, band: tuple[float, float] = (0.5, 40.0), notch_hz: float | None = 60.0) -> pd.DataFrame:
    """Zero-phase band-pass (Butterworth, 4th order) plus an optional mains notch."""
    fs = _check_fs(fs)
    lo, hi = band
    nyq = fs / 2
    if not 0 < lo < hi < nyq:
        raise ValueError(f"band must satisfy 0 < low < high < fs/2 ({nyq:g} Hz)")
    if notch_hz is not None and (not math.isfinite(notch_hz) or notch_hz < 0):
        raise ValueError(f"notch must be 0 (off) or a positive frequency in Hz, got {notch_hz}")
    chans = [c for c in df.columns if c != "time_s"]
    if not chans:
        raise ValueError("no channel columns to clean")
    x = df[chans].to_numpy(dtype=float).T
    if not np.isfinite(x).all():
        raise ValueError("channels contain NaN or infinite values (load_csv fills gaps; fill them before calling clean)")
    sos = signal.butter(4, [lo, hi], btype="bandpass", fs=fs, output="sos")
    if x.shape[1] <= 3 * (2 * len(sos) + 1):
        raise ValueError(f"recording is too short to filter: {x.shape[1]} samples")
    out = df.copy()
    y = signal.sosfiltfilt(sos, x, axis=1)
    if notch_hz and notch_hz < nyq:
        b, a = signal.iirnotch(notch_hz, Q=30, fs=fs)
        y = signal.filtfilt(b, a, y, axis=1)
    out[chans] = y.T
    return out


def detect_beats(x: np.ndarray, fs: float, min_rr_s: float = 0.2) -> np.ndarray:
    """R-peak sample indices in a cleaned channel (polarity is detected automatically).

    Peaks must reach half the 98th percentile and be at least ``min_rr_s`` apart
    (0.2 s, i.e. up to 300 bpm); within that distance the taller peak wins. A peak
    more than twice as wide (at half height) as the narrowest ones is dropped as a
    T wave when it comes within 0.45 s after the previous kept beat and is lower
    than it (or, before the first beat, is lower than the first narrow beat). So a
    tall T wave is not counted and a small beat is kept. A wide beat is kept when
    it is taller than the beat before it or comes more than 0.45 s after it, which
    at a steady rhythm means up to about 120 bpm.
    """
    fs = _check_fs(fs)
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        raise ValueError("empty signal")
    if not np.isfinite(x).all():
        raise ValueError("signal contains NaN or infinite values")
    if abs(x.min()) > abs(x.max()):
        x = -x
    height = np.percentile(x, 98) * 0.5
    peaks, _ = signal.find_peaks(x, height=height, distance=max(1, int(min_rr_s * fs)))
    if len(peaks) < 2:
        return peaks
    # A QRS complex is narrow; a T wave is broad, lower than its beat and close
    # after it. A wide peak that is not all three is a beat (e.g. a wide QRS).
    widths = signal.peak_widths(x, peaks, rel_height=0.5)[0] / fs
    narrow = widths <= WIDE_PEAK * float(np.percentile(widths, 10))
    keep = narrow.copy()
    if not narrow.any():
        return peaks
    first = int(np.argmax(narrow))
    last = None  # index of the latest kept peak, narrow or wide
    for k in range(len(peaks)):
        if not narrow[k]:
            if last is None:  # before any kept beat: the T wave of a beat cut off at the start
                keep[k] = k > first or x[peaks[k]] >= x[peaks[first]]
            else:
                keep[k] = not ((peaks[k] - peaks[last]) / fs <= T_WINDOW_S and x[peaks[k]] < x[peaks[last]])
        if keep[k]:
            last = k
    return peaks[keep]


def beat_snr(x: np.ndarray, peaks: np.ndarray) -> float:
    """Median beat height over the robust noise level (1.4826 x MAD) of the channel."""
    x = np.asarray(x, dtype=float)
    if abs(x.min()) > abs(x.max()):
        x = -x
    if len(peaks) == 0:
        return 0.0
    sigma = 1.4826 * float(np.median(np.abs(x - np.median(x))))
    return float(np.median(x[peaks]) / sigma) if sigma > 0 else float("inf")


@dataclass
class Summary:
    channel: str
    rms_mv: float
    peak_to_peak_mv: float
    beats: int
    mean_hr_bpm: float | None
    rhythm_ok: bool


def summarize(df: pd.DataFrame, fs: float) -> list[Summary]:
    """Per-channel RMS and peak-to-peak, plus beat count and mean heart rate.

    ``rhythm_ok`` is False (and ``mean_hr_bpm`` None) when there are fewer than
    three beats, the beat-to-beat intervals vary by more than 30%, or the beats
    stand less than 6x above the channel's noise level. That is what a channel
    without a clear heartbeat (noise, a disconnected lead) looks like. It is a
    rough, cautious check: a moderately noisy channel can still pass with a few
    extra or missed beats, and a correctly counted noisy channel can be flagged.
    """
    fs = _check_fs(fs)
    chans = [c for c in df.columns if c != "time_s"]
    if not chans or len(df) == 0:
        raise ValueError("nothing to summarize: no channels or no samples")
    rows = []
    for c in chans:
        x = df[c].to_numpy(dtype=float)
        peaks = detect_beats(x, fs)
        rr = np.diff(peaks) / fs
        ok = (len(rr) >= 2 and float(np.std(rr) / np.mean(rr)) <= MAX_RR_CV
              and beat_snr(x, peaks) >= MIN_SNR)
        hr = float(60.0 / np.mean(rr)) if ok else None
        rows.append(Summary(c, float(np.sqrt(np.mean(x ** 2))), float(np.ptp(x)), int(len(peaks)), hr, bool(ok)))
    return rows
