"""Loading, cleaning and measuring multichannel voltage recordings."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal


def load_csv(path: str | Path, time_col: str = "time_s", fs: float | None = None) -> tuple[pd.DataFrame, float]:
    """Read a CSV with one column per channel. Returns (frame, sampling rate in Hz).

    If there is no time column, pass ``fs`` and one is added. Non-numeric
    channel columns are rejected; gaps (NaN) are filled by linear interpolation.
    """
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
    if len(df) < 2:
        raise ValueError("need at least two samples")
    t = pd.to_numeric(df[time_col], errors="coerce")
    if t.isna().any():
        rows = (np.flatnonzero(t.isna().to_numpy()) + 2).tolist()[:5]
        raise ValueError(f"time column has blank or non-numeric values (CSV lines {rows})")
    df[time_col] = t
    dt = np.diff(t.to_numpy())
    if np.any(dt <= 0):
        raise ValueError("time column must be strictly increasing")
    est_fs = 1.0 / float(np.median(dt))
    if fs is None:
        fs = est_fs
    df[chans] = df[chans].interpolate(limit_direction="both")
    return df.rename(columns={time_col: "time_s"}), float(fs)


def clean(df: pd.DataFrame, fs: float, band: tuple[float, float] = (0.5, 40.0), notch_hz: float | None = 60.0) -> pd.DataFrame:
    """Zero-phase band-pass (Butterworth, 4th order) plus an optional mains notch."""
    lo, hi = band
    nyq = fs / 2
    if not 0 < lo < hi < nyq:
        raise ValueError(f"band must satisfy 0 < low < high < fs/2 ({nyq:g} Hz)")
    sos = signal.butter(4, [lo, hi], btype="bandpass", fs=fs, output="sos")
    out = df.copy()
    chans = [c for c in df.columns if c != "time_s"]
    x = df[chans].to_numpy().T
    y = signal.sosfiltfilt(sos, x, axis=1)
    if notch_hz and notch_hz < nyq:
        b, a = signal.iirnotch(notch_hz, Q=30, fs=fs)
        y = signal.filtfilt(b, a, y, axis=1)
    out[chans] = y.T
    return out


def detect_beats(x: np.ndarray, fs: float, min_rr_s: float = 0.3) -> np.ndarray:
    """R-peak sample indices in a cleaned channel (polarity is detected automatically)."""
    x = np.asarray(x, dtype=float)
    if abs(x.min()) > abs(x.max()):
        x = -x
    height = np.percentile(x, 98) * 0.5
    peaks, _ = signal.find_peaks(x, height=height, distance=max(1, int(min_rr_s * fs)))
    return peaks


@dataclass
class Summary:
    channel: str
    rms_mv: float
    peak_to_peak_mv: float
    beats: int
    mean_hr_bpm: float | None


def summarize(df: pd.DataFrame, fs: float) -> list[Summary]:
    """Per-channel RMS and peak-to-peak, plus beat count and mean heart rate."""
    chans = [c for c in df.columns if c != "time_s"]
    rows = []
    for c in chans:
        x = df[c].to_numpy()
        peaks = detect_beats(x, fs)
        hr = None
        if len(peaks) >= 2:
            hr = float(60.0 / np.mean(np.diff(peaks) / fs))
        rows.append(Summary(c, float(np.sqrt(np.mean(x ** 2))), float(np.ptp(x)), int(len(peaks)), hr))
    return rows
