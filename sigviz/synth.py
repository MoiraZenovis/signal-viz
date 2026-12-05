"""Synthetic multichannel voltage recordings for demos and tests.

Nothing here is real patient data. The signals are made from simple models:
a Gaussian-sum ECG-like beat train, baseline wander, mains hum and white noise.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _beat(t: np.ndarray) -> np.ndarray:
    """One ECG-like beat (P, Q, R, S, T waves) as a sum of Gaussians, t in seconds from the R peak."""
    waves = [  # (centre s, width s, amplitude mV)
        (-0.20, 0.025, 0.12),   # P
        (-0.03, 0.010, -0.15),  # Q
        (0.00, 0.012, 1.10),    # R
        (0.03, 0.010, -0.25),   # S
        (0.25, 0.045, 0.30),    # T
    ]
    return sum(a * np.exp(-((t - c) ** 2) / (2 * w ** 2)) for c, w, a in waves)


def make_recording(
    seconds: float = 20.0,
    fs: int = 500,
    channels: int = 4,
    heart_rate: float = 72.0,
    hrv: float = 0.04,
    mains_hz: float = 60.0,
    noise_mv: float = 0.03,
    seed: int = 7,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Return (frame, r_peak_times).

    frame has a ``time_s`` column and one column per channel in millivolts
    (``ch1`` ... ``chN``). Each channel sees the same heartbeat with its own
    gain and polarity (like different leads), plus its own wander, hum and noise.
    r_peak_times are the true beat times in seconds, for testing detectors.
    """
    if seconds <= 0 or fs <= 0 or channels <= 0:
        raise ValueError("seconds, fs and channels must be positive")
    rng = np.random.default_rng(seed)
    n = int(round(seconds * fs))
    t = np.arange(n) / fs

    # Beat times with a little beat-to-beat variability.
    mean_rr = 60.0 / heart_rate
    peaks, now = [], 0.4
    while now < seconds - 0.4:
        peaks.append(now)
        now += mean_rr * (1 + hrv * rng.standard_normal())
    peaks = np.array(peaks)

    clean = np.zeros(n)
    for p in peaks:
        lo, hi = max(0, int((p - 0.4) * fs)), min(n, int((p + 0.6) * fs))
        clean[lo:hi] += _beat(t[lo:hi] - p)

    gains = np.linspace(1.0, 0.45, channels) * np.where(np.arange(channels) % 3 == 2, -1, 1)
    data = {"time_s": t}
    for i in range(channels):
        wander = 0.15 * np.sin(2 * np.pi * (0.2 + 0.05 * i) * t + rng.uniform(0, 2 * np.pi))
        hum = 0.05 * np.sin(2 * np.pi * mains_hz * t + rng.uniform(0, 2 * np.pi))
        noise = noise_mv * rng.standard_normal(n)
        data[f"ch{i + 1}"] = gains[i] * clean + wander + hum + noise
    return pd.DataFrame(data), peaks
