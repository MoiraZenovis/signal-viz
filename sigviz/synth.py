"""Synthetic multichannel voltage recordings for demos and tests.

Nothing here is real patient data. The signals are made from simple models:
a Gaussian-sum ECG-like beat train, baseline wander, mains hum and white noise.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _beat(t: np.ndarray, t_wave_mv: float = 0.30, qrs_scale: float = 1.0) -> np.ndarray:
    """One ECG-like beat (P, Q, R, S, T waves) as a sum of Gaussians, t in seconds from the R peak.

    ``qrs_scale`` widens the Q, R and S waves (and their spacing) by that factor.
    """
    q = qrs_scale
    waves = [  # (centre s, width s, amplitude mV)
        (-0.20, 0.025, 0.12),   # P
        (-0.03 * q, 0.010 * q, -0.15),  # Q
        (0.00, 0.012 * q, 1.10),    # R
        (0.03 * q, 0.010 * q, -0.25),   # S
        (0.25, 0.045, t_wave_mv),  # T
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
    t_wave_mv: float = 0.30,
    alternans: float = 0.0,
    wide_qrs: float = 1.0,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Return (frame, r_peak_times).

    frame has a ``time_s`` column and one column per channel in millivolts
    (``ch1`` ... ``chN``). Each channel sees the same heartbeat with its own
    gain and polarity (like different leads), plus its own wander, hum and noise.
    r_peak_times are the true beat times in seconds, for testing detectors.
    ``t_wave_mv`` sets the T-wave height (the R wave is 1.1 mV) and ``alternans``
    shrinks every second beat by that fraction; ``wide_qrs`` widens the QRS of every
    second beat by that factor (like alternating wide beats). These test detectors on harder cases.
    """
    if seconds <= 0 or fs <= 0 or channels <= 0:
        raise ValueError("seconds, fs and channels must be positive")
    if not heart_rate > 0:
        raise ValueError("heart_rate must be positive")
    if not 0 <= hrv < 0.5:
        raise ValueError("hrv must be at least 0 and below 0.5")
    if not 0 <= alternans < 1:
        raise ValueError("alternans must be at least 0 and below 1")
    if not 1 <= wide_qrs <= 5:
        raise ValueError("wide_qrs must be between 1 and 5")
    rng = np.random.default_rng(seed)
    n = int(round(seconds * fs))
    t = np.arange(n) / fs

    # Beat times with a little beat-to-beat variability.
    mean_rr = 60.0 / heart_rate
    peaks, now = [], 0.4
    while now < seconds - 0.4:
        peaks.append(now)
        now += mean_rr * max(0.5, 1 + hrv * rng.standard_normal())  # never shorter than half the mean
    peaks = np.array(peaks)

    clean = np.zeros(n)
    for k, p in enumerate(peaks):
        lo, hi = max(0, int((p - 0.4) * fs)), min(n, int((p + 0.6) * fs))
        beat = _beat(t[lo:hi] - p, t_wave_mv, wide_qrs if k % 2 else 1.0)
        clean[lo:hi] += beat * (1 - alternans) if k % 2 else beat

    gains = np.linspace(1.0, 0.45, channels) * np.where(np.arange(channels) % 3 == 2, -1, 1)
    data = {"time_s": t}
    for i in range(channels):
        wander = 0.15 * np.sin(2 * np.pi * (0.2 + 0.05 * i) * t + rng.uniform(0, 2 * np.pi))
        hum = 0.05 * np.sin(2 * np.pi * mains_hz * t + rng.uniform(0, 2 * np.pi))
        noise = noise_mv * rng.standard_normal(n)
        data[f"ch{i + 1}"] = gains[i] * clean + wander + hum + noise
    return pd.DataFrame(data), peaks
