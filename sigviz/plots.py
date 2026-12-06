"""Static (matplotlib) and interactive (plotly) views of a recording."""
from __future__ import annotations

from itertools import cycle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import signal

from .process import detect_beats

COLORS = ["#2a6f97", "#c8553d", "#3c8d5a", "#7b5ea7", "#b08900", "#4a4e69", "#d17a22", "#1b998b"]
MAX_POINTS = 20_000  # per trace in the interactive view; longer recordings are reduced to min/max pairs


def _minmax(t: np.ndarray, y: np.ndarray, max_points: int = MAX_POINTS) -> tuple[np.ndarray, np.ndarray]:
    """Keep the min and max of each block so peaks survive, with at most ``max_points`` points."""
    n = len(y)
    if n <= max_points:
        return t, y
    block = int(np.ceil(n / (max_points // 2 - 1)))
    m = n // block * block
    yb = y[:m].reshape(-1, block)
    tb = t[:m].reshape(-1, block)
    i_lo, i_hi = yb.argmin(axis=1), yb.argmax(axis=1)
    first = np.minimum(i_lo, i_hi)[:, None]
    second = np.maximum(i_lo, i_hi)[:, None]
    idx = np.hstack([first, second])
    rows = np.arange(len(yb))[:, None]
    ts, ys = tb[rows, idx].ravel(), yb[rows, idx].ravel()
    if m < n:  # the leftover samples at the end form one last, shorter block
        lo, hi = m + int(np.argmin(y[m:])), m + int(np.argmax(y[m:]))
        tail = sorted({lo, hi})
        ts, ys = np.concatenate([ts, t[tail]]), np.concatenate([ys, y[tail]])
    return ts, ys


def _chans(df):
    return [c for c in df.columns if c != "time_s"]


def stacked(raw: pd.DataFrame, cleaned: pd.DataFrame, fs: float, out: Path, window_s: float = 6.0) -> Path:
    """Raw vs cleaned, one row per channel, first ``window_s`` seconds, R-peaks marked."""
    chans = _chans(raw)
    n = min(len(raw), int(window_s * fs))
    t = raw["time_s"].to_numpy()[:n]
    fig, axes = plt.subplots(len(chans), 1, figsize=(11, 1.9 * len(chans)), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, c, col in zip(axes, chans, cycle(COLORS)):
        ax.plot(t, raw[c].to_numpy()[:n], color="#bbbbbb", lw=0.8, label="raw")
        y = cleaned[c].to_numpy()[:n]
        ax.plot(t, y, color=col, lw=1.1, label="cleaned")
        pk = detect_beats(cleaned[c].to_numpy(), fs)
        pk = pk[pk < n]
        ax.plot(t[pk], y[pk], "v", color="black", ms=4, label="detected beat")
        ax.set_ylabel(f"{c}\n(mV)", rotation=0, ha="right", va="center")
        ax.grid(alpha=0.25)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=3, frameon=False, fontsize=8)
    axes[-1].set_xlabel("time (s)")
    fig.suptitle("Multichannel recording: raw vs band-pass + notch filtered", x=0.01, ha="left")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def spectra(raw: pd.DataFrame, cleaned: pd.DataFrame, fs: float, out: Path) -> Path:
    """Welch power spectral density of the first channel, raw vs cleaned, plus a spectrogram."""
    c = _chans(raw)[0]
    f, p_raw = signal.welch(raw[c].to_numpy(), fs=fs, nperseg=int(min(len(raw), 4 * fs)))
    _, p_cln = signal.welch(cleaned[c].to_numpy(), fs=fs, nperseg=int(min(len(raw), 4 * fs)))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.6))
    a1.semilogy(f, p_raw, color="#bbbbbb", label="raw")
    a1.semilogy(f, p_cln, color=COLORS[0], label="cleaned")
    fmax = min(100, fs / 2)
    a1.set_xlim(0, fmax)
    vis = (f > 0) & (f <= fmax)
    a1.set_ylim(min(p_cln[vis].min(), p_raw[vis].min()) * 0.5, max(p_cln[vis].max(), p_raw[vis].max()) * 2)
    a1.set_xlabel("frequency (Hz)")
    a1.set_ylabel("PSD (mV²/Hz)")
    a1.set_title(f"{c}: power spectrum (Welch)")
    a1.legend(frameon=False)
    a1.grid(alpha=0.25)
    nper = int(min(fs, len(cleaned)))
    ff, tt, sxx = signal.spectrogram(cleaned[c].to_numpy(), fs=fs, nperseg=nper, noverlap=int(nper * 0.9))
    db = 10 * np.log10(sxx + 1e-12)
    shown = db[ff <= 40]
    mesh = a2.pcolormesh(tt, ff, db, shading="auto", cmap="viridis", vmin=np.percentile(shown, 5), vmax=shown.max())
    fig.colorbar(mesh, ax=a2, label="power (dB)")
    a2.set_ylim(0, 40)
    a2.set_xlabel("time (s)")
    a2.set_ylabel("frequency (Hz)")
    a2.set_title(f"{c}: spectrogram (cleaned, dB)")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def interactive(raw: pd.DataFrame, cleaned: pd.DataFrame, fs: float, out: Path) -> Path:
    """One HTML file: every channel, raw/cleaned toggle, zoom and range slider.

    Plotly is loaded from its CDN. Traces longer than MAX_POINTS samples are
    reduced to per-block min/max pairs for display (beat markers stay exact),
    so the file stays small for long recordings.
    """
    chans = _chans(raw)
    fig = make_subplots(rows=len(chans), cols=1, shared_xaxes=True, vertical_spacing=0.02, subplot_titles=chans)
    t = raw["time_s"].to_numpy()
    for i, c in enumerate(chans, start=1):
        col = COLORS[(i - 1) % len(COLORS)]
        hover = f"{c} %{{y:.3f}} mV<extra></extra>"
        tr, yr = _minmax(t, raw[c].to_numpy())
        fig.add_trace(go.Scattergl(x=tr, y=yr, name="raw (all channels)", line=dict(color="#bbbbbb", width=1),
                                   hovertemplate=hover, legendgroup="raw", showlegend=i == 1,
                                   visible="legendonly"), row=i, col=1)
        y = cleaned[c].to_numpy()
        tc, yc = _minmax(t, y)
        fig.add_trace(go.Scattergl(x=tc, y=yc, name="cleaned (all channels)", line=dict(color=col, width=1.2),
                                   hovertemplate=hover, legendgroup="cleaned", showlegend=i == 1), row=i, col=1)
        pk = detect_beats(y, fs)
        fig.add_trace(go.Scattergl(x=t[pk], y=y[pk], mode="markers", name="beats (all channels)",
                                   marker=dict(symbol="triangle-down", size=6, color="black"),
                                   hovertemplate=f"{c} beat<extra></extra>", legendgroup="beats",
                                   showlegend=i == 1), row=i, col=1)
        fig.update_yaxes(title_text="mV", row=i, col=1)
    fig.update_xaxes(rangeslider=dict(visible=True, thickness=0.05), row=len(chans), col=1, title_text="time (s)")
    fig.update_layout(height=220 * len(chans) + 120, title="Multichannel recording (click legend items to show raw)",
                      template="plotly_white", hovermode="x unified", margin=dict(l=60, r=20, t=70, b=40))
    fig.update_xaxes(range=[t[0], min(t[-1], t[0] + 8)])
    fig.write_html(out, include_plotlyjs="cdn", full_html=True, div_id="sigviz")
    return out
