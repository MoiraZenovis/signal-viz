"""Static (matplotlib) and interactive (plotly) views of a recording."""
from __future__ import annotations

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


def _chans(df):
    return [c for c in df.columns if c != "time_s"]


def stacked(raw: pd.DataFrame, cleaned: pd.DataFrame, fs: float, out: Path, window_s: float = 6.0) -> Path:
    """Raw vs cleaned, one row per channel, first ``window_s`` seconds, R-peaks marked."""
    chans = _chans(raw)
    n = min(len(raw), int(window_s * fs))
    t = raw["time_s"].to_numpy()[:n]
    fig, axes = plt.subplots(len(chans), 1, figsize=(11, 1.9 * len(chans)), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, c, col in zip(axes, chans, COLORS * 4):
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
    ff, tt, sxx = signal.spectrogram(cleaned[c].to_numpy(), fs=fs, nperseg=int(fs), noverlap=int(fs * 0.9))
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
    """One self-contained HTML file: every channel, raw/cleaned toggle, zoom and range slider."""
    chans = _chans(raw)
    fig = make_subplots(rows=len(chans), cols=1, shared_xaxes=True, vertical_spacing=0.02, subplot_titles=chans)
    t = raw["time_s"].to_numpy()
    for i, c in enumerate(chans, start=1):
        col = COLORS[(i - 1) % len(COLORS)]
        fig.add_trace(go.Scattergl(x=t, y=raw[c], name=f"{c} raw", line=dict(color="#bbbbbb", width=1),
                                   legendgroup="raw", showlegend=i == 1, visible="legendonly"), row=i, col=1)
        fig.add_trace(go.Scattergl(x=t, y=cleaned[c], name=f"{c} cleaned", line=dict(color=col, width=1.2),
                                   legendgroup="cleaned", showlegend=i == 1), row=i, col=1)
        pk = detect_beats(cleaned[c].to_numpy(), fs)
        fig.add_trace(go.Scattergl(x=t[pk], y=cleaned[c].to_numpy()[pk], mode="markers", name="beats",
                                   marker=dict(symbol="triangle-down", size=6, color="black"),
                                   legendgroup="beats", showlegend=i == 1), row=i, col=1)
        fig.update_yaxes(title_text="mV", row=i, col=1)
    fig.update_xaxes(rangeslider=dict(visible=True, thickness=0.05), row=len(chans), col=1, title_text="time (s)")
    fig.update_layout(height=220 * len(chans) + 120, title="Multichannel recording (click legend items to show raw)",
                      template="plotly_white", hovermode="x unified", margin=dict(l=60, r=20, t=70, b=40))
    fig.update_xaxes(range=[0, min(t[-1], 8)])
    fig.write_html(out, include_plotlyjs="cdn", full_html=True)
    return out
