"""Command line: python -m sigviz [recording.csv] [--out DIR] [--fs HZ] [--band LO HI] [--notch HZ|0]

With no CSV, a synthetic 4-channel recording is generated (and saved as
examples/synthetic.csv) so the whole pipeline can be tried without data.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import warnings
from dataclasses import asdict
from pathlib import Path

from . import plots
from .process import MIN_SECONDS, clean, load_csv, summarize
from .synth import make_recording


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="sigviz",
        description="Clean, measure and plot a multichannel voltage recording. "
        "Without a CSV, runs on a synthetic 4-channel demo recording.",
    )
    ap.add_argument("csv", nargs="?", help="CSV with a time_s column (or pass --fs) and one numeric column per channel")
    ap.add_argument("--out", default="out", help="output folder (default: ./out)")
    ap.add_argument("--fs", type=float, help="sampling rate in Hz; required if the CSV has no time_s column, and overrides it if it has one")
    ap.add_argument("--band", type=float, nargs=2, default=(0.5, 40.0), metavar=("LO", "HI"), help="band-pass edges in Hz (default: 0.5 40)")
    ap.add_argument("--notch", type=float, default=60.0, help="mains notch in Hz (50 or 60, default 60); 0 turns it off")
    a = ap.parse_args(argv)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            code = _run(a)
        for w in caught:
            print(f"sigviz: warning: {w.message}", file=sys.stderr)
        return code
    except (ValueError, FileNotFoundError, OSError) as e:
        print(f"sigviz: error: {e}", file=sys.stderr)
        return 2


def _run(a) -> int:
    out = Path(a.out)
    if a.csv:
        raw, fs = load_csv(a.csv, fs=a.fs)
    else:
        raw, _ = make_recording()
        fs = 500.0
        ex = Path(__file__).resolve().parent.parent / "examples" / "synthetic.csv"
        ex.parent.mkdir(exist_ok=True)
        raw.round(5).to_csv(ex, index=False)
    if len(raw) < MIN_SECONDS * fs:
        raise ValueError(f"recording is too short: {len(raw)} samples, need at least {MIN_SECONDS:g} s "
                         f"({int(MIN_SECONDS * fs)} samples at {fs:g} Hz)")
    if a.notch < 0:
        raise ValueError(f"--notch must be 0 (off) or a positive frequency in Hz, got {a.notch:g}")
    cleaned = clean(raw, fs, band=tuple(a.band), notch_hz=a.notch or None)
    summary = [asdict(s) for s in summarize(cleaned, fs)]
    t = raw["time_s"].to_numpy()
    report = json.dumps({"fs_hz": fs, "seconds": round(float(t[-1] - t[0] + 1 / fs), 6), "channels": summary},
                        indent=2, allow_nan=False)
    names = ["channels.png", "spectrum.png", "interactive.html", "summary.json"]
    # Build everything in a temporary folder first, so a failure creates nothing.
    with tempfile.TemporaryDirectory(prefix="sigviz-") as tmp:
        tmp = Path(tmp)
        plots.stacked(raw, cleaned, fs, tmp / names[0])
        plots.spectra(raw, cleaned, fs, tmp / names[1])
        plots.interactive(raw, cleaned, fs, tmp / names[2])
        (tmp / names[3]).write_text(report)
        out.mkdir(parents=True, exist_ok=True)
        for n in names:
            shutil.move(str(tmp / n), str(out / n))
    for s in summary:
        hr = f"{s['mean_hr_bpm']:.1f} bpm" if s["mean_hr_bpm"] else "n/a (no clear rhythm)"
        print(f"{s['channel']}: rms {s['rms_mv']:.3f} mV, p-p {s['peak_to_peak_mv']:.2f} mV, beats {s['beats']}, HR {hr}")
    print("wrote", ", ".join(str(out / n) for n in names))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
