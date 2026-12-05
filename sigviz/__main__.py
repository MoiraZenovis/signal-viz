"""Command line: python -m sigviz [recording.csv] [--out DIR] [--fs HZ] [--band LO HI] [--notch HZ|0]

With no CSV, a synthetic 4-channel recording is generated (and saved as
examples/synthetic.csv) so the whole pipeline can be tried without data.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from . import plots
from .process import clean, load_csv, summarize
from .synth import make_recording


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="sigviz", description=__doc__.splitlines()[0])
    ap.add_argument("csv", nargs="?", help="CSV with a time_s column (or pass --fs) and one column per channel")
    ap.add_argument("--out", default="out", help="output folder (default: out)")
    ap.add_argument("--fs", type=float, help="sampling rate in Hz if the CSV has no time_s column")
    ap.add_argument("--band", type=float, nargs=2, default=(0.5, 40.0), metavar=("LO", "HI"))
    ap.add_argument("--notch", type=float, default=60.0, help="mains notch in Hz (50 or 60); 0 turns it off")
    a = ap.parse_args(argv)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.csv:
        raw, fs = load_csv(a.csv, fs=a.fs)
    else:
        raw, _ = make_recording()
        fs = 500.0
        ex = Path(__file__).resolve().parent.parent / "examples" / "synthetic.csv"
        ex.parent.mkdir(exist_ok=True)
        raw.round(5).to_csv(ex, index=False)
    cleaned = clean(raw, fs, band=tuple(a.band), notch_hz=a.notch or None)
    files = [
        plots.stacked(raw, cleaned, fs, out / "channels.png"),
        plots.spectra(raw, cleaned, fs, out / "spectrum.png"),
        plots.interactive(raw, cleaned, fs, out / "interactive.html"),
    ]
    summary = [asdict(s) for s in summarize(cleaned, fs)]
    (out / "summary.json").write_text(json.dumps({"fs_hz": fs, "seconds": float(raw["time_s"].iloc[-1]), "channels": summary}, indent=2))
    for s in summary:
        hr = f"{s['mean_hr_bpm']:.1f} bpm" if s["mean_hr_bpm"] else "n/a"
        print(f"{s['channel']}: rms {s['rms_mv']:.3f} mV, p-p {s['peak_to_peak_mv']:.2f} mV, beats {s['beats']}, HR {hr}")
    print("wrote", ", ".join(str(f) for f in files), "and", out / "summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
