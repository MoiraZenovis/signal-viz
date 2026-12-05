# signal-viz

Clean, measure and plot multichannel voltage recordings (ECG-style data) from a CSV, in one command.

![Four channels, raw in grey and filtered in colour, with detected beats marked](examples/channels.png)

**Everything in this repo uses synthetic data.** `sigviz/synth.py` generates ECG-like signals with baseline wander, 60 Hz mains hum and noise. It is a demonstration of a processing and plotting pipeline, not a medical device, and must not be used for diagnosis.

## What it does

| Step | How |
|---|---|
| Load | CSV with a `time_s` column (or pass `--fs`) and one numeric column per channel. Checks that time strictly increases, rejects non-numeric channels, fills gaps by linear interpolation. |
| Clean | Zero-phase 4th-order Butterworth band-pass (default 0.5–40 Hz) and a mains notch (60 Hz, or `--notch 50`, or `--notch 0` to turn it off). |
| Measure | Per channel: RMS, peak-to-peak, R-peak count and mean heart rate. Inverted leads are handled. Saved as `summary.json`. |
| Plot | `channels.png`: raw vs cleaned for every channel, with detected beats. `spectrum.png`: Welch PSD (raw vs cleaned) and a spectrogram. `interactive.html`: every channel in one zoomable page with a range slider and a raw/cleaned toggle. |

![Power spectrum before and after filtering, and a spectrogram](examples/spectrum.png)

## Use

Requires Python 3.10+. The tool runs from the repo folder (it is not a pip package).

```
git clone https://github.com/MoiraZenovis/signal-viz.git
cd signal-viz
pip install -r requirements.txt
python -m sigviz                          # demo: synthetic 4-channel recording, results in ./out
python -m sigviz my_recording.csv --out results
python -m sigviz raw.csv --fs 250 --band 1 35 --notch 50
```

Outputs go to `./out` unless you pass `--out`. The demo run also saves its input as `examples/synthetic.csv`. Bad input (no time column and no `--fs`, blank or non-numeric time values, text in a channel, an impossible band) stops with a one-line error message and exit code 2, before anything is written.

Example output from the demo run (`examples/summary.json`): 24 beats on each of the 4 channels over 20 s, with a mean heart rate of 73.2 bpm (the generator's setting is 72 bpm, with beat-to-beat variation).

The interactive view is at `examples/interactive.html` (download it and open it in a browser; it loads plotly from its CDN).

## Limits

- Beat detection is a simple threshold on the cleaned signal (half the 98th percentile, at least 0.3 s apart, so at most 200 bpm). It has only been tested on synthetic recordings, not on real patient data.
- `channels.png` shows the first 6 seconds; `spectrum.png` shows the first channel only. The interactive view has every channel and the full length.
- If you pass `--fs` and the CSV also has a `time_s` column, `--fs` wins.
- The mains notch is skipped when its frequency is at or above half the sampling rate.
- Gaps inside a channel are filled by linear interpolation; a channel with no values at all is rejected.

## Tests

```
python -m pytest -q
```

The 10 tests check that:
- the synthetic generator returns the expected columns, length and number of beats;
- the filter cuts 60 Hz hum by more than 20 dB and baseline wander by more than 10 dB;
- detected beats match the generator's true beat times within 20 ms on each of three channels, including an inverted one (three tests);
- the measured heart rate is within 4 bpm of the setting;
- bad CSVs, such as a missing sampling rate, non-increasing or blank time values, or text in a channel, are rejected with a clear message;
- an impossible filter band is rejected;
- the command line writes all four outputs;
- the command line reports bad input as a one-line error and writes nothing.

## Files

```
sigviz/synth.py      synthetic multichannel recordings with known beat times
sigviz/process.py    load_csv, clean, detect_beats, summarize
sigviz/plots.py      stacked channels, spectrum + spectrogram, interactive HTML
sigviz/__main__.py   command line
tests/               pytest suite
examples/            output of `python -m sigviz` on the synthetic recording
```

Dependencies: numpy, pandas, scipy, matplotlib, plotly (see `requirements.txt`).

MIT licensed. Made by Moira.
