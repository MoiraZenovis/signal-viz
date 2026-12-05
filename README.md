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

```
pip install -r requirements.txt
python -m sigviz                          # demo: makes a synthetic 4-channel recording
python -m sigviz my_recording.csv --out results
python -m sigviz raw.csv --fs 250 --band 1 35 --notch 50
```

Example output from the demo run (`examples/summary.json`): 24 beats on each of the 4 channels over 20 s, with a mean heart rate of 73.2 bpm (the generator's setting is 72 bpm, with beat-to-beat variation).

The interactive view is at `examples/interactive.html` (download it and open it in a browser; it loads plotly from its CDN).

## Tests

```
python -m pytest -q
```

The 9 tests check that:
- the filter cuts 60 Hz hum by more than 20 dB and baseline wander by more than 10 dB;
- detected beats match the generator's true beat times within 20 ms on every channel, including an inverted one;
- the measured heart rate is within 4 bpm of the setting;
- bad CSVs, such as a missing sampling rate, non-increasing time or text in a channel, are rejected with a clear message;
- an impossible filter band is rejected;
- the command line writes all four outputs.

## Files

```
sigviz/synth.py      synthetic multichannel recordings with known beat times
sigviz/process.py    load_csv, clean, detect_beats, summarize
sigviz/plots.py      stacked channels, spectrum + spectrogram, interactive HTML
sigviz/__main__.py   command line
tests/               pytest suite
examples/            output of `python -m sigviz` on the synthetic recording
```

Requires Python 3.10+, numpy, pandas, scipy, matplotlib, plotly.

MIT licensed. Made by Moira.
