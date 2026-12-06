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

Outputs go to `./out` unless you pass `--out`. The demo run also saves its input as `examples/synthetic.csv`. Bad input (no time column and no `--fs`, blank, non-numeric or infinite values, a recording shorter than 2 seconds, an impossible band or sampling rate) stops with a one-line error message and exit code 2, and nothing is written: the outputs are built in a temporary folder and only moved into `--out` once all of them succeed. Uneven time steps (missing rows) print a warning, because the filters assume even sampling.

Example output from the demo run (`examples/summary.json`): 24 beats on each of the 4 channels over 20 s, with a mean heart rate of 73.2 bpm (the generator's setting is 72 bpm, with beat-to-beat variation).

The interactive view is at `examples/interactive.html` (download it and open it in a browser; it loads plotly from its CDN).

## Limits

- Beat detection is a simple threshold on the cleaned signal: peaks above half the 98th percentile and at least 0.2 s apart. A peak more than twice as wide (at half height) as the narrowest ones is dropped as a T wave when it comes within 0.45 s after the previous beat and is lower than it, so a tall T wave is not counted (including the T wave of a wide beat, or one at the very start of the recording) while a wide beat is kept. The tests cover 40, 180, 195 and 200 bpm with beat-to-beat variation, a T wave at 0.8 mV against a 1.1 mV R wave (60 and 90 bpm), every second beat at half height (180 bpm), every second beat with a 3x wider QRS (50 and 75 bpm), and the same with a 0.6 mV T wave at 90 bpm. From about 120 bpm (when beats come less than 0.45 s apart), alternating wide beats can be dropped as T waves; in a synthetic check at 150 and 180 bpm, all 24 such channels were flagged (see `rhythm_ok`) rather than given a wrong rate. From about 110 bpm, wide beats also fill enough of the trace to fail the noise-level check, so a channel can be flagged even when every beat is found. All of it is synthetic; it has not been tested on real patient data.
- `summary.json` gives each channel a `rhythm_ok` flag. It is false, and `mean_hr_bpm` is null, when there are fewer than 3 beats, the beat intervals vary by more than 30%, or the beats stand less than 6x above the channel's noise level (for example a disconnected lead). The beat count is still reported either way. It is a rough check. In a sweep of 600 synthetic channels (noise 0.03 to 0.4 mV, 50 to 180 bpm, 6 seeds, 30 s each), 15% of the channels with a wrong beat count still passed (their heart rate was off by a median of 4%, at most 18%), and 24% of the correctly counted channels were flagged.
- `channels.png` shows the first 6 seconds; `spectrum.png` shows the first channel only. The interactive view has every channel and the full length. For long recordings it draws each trace as min/max pairs (at most 20,000 points per trace, so peaks stay visible) to keep the file small; beat markers stay exact. Its range slider shows no preview of the traces (a limit of plotly's WebGL traces).
- If you pass `--fs` and the CSV also has a `time_s` column, `--fs` wins.
- The mains notch is skipped when its frequency is at or above half the sampling rate.
- Gaps inside a channel are filled by linear interpolation; a channel with no values at all is rejected.

## Tests

```
python -m pytest -q
```

The 30 tests check that:
- the synthetic generator returns the expected columns, length and number of beats;
- the filter cuts 60 Hz hum by more than 20 dB and baseline wander by more than 10 dB;
- detected beats match the generator's true beat times within 20 ms on each of three channels, including an inverted one (three tests);
- the measured heart rate is within 4 bpm of the setting;
- every beat is found at 40, 180, 195 and 200 bpm with beat-to-beat variation (four tests), with a tall T wave at 60 and 90 bpm (two tests), with every second beat at half height, with every second beat wide at 50 and 75 bpm (two tests), and the T wave of a wide beat or at the start of a recording is not counted (three tests);
- a channel of pure noise is flagged as having no clear rhythm;
- bad CSVs, such as a missing sampling rate, non-increasing, blank or infinite time values, text or infinite values in a channel, or a sampling rate of 0, are rejected with a clear message (two tests);
- an impossible filter band, a negative notch, an empty signal and impossible generator settings are rejected (two tests);
- the command line writes all four outputs;
- a recording whose time starts at 1000 s with 34 channels gives the right duration, every channel and an interactive view that opens on the data;
- the command line reports bad input (including a too-short recording) as a one-line error and writes nothing (three tests), and a failure while plotting leaves no output folder behind;
- the interactive view's display reduction keeps a spike at the very end of a long trace.

## Files

```
sigviz/synth.py      synthetic multichannel recordings with known beat times
sigviz/process.py    load_csv, clean, detect_beats, summarize
sigviz/plots.py      stacked channels, spectrum + spectrogram, interactive HTML
sigviz/__main__.py   command line
tests/               pytest suite
examples/            output of `python -m sigviz` on the synthetic recording
```

Dependencies: numpy, pandas, scipy, matplotlib, plotly 7 (see `requirements.txt`; plotly is pinned to the major version that built `examples/`).

MIT licensed. Made by Moira.
