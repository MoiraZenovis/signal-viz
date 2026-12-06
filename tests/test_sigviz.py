import json

import numpy as np
import pandas as pd
import pytest
from scipy import signal

from sigviz.__main__ import main
from sigviz.process import clean, detect_beats, load_csv, summarize
from sigviz.synth import make_recording


def test_synthetic_shape_and_truth():
    df, peaks = make_recording(seconds=10, fs=250, channels=3)
    assert list(df.columns) == ["time_s", "ch1", "ch2", "ch3"]
    assert len(df) == 2500
    assert 10 <= len(peaks) <= 14  # ~72 bpm over 10 s


def test_clean_removes_mains_and_wander():
    df, _ = make_recording(seconds=20, fs=500, channels=1)
    out = clean(df, 500)
    f, p_raw = signal.welch(df["ch1"].to_numpy(), fs=500, nperseg=2000)
    _, p_cln = signal.welch(out["ch1"].to_numpy(), fs=500, nperseg=2000)
    at = lambda hz: int(np.argmin(abs(f - hz)))
    assert p_cln[at(60)] < p_raw[at(60)] / 100      # 60 Hz hum down by > 20 dB
    assert p_cln[at(0.2)] < p_raw[at(0.2)] / 10     # baseline wander down by > 10 dB


@pytest.mark.parametrize("ch", ["ch1", "ch2", "ch3"])  # ch3 has inverted polarity
def test_beats_match_truth(ch):
    df, truth = make_recording(seconds=20, fs=500, channels=3)
    found = detect_beats(clean(df, 500)[ch].to_numpy(), 500) / 500
    assert len(found) == len(truth)
    assert np.max(np.abs(found - truth)) < 0.02     # within 20 ms


def test_heart_rate_close_to_setting():
    df, _ = make_recording(seconds=30, heart_rate=90)
    hr = summarize(clean(df, 500), 500)[0].mean_hr_bpm
    assert abs(hr - 90) < 4


def test_load_csv_checks(tmp_path):
    p = tmp_path / "a.csv"
    pd.DataFrame({"v1": [1.0, np.nan, 3.0], "v2": [0, 1, 2]}).to_csv(p, index=False)
    with pytest.raises(ValueError, match="sampling rate"):
        load_csv(p)
    df, fs = load_csv(p, fs=100)
    assert fs == 100 and df["v1"].tolist() == [1.0, 2.0, 3.0]
    q = tmp_path / "b.csv"
    pd.DataFrame({"time_s": [0, 0.01, 0.01], "v": [1, 2, 3]}).to_csv(q, index=False)
    with pytest.raises(ValueError, match="increasing"):
        load_csv(q)
    r = tmp_path / "c.csv"
    pd.DataFrame({"time_s": [0, 0.01], "v": ["a", "b"]}).to_csv(r, index=False)
    with pytest.raises(ValueError, match="non-numeric"):
        load_csv(r)
    b = tmp_path / "d.csv"
    pd.DataFrame({"time_s": [0, None, 0.02], "v": [1, 2, 3]}).to_csv(b, index=False)
    with pytest.raises(ValueError, match="blank or non-numeric"):
        load_csv(b)


def test_bad_band_rejected():
    df, _ = make_recording(seconds=2, fs=100, channels=1)
    with pytest.raises(ValueError):
        clean(df, 100, band=(1, 60))


def test_cli_end_to_end(tmp_path):
    df, _ = make_recording(seconds=8, channels=2)
    p = tmp_path / "rec.csv"
    df.to_csv(p, index=False)
    assert main([str(p), "--out", str(tmp_path / "o")]) == 0
    for name in ("channels.png", "spectrum.png", "interactive.html", "summary.json"):
        assert (tmp_path / "o" / name).stat().st_size > 1000 or name == "summary.json"
    s = json.loads((tmp_path / "o" / "summary.json").read_text())
    assert len(s["channels"]) == 2 and s["fs_hz"] == pytest.approx(500)


def test_cli_reports_bad_input_cleanly(tmp_path, capsys):
    p = tmp_path / "bad.csv"
    pd.DataFrame({"v": [1.0, 2.0, 3.0]}).to_csv(p, index=False)
    assert main([str(p), "--out", str(tmp_path / "o")]) == 2
    assert "--fs" in capsys.readouterr().err
    assert not (tmp_path / "o").exists()


@pytest.mark.parametrize("bpm", [40, 180, 195, 200])
def test_fast_heart_rate_with_variability(bpm):
    df, truth = make_recording(seconds=30, heart_rate=bpm, hrv=0.04, channels=1)
    found = detect_beats(clean(df, 500)["ch1"].to_numpy(), 500)
    assert len(found) == len(truth)
    assert abs(summarize(clean(df, 500), 500)[0].mean_hr_bpm - bpm) < 6


def test_noise_channel_has_no_rhythm():
    rng = np.random.default_rng(1)
    n = 10_000
    df = pd.DataFrame({"time_s": np.arange(n) / 500, "noise": rng.standard_normal(n)})
    s = summarize(clean(df, 500), 500)[0]
    assert s.rhythm_ok is False and s.mean_hr_bpm is None


def test_load_csv_rejects_infinite_and_short(tmp_path):
    df, _ = make_recording(seconds=4, channels=1)
    p = tmp_path / "inf_t.csv"
    d = df.copy(); d.loc[len(d) - 1, "time_s"] = np.inf; d.to_csv(p, index=False)
    with pytest.raises(ValueError, match="time column has infinite"):
        load_csv(p)
    q = tmp_path / "inf_ch.csv"
    d = df.copy(); d.loc[10, "ch1"] = np.inf; d.to_csv(q, index=False)
    with pytest.raises(ValueError, match="infinite"):
        load_csv(q)
    with pytest.raises(ValueError, match="positive"):
        load_csv(p, fs=0)


def test_cli_rejects_short_recording(tmp_path, capsys):
    df, _ = make_recording(seconds=4, channels=1)
    r = tmp_path / "short.csv"
    df.iloc[:200].to_csv(r, index=False)
    assert main([str(r), "--out", str(tmp_path / "o")]) == 2
    assert "too short" in capsys.readouterr().err
    assert not (tmp_path / "o").exists()


def test_api_guards():
    with pytest.raises(ValueError):
        make_recording(heart_rate=-60)
    with pytest.raises(ValueError):
        make_recording(hrv=2)
    with pytest.raises(ValueError, match="empty"):
        detect_beats(np.array([]), 500)
    df, _ = make_recording(seconds=3, channels=1)
    with pytest.raises(ValueError, match="positive"):
        clean(df, 0)
    with pytest.raises(ValueError, match="notch"):
        clean(df, 500, notch_hz=-50)


def test_cli_offset_time_and_many_channels(tmp_path):
    df, _ = make_recording(seconds=10, channels=34)
    df["time_s"] += 1000.0
    p = tmp_path / "off.csv"
    df.to_csv(p, index=False)
    assert main([str(p), "--out", str(tmp_path / "o")]) == 0
    s = json.loads((tmp_path / "o" / "summary.json").read_text())
    assert s["seconds"] == pytest.approx(10.0)
    assert len(s["channels"]) == 34 and s["fs_hz"] == 500
    html = (tmp_path / "o" / "interactive.html").read_text(encoding="utf-8")
    assert '"range":[1000.0,1008.0]' in html.replace(" ", "")


def test_cli_failure_writes_nothing(tmp_path, capsys):
    df, _ = make_recording(seconds=4, channels=1)
    df.loc[5, "ch1"] = np.inf
    p = tmp_path / "inf.csv"
    df.to_csv(p, index=False)
    assert main([str(p), "--out", str(tmp_path / "o")]) == 2
    assert "infinite" in capsys.readouterr().err
    assert not (tmp_path / "o").exists()



@pytest.mark.parametrize("bpm", [60, 90])
def test_tall_t_wave_is_not_a_beat(bpm):
    df, truth = make_recording(seconds=30, heart_rate=bpm, t_wave_mv=0.8, channels=1)
    found = detect_beats(clean(df, 500)["ch1"].to_numpy(), 500)
    assert len(found) == len(truth)


def test_smaller_alternate_beats_are_kept():
    df, truth = make_recording(seconds=30, heart_rate=180, alternans=0.5, channels=1)
    found = detect_beats(clean(df, 500)["ch1"].to_numpy(), 500)
    assert len(found) == len(truth)


@pytest.mark.parametrize("bpm", [50, 75])
def test_wide_beats_are_kept(bpm):
    # every second beat has a QRS three times wider, like alternating wide beats
    df, truth = make_recording(seconds=30, heart_rate=bpm, wide_qrs=3, channels=1)
    c = clean(df, 500)
    found = detect_beats(c["ch1"].to_numpy(), 500)
    assert len(found) == len(truth)
    assert np.abs(found / 500 - truth).max() < 0.02
    s = summarize(c, 500)[0]
    assert s.rhythm_ok and abs(s.mean_hr_bpm - 60 / np.mean(np.diff(truth))) < 2


@pytest.mark.parametrize("seed", [1, 7])
def test_wide_beat_t_wave_is_not_a_beat(seed):
    # the T wave after a wide beat must not count as a beat either
    df, truth = make_recording(seconds=30, heart_rate=90, wide_qrs=3, t_wave_mv=0.6, channels=4, seed=seed)
    c = clean(df, 500)
    for ch in ("ch1", "ch2", "ch3", "ch4"):
        assert len(detect_beats(c[ch].to_numpy(), 500)) == len(truth)


def test_t_wave_at_the_start_is_not_a_beat():
    df, truth = make_recording(seconds=30, heart_rate=60, channels=1)
    for cut in (0.5, 0.55, 0.6):  # the recording starts just after an R wave
        part = df[df.time_s >= cut].reset_index(drop=True)
        found = detect_beats(clean(part, 500)["ch1"].to_numpy(), 500)
        assert len(found) == int((truth >= cut).sum())


def test_cli_failure_during_plotting_creates_nothing(tmp_path, monkeypatch, capsys):
    import sigviz.plots as plots

    def broken(*args, **kwargs):
        raise ValueError("simulated plotting failure")
    monkeypatch.setattr(plots, "spectra", broken)
    df, _ = make_recording(seconds=4, channels=1)
    p = tmp_path / "rec.csv"
    df.to_csv(p, index=False)
    assert main([str(p), "--out", str(tmp_path / "new" / "o")]) == 2
    assert "simulated plotting failure" in capsys.readouterr().err
    assert not (tmp_path / "new").exists()


def test_display_decimation_keeps_the_end():
    from sigviz.plots import _minmax
    t = np.arange(50_003) / 500
    y = np.zeros_like(t)
    y[-3] = 5.0
    ts, ys = _minmax(t, y, max_points=1000)
    assert len(ts) <= 1000 and ys.max() == 5.0 and ts[-1] >= t[-3]
