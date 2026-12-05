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
