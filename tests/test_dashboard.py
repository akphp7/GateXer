"""Runs the whole app headless on small untrained models and synthetic data (the real checkpoints are not in git)."""
import json
import os
import zipfile

import numpy as np
import pandas as pd
import pytest
import torch

pytest.importorskip("streamlit")
pytest.importorskip("plotly")
import fetch_assets
import gx_infer as GI
from model import GateXer
from official import Official

T, X = ["load", "solar", "wind"], ["temp", "ws100", "ghi", "cloud"]
GRID = "eia_ERCO"
APP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "dashboard", "app.py")


def checkpoint(path, preset, seed, df):
    torch.manual_seed(seed)
    S, E, d = 3, 4, 16
    ar = dict(preset=preset, S=S, E=E, seq=168, pred=24, d=d, layers=2, patch=24, cross="gated", ple=0, decomp=25, n_marks=6, fm=0, snb=0)
    if preset == "full":
        m = GateXer(S, E, 6, 168, 24, 24, d, 4, 2, 2 * d, 0.1, "gated", False, 2, 1, 25, 0)
    else:
        m = Official(preset, S, S + E, 168, 24, d, 4, 2, 2 * d, 0.1, 24)
    v = df[T + X].values
    torch.save(dict(arch=ar, state=m.state_dict(), targets=T, exog=X, mu=v.mean(0), sd=v.std(0) + 1e-6), path)


@pytest.fixture(scope="module")
def assets(tmp_path_factory):
    root = tmp_path_factory.mktemp("assets")
    for d in (f"models/{GRID}", "data", "daily", "meta"):
        os.makedirs(root / d)
    t = pd.date_range("2025-09-20", periods=24 * 27, freq="h")
    r = np.random.default_rng(0)
    day = np.clip(np.sin((t.hour - 6) / 12 * np.pi), 0, None)
    n = len(t)
    df = pd.DataFrame({"date": t, "load": 50000 + r.normal(0, 900, n), "solar": 15000 * day, "wind": 9000 + r.normal(0, 700, n),
                       "temp": 20 + r.normal(0, 2, n), "ws100": 7 + r.normal(0, 1, n), "ghi": 700 * day, "cloud": r.uniform(0, 100, n)})
    df.to_csv(root / f"data/{GRID}.csv", index=False)
    for tag, preset in (("gx", "full"), ("itransformer", "itransformer"), ("timexer", "timexer")):
        for s in range(2):
            checkpoint(root / f"models/{GRID}/{tag}_s{s}.pt", preset, s, df)
    days = pd.date_range("2025-09-28", periods=18)
    models = ["gx", "gx_nosh", "itransformer", "timexer", "snaive"]
    rows = [[d.date(), m, *(v := r.uniform(0.05, 0.3, 3)), v.mean()] for d in days for m in models]
    pd.DataFrame(rows, columns=["day", "model", *T, "mean"]).to_csv(root / f"daily/{GRID}.csv", index=False)
    json.dump(dict(grid=GRID, name="ERCOT", targets=T, exog=X, first_day=str(days[0].date()), last_day=str(days[-1].date()),
                   overall_nmae_ensemble={m: [0.03, 0.15, 0.26] for m in models}), open(root / f"meta/{GRID}.json", "w"))
    return root


def test_ensemble_shapes_and_gates(assets):
    e = GI.Ensemble([str(assets / f"models/{GRID}/gx_s{s}.pt") for s in range(2)])
    raw = pd.read_csv(assets / f"data/{GRID}.csv")
    out, gates = e.predict(raw[T + X].values[:168], GI.marks_from(pd.to_datetime(raw["date"][:168])))
    assert out.shape == (1, 24, 3) and np.isfinite(out).all()
    assert np.allclose(gates["alpha_src"], 0) and np.allclose(gates["alpha_ex"], 0)   # untrained gates are shut


def test_seasonal_naive_repeats_yesterday():
    raw = np.arange(168 * 3, dtype=float).reshape(168, 3)
    assert np.array_equal(GI.seasonal_naive(raw, 3)[0], raw[-24:])


def test_day_index_needs_full_history():
    ts = pd.date_range("2026-01-01", periods=24 * 10, freq="h")
    assert GI.day_index(ts, "2026-01-08") == 168
    assert GI.day_index(ts, "2026-01-07") is None and GI.day_index(ts, "2026-02-01") is None


def test_app_runs_without_a_key(assets, monkeypatch):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("GX_ASSETS", str(assets))
    monkeypatch.setenv("GX_LOG_URL", "no-log-here.csv")
    monkeypatch.delenv("EIA_API_KEY", raising=False)
    at = AppTest.from_file(APP, default_timeout=180).run()
    assert not at.exception and not at.error
    assert len(at.tabs) == 4
    assert any("not available in this session" in m.value for m in at.markdown)
    next(b for b in at.button if b.label == "Random day").click().run()
    assert not at.exception


def test_app_survives_a_broken_feed(assets, monkeypatch):
    import live_feed as LF
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("GX_ASSETS", str(assets))
    monkeypatch.setenv("GX_LOG_URL", "no-log-here.csv")
    monkeypatch.setenv("EIA_API_KEY", "NOT-A-REAL-KEY")

    def down(*a, **k):
        raise LF.FeedError("HTTP 503 from api.eia.gov")

    monkeypatch.setattr(LF, "_get", down)
    at = AppTest.from_file(APP, default_timeout=180).run()
    assert not at.exception
    assert any("503" in e.value for e in at.error) and any(m.label.startswith("GateXer error") for m in at.metric)


def test_bundle_with_wrong_checksum_is_rejected(tmp_path):
    p = tmp_path / "b.zip"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("models/x.pt", "x")
        z.writestr("meta/x.json", "{}")
    with pytest.raises(ValueError, match="Checksum"):
        fetch_assets.unpack(p, str(tmp_path / "out"))
    assert not (tmp_path / "out").exists()
    fetch_assets.unpack(p, str(tmp_path / "out"), fetch_assets.sha256_of(p))
    assert fetch_assets.ready(str(tmp_path / "out"))
    (tmp_path / "out" / ".unpacking").touch()               # an interrupted unpack does not count as ready
    assert not fetch_assets.ready(str(tmp_path / "out"))
