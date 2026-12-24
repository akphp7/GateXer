"""The live pipeline against mocked EIA and Open-Meteo responses: no network and no API key needed."""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("requests")
import live_feed as LF

GRID, KEY = "eia_ERCO", "NOT-A-REAL-KEY"
T, X = ["load", "solar", "wind"], ["temp", "ws100", "ghi", "cloud"]


def table(hours=24 * 12, start="2026-01-01"):
    t = pd.date_range(start, periods=hours, freq="h")
    day = np.clip(np.sin((t.hour - 6) / 12 * np.pi), 0, None)
    i = np.arange(hours)
    grid = pd.DataFrame({"load": 50000 + 8000 * np.sin(i / 24 * 2 * np.pi) + 50 * (i % 37), "solar": 20000 * day, "wind": 9000 + 10 * (i % 50)}, index=t)
    wx = pd.DataFrame({"temp": 20.0, "ws100": 7.0, "ghi": 800 * day, "cloud": 30.0}, index=t)
    return grid, wx


class Reply:
    def __init__(self, code=200, body=None, text=""):
        self.status_code, self._body, self.text = code, body, text

    def json(self):
        return self._body


def test_missing_hours_are_filled_and_negatives_clipped():
    grid, wx = table()
    grid.iloc[200:203, 0] = np.nan          # 3 h gap in load
    noon = grid.index[grid.index.hour == 12][5]
    grid.loc[noon, "wind"] = -40
    night = grid.index[grid.index.hour == 2][6]
    grid.loc[night, "solar"] = np.nan
    f, st = LF.build_frame(grid, wx, T, X)
    assert list(f.columns) == T + X and f.notna().all().all()
    assert f.loc[noon, "wind"] == 0 and f.loc[night, "solar"] == 0
    assert st["missing_filled"] >= 3


def test_long_gap_uses_the_same_hours_one_week_earlier():
    grid, wx = table()
    truth = grid["load"].copy()
    grid.iloc[220:240, 0] = np.nan
    f, _ = LF.build_frame(grid, wx, T, X)
    # interpolation covers the first 6 h of the gap; the rest comes from 168 h earlier
    assert np.allclose(f["load"].iloc[226:240], truth.iloc[226 - 168:240 - 168], rtol=1e-5)


def test_forecast_starts_after_the_slowest_series():
    grid, wx = table()
    grid.iloc[-5:, 2] = np.nan              # wind is published 5 h later than load
    f, st = LF.build_frame(grid, wx, T, X)
    assert f.index[-1] == grid.index[-6] and st["last_by"]["load"] == grid.index[-1]
    # load published after the forecast start is kept apart from the model input
    assert list(st["later"]["load"].index) == list(grid.index[-5:]) and st["later"]["wind"].empty


def test_too_little_history_is_a_readable_error():
    grid, wx = table(hours=100)
    with pytest.raises(LF.FeedError, match="168"):
        LF.build_frame(grid, wx, T, X)


@pytest.mark.parametrize("offset", [-1, 0, 2])
def test_timestamp_shift_is_detected(monkeypatch, offset):
    grid, _ = table()
    api = grid[["load"]].copy()
    api.index = api.index - pd.Timedelta(hours=offset)
    monkeypatch.setattr(LF, "fetch_eia", lambda *a, **k: api)
    best, err, _ = LF.calibrate_shift(GRID, KEY, grid.index, grid["load"].values)
    assert best == offset and err < 1e-9


def test_eia_pagination_and_parsing(monkeypatch):
    rows = [{"period": f"2026-01-01T{h:02d}", "value": str(100 + h)} for h in range(24)]

    def get(url, params, timeout):
        o = params["offset"]
        return Reply(body={"response": {"total": "24", "data": rows[o:o + 10]}})

    monkeypatch.setattr(LF.requests, "get", get)
    d = LF.fetch_eia(GRID, "2026-01-01", "2026-01-02", KEY, load_only=True)
    assert len(d) == 24 and d["load"].iloc[-1] == 123


def test_key_never_reaches_an_error_message(monkeypatch):
    monkeypatch.setattr(LF.requests, "get", lambda *a, **k: Reply(403, text=f"invalid api_key {KEY}"))
    with pytest.raises(LF.FeedError) as e:
        LF.fetch_eia(GRID, "2026-01-01", "2026-01-02", KEY)
    assert KEY not in str(e.value) and "403" in str(e.value)


def test_transient_failure_is_retried(monkeypatch):
    calls = []

    def get(*a, **k):
        calls.append(1)
        return Reply(503) if len(calls) == 1 else Reply(body={"ok": True})

    monkeypatch.setattr(LF.requests, "get", get)
    monkeypatch.setattr(LF.time, "sleep", lambda s: None)
    assert LF._get("https://example.org/x", {}) == {"ok": True} and len(calls) == 2
