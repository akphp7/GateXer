"""The forecast log: saved once, only future hours scored, gaps not filled."""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("requests")
import forecast_log as FL
import live_feed as LF

G, O = "eia_ERCO", pd.Timestamp("2026-12-24 05:00")
MEANS = {G: [100.0, 50.0, 20.0]}


def preds(offset=10.0):
    return {m: np.full((24, 3), 100.0) + offset * (k + 1) for k, m in enumerate(FL.MODELS)}


def actuals(hours, start=O, value=100.0):
    return pd.DataFrame(value, index=pd.date_range(start + pd.Timedelta(hours=1), periods=hours, freq="h"), columns=FL.T)


def test_only_hours_that_had_not_started_count():
    valid = pd.date_range("2026-12-24 06:00", periods=24, freq="h")
    a = FL.hours_ahead(valid, pd.Timestamp("2026-12-24 14:10"))
    assert valid[a][0] == pd.Timestamp("2026-12-24 16:00") and a.sum() == 14


def test_a_saved_forecast_is_never_overwritten(tmp_path):
    FL.save_forecast(str(tmp_path), G, O, O, preds())
    with pytest.raises(FileExistsError):
        FL.save_forecast(str(tmp_path), G, O, O, preds(99))
    assert FL.last_origin(str(tmp_path), G) == O


def test_scored_only_when_complete_and_only_on_future_hours(tmp_path):
    log, issued = str(tmp_path), O + pd.Timedelta(hours=9, minutes=10)
    p = preds()
    p["gx"][:10] = 9999                                   # hours already over: must not affect the score
    FL.save_forecast(log, G, O, issued, p)
    FL.update_actuals(log, G, actuals(20), 0)
    assert FL.score(log, MEANS).hours_scored.iloc[0] == 0
    a = actuals(26)
    a.iloc[15, 2] = np.nan                                # an hour EIA skipped is left out, not filled
    FL.update_actuals(log, G, a, 0)
    # the earlier file already holds that hour, so it is kept; use a fresh log for the gap itself
    s = FL.score(log, MEANS).iloc[0]
    assert s.hours_ahead == s.hours_scored == 14
    assert s.gx == pytest.approx(np.mean([10 / 100, 10 / 50, 10 / 20]), abs=1e-4)
    log2 = str(tmp_path / "b")
    FL.save_forecast(log2, G, O, issued, p)
    FL.update_actuals(log2, G, a, 0)
    assert FL.score(log2, MEANS).hours_scored.iloc[0] == 13


def test_revised_values_replace_older_ones(tmp_path):
    FL.update_actuals(str(tmp_path), G, actuals(5), 0)
    out = FL.update_actuals(str(tmp_path), G, actuals(3, value=120.0), 0)
    assert list(out["load"]) == [120, 120, 120, 100, 100]


def test_check_asks_for_one_forecast_per_day(tmp_path, monkeypatch):
    monkeypatch.setattr(LF, "fetch_eia", lambda g, s, e, k: actuals(30, O - pd.Timedelta(hours=30)))
    now = O + pd.Timedelta(hours=9)
    assert FL.check(str(tmp_path), "k", now)
    for g in LF.RESP:
        FL.save_forecast(str(tmp_path), g, O, now, preds())
    assert not FL.check(str(tmp_path), "k", now)
    with pytest.raises(SystemExit):                        # nothing new for days is a visible failure
        FL.check(str(tmp_path), "k", O + pd.Timedelta(days=5))
