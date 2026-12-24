"""Saves each live forecast before the outcome is known, and scores it once EIA has published what happened.

    python dashboard/forecast_log.py check --log DIR    # is there new data to forecast from? (light: pandas and requests only)
    python dashboard/forecast_log.py run   --log DIR    # save new forecasts, update the published actuals, recompute the scores

A scheduled GitHub Actions job runs this and commits DIR to the `forecast-log` branch, so the commit time shows when a forecast was saved.
EIA publishes solar and wind up to about a day late, so part of a 24 h window may be over when the forecast is made.
Only hours that began after the forecast was saved are scored; the others are kept in the file and marked ahead = 0.

DIR/forecasts/<grid>/<origin>.csv   written once, never changed
DIR/actuals/<grid>.csv              values published by EIA (gaps are left empty, not filled); EIA may revise them
DIR/scores.csv                      one row per forecast; derived from the two above
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

import live_feed as LF

T = ["load", "solar", "wind"]
MODELS = ["gx", "itransformer", "timexer", "snaive"]
MIN_STEP_H = 20          # at most one forecast per grid and day, also when EIA publishes in small pieces
STALE_DAYS = 4           # fail visibly when nothing could be saved for this long
STAMP = "%Y-%m-%dT%H"


def utcnow():
    return pd.Timestamp.now("UTC").tz_localize(None).floor("s")


def last_origin(log, grid):
    files = sorted(glob.glob(os.path.join(log, "forecasts", grid, "*.csv")))
    return pd.to_datetime(os.path.basename(files[-1])[:-4], format=STAMP) if files else None


def is_new(origin, last):
    return last is None or origin - last >= pd.Timedelta(hours=MIN_STEP_H)


def hours_ahead(valid, issued):
    """True where the whole hour lay in the future. EIA stamps can mark the end of an hour, so one hour is taken off to be safe."""
    return pd.DatetimeIndex(valid) - pd.Timedelta(hours=1) >= issued


def predict_all(grid, frame, assets):
    """24 h forecasts of every model from the last 168 rows, in MW, floored at zero (same steps as the Live tab)."""
    from gx_infer import Ensemble, marks_from, seasonal_naive
    h = frame.iloc[-168:]
    x, mk = h.values.astype("float32"), marks_from(h.index)
    out = {}
    for tag in MODELS[:3]:
        paths = sorted(glob.glob(os.path.join(assets, "models", grid, f"{tag}_s*.pt")))
        if paths:
            out[tag] = np.clip(Ensemble(paths).predict(x, mk)[0][0], 0, None)
    out["snaive"] = seasonal_naive(x, len(T))[0]
    return out


def save_forecast(log, grid, origin, issued, preds):
    path = os.path.join(log, "forecasts", grid, f"{origin:{STAMP}}.csv")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    valid = pd.date_range(origin + pd.Timedelta(hours=1), periods=24, freq="h")
    rows = [pd.DataFrame({"issued_utc": issued, "valid_utc": valid, "ahead": hours_ahead(valid, issued).astype(int), "model": m,
                          **{t: np.round(p[:, k], 1) for k, t in enumerate(T)}}) for m, p in preds.items()]
    with open(path, "x", newline="") as f:                       # "x": an existing forecast is never overwritten
        pd.concat(rows).to_csv(f, index=False)
    return path


def update_actuals(log, grid, eia, shift):
    path = os.path.join(log, "actuals", f"{grid}.csv")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    new = eia[T].copy()
    new.index = new.index + pd.Timedelta(hours=int(shift))
    new[["solar", "wind"]] = new[["solar", "wind"]].clip(lower=0)
    if os.path.exists(path):
        new = new.combine_first(pd.read_csv(path, index_col=0, parse_dates=True))      # newest published value wins
    new = new.sort_index()
    new.index.name = "valid_utc"
    new.to_csv(path)
    return new


def score(log, means):
    """Error = mean absolute error / that source's average output in the test period, averaged over load, solar and wind (as on the dashboard).
    A forecast is scored when every hour that was ahead has been published, or left out as a gap that EIA skipped."""
    rows = []
    for grid, tm in sorted(means.items()):
        act = pd.read_csv(os.path.join(log, "actuals", f"{grid}.csv"), index_col=0, parse_dates=True)
        done = min(act[t].last_valid_index() for t in T)
        for path in sorted(glob.glob(os.path.join(log, "forecasts", grid, "*.csv"))):
            f = pd.read_csv(path, parse_dates=["issued_utc", "valid_utc"])
            a = f[f.ahead == 1]
            row = {"grid": grid, "origin_utc": os.path.basename(path)[:-4], "issued_utc": f.issued_utc.iloc[0], "hours_ahead": a.valid_utc.nunique(),
                   "hours_scored": 0, **{m: np.nan for m in MODELS}}
            if len(a) and a.valid_utc.max() <= done:
                ok = act.reindex(a.valid_utc.unique()).dropna()
                row["hours_scored"] = len(ok)
                for m, sub in a.groupby("model"):
                    if len(ok):
                        p = sub.set_index("valid_utc").loc[ok.index, T]
                        row[m] = round(float((np.abs(p.values - ok.values).mean(0) / np.asarray(tm)).mean()), 5)
            rows.append(row)
    s = pd.DataFrame(rows)
    s.to_csv(os.path.join(log, "scores.csv"), index=False)
    return s


def check(log, key, now=None):
    now = now or utcnow()
    new = False
    for grid in LF.RESP:
        last = last_origin(log, grid)
        try:
            e = LF.fetch_eia(grid, now - pd.Timedelta(days=4), now, key)
            idx = [e[t].last_valid_index() for t in T]
            origin = None if None in idx else min(idx)
        except LF.FeedError as err:
            print(f"{grid}: feed problem, will try again next hour: {err}")
            origin = None
        fresh = origin is not None and is_new(origin, last)
        print(f"{grid}: data complete to {origin}, last saved forecast starts after {last} -> {'new' if fresh else 'nothing to do'}")
        new |= fresh
        if last is not None and now - last > pd.Timedelta(days=STALE_DAYS) and not fresh:
            sys.exit(f"{grid}: no forecast saved since {last}. Check the EIA key and feed.")
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as f:
            f.write(f"new={'true' if new else 'false'}\n")
    return new


def run(log, key, assets, now=None):
    """Returns the grids that failed; the others are still saved."""
    from gx_infer import parse_dates
    mpath = os.path.join(log, "test_period_means.json")
    means = json.load(open(mpath)) if os.path.exists(mpath) else {}
    failed = []
    for grid in LF.RESP:
        try:
            meta = json.load(open(os.path.join(assets, "meta", f"{grid}.json")))
            df = pd.read_csv(os.path.join(assets, "data", f"{grid}.csv"))
            ts = parse_dates(df["date"])
            sel = (ts >= pd.Timestamp(meta["first_day"])) & (ts < pd.Timestamp(meta["last_day"]) + pd.Timedelta(days=1))
            shift, _, _ = LF.calibrate_shift(grid, key, ts, df["load"].values.astype(float))
            eia, wx = LF.fetch_live(grid, key)
            frame, _ = LF.build_frame(eia, wx, meta["targets"], meta["exog"], shift)
            update_actuals(log, grid, eia, shift)
            means[grid] = [float(v) for v in df.loc[np.asarray(sel), T].mean()]
            origin = frame.index[-1]
            if is_new(origin, last_origin(log, grid)):
                preds = predict_all(grid, frame, assets)
                issued = now or utcnow()
                save_forecast(log, grid, origin, issued, preds)
                print(f"{grid}: saved the forecast after {origin} UTC at {issued} UTC, "
                      f"{hours_ahead(pd.date_range(origin + pd.Timedelta(hours=1), periods=24, freq='h'), issued).sum()} of 24 hours ahead")
        except (LF.FeedError, OSError) as e:
            print(f"{grid}: {type(e).__name__}: {LF._scrub(e, key)}")
            failed.append(grid)
    json.dump(means, open(mpath, "w"), indent=1)
    if means:
        s = score(log, means)
        print(f"{len(s)} forecasts saved, {(s.hours_scored > 0).sum()} scored")
    return failed


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "run"])
    ap.add_argument("--log", required=True)
    a = ap.parse_args()
    k = os.environ.get("EIA_API_KEY", "").strip()
    if not k:
        sys.exit("EIA_API_KEY is not set (repository Settings, Secrets and variables, Actions).")
    if a.cmd == "check":
        check(a.log, k)
    else:
        import fetch_assets
        fetch_assets.ensure()
        if run(a.log, k, fetch_assets.ASSETS):
            sys.exit(1)
