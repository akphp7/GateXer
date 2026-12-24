"""Live data for the dashboard (US grids only): the last ~16 days of hourly load / solar / wind from the EIA API (v2, route electricity/rto)
and matching weather from Open-Meteo. The result is one hourly table in the same column order and units the models were trained on.

The automated tests (tests/test_live_feed.py) use mocked responses, so they need neither a network nor a key.
The API key is read from the environment by the caller and is never printed: every error message is scrubbed of it.
"""
import time
import numpy as np
import pandas as pd
import requests

EIA = "https://api.eia.gov/v2/electricity/rto"
METEO = "https://api.open-meteo.com/v1/forecast"
RESP = {"eia_ERCO": "ERCO", "eia_CISO": "CISO"}                       # EIA balancing-authority codes
LOCAL_TZ = {"eia_ERCO": "America/Chicago", "eia_CISO": "America/Los_Angeles"}
# same five representative points per grid as datasets (add_weather.py), averaged with equal weights
POINTS = {
    "eia_ERCO": [(29.76, -95.37), (32.78, -96.80), (29.42, -98.49), (33.58, -101.86), (31.99, -102.08)],
    "eia_CISO": [(34.05, -118.24), (37.77, -122.42), (36.74, -119.79), (35.37, -119.02), (34.90, -117.02)],
}
VARS = {"temperature_2m": "temp", "wind_speed_100m": "ws100", "shortwave_radiation": "ghi", "cloud_cover": "cloud"}
DAYS = 16                                                              # 168 h lookback + 7 daily scoreboard forecasts + margin


class FeedError(Exception):
    """A readable problem with the live feed (shown to the user)."""


def _scrub(msg, key):
    msg = str(msg)
    return msg.replace(key, "***") if key else msg


def _get(url, params, key="", tries=3, timeout=40):
    last = ""
    for k in range(tries):
        try:
            r = requests.get(url, params=params, timeout=timeout)
            if r.status_code == 200:
                return r.json()
            last = f"HTTP {r.status_code} from {url.split('/')[2]}: {r.text[:200]}"
            if r.status_code in (400, 401, 403, 404):
                break                                                  # retrying will not help
        except Exception as e:                                         # timeouts, connection resets, bad JSON
            last = f"{type(e).__name__}: {str(e)[:200]}"
        time.sleep(2 * (k + 1))
    raise FeedError(_scrub(last, key))


def _eia_rows(route, facets, start, end, key):
    rows, offset = [], 0
    while True:
        p = {"api_key": key, "frequency": "hourly", "data[0]": "value", "start": start, "end": end,
             "sort[0][column]": "period", "sort[0][direction]": "asc", "offset": offset, "length": 5000}
        for f, vals in facets.items():
            p[f"facets[{f}][]"] = vals
        j = _get(f"{EIA}/{route}/data/", p, key)
        r = j.get("response") if isinstance(j, dict) else None
        if r is None:
            raise FeedError(_scrub(f"Unexpected EIA reply: {str(j)[:200]}", key))
        data = r.get("data", [])
        rows += data
        offset += len(data)
        if not data or offset >= int(r.get("total", offset)):
            break
    if not rows:
        raise FeedError(f"EIA returned no rows for {route} between {start} and {end}.")
    df = pd.DataFrame(rows)
    df["period"] = pd.to_datetime(df["period"], format="%Y-%m-%dT%H")
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    return df


def _one(df, mask=None):
    d = df if mask is None else df[mask]
    return d.drop_duplicates("period", keep="last").set_index("period")["value"].sort_index()


def fetch_eia(grid, start, end, key, load_only=False):
    """Hourly UTC table with columns load (demand), solar (SUN) and wind (WND), indexed by EIA's own period stamp."""
    code, s, e = RESP[grid], pd.Timestamp(start).strftime("%Y-%m-%dT%H"), pd.Timestamp(end).strftime("%Y-%m-%dT%H")
    out = {"load": _one(_eia_rows("region-data", {"respondent": [code], "type": ["D"]}, s, e, key))}
    if not load_only:
        gn = _eia_rows("fuel-type-data", {"respondent": [code], "fueltype": ["SUN", "WND"]}, s, e, key)
        out["solar"] = _one(gn, gn["fueltype"] == "SUN")
        out["wind"] = _one(gn, gn["fueltype"] == "WND")
    return pd.DataFrame(out)


def fetch_weather(grid, past_days=DAYS + 1):
    """Average of the grid's five points: temp (deg C), ws100 (m/s), ghi (W/m2), cloud (%), hourly, UTC labels."""
    pts = POINTS[grid]
    p = {"latitude": ",".join(str(a) for a, _ in pts), "longitude": ",".join(str(b) for _, b in pts), "hourly": ",".join(VARS),
         "past_days": past_days, "forecast_days": 1, "timezone": "UTC", "wind_speed_unit": "ms"}
    j = _get(METEO, p)
    js = j if isinstance(j, list) else [j]
    frames = []
    for e in js:
        if "hourly" not in e:
            raise FeedError(f"Unexpected Open-Meteo reply: {str(e)[:200]}")
        h = e["hourly"]
        frames.append(pd.DataFrame({"date": pd.to_datetime(h["time"]), **{VARS[v]: h[v] for v in VARS}}).set_index("date"))
    return pd.concat(frames).groupby(level=0).mean()


def fetch_live(grid, key, now=None):
    now = pd.Timestamp.now("UTC").tz_localize(None).floor("h") if now is None else pd.Timestamp(now)
    return fetch_eia(grid, now - pd.Timedelta(days=DAYS), now, key), fetch_weather(grid)


def calibrate_shift(grid, key, csv_ts, csv_load):
    """The training CSVs and the API may label the same hour differently (hour start vs hour end). Compare the API's demand with the
    training file over its last five days and return (best shift in hours, relative error at that shift, relative error at shift 0)."""
    csv = pd.Series(np.asarray(csv_load, float), index=pd.DatetimeIndex(csv_ts))
    end = csv.index.max()
    api = fetch_eia(grid, end - pd.Timedelta(days=5, hours=3), end + pd.Timedelta(hours=3), key, load_only=True)["load"]
    res = {}
    for s in range(-3, 4):
        a = api.copy()
        a.index = a.index + pd.Timedelta(hours=s)
        j = pd.concat([a, csv], axis=1, join="inner").dropna()
        if len(j) >= 48:
            res[s] = float((j.iloc[:, 0] - j.iloc[:, 1]).abs().mean() / j.iloc[:, 1].abs().mean())
    if not res:
        raise FeedError("Could not compare the API with the training file (no overlap). Timestamps could not be checked.")
    best = min(res, key=res.get)
    return best, res[best], res.get(0, float("nan"))


def build_frame(eia, wx, targets, exog, shift_h=0):
    """Join grid data and weather into a complete hourly table [targets + exog] ending at the last hour all three series have.
    Cleaning follows the training pipeline: negative solar/wind -> 0, gaps up to 6 h interpolated, longer gaps filled with the same
    hour of the previous week; night hours with no solar value are set to 0. Returns (table, stats)."""
    d = eia.copy()
    d.index = d.index + pd.Timedelta(hours=int(shift_h))
    d = d[~d.index.duplicated(keep="last")].sort_index()
    for c in targets:
        if c not in d or d[c].notna().sum() == 0:
            raise FeedError(f"EIA returned no {c} values for this grid.")
    d = d.reindex(pd.date_range(d.index.min(), d.index.max(), freq="h"))[list(targets)]
    last_by = {c: d[c].last_valid_index() for c in targets}
    t_end = min(last_by.values())
    later = {c: d.loc[d.index > t_end, c].dropna().clip(lower=0) for c in targets}   # published after the forecast start; never shown to the models
    d = d.loc[:t_end].join(wx[list(exog)], how="left")
    for c in ("solar", "wind"):
        if c in d:
            d[c] = d[c].clip(lower=0)
    if "solar" in d and "ghi" in d:
        d.loc[d["solar"].isna() & (d["ghi"] < 5), "solar"] = 0.0
    missing0 = int(d.isna().sum().sum())
    d = d.interpolate(limit=6, limit_area="inside")
    for c in d.columns:
        m = d[c].isna()
        d.loc[m, c] = d[c].shift(168)[m]
    ok = d.notna().all(axis=1).values
    bad = np.where(~ok)[0]
    if len(bad):
        d = d.iloc[bad[-1] + 1:]
    if len(d) < 168:
        raise FeedError(f"Only {len(d)} complete hours are available (168 are needed). EIA data may have long gaps right now.")
    stats = dict(rows=len(d), first=d.index[0], last=d.index[-1], missing_filled=missing0 - int(d.isna().sum().sum()), shift=int(shift_h), last_by=last_by, later=later)
    return d[list(targets) + list(exog)].astype("float32"), stats
