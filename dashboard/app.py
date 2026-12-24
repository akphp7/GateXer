"""GateXer: an interactive dashboard for day-ahead load, solar and wind forecasting.

Run locally:  streamlit run app.py        (needs the assets/ folder produced by the Kaggle notebook)
Every forecast on screen is computed live by the trained models on CPU. Days come from the held-out test period only.
"""
import os, glob, json
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from gx_infer import Ensemble, marks_from, parse_dates, day_index, seasonal_naive
import live_feed as LIVE
import fetch_assets

def _shim(fn):
    """Streamlit renamed use_container_width to width='stretch'; accept both so the app runs on old and new versions."""
    def w(*a, **kw):
        if kw.pop("use_container_width", False):
            try:
                return fn(*a, width="stretch", **kw)
            except Exception:
                return fn(*a, use_container_width=True, **kw)
        return fn(*a, **kw)
    return w


from streamlit.delta_generator import DeltaGenerator  # noqa: E402
for _n in ("plotly_chart", "dataframe", "button"):
    setattr(DeltaGenerator, _n, _shim(getattr(DeltaGenerator, _n)))
    setattr(st, _n, _shim(getattr(st, _n)))

# ---------------------------------------------------------------- settings you can edit
TITLE = "GateXer: day-ahead forecasting of load, solar and wind"
AUTHOR_LINE = "Alok Kumar, M.Tech research project, NIT Rourkela"
REPO_URL = "https://github.com/akphp7/GateXer"
LOG_URL = os.environ.get("GX_LOG_URL", "https://raw.githubusercontent.com/akphp7/GateXer/forecast-log/scores.csv")   # written by forecast_log.py
# -------------------------------------------------------------------------------------
ROOT = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.environ.get("GX_ASSETS", os.path.join(ROOT, "assets"))
TARGETS = ["load", "solar", "wind"]
TNAME = {"load": "Load", "solar": "Solar", "wind": "Wind"}
LABEL = {"gx": "GateXer", "gx_nosh": "GateXer, sharing off", "itransformer": "iTransformer", "timexer": "TimeXer", "snaive": "Seasonal naive"}
COL = {"actual": "#14283f", "gx": "#f26a1b", "itransformer": "#4f5bd5", "timexer": "#12a594", "snaive": "#8a94a3", "gx_nosh": "#ee7fac"}
MUTED = "#c5ccd8"   # context bars: everything that is not GateXer
DASH = {"gx": "solid", "itransformer": "dot", "timexer": "dashdot", "snaive": "longdash", "gx_nosh": "dash"}
GRID_ORDER = ["eia_ERCO", "eia_CISO", "opsd_DE", "opsd_ES"]
GRID_TZ = {"eia_ERCO": "America/Chicago", "eia_CISO": "America/Los_Angeles", "opsd_DE": "Europe/Berlin", "opsd_ES": "Europe/Madrid"}

st.set_page_config(page_title="GateXer forecasting dashboard", page_icon="⚡", layout="wide", initial_sidebar_state="collapsed")
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stApp, button, input, textarea, select {font-family:'IBM Plex Sans', system-ui, -apple-system, 'Segoe UI', sans-serif !important}
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] {visibility:hidden; height:0}
header[data-testid="stHeader"] {background:transparent; height:0}
.block-container {padding-top:1.1rem; padding-bottom:2rem; max-width:1280px}
h4 {font-size:1.05rem !important; font-weight:600 !important; letter-spacing:-0.005em; color:#14202e; padding:0.2rem 0 0.1rem}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {color:#5b6b7d !important; opacity:1 !important}
/* hero */
.hero {background:linear-gradient(120deg,#0e1a2b 0%,#16304f 60%,#1d3f66 100%); color:#fff; border-radius:14px; padding:26px 32px; margin-bottom:14px; display:flex; flex-wrap:wrap; gap:22px 48px; align-items:flex-end; justify-content:space-between; border-bottom:3px solid #f26a1b}
.hero h1 {font-size:2.35rem; font-weight:700; letter-spacing:-0.025em; margin:0; padding:0; line-height:1.05; color:#fff}
.hero p {margin:8px 0 0 0; color:#b9c7da; font-size:1.02rem; max-width:560px; line-height:1.45}
.hero > div:first-child {flex:1 1 420px} .hero .facts {display:flex; gap:34px; flex-wrap:nowrap; flex:0 0 auto}
.hero .fact {border-left:1px solid #3a557a; padding-left:16px}
.hero .fact b {display:block; font-size:1.75rem; font-weight:600; font-variant-numeric:tabular-nums; letter-spacing:-0.01em; color:#fff; line-height:1.1}
.hero .fact span {font-size:0.82rem; color:#9fb2cc}
.hero .by {width:100%; font-size:0.82rem; color:#8fa4c0; margin-top:-6px}
/* cards */
[data-testid="stMetric"] {background:#fff; border:1px solid #e1e6ee; border-radius:10px; padding:13px 14px 12px}
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] * {white-space:normal !important; overflow:visible !important; text-overflow:clip !important}
[data-testid="stMetricLabel"] {height:auto !important}
[data-testid="stMetricLabel"] p {font-size:0.82rem; color:#5b6b7d; font-weight:500}
[data-testid="stMetricValue"], [data-testid="stMetricValue"] * {font-size:clamp(1.05rem, 1.75vw, 1.6rem) !important; overflow:visible !important; text-overflow:clip !important; white-space:nowrap}
[data-testid="stMetricValue"] { font-weight:600; font-variant-numeric:tabular-nums; letter-spacing:-0.01em}
[data-testid="stMetricDelta"], [data-testid="stMetricDelta"] * {font-size:0.76rem !important; white-space:normal !important; overflow:visible !important; text-overflow:clip !important; line-height:1.3}
[data-testid="stMetricDelta"] {height:auto !important; max-width:100%}
[data-baseweb="tag"], [data-testid="stMultiSelect"] [data-tag] {background-color:#e6ebf3 !important; color:#14202e !important}
[data-baseweb="tag"] span, [data-tag] span, [data-tag] button {color:#14202e !important}
[data-testid="stPlotlyChart"] {background:#fff; border:1px solid #e1e6ee; border-radius:10px; overflow:hidden !important}
[data-testid="stDataFrame"] {border:1px solid #e1e6ee; border-radius:10px; overflow:hidden}
[data-testid="stExpander"] {background:#fff; border:1px solid #e1e6ee; border-radius:10px}
[data-testid="stExpander"] summary {font-weight:500}
/* tabs */
.stTabs [data-baseweb="tab-list"] {gap:4px; border-bottom:1px solid #dbe1ea}
.stTabs [data-baseweb="tab"] {height:42px; padding:0 16px; font-weight:500; color:#5b6b7d; border-radius:8px 8px 0 0}
.stTabs [aria-selected="true"] {color:#14202e; font-weight:600}
.stTabs [data-baseweb="tab-highlight"] {background:#f26a1b; height:3px}
/* controls */
.stButton > button {border-radius:8px; border:1px solid #cfd6e1; background:#fff; font-weight:500}
.stButton > button:hover {border-color:#f26a1b; color:#d4560d}
/* status pills */
.badge {display:inline-block;padding:5px 13px;border-radius:999px;background:#fdf1d6;color:#7a5200;font-size:13px;font-weight:500}
.live {display:inline-flex; align-items:center; gap:8px; padding:5px 14px; border-radius:999px; background:#e3f6ec; color:#0b5a2b; font-size:13px; font-weight:500}
.live i {flex:0 0 8px; width:8px; height:8px; border-radius:50%; background:#16a34a; box-shadow:0 0 0 0 rgba(22,163,74,.55); animation:pulse 2s infinite}
.live.late {background:#fdf1d6; color:#7a5200} .live.late i {background:#d08700; animation:none}
@keyframes pulse {70% {box-shadow:0 0 0 8px rgba(22,163,74,0)} 100% {box-shadow:0 0 0 0 rgba(22,163,74,0)}}
@media (prefers-reduced-motion: reduce) {.live i {animation:none}}
@media (max-width: 640px) {.hero {padding:22px 20px} .hero .facts {flex-wrap:wrap; gap:14px 24px; flex:1 1 100%} .live {border-radius:12px}}
.foot {font-size:12.5px; color:#6b7a8c; line-height:1.6}
</style>""", unsafe_allow_html=True)

_orig_dg_plotly, _orig_st_plotly = DeltaGenerator.plotly_chart, st.plotly_chart


def _sty(fig):
    fig.update_layout(font=dict(family="IBM Plex Sans, system-ui, sans-serif", color="#14202e", size=13),
                      hoverlabel=dict(font_family="IBM Plex Sans, system-ui, sans-serif", bgcolor="#14283f", font_color="#fff", bordercolor="#14283f"))
    fig.update_xaxes(linecolor="#d5dbe5", gridcolor="#edf0f5", zerolinecolor="#d5dbe5", tickfont=dict(color="#5b6b7d"))
    fig.update_yaxes(showline=False, gridcolor="#edf0f5", zerolinecolor="#d5dbe5", tickfont=dict(color="#5b6b7d"))
    fig.for_each_annotation(lambda an: an.update(font=dict(size=13, color="#3a4a5c")))
    return fig


def _dg_chart(self, fig, *a, **kw):
    kw.setdefault("config", {"displayModeBar": False})
    return _orig_dg_plotly(self, _sty(fig), *a, **kw)


def _st_chart(fig, *a, **kw):
    kw.setdefault("config", {"displayModeBar": False})
    return _orig_st_plotly(_sty(fig), *a, **kw)


DeltaGenerator.plotly_chart = _dg_chart
st.plotly_chart = _st_chart



# ---------------------------------------------------------------- loading (cached)
@st.cache_data
def available_grids():
    out = []
    for g in GRID_ORDER:
        if os.path.exists(f"{ASSETS}/meta/{g}.json") and glob.glob(f"{ASSETS}/models/{g}/*.pt"):
            out.append(g)
    return out


@st.cache_data
def meta_of(g):
    return json.load(open(f"{ASSETS}/meta/{g}.json"))


@st.cache_data
def data_of(g):
    df = pd.read_csv(f"{ASSETS}/data/{g}.csv")
    ts = parse_dates(df["date"])
    return df.reset_index(drop=True), ts, marks_from(ts)


@st.cache_data
def test_mean(g):
    """Average output per source over the whole test period: the common yardstick for every error figure on the Forecast and Live tabs."""
    df, ts, _ = data_of(g)
    m = meta_of(g)
    d0, d1 = pd.Timestamp(m["first_day"]), pd.Timestamp(m["last_day"]) + pd.Timedelta(days=1)
    sel = (ts >= d0) & (ts < d1)
    return df.loc[np.asarray(sel), TARGETS].mean().values.astype(float)


@st.cache_data
def daily_g(g):
    """Daily error per model, as % of the test-period average output (mean over load, solar, wind). Same yardstick as the headline figures."""
    df, ts, _ = data_of(g)
    d = pd.read_csv(f"{ASSETS}/daily/{g}.csv", parse_dates=["day"])
    dm = df.assign(day=pd.DatetimeIndex(ts).normalize()).groupby("day")[TARGETS].mean()
    tm = test_mean(g)
    out = {}
    for mod, sub in d.groupby("model"):
        s = sub.set_index("day")[TARGETS].join(dm, rsuffix="_m")
        out[mod] = pd.concat([s[t] * s[t + "_m"] / tm[k] for k, t in enumerate(TARGETS)], axis=1).mean(axis=1)
    return pd.DataFrame(out).dropna()


@st.cache_data
def best_base_of(g):
    ov = meta_of(g)["overall_nmae_ensemble"]
    return min(("itransformer", "timexer"), key=lambda t: float(np.mean(ov[t])))


@st.cache_data
def example_day(g):
    """The opening example: a day with near-median GateXer error on which it also leads the comparison models (the app says so)."""
    G = daily_g(g)
    bb = best_base_of(g)
    mid = G[G.gx.between(G.gx.quantile(0.4), G.gx.quantile(0.6))]
    ok = mid[(mid.gx < mid[bb] - 0.005) & (mid.gx < mid.snaive - 0.005)]
    pool = ok if len(ok) else mid
    return (pool.gx - G.gx.median()).abs().idxmin().date()


@st.cache_data
def evidence():
    p = f"{ASSETS}/evidence.json"
    if not os.path.exists(p):
        p = os.path.join(ROOT, "assets", "evidence.json")
    return json.load(open(p))


@st.cache_resource
def models_of(g):
    out = {}
    for tag in ("gx", "itransformer", "timexer"):
        paths = sorted(glob.glob(f"{ASSETS}/models/{g}/{tag}_s*.pt"))
        if paths:
            out[tag] = Ensemble(paths)
    return out


def window(g, i):
    df, ts, M = data_of(g)
    meta = meta_of(g)
    cols = meta["targets"] + meta["exog"]
    raw = df[cols].values.astype("float32")
    return raw[i - 168:i], M[i - 168:i], raw[i:i + 24], cols


@st.cache_data(show_spinner=False)
def forecasts(g, i):
    """All model forecasts for the day starting at row i (a forecast issued at 00:00 from the previous 168 h). Output is floored at zero."""
    hist, mk, act, cols = window(g, i)
    S = len(TARGETS)
    out, gates = {}, {}
    for tag, ens in models_of(g).items():
        p, gate = ens.predict(hist, mk)
        out[tag] = np.clip(p[0], 0, None)
        if gate is not None:
            gates[tag] = gate
    out["snaive"] = seasonal_naive(hist, S)[0]
    return out, gates, act


def whatif_forecast(g, i, k_hours, src, scale):
    """Re-run GateXer after scaling one source's measured values over the last k_hours of its 168 h input."""
    hist, mk, act, cols = window(g, i)
    h = hist.copy()
    h[168 - k_hours:168, src] = h[168 - k_hours:168, src] * scale
    p, _ = models_of(g)["gx"].predict(h, mk)
    return np.clip(p[0], 0, None)


def mae_g(p, a, tm):
    """Mean absolute error per source as a share of that source's test-period average output."""
    return np.abs(p - a).mean(0) / tm


def utc_offset(g, day):
    from datetime import datetime
    from zoneinfo import ZoneInfo
    dt = datetime(day.year, day.month, day.day, 12, tzinfo=ZoneInfo("UTC")).astimezone(ZoneInfo(GRID_TZ[g]))
    return int(dt.utcoffset().total_seconds() // 3600)


def clean0(x, nd=1):
    v = round(float(x), nd)
    return 0.0 if v == 0 else v


@st.cache_resource(show_spinner="First start: fetching the trained models (about 210 MB) ...")
def get_assets():
    fetch_assets.ensure(ASSETS)
    return True


# ---------------------------------------------------------------- header
try:
    get_assets()
except Exception as e:
    st.error(f"The trained models could not be fetched: {type(e).__name__}: {str(e)[:200]}")
    st.caption("Run `python dashboard/fetch_assets.py path/to/gx_dashboard_bundle.zip` to unpack a local copy.")
    st.stop()
grids = available_grids()
ev = evidence()
S = len(TARGETS)
_main = [r for r in ev["plain"] if r["grid"] != "grid_india"]
_g = np.array([r["gain"] for r in _main]) * 100
st.markdown(f"""<div class="hero"><div>
<h1>GateXer</h1>
<p>One model forecasts electricity load, solar and wind together, 24 hours ahead. Replay held-out days, or run the same trained models on the latest public grid data.</p></div>
<div class="facts">
<div class="fact"><b>{sum(r['gain'] > 0 for r in _main)} of {len(_main)}</b><span>main grids with the lowest error</span></div>
<div class="fact"><b>{_g.mean():.1f}%</b><span>average error reduction</span></div>
<div class="fact"><b>24 h</b><span>ahead, from 168 h of history</span></div></div>
{('<div class="by">' + AUTHOR_LINE + '</div>') if AUTHOR_LINE else ''}</div>""", unsafe_allow_html=True)

if not grids:
    st.error("No model files found in the assets folder. Run `python dashboard/fetch_assets.py`.")
    st.stop()
NAME = {g: meta_of(g)["name"] for g in grids}

with st.expander("About this dashboard"):
    st.markdown(
        "**The task.** Given the last 7 days (168 hours) of electricity demand (*load*), solar output and wind output of a grid, plus weather, forecast the next 24 hours of all three.\n\n"
        "**The model, GateXer.** A transformer with one forecasting stream per source. The streams can exchange information (with each other and with the weather) through *gates* "
        "that start fully shut, so training decides how much sharing is useful.\n\n"
        "**Replay (Forecast tab).** Each test day is forecast at 00:00 UTC from the previous 168 hours, then compared with what actually happened. "
        "Test days are the last 20% of each dataset and were never used for training.\n\n"
        "**Live (Live tab).** The same models, fed with the newest hours published by the EIA for ERCOT and CAISO, plus weather from Open-Meteo. "
        "EIA publishes with a delay, so the latest data is some hours old.\n\n"
        "**Error measure.** Mean absolute error as a percentage of the grid's average output over the test period (called nMAE in the report). Lower is better; the same yardstick is used for every model.\n\n"
        "**Comparison models.** *Seasonal naive* repeats yesterday's values. *iTransformer* and *TimeXer* are published neural forecasting models, trained here on the same data.\n\n"
        "**Data.** ERCOT and CAISO: EIA-930 hourly grid data with ERA5 weather. Germany and Spain: Open Power System Data. Forecasts are floored at zero."
    )

tab1, tabL, tab2, tab3 = st.tabs(["Forecast replay", "Live, US grids", "Inside the model", "Evidence"])

# ================================================================ TAB 1: forecast
with tab1:
    c1, c2, c3, c4 = st.columns([1.2, 1.4, 1, 1], vertical_alignment="bottom")

    def _new_grid():
        st.session_state["day"] = example_day(st.session_state["grid"])

    grid = c1.selectbox("Grid", grids, format_func=lambda g: NAME[g], key="grid", on_change=_new_grid)
    meta = meta_of(grid)
    first, last = pd.Timestamp(meta["first_day"]).date(), pd.Timestamp(meta["last_day"]).date()
    if "day" not in st.session_state or not (first <= st.session_state["day"] <= last):
        st.session_state["day"] = example_day(grid)
    G = daily_g(grid)
    gxd = G["gx"]
    bb = best_base_of(grid)

    def _set_day(d):
        st.session_state["day"] = pd.Timestamp(d).date()

    c2.date_input("Test day", min_value=first, max_value=last, key="day", help="Only days from the held-out test period (never seen in training).")
    c3.button("Example day", on_click=_set_day, args=(example_day(grid),), use_container_width=True, help="A day with close to median error on which GateXer leads the comparison models. Random day picks from all test days.")
    c4.button("Random day", on_click=lambda: _set_day(np.random.choice(gxd.index)), use_container_width=True)

    day = st.session_state["day"]
    df, ts, M = data_of(grid)
    i = day_index(ts, day)
    if i is None:
        st.warning("That day is not fully inside the data. Pick another day.")
        st.stop()
    fc, gates, act = forecasts(grid, i)
    hist, mk, _, cols = window(grid, i)
    tm = test_mean(grid)
    errs = {tag: mae_g(p, act[:, :S], tm) for tag, p in fc.items()}
    off = utc_offset(grid, day)

    r1, r2 = st.columns([3, 2])
    shown = r1.slider("Reveal actual values up to hour (UTC). The forecast was made at 00:00, before any of them.", 1, 24, 24, key="shown")
    opts = [t for t in ("itransformer", "timexer", "snaive") if t in fc]
    compare = r2.multiselect("Compare with", opts, default=[t for t in (bb, "snaive") if t in opts], format_func=lambda t: LABEL[t])
    now = shown - 1
    unit = "MW"

    def tile_delta(k):
        d = fc["gx"][now, k] - act[now, k]
        return f"{abs(d):,.0f} MW {'above' if d > 0 else 'below'} actual" if abs(d) >= 0.5 else "matches actual"

    tiles = st.columns(5)
    tiles[0].metric(f"Load, {now:02d}:00 UTC", f"{act[now, 0]:,.0f} {unit}", tile_delta(0), delta_color="off", delta_arrow="off")
    tiles[1].metric("Solar", f"{act[now, 1]:,.0f} {unit}", tile_delta(1), delta_color="off", delta_arrow="off")
    tiles[2].metric("Wind", f"{act[now, 2]:,.0f} {unit}", tile_delta(2), delta_color="off", delta_arrow="off")
    tiles[3].metric("Temperature", f"{clean0(act[now, S]):.1f} °C", "measured", delta_color="off", delta_arrow="off")
    d_pt = 100 * (errs["gx"].mean() - errs[bb].mean())
    tiles[4].metric("GateXer error, this day", f"{100 * errs['gx'].mean():.1f}%", f"{clean0(d_pt):+.1f} pts vs {LABEL[bb]}", delta_color="inverse")

    def main_fig(n_show):
        fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.07, subplot_titles=[f"{TNAME[t]} ({unit})" for t in TARGETS])
        hours = np.arange(24)
        for r, t in enumerate(TARGETS, 1):
            a = act[:, r - 1].astype(float).copy(); a[n_show:] = np.nan
            fig.add_trace(go.Scatter(x=hours, y=a, name="Actual", legendgroup="a", showlegend=(r == 1), line=dict(color=COL["actual"], width=3)), row=r, col=1)
            # error band between forecast and actual, only over the hours revealed so far
            h_ = hours[:n_show]
            fig.add_trace(go.Scatter(x=np.r_[h_, h_[::-1]], y=np.r_[fc["gx"][:n_show, r - 1], act[:n_show, r - 1][::-1]], fill="toself", mode="lines",
                                     line=dict(width=0), fillcolor="rgba(242,106,27,0.13)", hoverinfo="skip", showlegend=False), row=r, col=1)
            for tag in ["gx"] + compare:
                fig.add_trace(go.Scatter(x=hours, y=fc[tag][:, r - 1], name=LABEL[tag], legendgroup=tag, showlegend=(r == 1),
                                         line=dict(color=COL[tag], width=2.6 if tag == "gx" else 1.5, dash=DASH[tag])), row=r, col=1)
        fig.update_xaxes(tickmode="array", tickvals=list(range(0, 24, 3)), ticktext=[f"{h:02d}:00" for h in range(0, 24, 3)], showgrid=False)
        fig.update_xaxes(title_text=f"Hour of day, UTC (local time at {NAME[grid]} is UTC{off:+d})", row=3, col=1)
        fig.update_yaxes(gridcolor="rgba(128,128,128,0.18)", rangemode="tozero", tickformat=",")
        fig.update_yaxes(rangemode="normal", row=1, col=1)  # load sits far from zero; let it autoscale
        fig.update_layout(height=660, margin=dict(l=10, r=10, t=60, b=10), hovermode="x unified", legend=dict(orientation="h", y=1.09, x=0),
                          plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
        return fig

    holder = st.empty()
    holder.plotly_chart(main_fig(shown), use_container_width=True, key="main_chart")
    if st.button("Play this day", help="Replays the day hour by hour"):
        import time
        for n in range(1, 25):
            holder.plotly_chart(main_fig(n), use_container_width=True, key=f"play_{n}")
            time.sleep(0.12)

    e1, e2 = st.columns([1, 1])
    with e1:
        st.markdown("**Error on this day** (% of average output, lower is better)")
        order = sorted(errs, key=lambda t: errs[t].mean())
        fig = go.Figure(go.Bar(y=[LABEL[t] for t in order], x=[100 * errs[t].mean() for t in order], orientation="h",
                               marker_color=[COL["gx"] if t == "gx" else MUTED for t in order], text=[f"{100 * errs[t].mean():.1f}%" for t in order], textposition="outside", cliponaxis=False))
        fig.update_layout(height=250, margin=dict(l=10, r=70, t=10, b=10), yaxis=dict(autorange="reversed"), xaxis=dict(visible=False),
                          plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)
    with e2:
        st.markdown(f"**Across all {len(G)} test days** (average error)")
        names = [t for t in ("gx", "itransformer", "timexer", "snaive") if t in G.columns]
        names = sorted(names, key=lambda t: float(G[t].mean()))
        fig = go.Figure(go.Bar(y=[LABEL[t] for t in names], x=[100 * float(G[t].mean()) for t in names], orientation="h", marker_color=[COL["gx"] if t == "gx" else MUTED for t in names],
                               text=[f"{100 * float(G[t].mean()):.1f}%" for t in names], textposition="outside", cliponaxis=False))
        fig.update_layout(height=250, margin=dict(l=10, r=70, t=10, b=10), yaxis=dict(autorange="reversed"), xaxis=dict(visible=False),
                          plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)
        wins = float((gxd < G[bb]).mean())
        st.caption(f"GateXer had a lower error than {LABEL[bb]} on {100 * wins:.0f}% of the {len(G)} individual days.")

# ================================================================ TAB 2: inside the model
with tab2:
    st.caption(f"Shown for {NAME[grid]}, test day {day:%d %b %Y} (choose them on the Forecast replay tab).")
    g1, g2 = st.columns([1, 1])
    with g1:
        st.markdown("#### How far are the gates open?")
        if "gx" in gates:
            gt = gates["gx"]
            vals = np.concatenate([np.ravel(gt["alpha_src"]), np.ravel(gt["alpha_ex"])])
            top = float(max(0.3, min(1.0, 1.35 * vals.max())))
            fig = go.Figure()
            for nm, key, c in (("From the other sources", "alpha_src", "#4f5bd5"), ("From the weather", "alpha_ex", "#12a594")):
                fig.add_trace(go.Bar(y=[TNAME[t] for t in TARGETS], x=gt[key], name=nm, orientation="h", marker_color=c,
                                     text=[f"{v:.2f}" for v in gt[key]], textposition="outside", cliponaxis=False))
            fig.update_layout(barmode="group", height=250, margin=dict(l=10, r=40, t=10, b=10), legend=dict(orientation="h", y=1.18, x=0),
                              xaxis=dict(range=[0, top], title="gate strength (0 = shut, 1 = fully open)", gridcolor="rgba(128,128,128,0.18)"), yaxis=dict(autorange="reversed"),
                              plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, use_container_width=True)
            st.caption("Each source's forecast stream has two gates, one for information from the other sources and one for the weather. They start shut, "
                       "so the model begins as three independent forecasters; training opens them partway. Values are the learned gate strengths, averaged over the model's two blocks and three seeds.")
        else:
            st.info("No gate statistics available for this model.")
    with g2:
        st.markdown("#### What is the sharing worth?")
        ov = meta["overall_nmae_ensemble"]
        if "gx_nosh" in ov:
            a, b_ = 100 * np.mean(ov["gx"]), 100 * np.mean(ov["gx_nosh"])
            er = next(r for r in ev["plain"] if r["grid"] == grid)      # same figures as the Evidence tab
            it, lead, cmp_name = 100 * er["baseline_nmae"], 100 * (er["baseline_nmae"] - er["gx"]), LABEL.get(er["baseline"], er["baseline"])
            m2 = st.columns(2)
            m2[0].metric("Error reduction from sharing", f"{100 * (b_ - a) / b_:.1f}%", f"{b_:.1f}% without, {a:.1f}% with", delta_color="off", delta_arrow="off")
            m2[1].metric(f"Error vs {cmp_name}", f"{100 * er['gain']:.1f}% lower", f"{100 * er['gx']:.1f}% against {it:.1f}%", delta_color="off", delta_arrow="off")
            st.caption(f"Whole test period for {NAME[grid]}, average over load, solar and wind. Without sharing is the same network with the exchange between sources and the weather input removed. "
                       + (f" Of GateXer's {lead:.1f}-point lead over {cmp_name}, switching sharing off gives back {b_ - a:.1f} points." if (b_ - a) >= 0.5 * lead else ""))
        else:
            st.info("The comparison model is not in this bundle.")

    st.markdown("#### What-if explorer")
    st.caption("Scale what one source produced over the last hours before the forecast, and the model is re-run on the edited history. "
               "It is a sensitivity probe of the trained network, not a physical simulation.")
    w1, w2, w3 = st.columns(3)
    src = w1.selectbox("Source to edit", list(range(S)), index=1, format_func=lambda k: TNAME[TARGETS[k]])
    kh = w2.slider("Edit the last N hours", 6, 48, 24, step=6)
    sc = w3.slider("Scale (% of measured)", 20, 150, 70, 5)
    wi = whatif_forecast(grid, i, kh, src, sc / 100)
    fig = make_subplots(rows=1, cols=3, subplot_titles=[f"{TNAME[t]}: forecast, before and after" for t in TARGETS], horizontal_spacing=0.08)
    hours = np.arange(24)
    for r in range(1, 4):
        fig.add_trace(go.Scatter(x=hours, y=fc["gx"][:, r - 1], name="Original forecast", legendgroup="o", showlegend=(r == 1), line=dict(color=COL["gx"], width=2.5)), row=1, col=r)
        fig.add_trace(go.Scatter(x=hours, y=wi[:, r - 1], name="After the edit", legendgroup="e", showlegend=(r == 1), line=dict(color="#222", width=2.2, dash="dash")), row=1, col=r)
    fig.update_xaxes(tickmode="array", tickvals=[0, 6, 12, 18], ticktext=["00:00", "06:00", "12:00", "18:00"], showgrid=False)
    fig.update_yaxes(gridcolor="rgba(128,128,128,0.18)", tickformat=",")
    fig.update_layout(height=330, margin=dict(l=10, r=10, t=50, b=10), hovermode="x unified", legend=dict(orientation="h", y=1.2, x=0),
                      plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, use_container_width=True)
    mx = np.abs(wi - fc["gx"]).max(0)
    st.caption(f"Largest change in the forecast after scaling {TNAME[TARGETS[src]].lower()} to {sc}% for the last {kh} h: " + ", ".join(f"{TNAME[t].lower()} {mx[k]:,.0f} MW" for k, t in enumerate(TARGETS)) + ".")

# ================================================================ TAB 3: evidence
with tab3:
    plain = ev["plain"]
    main = [r for r in plain if r["grid"] != "grid_india"]
    gains = np.array([r["gain"] for r in main]) * 100
    n = len(main)
    k = st.columns(3)
    k[0].metric("Lowest error", f"{sum(r['gain'] > 0 for r in main)} of {n} grids", "3-seed ensembles, main grids", delta_color="off", delta_arrow="off")
    k[1].metric("Average error reduction", f"{gains.mean():.1f}%", f"range {gains.min():.1f}% to {gains.max():.1f}%", delta_color="off", delta_arrow="off")
    k[2].metric("Statistically clear on", f"{sum(r['lo'] > 0 for r in main)} of {n} grids", "95% interval above zero", delta_color="off", delta_arrow="off")
    fig = go.Figure()
    xs = [f"{r['name']}<br>{100 * r['gain']:+.1f}%" for r in main]
    fig.add_trace(go.Bar(x=xs, y=[100 * r["gain"] for r in main], marker_color=COL["gx"],
                         error_y=dict(type="data", symmetric=False, array=[100 * (r["hi"] - r["gain"]) for r in main], arrayminus=[100 * (r["gain"] - r["lo"]) for r in main])))
    fig.update_layout(height=360, margin=dict(l=10, r=10, t=30, b=10), yaxis=dict(title="Error reduction vs strongest comparison model", ticksuffix="%", gridcolor="rgba(128,128,128,0.18)"),
                      plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", showlegend=False)
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Bars: how much lower GateXer's 24 h error is than the better of iTransformer and TimeXer on each grid. Whiskers: 95% interval from a paired bootstrap over test days. "
               "The interactive tabs run ERCOT, CAISO, Germany and Spain; the other grids come from offline runs of the same code.")
    t = pd.DataFrame([{"Grid": r["name"], "GateXer": f"{100 * r['gx']:.2f}%", "Strongest comparison": f"{LABEL.get(r['baseline'], r['baseline'])}  {100 * r['baseline_nmae']:.2f}%",
                       "Reduction": f"{100 * r['gain']:+.1f}%", "95% interval": f"[{100 * r['lo']:+.1f}, {100 * r['hi']:+.1f}]"} for r in main])
    st.dataframe(t, use_container_width=True, hide_index=True, height=int(35 * (len(t) + 1) + 3))
    with st.expander("Stricter comparison (optional detail)"):
        cr = ev["corrected"]
        st.write("If every trainable model is also built on top of yesterday's values (predicting a correction to them), GateXer and TimeXer tie: the intervals include zero on every grid tested.")
        st.dataframe(pd.DataFrame([{"Grid": r["name"].replace(" (stress case)", ""), "GateXer": f"{100 * r['gx']:.2f}%", "TimeXer": f"{100 * r['timexer']:.2f}%", "Difference": f"{100 * r['gain']:+.2f}%",
                                    "95% interval": f"[{100 * r['lo']:+.1f}, {100 * r['hi']:+.1f}]"} for r in cr]), use_container_width=True, hide_index=True)
    st.markdown("**Limitations**")
    st.markdown("- The model sees measured weather for the hours before the forecast, not a weather forecast, and it gives point forecasts without uncertainty ranges.\n"
                "- This is a research demonstration: it replays held-out days and a public data feed, and has not been compared with grid operators' own forecasts.\n"
                f"- Results are for the grids and periods shown; one further grid (India, a single national series) showed no improvement and is [reported separately]({REPO_URL}/blob/main/docs/SCOPE_AND_FUTURE_WORK.md).")


# ================================================================ TAB: live now (last in the script so the replay tabs render first)
def _eia_key():
    k = os.environ.get("EIA_API_KEY", "")
    if not k:
        try:
            k = st.secrets.get("EIA_API_KEY", "")
        except Exception:
            k = ""
    return str(k).strip()


@st.cache_data(ttl=86400, show_spinner=False)
def live_shift(g, _key):
    d_, t_, _m = data_of(g)
    return LIVE.calibrate_shift(g, _key, t_, d_["load"].values.astype(float))


@st.cache_data(ttl=600, show_spinner="Fetching the latest data from EIA and Open-Meteo ...")
def live_data(g, _key):
    mt = meta_of(g)
    shift, mae_best, mae0 = live_shift(g, _key)
    eia, wx = LIVE.fetch_live(g, _key)
    frame, stats = LIVE.build_frame(eia, wx, mt["targets"], mt["exog"], shift)
    stats.update(calib_mae=mae_best, calib_mae0=mae0, fetched=pd.Timestamp.now("UTC").tz_localize(None).floor("min"))
    return frame, stats


def live_run(g, frame, end_pos):
    h = frame.values[end_pos - 168:end_pos].astype("float32")
    mk = marks_from(frame.index[end_pos - 168:end_pos])
    out = {tag: np.clip(ens.predict(h, mk)[0][0], 0, None) for tag, ens in models_of(g).items()}
    out["snaive"] = seasonal_naive(h, S)[0]
    return out


@st.cache_data(show_spinner=False)
def live_results(g, t_end, _frame):
    now_fc = live_run(g, _frame, len(_frame))
    score = []
    tm_ = test_mean(g)
    for k in range(1, min(7, (len(_frame) - 168) // 24) + 1):
        e = len(_frame) - 24 * k
        outs = live_run(g, _frame, e)
        act_ = _frame.values[e:e + 24, :S]
        score.append((_frame.index[e], {t: float(mae_g(p, act_, tm_).mean()) for t, p in outs.items()}))
    return now_fc, score


@st.cache_data(ttl=1800, show_spinner=False)
def saved_scores():
    """The log of forecasts saved in advance, or None when it cannot be read (the tab then leaves the section out)."""
    try:
        src = LOG_URL
        if src.startswith("http"):
            import io
            import requests
            rep = requests.get(src, timeout=6)
            rep.raise_for_status()
            src = io.StringIO(rep.text)
        return pd.read_csv(src, parse_dates=["issued_utc"])
    except Exception:
        return None


def saved_section(g):
    s = saved_scores()
    s = None if s is None else s[(s.grid == g) & (s.hours_ahead > 0)].sort_values("issued_utc")
    if s is None or not len(s):
        return
    done = s[s.hours_scored > 0]
    st.markdown("#### Forecasts saved in advance")
    how = (f"A scheduled job saves a forecast when EIA publishes new data, and scores it later. Only hours that had not started yet when it was saved are counted. "
           f"Saved for {NAME[g]} since {s.issued_utc.iloc[0]:%d %b %Y}: {len(s)}; scored so far: {len(done)}. [See every saved forecast]({REPO_URL}/tree/forecast-log).")
    if len(done):
        names = [t for t in ("gx", "itransformer", "timexer", "snaive") if done[t].notna().all()]
        w = done.hours_scored / done.hours_scored.sum()
        m = {t: 100 * float((done[t] * w).sum()) for t in names}
        f = go.Figure(go.Bar(y=[LABEL[t] for t in names], x=[m[t] for t in names], orientation="h", marker_color=[COL["gx"] if t == "gx" else MUTED for t in names],
                             text=[f"{m[t]:.1f}%" for t in names], textposition="outside", cliponaxis=False))
        f.update_layout(height=230, margin=dict(l=10, r=60, t=10, b=10), yaxis=dict(autorange="reversed"), xaxis=dict(visible=False),
                        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(f, use_container_width=True, key="saved_bar")
        how = f"Average error over {int(done.hours_scored.sum())} hours, % of average output, lower is better. " + how
        if len(done) < 14:
            how += " The record is still short, so differences between models can be chance."
    st.caption(how)


with tabL:
    live_grids = [g for g in grids if g in LIVE.RESP]
    key = _eia_key()
    if not live_grids:
        st.info("Live mode needs the ERCOT or CAISO models in the assets folder.")
    elif not key:
        st.markdown('<span class="badge">Live data is not available in this session.</span>', unsafe_allow_html=True)
        st.caption("The Forecast replay tab runs the same models on held-out days. (Developers: live mode needs an EIA API key in the EIA_API_KEY setting; see the README.)")
    else:
        lc = st.columns([1.2, 1.4, 1, 2], vertical_alignment="bottom")
        lg = lc[0].selectbox("Grid", live_grids, format_func=lambda g: NAME[g], key="live_grid")
        tzname = LIVE.LOCAL_TZ[lg]
        tzsel = lc[1].radio("Show times in", ["UTC", "Local"], index=1, horizontal=True, key="live_tz", help=f"Local = {tzname}")
        if lc[2].button("Refresh now", help="Fetch the newest hours (data is cached for 10 minutes otherwise)."):
            live_data.clear()
        try:
            frame, stt = live_data(lg, key)
            t_end = frame.index[-1]
            now_fc, score = live_results(lg, str(t_end), frame)
        except LIVE.FeedError as e:
            st.error(f"Live data is not available right now: {e}")
            st.caption("The Forecast tab still works. Check the key, your internet connection and that api.eia.gov / open-meteo.com can be reached.")
            frame = None
        except Exception as e:
            st.error(f"Unexpected problem in live mode: {type(e).__name__}: {LIVE._scrub(str(e)[:300], key)}")
            frame = None
        if frame is not None:
            def disp(idx):
                idx = pd.DatetimeIndex(idx)
                return idx if tzsel == "UTC" else idx.tz_localize("UTC").tz_convert(tzname).tz_localize(None)

            lag_h = (pd.Timestamp.now("UTC").tz_localize(None) - t_end) / pd.Timedelta(hours=1)
            fx_idx = pd.date_range(t_end + pd.Timedelta(hours=1), periods=24, freq="h")
            late = lag_h > 24   # the whole 24 h window is already in the past
            slow = [k for k, v in stt["last_by"].items() if v == t_end]
            w0, w1 = disp(fx_idx)[[0, -1]]
            st.markdown(f'<span class="live{" late" if late else ""}"><i></i>Forecast window: {w0:%a %d %b %H:%M} to {w1:%a %d %b %H:%M} '
                        f'({"UTC" if tzsel == "UTC" else "local time"}). Latest complete data is about {lag_h:.0f} h old'
                        + (', so this window has already passed.' if late else '.') + '</span>', unsafe_allow_html=True)
            if lag_h > 6:
                st.caption(f"The model needs load, solar and wind together. EIA publishes {' and '.join(slow)} last, so the forecast starts where {'they end' if len(slow) > 1 else 'it ends'}.")
            lopts = [t for t in ("itransformer", "timexer", "snaive") if t in now_fc]
            lcmp = st.multiselect("Compare with", lopts, default=[t for t in ("itransformer", "snaive") if t in lopts], format_func=lambda t: LABEL[t], key="live_cmp")
            cur = frame.iloc[-1]
            pk = int(np.argmax(now_fc["gx"][:, 0]))
            tl = st.columns(5)
            at_ = f"{disp([t_end])[0]:%a %H:%M}"
            tl[0].metric(f"Load, {at_}", f"{cur['load']:,.0f} MW", "published", delta_color="off", delta_arrow="off")
            tl[1].metric(f"Solar, {at_}", f"{cur['solar']:,.0f} MW", "published", delta_color="off", delta_arrow="off")
            tl[2].metric(f"Wind, {at_}", f"{cur['wind']:,.0f} MW", "published", delta_color="off", delta_arrow="off")
            tl[3].metric(f"Temperature, {at_}", f"{clean0(cur['temp']):.1f} °C", "analysis", delta_color="off", delta_arrow="off")
            tl[4].metric("Forecast peak load", f"{now_fc['gx'][pk, 0]:,.0f} MW", f"at {disp([fx_idx[pk]])[0]:%a %H:%M}", delta_color="off", delta_arrow="off")

            later = stt.get("later", {}).get("load", pd.Series(dtype=float)).reindex(fx_idx)
            n_later = int(later.notna().sum())
            hn = 48
            hx, fx = disp(frame.index[-hn:]), disp(fx_idx)
            fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.07, subplot_titles=[f"{TNAME[t]} (MW)" for t in TARGETS])
            for r, t in enumerate(TARGETS, 1):
                fig.add_trace(go.Scatter(x=hx, y=frame[t].values[-hn:], name="Measured", legendgroup="a", showlegend=(r == 1), line=dict(color=COL["actual"], width=3)), row=r, col=1)
                for tag in ["gx"] + lcmp:
                    fig.add_trace(go.Scatter(x=fx, y=now_fc[tag][:, r - 1], name=LABEL[tag], legendgroup=tag, showlegend=(r == 1),
                                             line=dict(color=COL[tag], width=2.5 if tag == "gx" else 1.6, dash=DASH[tag])), row=r, col=1)
                if t == "load" and n_later:
                    fig.add_trace(go.Scatter(x=fx, y=later.values, name="Load published since", mode="markers", marker=dict(color=COL["actual"], size=6)), row=r, col=1)
                fig.add_shape(type="line", x0=hx[-1], x1=hx[-1], xref="x" if r == 1 else f"x{r}", yref="y domain" if r == 1 else f"y{r} domain", y0=0, y1=1,
                              line=dict(color="#888", width=1.5, dash="dash"))
            fig.update_xaxes(showgrid=False)
            fig.update_yaxes(gridcolor="rgba(128,128,128,0.18)", rangemode="tozero", tickformat=",")
            fig.update_yaxes(rangemode="normal", row=1, col=1)
            fig.update_layout(height=640, margin=dict(l=10, r=10, t=60, b=10), hovermode="x unified", legend=dict(orientation="h", y=1.09, x=0),
                              plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, use_container_width=True, key="live_chart")
            st.caption("Left of the dashed line: the last 48 hours as published by EIA. Right: the forecast for the 24 hours that follow, made from the previous 168 hours. "
                       "EIA data is preliminary and can be revised.")
            if n_later >= 6:
                ok_ = later.notna().values
                e_ = {t: 100 * np.abs(now_fc[t][ok_, 0] - later.values[ok_]).mean() / later.values[ok_].mean() for t in ["gx"] + lcmp}
                st.caption(f"Dots: load that EIA has already published for {n_later} of these 24 hours. The models did not see it. Load error over those hours: "
                           + ", ".join(f"{LABEL[t]} {v:.1f}%" for t, v in e_.items()) + ".")

            if score:
                st.markdown("#### The last seven days, replayed")
                names = [t for t in ("gx", "itransformer", "timexer", "snaive") if t in score[0][1]]
                tab_ = pd.DataFrame({LABEL[t]: [100 * sc[t] for _, sc in score] for t in names}, index=pd.Index([f"{disp([d0])[0]:%a %d %b, %H:%M}" for d0, _ in score], name="24 h forecast window starting"))
                means = {t: float(np.mean([sc[t] for _, sc in score])) for t in names}
                bb = min([t for t in ("itransformer", "timexer") if t in means], key=lambda t: means[t])
                wins = sum(sc["gx"] < sc[bb] for _, sc in score)
                figb = go.Figure(go.Bar(y=[LABEL[t] for t in names], x=[100 * means[t] for t in names], orientation="h", marker_color=[COL["gx"] if t == "gx" else MUTED for t in names],
                                        text=[f"{100 * means[t]:.1f}%" for t in names], textposition="outside", cliponaxis=False))
                figb.update_layout(height=230, margin=dict(l=10, r=60, t=10, b=10), yaxis=dict(autorange="reversed"), xaxis=dict(visible=False),
                                   plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(figb, use_container_width=True, key="live_bar")
                st.caption(f"Each window is a 24 h forecast made from the 168 hours before the window, scored on what was then published (error as % of average output, lower is better). "
                           f"Average over {len(score)} windows: GateXer {100 * means['gx']:.1f}%, {LABEL[bb]} {100 * means[bb]:.1f}%, seasonal naive {100 * means['snaive']:.1f}%. "
                           f"GateXer was better than {LABEL[bb]} in {wins} of {len(score)} windows. A week is a small sample.")
                Gl = daily_g(lg)
                mm = Gl[Gl.index.month == t_end.month].mean()
                if len(mm.dropna()):
                    st.caption(f"For comparison, the held-out backtest over {t_end:%B} days of the test period gives GateXer {100 * mm['gx']:.1f}%, {LABEL[bb]} {100 * mm[bb]:.1f}%, seasonal naive {100 * mm['snaive']:.1f}%.")
                with st.expander("Show each window"):
                    st.dataframe(tab_.style.format("{:.1f}%"), use_container_width=True)
            saved_section(lg)
            with st.expander("Data check (freshness and alignment)"):
                st.write("Latest hour published per series (UTC): " + ", ".join(f"{k} {v:%d %b %H:%M}" for k, v in stt["last_by"].items()) + ". The forecast starts after the earliest of these.")
                st.write(f"Rows: {stt['rows']} hourly ({stt['first']} to {stt['last']} UTC). Gaps filled: {stt['missing_filled']} values. Fetched {stt['fetched']} UTC.")
                st.write(f"Timestamp alignment: the API was compared with the training file over its last five days; best shift {stt['shift']:+d} h, "
                         f"mean difference {100 * stt['calib_mae']:.1f}% (at shift 0: {100 * stt['calib_mae0']:.1f}%). "
                         + ("A mean difference above 3% would mean the series do not match the training data well." if stt["calib_mae"] > 0.03 else "That is a good match."))
                st.dataframe(frame.tail(6).round(1), use_container_width=True)

st.divider()
st.caption("Data: [U.S. Energy Information Administration](https://www.eia.gov/opendata/) EIA-930 hourly grid data; weather from [Open-Meteo.com](https://open-meteo.com/) (CC BY 4.0, ERA5 reanalysis for training); "
           "Germany and Spain from [Open Power System Data](https://open-power-system-data.org/) (weather: NASA MERRA-2)."
           + (f"  Code and method: [GitHub]({REPO_URL})." if REPO_URL else ""))
