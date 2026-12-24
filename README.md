# GateXer

**Day-ahead forecasts of electricity load, solar and wind from one model, served on live U.S. grid data.**

[![tests](https://github.com/akphp7/GateXer/actions/workflows/ci.yml/badge.svg)](https://github.com/akphp7/GateXer/actions/workflows/ci.yml)
[![forecast log](https://github.com/akphp7/GateXer/actions/workflows/forecast-log.yml/badge.svg)](https://github.com/akphp7/GateXer/actions/workflows/forecast-log.yml)
[![licence: MIT](https://img.shields.io/badge/licence-MIT-blue)](LICENSE)

### [Open the live dashboard](https://gatexer.streamlit.app/)

It sleeps when unused, so the first load can take a minute or more.

![A test day replayed hour by hour: the forecast was fixed at 00:00 and the actual values are revealed over it](figures/dashboard_replay.gif)

*One held-out day in Texas (ERCOT). The forecast is fixed at 00:00; the dark line is what then happened.*

## What it does

- **Forecasts** the next 24 hours of load, solar and wind for a power grid from the last 168 hours of grid and weather data.
- **Runs live** on U.S. EIA and Open-Meteo data for ERCOT (Texas) and CAISO (California).
- **Keeps a record of itself.** A scheduled job saves each forecast to a [public branch](https://github.com/akphp7/GateXer/tree/forecast-log), then scores it once the real values are published.
- **Beats strong baselines offline:** lowest error on all 11 main test grids, 4.8% lower on average than the best of iTransformer, TimeXer, PatchTST, DLinear and a seasonal rule.

![Live forecast for ERCOT on 23 December 2026](figures/dashboard_live.png)

*The Live tab on real EIA data. Dots are load values the models never saw. On this day the models track the morning closely, then come in low, most of all at the evening peak.*

## Architecture

```mermaid
flowchart LR
  A[Public grid and<br/>weather history] --> B[Train and evaluate<br/>11 grids, 3 seeds] --> C[(Model bundle<br/>GitHub release)]
  D[EIA and<br/>Open-Meteo APIs] --> E[Live feed<br/>retry, align, fill gaps] --> F[Inference on CPU<br/>3-seed ensembles] --> G[Dashboard<br/>Streamlit]
  C -->|SHA-256 checked| F
  F --> H[Forecast log<br/>GitHub Actions]
  H --> G
```

Code: [`live_feed.py`](dashboard/live_feed.py), [`gx_infer.py`](dashboard/gx_infer.py), [`app.py`](dashboard/app.py), [`forecast_log.py`](dashboard/forecast_log.py), and [`gatexer/`](gatexer) for training.

## Engineering decisions

| Problem | Decision |
|---|---|
| EIA publishes load within about an hour, but solar and wind up to about a day late | The forecast starts after the last hour all three share. The page says how old the data is and when the window has already passed |
| A score computed after the event proves little | Forecasts are committed before the outcome and never overwritten. Only hours that had not started yet are scored |
| Saving a forecast should not redeploy the app | The log lives on its own branch, so `main` stays untouched |
| The API and the training files could label the same hour differently | Live demand is compared with the training file at shifts of -3 to +3 hours and the best match is used |
| Missing hours | Up to 6 hours are interpolated and longer gaps use the same hours a week earlier. With fewer than 168 hours, the app stops with a clear error |
| PyTorch checkpoints are pickles, which can run code when loaded | The bundle is unpacked only if its SHA-256 matches the pinned value. Models stay out of git |
| An outage at EIA should not take the app down | Temporary errors are retried. If the feed stays down, the live tab shows why and the other tabs keep working |
| API keys leak through error messages | The key comes from the environment or host secrets and is removed from every message |

## Results

![Error reduction on each of the 11 grids, with 95% intervals](figures/dashboard_evidence.png)

Error is the mean absolute error divided by average output, averaged over load, solar and wind. Bars compare 3-seed ensembles on held-out data: how much lower GateXer's error is than the strongest baseline on that grid. On ERCOT, for example, it is 14.97% against 16.11%.

[Full tables, ablations and per-source results](docs/RESULTS.md). Splits are chronological, choices are made on validation data only, and every trained baseline gets the same tuning grid ([protocol](docs/PROTOCOL.md)).

**Limits**
- The model sees past weather, not weather forecasts, so it has not been compared with grid operators' own forecasts.
- It gives single values, not uncertainty ranges.
- When every model predicts the change from yesterday instead of the value itself, GateXer and TimeXer are tied on the five grids tested.
- One further test, a single all-India series, showed no gain.

More in [scope and future work](docs/SCOPE_AND_FUTURE_WORK.md).

## The model

Forecasting load, solar and wind together can help one and hurt another. GateXer starts as three separate forecasters and learns where sharing helps: gates that begin fully closed control how much each source takes from the other sources and from the weather. It has 633 k parameters and trains in about 100 seconds on a free Kaggle GPU. [Method](docs/METHOD.md) · [model code](gatexer/model.py)

![GateXer model overview](figures/Fig1_GateXer_overview.png)

## Run it

```bash
git clone https://github.com/akphp7/GateXer.git && cd GateXer
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r dashboard/requirements.txt
streamlit run dashboard/app.py      # first start downloads 210 MB of models
```

The live tab needs a free [EIA API key](https://www.eia.gov/opendata/register.php) in `EIA_API_KEY`; the rest works without one. See [`dashboard/README.md`](dashboard/README.md).

```bash
pip install pytest && pytest -q tests   # no network, key or GPU needed
```

The tests cover data cleaning, time alignment, retries, key scrubbing, forecast scoring, the model and a full run of the app. They run on every push. To train the models yourself, follow [`docs/REPRODUCE.md`](docs/REPRODUCE.md).

## Repository

```
dashboard/   app, live feed, CPU inference, forecast log
gatexer/     model, training, baselines, experiment runner
data_prep/   raw public data to clean hourly tables
analysis/    bootstrap intervals and result tables
results/     recorded runs behind every reported number
tests/       CPU tests, run in CI
docs/        method, protocol, results, data, reproduction, scope
```

## About

M.Tech research project at the National Institute of Technology Rourkela by Alok Kumar, with Prof. Manmath N. Sahoo (Wireless Networks & Computing Laboratory, Department of Computer Science & Engineering). The manuscript is in preparation; until then, please cite the repository ([`CITATION.cff`](CITATION.cff)).

Code is under the [MIT licence](LICENSE). Baselines use the official [Time-Series-Library](https://github.com/thuml/Time-Series-Library) code (MIT, in `gatexer/tslib_vendor`). Data: U.S. EIA, Open Power System Data, Grid-India and [Open-Meteo](https://open-meteo.com/) (CC BY 4.0); raw datasets are not redistributed ([sources and licences](docs/DATA.md)).
