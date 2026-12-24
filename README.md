# GateXer: day-ahead forecasting of load, solar and wind, with a live dashboard

[![tests](https://github.com/akphp7/GateXer/actions/workflows/ci.yml/badge.svg)](https://github.com/akphp7/GateXer/actions/workflows/ci.yml)

An end-to-end forecasting project: a data pipeline over public grid and weather feeds, a multi-task Transformer written in PyTorch, a controlled evaluation on 11 power grids, and a dashboard that runs the trained models on live U.S. grid data and scores its own recent forecasts.

**[Open the live dashboard](https://gatexer.streamlit.app/)** (it sleeps when unused; the first load can take a minute or more)

![Dashboard](figures/dashboard.png)

The model, GateXer, forecasts the next 24 hours of **electricity load, solar generation and wind generation together**.
It starts as three independent forecasters and learns, through a small router and zero-initialised gates, **where sharing information with the other sources and with the weather actually lowers the error**. Nothing is forced to share.

> **Status:** M.Tech research project at the National Institute of Technology, Rourkela. The manuscript is in preparation.
> Authors: Alok Kumar and Prof. Manmath N. Sahoo, Wireless Networks & Computing Laboratory, Department of Computer Science & Engineering, National Institute of Technology Rourkela.

![GateXer overview](figures/Fig1_GateXer_overview.png)

## How the system fits together

```mermaid
flowchart LR
  subgraph Offline
    A[EIA-930, OPSD<br/>grid data] --> C[data_prep/<br/>clean hourly tables]
    B[ERA5 / MERRA-2<br/>weather] --> C
    C --> D[gatexer/<br/>train and evaluate<br/>11 grids, 3 seeds]
    D --> E[(Release bundle<br/>checkpoints + test slice)]
  end
  subgraph Online
    F[EIA API v2] --> H[live_feed.py<br/>retry, align, fill gaps]
    G[Open-Meteo API] --> H
    H --> I[gx_infer.py<br/>3-seed ensembles, CPU]
    E -->|SHA-256 checked| I
    I --> J[app.py<br/>Streamlit dashboard]
    H -->|published actuals| J
  end
```

| Concern | How it is handled |
|---|---|
| Feed errors | Three tries with back-off for temporary failures; client errors stop at once; the app shows the reason and the replay tabs keep working |
| Track record | A scheduled job saves each forecast to the [`forecast-log`](https://github.com/akphp7/GateXer/tree/forecast-log) branch before the outcome is known, then scores only the hours that were still ahead |
| Late data | Load, solar and wind can arrive at different times; the forecast starts after the last hour all three share, and the page states how old the data is |
| Misaligned timestamps | Live demand is compared with the training file at shifts of -3 to +3 hours, and the best match is applied |
| Gaps | Up to 6 hours interpolated, longer gaps filled from the same hours a week earlier; fewer than 168 complete hours is an error, not a guess |
| Secrets | The API key comes from the environment or Streamlit secrets and is removed from every error message |
| Model files | Kept out of git; downloaded from the release and unpacked only if the checksum matches |
| Tests | Data cleaning, alignment, pagination, retries, key scrubbing, inference and the full app run headless in CI with mocked feeds |

This is a deployed demonstration, not an operational forecasting service. See [`dashboard/README.md`](dashboard/README.md) to run it.

## Research question

Joint load/solar/wind models usually share one encoder between all targets. That helps some targets and can hurt others (negative transfer). Most are also tested on one dataset against older baselines. GateXer asks a narrower question: **can a model learn where to share, and is that better than fixed sharing?** We test it on 11 grids against the official PatchTST, iTransformer and TimeXer implementations under one protocol.

## Highlights

* **Lowest error on all 11 power grids** (4 U.S. operators, 7 European countries) against the official PatchTST, iTransformer, TimeXer, DLinear and a seasonal-naive forecast.
* **4.8% lower error on average** than the strongest baseline (2.4% to 8.4% per grid), with 95% bootstrap intervals above zero on every grid.
* **Largest gains for solar (8.6%) and load (6.2%);** the model learns where sharing with other sources and with weather helps instead of forcing it.
* **Small and fast:** 633 k parameters, about 100 s per training run on a free Kaggle GPU.
* Honest, leak-free protocol: chronological split, validation-only selection, same data, split and tuning grid for every trained model, 3 seeds, paired bootstrap.

## Results at a glance

nMAE = MAE / mean actual (lower is better). Gain = relative error reduction of a 3-seed GateXer ensemble over the strongest official baseline on that grid (also a 3-seed ensemble). Grey in the plot is the all-India stress case, discussed in [`docs/SCOPE_AND_FUTURE_WORK.md`](docs/SCOPE_AND_FUTURE_WORK.md).

<p align="center"><img src="figures/FigA_gain_per_grid.png" width="62%" alt="nMAE gain of GateXer over the strongest official baseline per grid"></p>

| Grid | GateXer nMAE | Strongest baseline | Its nMAE | Gain |
|---|---|---|---|---|
| ERCOT (Texas) | 0.1497 | iTransformer | 0.1611 | 7.1% |
| CAISO (California) | 0.1451 | iTransformer | 0.1542 | 5.9% |
| SWPP | 0.1548 | iTransformer | 0.1689 | 8.4% |
| MISO | 0.1650 | TimeXer | 0.1752 | 5.8% |
| Germany | 0.1795 | iTransformer | 0.1884 | 4.8% |
| Spain | 0.1440 | iTransformer | 0.1496 | 3.8% |
| France | 0.1681 | TimeXer | 0.1723 | 2.5% |
| Denmark | 0.2404 | TimeXer | 0.2463 | 2.4% |
| Portugal | 0.1953 | iTransformer | 0.2032 | 3.9% |
| Austria | 0.2587 | TimeXer | 0.2653 | 2.5% |
| Greece | 0.1787 | iTransformer | 0.1891 | 5.5% |

### A week of 24-hour forecasts (ERCOT, test period)

GateXer follows the daily load cycle, the solar peaks and the wind ramps more closely than the strongest baselines.

![One test week of ERCOT forecasts](figures/FigD_week.png)

### Where the gains come from

<p align="center">
<img src="figures/FigB_gain_per_target.png" width="48%" alt="Gain per target">
<img src="figures/FigC_horizon.png" width="48%" alt="Error by forecast horizon">
</p>

* Solar gains the most (8.6%), then load (6.2%), then wind (2.3%).
* GateXer is the best model from the middle of the 24-hour horizon onward (6 h: 0.153 against 0.163 for the best baseline; 24 h: 0.236 against 0.243).

### Sharing with sources and with weather, learned by the gates

Both routes contribute, in different amounts on different grids. A single fixed design cannot be best everywhere, which is why GateXer lets gates decide.

<p align="center"><img src="figures/FigG_ablation_sharing.png" width="70%" alt="Ablation of sharing"></p>

### A simple trick that helps every model

Predicting the change from the same hour 24 h earlier (the *yesterday-correction*) lowers the error of every model by 3% to 9%. When all models use it, GateXer matches the strongest baseline, TimeXer, and stays ahead of iTransformer and PatchTST on four of five grids. Details in [`docs/RESULTS.md`](docs/RESULTS.md).

## How it works

1. **Normalise and split:** each window is normalised by its own mean and std (RevIN); a 25-hour moving average splits trend from remainder.
2. **Tokenise:** each source's 168-hour history becomes 7 patches of 24 h plus one global token; each weather or calendar channel becomes one token.
3. **Two encoder blocks:** temporal self-attention within each source, then **CrossMix**, then a feed-forward network.
4. **CrossMix:** attention across sources, attention onto weather/calendar tokens, a router (none / sources / weather) and gates `tanh(alpha)` that start at zero, so each block starts as the identity.
5. **Head:** a source-specific linear layer gives the next 24 hours. Training uses MAE per source balanced by FAMO.

The model has 632,794 parameters at width 128 and trains in about 100 seconds on a Kaggle T4. See [`docs/METHOD.md`](docs/METHOD.md).

## Repository layout

```
dashboard/      Streamlit app, live data feed, CPU inference, asset download
gatexer/        model, training, baselines, experiment runner (main code)
  tslib_vendor/   official TimeXer / PatchTST / iTransformer code from Time-Series-Library (MIT)
data_prep/      scripts that turn the raw public datasets into clean hourly CSVs
analysis/       aggregation and paired-bootstrap scripts, table generator
results/        per-run results (results_all.csv) and bootstrap outputs used in the paper
figures/        final figures (PDF/PNG/SVG) and the scripts that draw the results figures
docs/           method, protocol, results, data, reproduction guide, limitations
tests/          CPU tests: model properties, smoke training run, live feed (mocked), full app run
Dockerfile      container image for the dashboard
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt -r dashboard/requirements.txt

# 0. the dashboard (downloads about 210 MB of trained models on first start)
streamlit run dashboard/app.py

# 1. tests (a few seconds to a minute on CPU)
pip install pytest && pytest -q tests

# 2. a 1-epoch smoke run on synthetic data (checks that everything works; the numbers mean nothing)
cd gatexer && python make_synth.py
python train.py --csv synth.csv --exog temp,cloud,wspeed --preset full --decomp 25 --ple 0 --net 0 --ramp 0 \
                --epochs 1 --bs 128 --max_train_windows 800 --out smoke.json
```

Reproducing the real experiments (data download, weather, the exact commands for every stage) is in [`docs/REPRODUCE.md`](docs/REPRODUCE.md). Raw datasets are **not** redistributed here; see [`docs/DATA.md`](docs/DATA.md) for sources and licences.

## Experimental protocol in brief

* Task: hourly load, solar and wind; lookback 168 h, horizon 24 h; chronological 70/10/20 split; standardisation from training data only.
* All model choices (width, lookback, variants) are made on **validation** data. The test set is read once per run.
* Every baseline receives the inputs it was designed for and the same tuning grid; baselines are the official Time-Series-Library implementations.
* 3 seeds per model, 3-seed ensembles, paired bootstrap with 24-phase averaging for the intervals.
* A model with the yesterday-correction is only ever compared with other corrected models.

Details: [`docs/PROTOCOL.md`](docs/PROTOCOL.md).

## Scope

The study covers 11 grids and 24-hour point forecasts with past observed weather as input, plus one all-India stress case. What is not covered, and the planned next steps, are listed in [`docs/SCOPE_AND_FUTURE_WORK.md`](docs/SCOPE_AND_FUTURE_WORK.md).

## Citation

The manuscript is in preparation. Until it is available, please cite the repository (see `CITATION.cff`).

## Acknowledgements

Built on ideas from TimeXer, PatchTST, iTransformer, DLinear, RevIN, FAMO, TimeFilter and Gateformer. The baselines use the official [Time-Series-Library](https://github.com/thuml/Time-Series-Library) code (MIT, vendored in `gatexer/tslib_vendor`). Data from the Open Power System Data project, the U.S. EIA, Grid-India and the Open-Meteo archive (ERA5-based); see `docs/DATA.md`.

## Licence

Code: MIT (see `LICENSE`). Vendored Time-Series-Library code keeps its own MIT licence in `gatexer/tslib_vendor/LICENSE_TSLib_MIT`. Datasets keep their original licences.
