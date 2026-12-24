# Dashboard

Runs the trained GateXer, iTransformer and TimeXer ensembles on CPU. All commands are run from the repository root.

| Tab | What it shows |
|---|---|
| Forecast replay | Any held-out test day for ERCOT, CAISO, Germany or Spain, forecast on the spot and compared with what happened |
| Live, US grids | The latest hours published by EIA, a 24-hour forecast, and the last seven forecasts scored against published data |
| Inside the model | Learned gate values, the value of sharing, and a what-if explorer |
| Evidence | Results on 11 grids with 95% intervals, and limitations |

## Run locally

```bash
pip install -r dashboard/requirements.txt
streamlit run dashboard/app.py
```

The first start downloads the models (about 210 MB). To use a copy you already have: `python dashboard/fetch_assets.py path/to/gx_dashboard_bundle.zip`.

## Turn on live data

Get a free key at <https://www.eia.gov/opendata/register.php> and set it as `EIA_API_KEY`. Never commit it.

* Windows PowerShell: `$env:EIA_API_KEY = "your-key"`
* macOS or Linux: `export EIA_API_KEY=your-key`
* Streamlit Community Cloud: app settings, Secrets, `EIA_API_KEY = "your-key"`

Without a key the other three tabs work as normal.

## Docker

```bash
docker build -t gatexer .
docker run -p 8501:8501 -e EIA_API_KEY=your-key gatexer
```

## Files

```
app.py            the Streamlit page
live_feed.py      EIA and Open-Meteo clients, timestamp alignment, cleaning
gx_infer.py       loads checkpoints and forecasts; same scaling and calendar features as training
fetch_assets.py   downloads and verifies the model bundle
build_bundle.py   creates that bundle from training outputs
```

## Limits

* Live mode covers ERCOT and CAISO. The Germany and Spain data ends in 2019.
* EIA data is preliminary, is published with a delay that varies from a few hours to about a day, and can be revised.
* Live weather comes from Open-Meteo's recent analysis; training used ERA5, so inputs differ slightly.
* Models see past weather only, and give point forecasts.

Data: U.S. EIA (public), Open Power System Data (CC BY 4.0), weather from [Open-Meteo.com](https://open-meteo.com/) (CC BY 4.0).
