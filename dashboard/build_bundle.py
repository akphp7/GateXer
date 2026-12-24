"""Turns the files written by train.py (checkpoints + test predictions) into the small bundle the dashboard needs.
Runs on Kaggle at the end of the notebook; also runs locally (CPU) for a smoke test.

out_dir/
  models/<grid>/<tag>_s<seed>.pt      trained checkpoints
  data/<grid>.csv                     168 h before the test period + the whole test period (raw units, naive timestamps)
  daily/<grid>.csv                    per test day nMAE of every model (one forecast per day, issued at 00:00)
  meta/<grid>.json                    targets, weather columns, test-day range, overall test nMAE per model
"""
import os, json, shutil
import numpy as np, pandas as pd

L, H = 168, 24
OVERALL_MODELS = ("gx", "gx_nosh", "itransformer", "timexer", "snaive")


def _crop(csv, start, date="date"):
    df = pd.read_csv(csv)
    d = pd.to_datetime(df[date])
    if start:
        df = df[d >= pd.Timestamp(start, tz=d.dt.tz)]
    return df.reset_index(drop=True)


def _nmae(P, Y):          # P, Y [n, H, S]  -> per target MAE / mean actual (same as the report)
    return np.abs(P - Y).mean((0, 1)) / np.abs(Y).mean((0, 1)).clip(1e-9)


def build_grid(grid, csv, start, targets, exog, run_dir, out_dir, models, display=None):
    """models: {tag: [seed, ...]}. Expects run_dir/<tag>_s<seed>.{json,npz,pt}."""
    df = _crop(csv, start); N = len(df)
    n_tr, n_va = int(N * 0.7), int(N * 0.1); first_test = n_tr + n_va
    cols = targets + exog; S = len(targets)
    ts = pd.to_datetime(df["date"].astype(str).str[:19])
    raw = df[cols].values.astype("float32")

    os.makedirs(f"{out_dir}/data", exist_ok=True); os.makedirs(f"{out_dir}/daily", exist_ok=True)
    os.makedirs(f"{out_dir}/meta", exist_ok=True); os.makedirs(f"{out_dir}/models/{grid}", exist_ok=True)
    keep = df.iloc[first_test - L:].copy(); keep["date"] = ts.iloc[first_test - L:].dt.strftime("%Y-%m-%d %H:%M:%S").values
    keep[["date"] + cols].to_csv(f"{out_dir}/data/{grid}.csv", index=False)

    preds, te_idx, Y, info = {}, None, None, {}
    for tag, seeds in models.items():
        Ps = []
        for s in seeds:
            z = np.load(f"{run_dir}/{tag}_s{s}.npz")
            if te_idx is None: te_idx, Y = z["te_idx"], z["test_Y"]
            assert (z["te_idx"] == te_idx).all(), "windows differ between runs"
            Ps.append(z["test_P"])
            shutil.copy(f"{run_dir}/{tag}_s{s}.pt", f"{out_dir}/models/{grid}/{tag}_s{s}.pt")
        preds[tag] = np.mean(Ps, 0)
        js = [json.load(open(f"{run_dir}/{tag}_s{s}.json")) for s in seeds]
        info[tag] = dict(seeds=list(seeds), params=js[0]["extra"].get("params"), seconds=float(np.mean([j["seconds"] for j in js])),
                         single_seed_nmae=np.mean([j["metrics"]["nmae"] for j in js], 0).tolist())
    pos = te_idx + L                                              # first forecast hour of each test window
    base = np.stack([raw[p - 24:p, :S].repeat((H + 23) // 24, 0)[:H] for p in pos])   # yesterday repeated
    preds["snaive"] = base
    assert np.allclose(Y, np.stack([raw[p:p + H, :S] for p in pos]), atol=1e-2), "targets do not line up with the CSV"

    day = np.where(ts.iloc[pos].dt.hour.values == 0)[0]           # windows whose forecast starts at 00:00
    rows = []
    for k in day:
        for tag, P in preds.items():
            e = np.abs(P[k] - Y[k]).mean(0) / np.abs(Y[k]).mean(0).clip(1e-9)
            rows.append([ts.iloc[pos[k]].strftime("%Y-%m-%d"), tag] + e.tolist() + [float(e.mean())])
    pd.DataFrame(rows, columns=["day", "model"] + targets + ["mean"]).to_csv(f"{out_dir}/daily/{grid}.csv", index=False)

    overall = {tag: _nmae(P, Y).tolist() for tag, P in preds.items()}
    meta = dict(grid=grid, name=display or grid, targets=targets, exog=exog, n_rows=int(N), n_test_windows=int(len(te_idx)),
                first_day=ts.iloc[pos[day[0]]].strftime("%Y-%m-%d"), last_day=ts.iloc[pos[day[-1]]].strftime("%Y-%m-%d"),
                n_days=int(len(day)), overall_nmae_ensemble=overall, models=info,
                tz_note="timestamps are exactly as in the source data file")
    json.dump(meta, open(f"{out_dir}/meta/{grid}.json", "w"), indent=1)
    return meta
