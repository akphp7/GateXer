"""Inference helpers for the dashboard: rebuild a trained model from a train.py checkpoint and forecast one day.

Everything here mirrors train.py exactly (same standardisation, same calendar marks, same model call), so a reloaded
checkpoint reproduces the numbers of the training run. CPU only.
"""
import os, sys
import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "gatexer"))
from model import GateXer          # noqa: E402
from official import Official      # noqa: E402

torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))


def marks_from(dates):
    """Same calendar features as train.py: hour-of-day, day-of-week, day-of-year as sin/cos pairs."""
    d = pd.DatetimeIndex(dates)
    f = lambda v, p: np.stack([np.sin(2 * np.pi * v / p), np.cos(2 * np.pi * v / p)], -1)
    return np.concatenate([f(d.hour.values, 24), f(d.dayofweek.values, 7), f(d.dayofyear.values, 366)], -1).astype("float32")


class Predictor:
    """One trained model. predict() takes the raw 168-hour window and returns the raw 24-hour forecast."""

    def __init__(self, path):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        ar = ck["arch"]
        self.ck, self.arch = ck, ar
        self.S, self.E, self.L, self.H = ar["S"], ar["E"], ar["seq"], ar["pred"]
        self.targets, self.exog = ck["targets"], ck["exog"]
        self.mu, self.sd = np.asarray(ck["mu"], "float32"), np.asarray(ck["sd"], "float32")
        if ar["preset"] in ("patchtst", "itransformer", "timexer"):
            m = Official(ar["preset"], self.S, self.S + self.E, self.L, self.H, ar["d"], 4, ar["layers"], 2 * ar["d"], 0.1, ar["patch"])
        else:
            m = GateXer(self.S, self.E, ar["n_marks"], self.L, self.H, ar["patch"], ar["d"], 4, ar["layers"], 2 * ar["d"], 0.1,
                        ar["cross"], bool(ar["ple"]), 2, 1, ar["decomp"], (ar["n_marks"] if ar["fm"] else 0))
        m.load_state_dict(ck["state"])
        self.model = m.eval()
        self.is_gx = isinstance(m, GateXer)

    @torch.no_grad()
    def predict(self, raw, marks):
        """raw [B or 1, L, S+E] in original units (targets first, then weather), marks [B or 1, L, M].
        Returns (pred [B, H, S] in original units, gate dict or None)."""
        raw = np.asarray(raw, "float32")
        if raw.ndim == 2:
            raw, marks = raw[None], np.asarray(marks)[None]
        x = torch.from_numpy(((raw - self.mu) / self.sd).astype("float32"))
        m = torch.from_numpy(np.asarray(marks, "float32"))
        p, _ = self.model(x, m)
        if self.arch.get("snb"):
            base = x[:, -24:, :self.S].repeat(1, (self.H + 23) // 24, 1)[:, :self.H]
            p = p + base - x[:, :, :self.S].mean(1, keepdim=True)
        out = p.numpy() * self.sd[:self.S] + self.mu[:self.S]
        return out, (self.gates() if self.is_gx else None)

    def gates(self):
        """Router shares and learned gate gains from the last forward pass (None when the model has no gate)."""
        gs = self.model.gate_stats()
        if not gs:
            return None
        rp = np.mean([g["region_probs"] for g in gs], 0)               # [S, 3]  none / other sources / weather
        a_src = np.mean([np.abs(g["alpha_src"]) for g in gs], 0)       # [S]
        a_ex = np.mean([np.abs(g["alpha_ex"]) for g in gs], 0)
        return dict(router=rp, alpha_src=a_src, alpha_ex=a_ex)


class Ensemble:
    """Mean of several seeds of the same model (the headline GateXer numbers are 3-seed ensembles)."""

    def __init__(self, paths):
        self.members = [Predictor(p) for p in paths]
        self.targets, self.exog, self.L, self.H, self.S = (self.members[0].targets, self.members[0].exog, self.members[0].L,
                                                          self.members[0].H, self.members[0].S)
        self.is_gx = self.members[0].is_gx

    def predict(self, raw, marks):
        outs, gs = [], []
        for m in self.members:
            o, g = m.predict(raw, marks)
            outs.append(o)
            if g is not None:
                gs.append(g)
        gate = None
        if gs:
            gate = {k: np.mean([g[k] for g in gs], 0) for k in gs[0]}
        return np.mean(outs, 0), gate


def seasonal_naive(raw, S, H=24):
    """Yesterday's values repeated: the simplest honest baseline."""
    raw = np.asarray(raw)
    if raw.ndim == 2:
        raw = raw[None]
    return raw[:, -24:, :S].repeat((H + 23) // 24, 1)[:, :H]


def nmae(pred, actual):
    """MAE / mean(actual), per target. Same definition as the report."""
    pred, actual = np.asarray(pred), np.asarray(actual)
    return np.abs(pred - actual).mean(0) / np.abs(actual).mean(0).clip(1e-9)


def parse_dates(series):
    """Naive timestamps taken from the first 19 characters of the CSV date text (so +00:00 suffixes are dropped).
    Same hour / weekday / day-of-year values that train.py computes, because the stored times are already in one fixed zone."""
    return pd.to_datetime(series.astype(str).str[:19])


def day_index(ts, day, L=168, H=24):
    """Row index i of 00:00 on `day`, so history is rows [i-L, i) and the forecast target is rows [i, i+H).
    Returns None when that does not fit inside the data."""
    hit = np.where(np.asarray(ts) == np.datetime64(pd.Timestamp(day).normalize()))[0]
    if len(hit) == 0:
        return None
    i = int(hit[0])
    return i if (i - L >= 0 and i + H <= len(ts)) else None
