"""Shared helpers for the post-hoc analyses (annotation quality, leakage, classical baselines, extended
metrics, label-source ablation, learning curves, figures).

Read-only: loads the frozen manifests (data_frozen/) and the stored run outputs (runs/), writes only into
analysis/out/ and analysis/figs/.  All metrics use explicit label lists so a missing class never changes shapes.
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, matthews_corrcoef, precision_recall_fscore_support

HERE = os.path.dirname(os.path.abspath(__file__))
RV2 = os.path.dirname(HERE)                      # repository root
sys.path.insert(0, RV2)

from rv2.common import load_config, load_json   # noqa: E402
from rv2.manifest import read_manifest, verify_checksums  # noqa: E402
from rv2.textnorm import preprocess            # noqa: E402

CFG = load_config(os.path.join(RV2, "configs", "default.yaml"))
FROZEN = os.path.join(CFG["project_root"], CFG["frozen_dir"])
RUNS = os.path.join(CFG["project_root"], CFG["out_root"])
OUT = os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)

L3 = CFG["data"]["hs_labels_3class"]            # [HATE, OFFENSIVE, NEUTRAL]
LB = CFG["data"]["hs_labels_binary"]            # [HARMFUL, NEUTRAL]
TO_BIN = {"HATE": "HARMFUL", "OFFENSIVE": "HARMFUL", "NEUTRAL": "NEUTRAL"}
SEEDS = CFG["seeds"]
ARABIC = ["arabertv2", "arbert", "camelbert_da", "marbert", "marbertv2", "qarib", "sudabert_v2"]
MULTI = ["mbert", "xlm_roberta"]


def hs_manifest() -> pd.DataFrame:
    verify_checksums(FROZEN, ["hs_manifest.tsv"])
    df = read_manifest(os.path.join(FROZEN, "hs_manifest.tsv"))
    assert df.uid.is_unique and len(df) == 39140
    return df


def dump(obj, name):
    p = os.path.join(OUT, name)
    with open(p + ".tmp", "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False, default=_default)
    os.replace(p + ".tmp", p)
    return p


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


# ------------------------------------------------------------------ metrics
def full_metrics(y, pred, names, prob_pos=None, pos=0) -> dict:
    """Macro and per-class P/R/F1, accuracy, MCC; average precision (AP, sklearn step-wise) of class `pos`."""
    y, pred = np.asarray(y), np.asarray(pred)
    labels = list(range(len(names)))
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
    mp, mr, mf, _ = precision_recall_fscore_support(y, pred, labels=labels, average="macro", zero_division=0)
    out = {"n": int(len(y)), "accuracy": float((y == pred).mean()), "macro_precision": float(mp),
           "macro_recall": float(mr), "macro_f1": float(mf), "mcc": float(matthews_corrcoef(y, pred)),
           "per_class": {n: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]),
                             "support": int(s[i])} for i, n in enumerate(names)}}
    if prob_pos is not None and (y == pos).any():
        out[f"ap_{names[pos]}"] = float(average_precision_score((y == pos).astype(int), prob_pos))
    return out


def fast_f1_counts(y, pred, C, w=None):
    """Macro-F1 from (optionally weighted) counts; w = bootstrap multiplicities."""
    if w is None:
        w = np.ones(len(y))
    tp = np.bincount(y[y == pred], weights=w[y == pred], minlength=C)
    py = np.bincount(pred, weights=w, minlength=C)
    ty = np.bincount(y, weights=w, minlength=C)
    denom = py + ty
    f = np.where(denom > 0, 2 * tp / np.where(denom > 0, denom, 1), 0.0)
    return f.mean()


def macro_f1(y, pred, C):
    return float(fast_f1_counts(np.asarray(y), np.asarray(pred), C))


def boot_weights(n, B, seed=0):
    """B x n multiplicity matrix of a nonparametric bootstrap over items (fixed rng for reproducibility)."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(B, n))
    W = np.zeros((B, n), dtype=np.float32)
    for b in range(B):
        W[b] = np.bincount(idx[b], minlength=n)
    return W


def seedavg_f1_boot(y, preds, C, W):
    """Seed-averaged macro-F1 for each bootstrap row; preds = list of prediction vectors (one per seed)."""
    out = np.zeros(len(W))
    for b in range(len(W)):
        out[b] = np.mean([fast_f1_counts(y, p, C, W[b]) for p in preds])
    return out


def ci(v, level=0.95):
    a = (1 - level) / 2
    return [float(np.quantile(v, a)), float(np.quantile(v, 1 - a))]


def mean_sd(v):
    v = np.asarray(v, float)
    return {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0, "n": int(len(v))}


# ------------------------------------------------------------------ stored runs
def run_dirs(pattern):
    return sorted(d for d in glob.glob(os.path.join(RUNS, pattern)) if os.path.exists(os.path.join(d, "DONE")))


def load_preds(d, split="test"):
    z = np.load(os.path.join(d, f"preds_{split}.npz"), allow_pickle=True)
    return {"uids": np.asarray(z["uids"]).astype(str), "y": np.asarray(z["y"]), "probs": np.asarray(z["probs"]),
            "logits": np.asarray(z["logits"]) if "logits" in z.files else None}


def hs_systems(task):
    """Reported hate-speech systems -> glob of their TEST prediction dirs (mirrors rv2.evaluate.systems_for)."""
    from rv2.evaluate import systems_for
    S = systems_for(CFG, RUNS, task)
    return {k: v for k, v in S.items() if run_dirs(v)}


def seed_of(run_name):
    for part in os.path.basename(run_name).split("__"):
        if part.startswith("s") and part[1:].isdigit():
            return int(part[1:])
    return None


def checked_system_runs(pattern, task, manifest_df):
    """Integrity checks for one system: exactly one run per configured seed, unique complete test uids equal to the
    test partition, y equal to the manifest label, probability matrix of the right width."""
    names = L3 if task == "3class" else LB
    col = "label3" if task == "3class" else "label_bin"
    test = manifest_df[manifest_df.split == "test"]
    want = set(test.uid)
    lab = dict(zip(test.uid, test[col]))
    dirs = run_dirs(pattern)
    seeds = [seed_of(d) for d in dirs]
    assert sorted(seeds) == sorted(SEEDS), f"{pattern}: seeds {seeds}"
    out = {}
    for d, s in zip(dirs, seeds):
        z = load_preds(d)
        u = list(z["uids"])
        assert len(u) == len(set(u)) == len(want) and set(u) == want, f"{d}: test uids incomplete"
        assert all(names[int(yy)] == lab[uu] for yy, uu in zip(z["y"], u)), f"{d}: y differs from manifest"
        assert z["probs"].shape == (len(u), len(names)), f"{d}: probs shape"
        assert np.allclose(z["probs"].sum(1), 1, atol=1e-4), f"{d}: probs do not sum to 1"
        out[s] = (d, z)
    return out
