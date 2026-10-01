"""Metrics for the external human-labelled evaluation (CPU).

Targets (label mapping fixed before any prediction was inspected):
  L-HSAB  binary: hate, abusive -> HARMFUL; normal -> NEUTRAL      three-class: hate->HATE, abusive->OFFENSIVE, normal->NEUTRAL
  OSACT4  binary: OFF -> HARMFUL; NOT_OFF -> NEUTRAL               three-class: HS->HATE, OFF & not HS->OFFENSIVE, NOT_OFF->NEUTRAL
Systems: the nine encoders (five seeds each, zero-shot), the validation-selected ensemble (MARBERTv2, AraBERTv2, QARiB,
uniform probability average per seed), the character n-gram SVM refitted on our training partition with its
validation-selected setting, the majority class, and two in-domain references trained on each external dataset by
stratified 5-fold CV (MARBERTv2 from e1 'indomain'; character n-gram SVM, same folds).
Output: out/e2_external_metrics.json
"""
from __future__ import annotations

import os
import sys

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import LinearSVC

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from xcommon import (CFG, SEEDS, boot_weights, ci, dump, full_metrics, macro_f1, mean_sd,  # noqa: E402
                     seedavg_f1_boot, hs_manifest)
from e1_external_transfer import MODE, OUTX, load_external, preprocess  # noqa: E402

MODELS = list(CFG["models"])
ENS = ["marbertv2", "arabertv2", "qarib"]
NAMES = {"binary": ["HARMFUL", "NEUTRAL"], "3class": ["HATE", "OFFENSIVE", "NEUTRAL"]}
B = 2000
SVM_FEAT = dict(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True, max_features=500000)
SVM_HP = dict(C=0.2, class_weight="balanced")       # validation-selected setting for both tasks (a3)


def targets():
    e = load_external()
    lh, os4 = e["lhsab"], e["osact4"]
    y_lh3 = lh.label.map({"hate": 0, "abusive": 1, "normal": 2}).values
    y_os3 = np.where(os4.hs == 1, 0, np.where(os4.off == 1, 1, 2))
    return {
        "lhsab": {"texts": list(lh.text), "binary": (y_lh3 == 2).astype(int), "3class": y_lh3},
        "osact4": {"texts": list(os4.text), "binary": (y_os3 == 2).astype(int), "3class": y_os3},
    }


def own_train():
    df = hs_manifest()
    tr = df[df.split == "train"]
    X = [preprocess(t, MODE) for t in tr.text]
    return {"binary": (X, tr.label_bin.map({n: i for i, n in enumerate(NAMES["binary"])}).values),
            "3class": (X, tr.label3.map({n: i for i, n in enumerate(NAMES["3class"])}).values)}


def summarise(y, preds, C, names, W, probs=None):
    per = [full_metrics(y, p, names) for p in preds]
    out = {"macro_f1": mean_sd([m["macro_f1"] * 100 for m in per]),
           "mcc": mean_sd([m["mcc"] for m in per]),
           "per_class_f1": {n: mean_sd([m["per_class"][n]["f1"] * 100 for m in per]) for n in names},
           "macro_f1_ci": [100 * v for v in ci(seedavg_f1_boot(y, preds, C, W))]}
    return out


def svm_fit_predict(tr_x, tr_y, te_x):
    v = TfidfVectorizer(**SVM_FEAT).fit(tr_x)
    clf = LinearSVC(random_state=0, max_iter=20000, **SVM_HP).fit(v.transform(tr_x), tr_y)
    return clf.predict(v.transform(te_x))


def main():
    T = targets()
    res = {}
    own = own_train()
    for ds, t in T.items():
        X = [preprocess(x, MODE) for x in t["texts"]]
        res[ds] = {}
        for task in ("binary", "3class"):
            y = np.asarray(t[task]); C = len(NAMES[task]); names = NAMES[task]
            W = boot_weights(len(y), B, seed=0)
            r = {"n": int(len(y)), "support": {n: int((y == i).sum()) for i, n in enumerate(names)}, "systems": {}}
            logits = {m: [np.load(os.path.join(OUTX, f"pred__{m}__{task}__s{s}.npz"))[f"logits_{ds}"] for s in SEEDS]
                      for m in MODELS}
            for m in MODELS:
                r["systems"][m] = summarise(y, [lo.argmax(1) for lo in logits[m]], C, names, W)
            def sm(a):
                a = a - a.max(1, keepdims=True); e = np.exp(a); return e / e.sum(1, keepdims=True)
            ens = [np.mean([sm(logits[m][k]) for m in ENS], 0).argmax(1) for k in range(len(SEEDS))]
            r["systems"]["ensemble"] = summarise(y, ens, C, names, W)
            trx, tr_y = own[task]
            r["systems"]["char_svm"] = summarise(y, [svm_fit_predict(trx, tr_y, X)], C, names, W)
            maj = int(np.argmax(np.bincount(tr_y, minlength=C)))
            r["systems"]["majority"] = summarise(y, [np.full(len(y), maj)], C, names, W)
            # in-domain references (5-fold CV on the external data)
            key = {("lhsab", "binary"): "lhsab_binary", ("lhsab", "3class"): "lhsab_3class",
                   ("osact4", "binary"): "osact4_off", ("osact4", "3class"): "osact4_3class"}.get((ds, task))
            if key:
                fn = os.path.join(OUTX, f"indomain__marbertv2__{key}.npz")
                if os.path.exists(fn):
                    z = np.load(fn)
                    flip = key == "osact4_off"                                   # stored as OFF=1
                    yy = 1 - z["y"] if flip else z["y"]
                    pred = z["logits"].argmax(1)
                    pred = 1 - pred if flip else pred
                    assert (yy == y).all(), key
                    r["systems"]["indomain_marbertv2"] = summarise(y, [pred], C, names, W)
                    folds = z["fold"]
                    sp = np.zeros(len(y), int)
                    for k in range(5):
                        te = folds == k
                        sp[te] = svm_fit_predict([X[i] for i in np.where(~te)[0]], y[~te], [X[i] for i in np.where(te)[0]])
                    r["systems"]["indomain_char_svm"] = summarise(y, [sp], C, names, W)
            res[ds][task] = r
            best = max(MODELS, key=lambda m: r["systems"][m]["macro_f1"]["mean"])
            print(ds, task, "best encoder", best, round(r["systems"][best]["macro_f1"]["mean"], 2),
                  "ens", round(r["systems"]["ensemble"]["macro_f1"]["mean"], 2),
                  "svm", round(r["systems"]["char_svm"]["macro_f1"]["mean"], 2),
                  "indomain", round(r["systems"].get("indomain_marbertv2", {}).get("macro_f1", {}).get("mean", float("nan")), 2),
                  flush=True)
    dump(res, "e2_external_metrics.json")


if __name__ == "__main__":
    main()
