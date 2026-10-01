"""A3. Classical baselines on every task of the paper.

Features: word 1-2-gram TF-IDF, character (char_wb) 2-5-gram TF-IDF, and their concatenation; fitted on the
training partition only.  Classifiers: logistic regression, linear SVM, complement naive Bayes; plus a
majority-class baseline.  Each (feature, classifier) family picks its hyper-parameters on the VALIDATION partition
(macro-F1); the test partition is scored once per family.  Same preprocessing as the transformer runs
(hate speech: Algorithm 3; sentiment: 'minimal').  All learners are deterministic (liblinear / lbfgs, fixed
random_state), so one run per family; for SudSenti2/3 the frozen 10 folds give the spread.
Outputs per-family test metrics and the test predictions of the val-selected configuration (for paired CIs).
"""
from __future__ import annotations

import itertools
import os
import sys
import time

import numpy as np
import scipy.sparse as sp
from joblib import Parallel, delayed
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC

from xcommon import CFG, OUT, dump, full_metrics, macro_f1, mean_sd, preprocess
from rv2.manifest import load_task

FEATS = {
    "word12": dict(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=300000),
    "char25": dict(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True, max_features=500000),
}
CLFS = {
    "logreg": [dict(C=c, class_weight=w) for c in (0.25, 1.0, 4.0, 16.0) for w in (None, "balanced")],
    "linsvm": [dict(C=c, class_weight=w) for c in (0.05, 0.2, 0.5, 1.0) for w in (None, "balanced")],
    "cnb": [dict(alpha=a) for a in (0.1, 0.3, 1.0)],
}


def make_clf(name, hp):
    if name == "logreg":
        return LogisticRegression(max_iter=3000, solver="lbfgs", random_state=0, **hp)
    if name == "linsvm":
        return LinearSVC(random_state=0, max_iter=20000, **hp)
    return ComplementNB(**hp)


def featurise(tr, va, te, kind):
    if kind in FEATS:
        v = TfidfVectorizer(**FEATS[kind]).fit(tr)
        return v.transform(tr), v.transform(va), v.transform(te)
    a = featurise(tr, va, te, "word12")
    b = featurise(tr, va, te, "char25")
    return tuple(sp.hstack([x, y]).tocsr() for x, y in zip(a, b))


def scores_of(clf, X):
    if hasattr(clf, "predict_proba"):
        return clf.predict_proba(X)
    return clf.decision_function(X)


def fit_family(Xtr, ytr, Xva, yva, Xte, cname, C):
    best = None
    for hp in CLFS[cname]:
        clf = make_clf(cname, hp).fit(Xtr, ytr)
        f = macro_f1(yva, clf.predict(Xva), C)
        if best is None or f > best[0] + 1e-12:
            best = (f, hp, clf)
    f, hp, clf = best
    s = scores_of(clf, Xte)
    if s.ndim == 1:                                   # binary LinearSVC decision -> 2 columns
        s = np.stack([-s, s], 1)
    return {"val_macro_f1": f, "hp": hp, "pred": clf.predict(Xte), "score": s}


def run_split(data, prep):
    names = data["label_names"]
    C = len(names)
    tx = {s: [preprocess(t, prep) for t in data[s]["text"]] for s in ("train", "val", "test")}
    y = {s: np.asarray(data[s]["y"]) for s in ("train", "val", "test")}
    res = {}
    maj = np.bincount(y["train"], minlength=C).argmax()
    res["majority"] = {"val_macro_f1": macro_f1(y["val"], np.full(len(y["val"]), maj), C), "hp": {"class": names[maj]},
                       "test": full_metrics(y["test"], np.full(len(y["test"]), maj), names),
                       "pred": np.full(len(y["test"]), maj).tolist()}
    feats = {k: featurise(tx["train"], tx["val"], tx["test"], k) for k in ("word12", "char25", "word+char")}
    jobs = [(fk, cn) for fk in feats for cn in CLFS]
    outs = Parallel(n_jobs=min(len(jobs), 9))(
        delayed(fit_family)(feats[fk][0], y["train"], feats[fk][1], y["val"], feats[fk][2], cn, C) for fk, cn in jobs)
    for (fk, cn), o in zip(jobs, outs):
        pos = 0                                       # HATE / HARMFUL / neg is index 0 in every label list
        prob = o["score"][:, pos] if cn != "linsvm" else None
        res[f"{fk}+{cn}"] = {"val_macro_f1": o["val_macro_f1"], "hp": o["hp"],
                             "test": full_metrics(y["test"], o["pred"], names, prob_pos=prob, pos=pos),
                             "pred": o["pred"].tolist()}
    return res, y["test"].tolist(), data["test"]["uid"]


def main():
    tasks = sys.argv[1:] or ["binary", "3class", "telecom", "sudsenti2", "sudsenti3"]
    prep = CFG["preprocessing"]
    for task in tasks:
        t0 = time.time()
        if task in ("binary", "3class", "telecom"):
            data = load_task(CFG, task)
            res, ytest, uids = run_split(data, prep["hs"] if task in ("binary", "3class") else prep["telecom"])
            out = {"task": task, "label_names": data["label_names"], "test_uids": uids, "y_test": ytest,
                   "families": res}
        else:
            folds = {}
            for f in range(CFG["data"][f"{task}_folds"]):
                data = load_task(CFG, task, fold=f)
                res, ytest, uids = run_split(data, prep[task])
                folds[str(f)] = {"families": res, "y_test": ytest, "test_uids": uids}
            fams = folds["0"]["families"].keys()
            summary = {fam: {"test_macro_f1": mean_sd([folds[k]["families"][fam]["test"]["macro_f1"] for k in folds]),
                             "test_accuracy": mean_sd([folds[k]["families"][fam]["test"]["accuracy"] for k in folds])}
                       for fam in fams}
            out = {"task": task, "label_names": data["label_names"], "folds": folds, "summary": summary}
        dump(out, f"a3_classical_{task}.json")
        if "families" in out:
            best = max((k for k in out["families"] if k != "majority"), key=lambda k: out["families"][k]["val_macro_f1"])
            line = {k: round(v["test"]["macro_f1"] * 100, 2) for k, v in out["families"].items()}
            print(task, f"{time.time() - t0:.0f}s", "val-best family:", best, line)
        else:
            print(task, f"{time.time() - t0:.0f}s", {k: round(v["test_macro_f1"]["mean"] * 100, 2) for k, v in out["summary"].items()})


if __name__ == "__main__":
    main()
