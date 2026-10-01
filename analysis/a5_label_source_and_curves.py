"""A5. Label-source ablation and learning curves with the classical model (CPU).

Model: character 2-5-gram TF-IDF + linear SVM (the family that won on VALIDATION for both hate-speech tasks in A3),
C and class weight chosen on validation for every arm and every subset.  The TF-IDF vocabulary is fitted on the
training text of the arm (label-free), so arms that use fewer sentences also see fewer n-grams.

Label-source arms (training partition; the validation labels used for model selection come from the same source):
  hybrid       : frozen hybrid labels, all training sentences (control)
  ws           : weak-supervision vote, all sentences (rows without any LF vote keep the rule's NEUTRAL default)
  ws_voted     : weak-supervision vote, only sentences with >= 1 LF vote
  gpt, llama   : one LLM's labels, all sentences
  llm_consensus: sentences where GPT-4o-mini and Llama agree, their shared label
  hybrid_matched_<arm>: hybrid labels on a random subset of the same size as <arm> (size control, rng 0)
Binary agreement references are defined AFTER collapsing to HARMFUL/NEUTRAL (two sources that say HATE and
OFFENSIVE agree in the binary task); the llm_consensus TRAINING subset uses 3-class agreement in both tasks.
Test references (fixed in advance; the full hybrid test set is primary):
  hybrid_full (3,914), tier1 (all sources agree), not_tier1, and leave-one-source-out references:
  agree_gpt_llama (WS left out), agree_ws_llama (GPT left out), agree_ws_gpt (Llama left out), each on the test rows
  where the two remaining sources agree.
Learning curves: nested, stratified (by the 3-class label) subsets of 5, 10, 25, 50 and 100% of the training
partition, five subset seeds (42-46), both tasks.
"""
from __future__ import annotations

import numpy as np
from joblib import Parallel, delayed
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC

from xcommon import L3, LB, TO_BIN, dump, hs_manifest, macro_f1, mean_sd, preprocess

FEAT = dict(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True, max_features=500000)
GRID = [dict(C=c, class_weight=w) for c in (0.05, 0.2, 0.5, 1.0) for w in (None, "balanced")]
FRACS = [0.05, 0.10, 0.25, 0.50, 1.0]
SUBSEEDS = [42, 43, 44, 45, 46]


def train_eval(tr_txt, tr_y, va_txt, va_y, te_txt, C):
    vec = TfidfVectorizer(**FEAT).fit(tr_txt)
    Xtr, Xva, Xte = vec.transform(tr_txt), vec.transform(va_txt), vec.transform(te_txt)
    best = None
    for hp in GRID:
        clf = LinearSVC(random_state=0, max_iter=20000, **hp).fit(Xtr, tr_y)
        f = macro_f1(va_y, clf.predict(Xva), C)
        if best is None or f > best[0] + 1e-12:
            best = (f, hp, clf)
    return {"val_macro_f1": best[0], "hp": best[1], "pred": best[2].predict(Xte)}


def main():
    df = hs_manifest()
    df["x"] = df.text.map(lambda t: preprocess(t, "alg3"))
    tr, va, te = (df[df.split == s].reset_index(drop=True) for s in ("train", "val", "test"))
    out = {"model": "char_wb 2-5 TF-IDF + LinearSVC", "grid": GRID}
    for task, names in (("binary", LB), ("3class", L3)):
        C = len(names)
        n2i = {n: i for i, n in enumerate(names)}
        enc = (lambda v: np.array([n2i[TO_BIN[s]] for s in v])) if task == "binary" else (lambda v: np.array([n2i[s] for s in v]))
        # ---------------- test references
        gT, lT, wT, hT = enc(te.gpt_label), enc(te.llama_label), enc(te.ws_v2), enc(te.label3)
        refs = {"hybrid_full": (np.ones(len(te), bool), hT),
                "tier1": (te.method_v2.values == "full_agreement", hT),
                "not_tier1": (te.method_v2.values != "full_agreement", hT),
                "agree_gpt_llama": (gT == lT, gT), "agree_ws_llama": (wT == lT, wT), "agree_ws_gpt": (wT == gT, wT)}
        # ---------------- arms
        cons_tr = (tr.gpt_label == tr.llama_label).values
        cons_va = (va.gpt_label == va.llama_label).values
        voted_tr, voted_va = (tr.ws_novote.astype(int) == 0).values, (va.ws_novote.astype(int) == 0).values
        allt, allv = np.ones(len(tr), bool), np.ones(len(va), bool)
        arms = {"hybrid": (allt, "label3", allv, "label3"), "ws": (allt, "ws_v2", allv, "ws_v2"),
                "ws_voted": (voted_tr, "ws_v2", voted_va, "ws_v2"), "gpt": (allt, "gpt_label", allv, "gpt_label"),
                "llama": (allt, "llama_label", allv, "llama_label"),
                "llm_consensus": (cons_tr, "gpt_label", cons_va, "gpt_label")}
        rng = np.random.default_rng(0)
        for a in ("ws_voted", "llm_consensus"):
            k = int(arms[a][0].sum())
            m = np.zeros(len(tr), bool)
            m[rng.choice(len(tr), size=k, replace=False)] = True
            arms[f"hybrid_matched_{a}"] = (m, "label3", allv, "label3")
        jobs = list(arms.items())
        res = Parallel(n_jobs=len(jobs))(delayed(train_eval)(
            tr.x.values[mt].tolist(), enc(tr[ct].values[mt]), va.x.values[mv].tolist(), enc(va[cv].values[mv]),
            te.x.tolist(), C) for _, (mt, ct, mv, cv) in jobs)
        ab = {}
        for (a, (mt, ct, mv, cv)), r in zip(jobs, res):
            ab[a] = {"n_train": int(mt.sum()), "train_label_dist": {names[i]: int(c) for i, c in enumerate(np.bincount(enc(tr[ct].values[mt]), minlength=C))},
                     "val_macro_f1_own_labels": r["val_macro_f1"], "hp": r["hp"],
                     "test": {rn: {"n": int(m.sum()), "macro_f1": macro_f1(yr[m], r["pred"][m], C)} for rn, (m, yr) in refs.items()}}
        # ---------------- learning curves
        strat = tr.label3.values
        lc_jobs = []
        for s in SUBSEEDS:
            order = np.arange(len(tr))
            subsets = {}
            prev = order
            for f in sorted(FRACS, reverse=True):          # nested: each smaller subset is drawn from the larger one
                if f == 1.0:
                    subsets[f] = order
                    continue
                n = int(round(f * len(tr)))
                keep, _ = train_test_split(prev, train_size=n, random_state=s, stratify=strat[prev])
                subsets[f] = np.sort(keep)
                prev = subsets[f]
            for f in FRACS:
                if f == 1.0 and s != SUBSEEDS[0]:
                    continue                               # deterministic learner: the full set is one run
                lc_jobs.append((s, f, subsets[f]))
        lres = Parallel(n_jobs=12)(delayed(train_eval)(
            tr.x.values[ix].tolist(), enc(tr.label3.values[ix]), va.x.tolist(), enc(va.label3), te.x.tolist(), C)
            for _, _, ix in lc_jobs)
        lc = {}
        for (s, f, ix), r in zip(lc_jobs, lres):
            lc.setdefault(str(f), []).append({"subset_seed": s, "n_train": int(len(ix)),
                                              "test_macro_f1": macro_f1(hT, r["pred"], C), "val_macro_f1": r["val_macro_f1"]})
        lcs = {f: {"n_train": v[0]["n_train"], "test_macro_f1": mean_sd([x["test_macro_f1"] for x in v])} for f, v in lc.items()}
        out[task] = {"refs_n": {k: int(m.sum()) for k, (m, _) in refs.items()}, "ablation": ab,
                     "learning_curve_runs": lc, "learning_curve": lcs}
        print(task)
        for a, v in ab.items():
            print("  %-28s n=%5d " % (a, v["n_train"]) + " ".join(f"{k}={x['macro_f1'] * 100:.2f}" for k, x in v["test"].items()))
        print("  curve", {f: round(v["test_macro_f1"]["mean"] * 100, 2) for f, v in lcs.items()})
    dump(out, "a5_label_source_and_curves.json")


if __name__ == "__main__":
    main()
