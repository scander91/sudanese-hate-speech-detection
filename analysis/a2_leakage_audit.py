"""A2. Near-duplicate (leakage) audit between training and evaluation partitions.

Exact duplicates were already removed (canonical-key de-duplication; zero shared hashes for every model-input
representation except the lossy CNN one).  Here: character 3-5-gram TF-IDF (on Algorithm 3 text) cosine similarity
of every validation/test sentence to its nearest TRAINING sentence.  Report counts at cosine >= 0.80/0.90/0.95,
label agreement with the nearest neighbour, and re-score every stored hate-speech system on the test sentences that
have NO training neighbour above each threshold (seed-mean macro-F1 and the difference to the full test set).
Thresholds are fixed in advance; nothing is tuned on test.
"""
from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from xcommon import L3, LB, checked_system_runs, dump, hs_manifest, hs_systems, macro_f1, mean_sd, preprocess

THR = [0.80, 0.90, 0.95]


def nearest_train(Xq, Xt, chunk=2000):
    best = np.zeros(Xq.shape[0])
    arg = np.zeros(Xq.shape[0], dtype=int)
    XtT = Xt.T.tocsc()
    for s in range(0, Xq.shape[0], chunk):
        S = (Xq[s:s + chunk] @ XtT).toarray()
        arg[s:s + chunk] = S.argmax(1)
        best[s:s + chunk] = S.max(1)
    return best, arg


def main():
    df = hs_manifest()
    txt = df.text.map(lambda t: preprocess(t, "alg3")).values
    split = df.split.values
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1, sublinear_tf=True)
    vec.fit(txt[split == "train"])
    X = vec.transform(txt)                       # rows are L2-normalised -> dot product = cosine
    tr = np.where(split == "train")[0]
    out = {"representation": "char_wb 3-5 TF-IDF on alg3 text, fitted on train", "thresholds": THR}
    near = {}
    for part in ("val", "test"):
        q = np.where(split == part)[0]
        best, arg = nearest_train(X[q], X[tr])
        nn = tr[arg]
        same3 = df.label3.values[q] == df.label3.values[nn]
        r = {"n": int(len(q)), "cosine_quantiles": {str(p): float(np.quantile(best, p)) for p in (0.5, 0.9, 0.99, 1.0)}}
        for t in THR:
            m = best >= t
            r[f">={t}"] = {"n": int(m.sum()), "share": float(m.mean()),
                           "nn_same_label3": float(same3[m].mean()) if m.any() else None}
        out[part] = r
        near[part] = dict(zip(df.uid.values[q], best))
    # examples for manual inspection (written to a separate private file, not the paper)
    q = np.where(split == "test")[0]
    best_t = np.array([near["test"][u] for u in df.uid.values[q]])

    # re-score stored systems on the test subset without close training neighbours
    rescore = {}
    for task, names in (("binary", LB), ("3class", L3)):
        C = len(names)
        for sysname, pat in hs_systems(task).items():
            runs = checked_system_runs(pat, task, df)
            full, kept = {str(t): [] for t in THR}, {str(t): [] for t in THR}
            allf = []
            for s_ in sorted(runs):
                d, z = runs[s_]
                pred = z["probs"].argmax(1)
                cos = np.array([near["test"][u] for u in z["uids"]])
                allf.append(macro_f1(z["y"], pred, C))
                for t in THR:
                    keep = cos < t
                    kept[str(t)].append(macro_f1(z["y"][keep], pred[keep], C))
            rescore[f"{task}|{sysname}"] = {"full_test": mean_sd(allf),
                                            **{f"without_cos>={t}": {**mean_sd(kept[str(t)]),
                                               "delta_vs_full": float(np.mean(kept[str(t)]) - np.mean(allf))}
                                               for t in THR}}
    out["rescored_systems"] = rescore
    out["test_kept_counts"] = {str(t): int((best_t < t).sum()) for t in THR}
    p = dump(out, "a2_leakage_audit.json")
    print("wrote", p)
    for part in ("val", "test"):
        print(part, {k: v for k, v in out[part].items() if k.startswith(">=")})
    for k in ("binary|base:marbertv2", "3class|base:marbertv2", "binary|ensemble(val-selected)", "3class|ensemble(val-selected)"):
        if k in rescore:
            print(k, round(rescore[k]["full_test"]["mean"] * 100, 2),
                  {t: round(rescore[k][f"without_cos>={t}"]["mean"] * 100, 2) for t in THR})


if __name__ == "__main__":
    main()
