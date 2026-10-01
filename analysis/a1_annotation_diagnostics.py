"""A1. Annotation diagnostics (no training, no test-set model selection).

1. Source agreement over the 39,140 de-duplicated sentences: pairwise % agreement and Cohen's kappa (3-class and
   binary), Fleiss' kappa of the three sources, source-vs-source confusion matrices, tier distribution per split,
   and which source dissents in the two-of-three cases.
2. Labelling-function (LF) analysis on the TRAINING rows: polarity, coverage, overlap, conflict, and agreement with
   GPT-4o-mini, with Llama-3.1-70B and with the LLM-consensus label (rows where both LLMs agree).  The LLM labels are
   automatic, so these are agreement rates, not accuracies.
3. Aggregation rules for the LF votes: the frozen inverse-coverage weighted vote (reproduced and asserted equal to
   ws_v2), an unweighted majority vote with the same tie and no-vote policy, and a Dawid-Skene EM model fitted on the
   training rows.  For each rule: agreement with each LLM and with the LLM consensus on all rows, and how many final
   hybrid labels would change if that rule replaced ws_v2 in the resolution step.
"""
from __future__ import annotations

import os
from collections import Counter
from itertools import combinations

import numpy as np
from sklearn.metrics import cohen_kappa_score, confusion_matrix

from xcommon import FROZEN, L3, TO_BIN, dump, hs_manifest, load_json

HATE, OFF, NEU, ABST = 0, 1, 2, -1
NAME = {HATE: "HATE", OFF: "OFFENSIVE", NEU: "NEUTRAL"}
IDX = {v: k for k, v in NAME.items()}


def resolve(ws, gpt, llama):
    c = Counter([ws, gpt, llama]).most_common()
    if c[0][1] == 3:
        return c[0][0], "full_agreement"
    if c[0][1] == 2:
        return c[0][0], "majority_vote"
    return gpt, "gpt_tiebreaker"


def fleiss_kappa(labels: np.ndarray, k: int) -> float:
    """labels: n x raters array of category indices."""
    n, r = labels.shape
    counts = np.stack([(labels == j).sum(1) for j in range(k)], 1)
    p_j = counts.sum(0) / (n * r)
    P_i = ((counts ** 2).sum(1) - r) / (r * (r - 1))
    Pbar, Pe = P_i.mean(), (p_j ** 2).sum()
    return float((Pbar - Pe) / (1 - Pe))


def lf_weights(L):
    n, m = L.shape
    w = np.array([1.0 / (np.sum(L[:, j] != ABST) / n + 0.005) for j in range(m)])
    return w / w.sum() * m


def weighted_vote(L, w):
    """Same tie policy as the frozen rule: first max in order HATE, OFFENSIVE, NEUTRAL; no votes -> NEUTRAL."""
    S = np.zeros((len(L), 3))
    for c in range(3):
        S[:, c] = ((L == c) * w[None, :]).sum(1)
    lab = S.argmax(1)                       # argmax returns the first maximum -> same order as the dict max
    nov = S.sum(1) == 0
    lab[nov] = NEU
    return lab, nov


def dawid_skene(L, n_iter=200, tol=1e-6, smooth=0.01):
    """Dawid-Skene EM with ABSTAIN modelled as a fourth observed outcome.

    All 40 LFs are unipolar (each votes for one class only), so a model that ignores abstentions has no
    information and collapses to the prior; modelling P(abstain | true class) per LF is what makes the votes
    informative (as in Snorkel-style label models).  conf[j, true, out] with out in {HATE, OFF, NEU, ABSTAIN}.
    Initialised from the unweighted vote; rows without any vote keep the same NEUTRAL default at prediction time."""
    n, m = L.shape
    K = 3
    O = np.where(L == ABST, K, L)                 # outcome index 0..3
    lab0, nov = weighted_vote(L, np.ones(m))
    T = np.full((n, K), 1.0 / K)
    T[~nov] = 0.9 * np.eye(K)[lab0[~nov]] + 0.1 / K
    for _ in range(n_iter):
        prior = T.mean(0) + 1e-12
        conf = np.full((m, K, K + 1), smooth)
        for j in range(m):
            for v in range(K + 1):
                conf[j, :, v] += T[O[:, j] == v].sum(0)
        conf /= conf.sum(2, keepdims=True)
        newT = _ds_posterior(O, conf, prior)
        delta = np.abs(newT - T).max()
        T = newT
        if delta < tol:
            break
    return T, conf, prior


def _ds_posterior(O, conf, prior):
    n, m = O.shape
    logT = np.tile(np.log(prior), (n, 1))
    for j in range(m):
        logT += np.log(conf[j][:, O[:, j]].T)
    T = np.exp(logT - logT.max(1, keepdims=True))
    return T / T.sum(1, keepdims=True)


def ds_alignment(L, conf, prior):
    """Latent DS classes are identified only up to permutation; map them to labels by maximum overlap with the
    unweighted vote on rows with at least one LF vote (Hungarian assignment, fitted on TRAIN rows)."""
    from scipy.optimize import linear_sum_assignment
    O = np.where(L == ABST, 3, L)
    z = _ds_posterior(O, conf, prior).argmax(1)
    mv, nov = weighted_vote(L, np.ones(L.shape[1]))
    C = np.zeros((3, 3))
    for a, b in zip(z[~nov], mv[~nov]):
        C[a, b] += 1
    r, c = linear_sum_assignment(-C)
    return dict(zip(r.tolist(), c.tolist())), C.tolist()


def dawid_skene_predict(L, conf, prior, mapping):
    O = np.where(L == ABST, 3, L)
    lab = np.vectorize(mapping.get)(_ds_posterior(O, conf, prior).argmax(1))
    nov = (L != ABST).sum(1) == 0
    lab[nov] = NEU                          # same no-vote default as the frozen rule
    return lab, nov


def agree_block(lab_names, df, rows=None):
    """Agreement of a label vector with GPT, Llama, LLM consensus, and the hybrid label."""
    m = np.ones(len(df), bool) if rows is None else rows
    lab = np.asarray(lab_names)[m]
    g, l = df.gpt_label.values[m], df.llama_label.values[m]
    cons = g == l
    out = {"n": int(m.sum()),
           "agree_gpt": float((lab == g).mean()), "agree_llama": float((lab == l).mean()),
           "agree_llm_consensus": float((lab[cons] == g[cons]).mean()), "n_llm_consensus": int(cons.sum()),
           "kappa_gpt": float(cohen_kappa_score(lab, g)), "kappa_llama": float(cohen_kappa_score(lab, l))}
    return out


def main():
    df = hs_manifest()
    rep = load_json(os.path.join(FROZEN, "phase0_report.json"))
    lf_names = rep["lf"]["names"]
    L40 = np.load(os.path.join(FROZEN, "hs_lf_matrix_40k.npy"))
    L = L40[df.orig_row.astype(int).values]
    assert L.shape == (39140, 40)
    split = df.split.values
    out = {"n_sentences": int(len(df)), "split_sizes": {s: int((split == s).sum()) for s in ("train", "val", "test")}}

    # ---------------------------------------------------------------- 1. source agreement
    src = {"ws": df.ws_v2.values, "gpt": df.gpt_label.values, "llama": df.llama_label.values}
    pair = {}
    for a, b in combinations(src, 2):
        A, Bv = src[a], src[b]
        Ab, Bb = np.vectorize(TO_BIN.get)(A), np.vectorize(TO_BIN.get)(Bv)
        pair[f"{a}_vs_{b}"] = {
            "agree_3class": float((A == Bv).mean()), "kappa_3class": float(cohen_kappa_score(A, Bv)),
            "agree_binary": float((Ab == Bb).mean()), "kappa_binary": float(cohen_kappa_score(Ab, Bb)),
            "confusion_3class_rows_" + a + "_cols_" + b: confusion_matrix(A, Bv, labels=L3).tolist()}
    out["pairwise"] = pair
    lab3 = np.stack([np.vectorize(IDX.get)(src[s]) for s in src], 1)
    labb = (lab3 == NEU).astype(int)
    out["fleiss_kappa_3class"] = fleiss_kappa(lab3, 3)
    out["fleiss_kappa_binary"] = fleiss_kappa(labb, 2)
    out["label_distribution_by_source"] = {s: dict(Counter(v)) for s, v in src.items()}
    out["label_distribution_hybrid"] = dict(Counter(df.label3.values))
    out["tiers_by_split"] = {s: dict(Counter(df.method_v2.values[split == s])) for s in ("train", "val", "test", "all")
                             if s != "all"} | {"all": dict(Counter(df.method_v2.values))}
    # dissenting source in the two-of-three cases
    mv = df.method_v2.values == "majority_vote"
    dis = []
    for w, g, l in zip(src["ws"][mv], src["gpt"][mv], src["llama"][mv]):
        dis.append("ws" if g == l else ("gpt" if w == l else "llama"))
    out["dissenting_source_in_majority_vote"] = dict(Counter(dis))
    out["dissenting_source_in_majority_vote_test"] = dict(Counter(np.array(dis)[split[mv] == "test"]))
    # resolution check
    rr = [resolve(a, b, c) for a, b, c in zip(src["ws"], src["gpt"], src["llama"])]
    assert all(x[0] == y for x, y in zip(rr, df.label3.values)) and all(x[1] == y for x, y in zip(rr, df.method_v2.values))
    nov_manifest = df.ws_novote.astype(int).values.astype(bool)
    _, nov_L = weighted_vote(L, np.ones(40))
    assert (nov_manifest == nov_L).all(), "ws_novote disagrees with the LF matrix"
    out["ws_novote"] = {"all": int(df.ws_novote.astype(int).sum()),
                        **{s: int(df.ws_novote.astype(int).values[split == s].sum()) for s in ("train", "val", "test")},
                        "hybrid_label_of_novote_rows": dict(Counter(df.label3.values[nov_manifest]))}

    # ---------------------------------------------------------------- 2. LF analysis (train rows)
    tr = split == "train"
    Lt = L[tr]
    g_t, l_t = df.gpt_label.values[tr], df.llama_label.values[tr]
    cons_t = g_t == l_t
    fired = Lt != ABST
    nfired = fired.sum(1)
    lfs = []
    for j, nm in enumerate(lf_names):
        f = fired[:, j]
        votes = Lt[f, j]
        pol = dict(Counter(NAME[int(v)] for v in votes))
        other = (Lt != ABST) & (np.arange(40) != j)[None, :]
        conflict = f & np.any(other & (Lt != Lt[:, [j]]), axis=1)
        vname = np.array([NAME.get(int(v), "") for v in Lt[:, j]])
        row = {"lf": nm, "polarity": pol, "coverage": float(f.mean()), "n_fired": int(f.sum()),
               "overlap": float((f & (nfired > 1)).sum() / max(f.sum(), 1)),
               "conflict": float(conflict.sum() / max(f.sum(), 1))}
        if f.any():
            row["agree_gpt"] = float((vname[f] == g_t[f]).mean())
            row["agree_llama"] = float((vname[f] == l_t[f]).mean())
            fc = f & cons_t
            row["n_fired_llm_consensus"] = int(fc.sum())
            row["agree_llm_consensus"] = float((vname[fc] == g_t[fc]).mean()) if fc.any() else None
        lfs.append(row)
    out["lf_train"] = {"n_train": int(tr.sum()), "lfs": lfs,
                       "any_lf_coverage": float((nfired > 0).mean()),
                       "mean_lfs_fired_when_any": float(nfired[nfired > 0].mean()),
                       "rows_with_conflict": float(np.mean([len(set(r[r != ABST])) > 1 for r in Lt])),
                       "lf_vote_label_totals": {NAME[c]: int((Lt == c).sum()) for c in range(3)}}

    # ---------------------------------------------------------------- 3. aggregation rules
    w_tr = lf_weights(Lt)
    wv, nov = weighted_vote(L, w_tr)
    ws_rep = np.array([NAME[int(v)] for v in wv])
    n_eq = int((ws_rep == df.ws_v2.values).sum())
    assert n_eq == len(df), f"weighted vote not reproduced: {n_eq}"
    mv_lab, _ = weighted_vote(L, np.ones(40))
    T, conf, prior = dawid_skene(Lt)
    ds_map, ds_overlap = ds_alignment(Lt, conf, prior)
    ds_lab, _ = dawid_skene_predict(L, conf, prior, ds_map)
    rules = {"inverse_coverage_weighted (frozen)": ws_rep,
             "unweighted_plurality": np.array([NAME[int(v)] for v in mv_lab]),
             "dawid_skene": np.array([NAME[int(v)] for v in ds_lab])}
    agg = {}
    voted = ~nov
    for rn, lab in rules.items():
        resolved = [resolve(a, b, c) for a, b, c in zip(lab, src["gpt"], src["llama"])]
        lab3_new = np.array([x[0] for x in resolved])
        agg[rn] = {"all_rows": agree_block(lab, df), "rows_with_lf_vote": agree_block(lab, df, voted),
                   "label_distribution": dict(Counter(lab)),
                   "hybrid_labels_changed_vs_frozen": int((lab3_new != df.label3.values).sum()),
                   "hybrid_labels_changed_test": int((lab3_new != df.label3.values)[split == "test"].sum()),
                   "tiers_if_used": dict(Counter(x[1] for x in resolved))}
    agg["dawid_skene_latent_prior_train"] = prior.tolist()
    agg["dawid_skene_latent_to_label"] = {str(k): NAME[v] for k, v in ds_map.items()}
    agg["dawid_skene_latent_vs_unweighted_vote_train"] = ds_overlap
    agg["n_rows_with_lf_vote"] = int(voted.sum())
    out["aggregation"] = agg
    p = dump(out, "a1_annotation_diagnostics.json")
    print("wrote", p)
    print("fleiss 3c %.4f bin %.4f" % (out["fleiss_kappa_3class"], out["fleiss_kappa_binary"]))
    for k, v in pair.items():
        print(k, "agree3 %.4f kappa3 %.4f" % (v["agree_3class"], v["kappa_3class"]))
    for rn in rules:
        print(rn, {k: round(v, 4) if isinstance(v, float) else v for k, v in agg[rn]["all_rows"].items()},
              "changed", agg[rn]["hybrid_labels_changed_vs_frozen"])


if __name__ == "__main__":
    main()
