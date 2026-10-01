"""A4. Extended evaluation of the STORED hate-speech systems (no retraining, no test-set selection).

Per system and task, over the five seeds (mean, sd):
  * per-class precision / recall / F1, macro-F1, accuracy, MCC, PR-AUC of the HATE (3-class) / HARMFUL (binary) class;
  * calibration: Brier score and 15-bin ECE before and after temperature scaling, the temperature fitted on the
    VALIDATION predictions of the same trained model (test runs re-evaluate the base checkpoints; their stored
    validation logits match exactly, see info.json val_check);
  * agreement-stratified macro-F1 on the test partition: Tier 1 (all three sources agree), Tier 2 (two agree),
    Tier 3 (GPT tie-break), and within Tier 2 by the dissenting source;
  * leave-one-source-out references: macro-F1 against the GPT-4o-mini, Llama-3.1-70B and weak-supervision labels
    alone, and against the label of the other two sources on rows where those two agree.
Paired bootstrap (B=10,000, rng 0, the same resampled test sentences for both systems, seed-matched, seed-averaged
macro-F1 difference) of every system against MARBERTv2, and of the mean Arabic-specific encoder against the mean
multilingual encoder.  Ensemble complementarity: pairwise disagreement and joint-error rates of the three
validation-selected members, and a 5-seed MARBERTv2 probability average as an averaging-only control.
"""
from __future__ import annotations

import os

import numpy as np
from scipy.optimize import minimize_scalar

from xcommon import (ARABIC, L3, LB, MULTI, RUNS, TO_BIN, boot_weights, checked_system_runs, ci, dump,
                     fast_f1_counts, full_metrics, hs_manifest, hs_systems, load_json, load_preds, macro_f1, mean_sd,
                     run_dirs, seed_of)

B = 10000


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def ece(probs, y, bins=15):
    conf = probs.max(1)
    pred = probs.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        m = (conf > a) & (conf <= b)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


def brier(probs, y):
    """Multiclass Brier score: sum over classes of squared error, averaged over items (binary value = 2 x the
    positive-class Brier score)."""
    oh = np.eye(probs.shape[1])[y]
    return float(((probs - oh) ** 2).sum(1).mean())


def fit_temperature(logits, y):
    def nll(t):
        p = softmax(logits / t)
        return -np.log(p[np.arange(len(y)), y] + 1e-12).mean()
    return float(minimize_scalar(nll, bounds=(0.05, 20.0), method="bounded").x)


def val_logits_for(test_dir):
    """Validation logits of the same trained model: base__ run named in info.json, or the pseudo-run itself."""
    if os.path.exists(os.path.join(test_dir, "preds_val.npz")):
        z = load_preds(test_dir, "val")
    else:
        info = load_json(os.path.join(test_dir, "info.json"))
        tr = info.get("train_run")
        if not tr or not os.path.exists(os.path.join(RUNS, tr, "preds_val.npz")):
            return None
        z = load_preds(os.path.join(RUNS, tr), "val")
    return calib_scores(z), z["y"]


def calib_scores(z):
    """Logits if they reproduce the stored probabilities; otherwise log-probabilities (e.g. probability-averaged
    ensembles), so temperature scaling always acts on the scores that produced the reported probabilities."""
    if z["logits"] is not None and np.allclose(softmax(z["logits"]), z["probs"], atol=1e-4):
        return z["logits"]
    return np.log(np.clip(z["probs"], 1e-12, 1))


def main():
    df = hs_manifest().set_index("uid")
    out = {"B": B}
    for task, names in (("binary", LB), ("3class", L3)):
        C = len(names)
        n2i = {n: i for i, n in enumerate(names)}
        conv = (lambda s: n2i[TO_BIN[s]]) if task == "binary" else (lambda s: n2i[s])
        systems = hs_systems(task)
        T = {}
        ref_uids = None
        preds_by_sys = {}
        for sysname, pat in systems.items():
            per_seed = []
            preds = {}
            checked = checked_system_runs(pat, task, df.reset_index())
            for s_ in sorted(checked):
                d, z = checked[s_]
                if ref_uids is None:
                    ref_uids = z["uids"]
                    meta = df.loc[ref_uids]
                    tier = meta.method_v2.values
                    g = np.array([conv(s) for s in meta.gpt_label.values])
                    l = np.array([conv(s) for s in meta.llama_label.values])
                    w = np.array([conv(s) for s in meta.ws_v2.values])
                    gs, ls, ws = meta.gpt_label.values, meta.llama_label.values, meta.ws_v2.values
                    dissent = np.where(tier != "majority_vote", "",
                                       np.where(gs == ls, "ws", np.where(ws == ls, "gpt", "llama")))
                assert (z["uids"] == ref_uids).all()
                probs = z["probs"]
                pred = probs.argmax(1)
                y = z["y"]
                m = full_metrics(y, pred, names, prob_pos=probs[:, 0], pos=0)
                m["brier"], m["ece"] = brier(probs, y), ece(probs, y)
                v = val_logits_for(d)
                if v is not None:
                    tl = calib_scores(z)
                    t = fit_temperature(*v)
                    pt = softmax(tl / t)
                    m["temperature"], m["brier_ts"], m["ece_ts"] = t, brier(pt, y), ece(pt, y)
                strata = {}
                for tn in ("full_agreement", "majority_vote", "gpt_tiebreaker"):
                    k = tier == tn
                    strata[tn] = {"n": int(k.sum()), "macro_f1": macro_f1(y[k], pred[k], C)}
                for src in ("ws", "gpt", "llama"):
                    k = dissent == src
                    strata[f"majority_vote_dissent_{src}"] = {"n": int(k.sum()), "macro_f1": macro_f1(y[k], pred[k], C)}
                m["strata"] = strata
                loso = {"vs_gpt": macro_f1(g, pred, C), "vs_llama": macro_f1(l, pred, C), "vs_ws": macro_f1(w, pred, C)}
                for a, (r1, r2) in {"without_gpt": (w, l), "without_llama": (w, g), "without_ws": (g, l)}.items():
                    k = r1 == r2
                    loso[f"vs_agreement_{a}"] = {"n": int(k.sum()), "macro_f1": macro_f1(r1[k], pred[k], C)}
                m["leave_one_source_out"] = loso
                per_seed.append(m)
                preds[seed_of(d)] = pred
            preds_by_sys[sysname] = preds
            agg = {k: mean_sd([s[k] for s in per_seed]) for k in
                   ("macro_f1", "accuracy", "mcc", f"ap_{names[0]}", "brier", "ece")}
            for k in ("temperature", "brier_ts", "ece_ts"):
                if all(k in s for s in per_seed):
                    agg[k] = mean_sd([s[k] for s in per_seed])
            agg["per_class"] = {n: {q: mean_sd([s["per_class"][n][q] for s in per_seed]) for q in ("precision", "recall", "f1")}
                                for n in names}
            agg["strata"] = {k: {"n_items": per_seed[0]["strata"][k]["n"], "macro_f1": mean_sd([s["strata"][k]["macro_f1"] for s in per_seed])}
                             for k in per_seed[0]["strata"]}
            lo = per_seed[0]["leave_one_source_out"]
            agg["leave_one_source_out"] = {k: (mean_sd([s["leave_one_source_out"][k] for s in per_seed]) if not isinstance(lo[k], dict)
                                               else {"n_items": lo[k]["n"], "macro_f1": mean_sd([s["leave_one_source_out"][k]["macro_f1"] for s in per_seed])})
                                           for k in lo}
            T[sysname] = agg
        # ---------------- paired bootstrap vs MARBERTv2 and Arabic vs multilingual
        y = load_preds(run_dirs(systems["base:marbertv2"])[0])["y"]
        for sysname, pat in systems.items():
            for d in run_dirs(pat):
                assert (load_preds(d)["y"] == y).all(), d
        W = boot_weights(len(y), B, seed=0)
        ref = preds_by_sys["base:marbertv2"]

        def boot_sys(preds):
            return np.array([np.mean([fast_f1_counts(y, preds[s], C, W[b]) for s in sorted(preds)]) for b in range(B)])
        ref_b = boot_sys(ref)
        ref_pt = np.mean([macro_f1(y, ref[s], C) for s in sorted(ref)])
        paired = {}
        for sysname, preds in preds_by_sys.items():
            if sysname == "base:marbertv2" or sorted(preds) != sorted(ref):
                continue
            b = boot_sys(preds)
            pt = np.mean([macro_f1(y, preds[s], C) for s in sorted(preds)])
            paired[sysname] = {"delta_vs_marbertv2": float(pt - ref_pt), "ci95": ci(b - ref_b)}
        arab = {m: boot_sys(preds_by_sys[f"base:{m}"]) for m in ARABIC + MULTI}
        ga = np.mean([arab[m] for m in ARABIC], 0)
        gm = np.mean([arab[m] for m in MULTI], 0)
        pa = np.mean([np.mean([macro_f1(y, preds_by_sys[f"base:{m}"][s], C) for s in SEEDS_]) for m in ARABIC])
        pm = np.mean([np.mean([macro_f1(y, preds_by_sys[f"base:{m}"][s], C) for s in SEEDS_]) for m in MULTI])
        valsc = load_json(os.path.join(RUNS, "_selection", f"best_single_{task}.json"))["scores"]
        best_a = max(ARABIC, key=lambda m: valsc[m])
        best_m = max(MULTI, key=lambda m: valsc[m])
        groups = {"mean_arabic_minus_mean_multilingual": {"delta": float(pa - pm), "ci95": ci(ga - gm)},
                  "best_by_validation": {"arabic": best_a, "multilingual": best_m},
                  f"{best_a}_minus_{best_m}": {"delta": float(T[f'base:{best_a}']['macro_f1']['mean'] - T[f'base:{best_m}']['macro_f1']['mean']),
                                               "ci95": ci(arab[best_a] - arab[best_m])}}
        # ---------------- ensemble complementarity
        sel = load_json(os.path.join(RUNS, "_selection", f"ensemble_{task}.json"))["chosen"]
        mem = sel["members"]
        comp = {"members": mem, "rule": sel["rule"], "pairs": {}}
        for i in range(len(mem)):
            for j in range(i + 1, len(mem)):
                a, b2 = preds_by_sys[f"base:{mem[i]}"], preds_by_sys[f"base:{mem[j]}"]
                dis = [float((a[s] != b2[s]).mean()) for s in SEEDS_]
                both = [float(((a[s] != y) & (b2[s] != y)).mean()) for s in SEEDS_]
                comp["pairs"][f"{mem[i]}|{mem[j]}"] = {"disagreement": mean_sd(dis), "joint_error": mean_sd(both)}
        oracle = [float(np.mean(np.any([preds_by_sys[f"base:{m}"][s] == y for m in mem], 0))) for s in SEEDS_]
        comp["oracle_any_member_correct_acc"] = mean_sd(oracle)
        P = [load_preds(d)["probs"] for d in run_dirs(systems["base:marbertv2"])]
        comp["marbertv2_5seed_prob_average_macro_f1"] = macro_f1(y, np.mean(P, 0).argmax(1), C)
        PE = [np.mean([load_preds(d)["probs"] for d in run_dirs(systems[f"base:{m}"])], 0) for m in mem]
        comp["members_5seed_prob_average_macro_f1"] = macro_f1(y, np.mean(PE, 0).argmax(1), C)
        out[task] = {"systems": T, "paired_vs_marbertv2": paired, "groups": groups, "ensemble": comp}
        print(task, "done", len(T), "systems")
        for k in ("base:marbertv2", "ensemble(val-selected)"):
            s = T[k]
            print(" ", k, "F1 %.2f MCC %.4f PRAUC %.4f ECE %.4f->%s" % (s["macro_f1"]["mean"] * 100, s["mcc"]["mean"],
                  s[f"ap_{names[0]}"]["mean"], s["ece"]["mean"], round(s["ece_ts"]["mean"], 4) if "ece_ts" in s else "-"),
                  {k2: (v["n_items"], round(v["macro_f1"]["mean"] * 100, 2)) for k2, v in s["strata"].items()})
        print("  groups", groups["mean_arabic_minus_mean_multilingual"], comp["marbertv2_5seed_prob_average_macro_f1"],
              comp["members_5seed_prob_average_macro_f1"])
    dump(out, "a4_extended_metrics.json")


SEEDS_ = [42, 43, 44, 45, 46]

if __name__ == "__main__":
    main()
