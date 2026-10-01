"""Result figures for the resubmission, all from stored outputs (runs/_report/summary.json, extra_v3/out/*.json).

One style: TeX Gyre Termes (Times) 8 pt, black axes, colour-blind-safe Okabe-Ito colours with one fixed colour per
model family and per annotation source, widths 3.5 in (column) or 7.16 in (text).  Vector PDF output.
"""
from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402

from xcommon import L3, LB, OUT, RUNS, SEEDS, boot_weights, ci, fast_f1_counts, hs_manifest, load_preds, run_dirs  # noqa: E402

TEX = os.path.expanduser("~/.TinyTeX/texmf-dist/fonts/opentype/public/tex-gyre")
for f in ("texgyretermes-regular.otf", "texgyretermes-bold.otf", "texgyretermes-italic.otf"):
    font_manager.fontManager.addfont(os.path.join(TEX, f))
plt.rcParams.update({
    "font.family": "TeX Gyre Termes", "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8,
    "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.edgecolor": "black", "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02, "legend.frameon": False})
COL, TXT = 3.5, 7.16
FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figs")
os.makedirs(FIG, exist_ok=True)

FAM = {"Classical": "#CC79A7", "CNN": "#56B4E9", "Arabic encoder": "#0072B2",
       "Multilingual encoder": "#E69F00", "Hybrid": "#009E73"}
SRC = {"Hybrid": "#009E73", "WS": "#D55E00", "GPT-4o-mini": "#0072B2", "Llama-3.1-70B": "#E69F00",
       "LLM consensus": "#CC79A7"}
NICE = {"base:marbertv2": "MARBERTv2", "base:marbert": "MARBERT", "base:arabertv2": "AraBERTv2", "base:arbert": "ARBERT",
        "base:camelbert_da": "CAMeLBERT-DA", "base:qarib": "QARiB", "base:sudabert_v2": "SudaBERT-v2",
        "base:xlm_roberta": "XLM-RoBERTa", "base:mbert": "mBERT", "bilstm": "SudaBERT-v2 + BiLSTM-attention",
        "distill": "Distillation", "ensemble(val-selected)": "Ensemble", "cnn:cnn_baseline": "CNN baseline",
        "cnn:scm_mma": "SCM+MMA CNN"}


def load(name):
    with open(os.path.join(OUT, name)) as f:
        return json.load(f)


def family(k):
    if k.startswith("classical"):
        return "Classical"
    if k.startswith("cnn") or k == "bilstm":
        return "CNN" if k.startswith("cnn") else "Hybrid"
    if k in ("base:xlm_roberta", "base:mbert"):
        return "Multilingual encoder"
    if k.startswith("base:"):
        return "Arabic encoder"
    return "Hybrid"


def save(fig, name):
    fig.savefig(os.path.join(FIG, name))
    plt.close(fig)
    print("wrote", name)


# ---------------------------------------------------------------- Fig. model comparison (dot plot + item CI)
MARK = {"Arabic encoder": "s", "Multilingual encoder": "^", "Hybrid": "D", "CNN": "o", "Classical": "P"}
GROUPS = [("Hybrid models", ["ensemble(val-selected)", "bilstm", "distill"]),
          ("Arabic-specific encoders", ["base:arabertv2", "base:marbertv2", "base:qarib", "base:sudabert_v2", "base:marbert",
                                        "base:camelbert_da", "base:arbert"]),
          ("Multilingual encoders", ["base:xlm_roberta", "base:mbert"]),
          ("n-gram and CNN models", ["classical", "cnn:cnn_baseline", "cnn:scm_mma"])]
SYS_NAMES = dict(NICE, bilstm="SudaBERT-v2 + BiLSTM+Attn", distill="SudaBERT-v2 + distillation",
                 classical="Character n-gram + linear SVM", **{"cnn:scm_mma": "SCM+MMA"})  # names as in the result tables


def model_values():
    """(task, key) -> (mean, lo, hi) in %: summary.json mean over five seeds + item bootstrap CI; SVM from a3."""
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    from rv2.evaluate import boot_ci
    rep = json.load(open(os.path.join(RUNS, "_report", "summary.json")))
    val = {}
    for t, C in (("binary", 2), ("3class", 3)):
        a3 = load(f"a3_classical_{t}.json")
        y, p = np.array(a3["y_test"]), np.array(a3["families"]["char25+linsvm"]["pred"])
        for _, ks in GROUPS:
            for k in ks:
                if k == "classical":
                    m = a3["families"]["char25+linsvm"]["test"]["macro_f1"]
                    lo, hi = boot_ci(y, [p], C)
                else:
                    s_ = rep[t]["systems"][k]["macro_f1"]
                    m, (lo, hi) = s_["mean"], s_["boot_ci95_items"]
                val[t, k] = (100 * m, 100 * lo, 100 * hi)
    return val


def fig_model_comparison():
    """Interval plot grouped by model family: test macro-F1 (mean over five seeds) with the 95% percentile bootstrap CI
    over test sentences (B = 2000), binary (a) and three-class (b); within a family ordered by three-class macro-F1."""
    from matplotlib.transforms import blended_transform_factory as blend
    val = model_values()
    for _, ks in GROUPS:  # within-group order = descending three-class macro-F1
        assert ks == sorted(ks, key=lambda k: -val["3class", k][0]), ks
    assert abs(val["binary", "ensemble(val-selected)"][0] - 86.15) < 0.005
    assert abs(val["3class", "ensemble(val-selected)"][0] - 78.36) < 0.005
    rows = []  # (slot, kind, key/label)
    for g, ks in GROUPS:
        rows.append(("head", g))
        rows += [("sys", k) for k in ks]
    fam = {k: ("Classical" if k == "classical" else family(k)) for _, ks in GROUPS for k in ks}
    fig, axes = plt.subplots(1, 2, figsize=(TXT, 3.55), sharey=True, gridspec_kw={"wspace": 0.2})
    xl = {"binary": (68.5, 89.5), "3class": (59.5, 80.5)}
    for ax, t, ttl in ((axes[0], "binary", "(a) Binary"), (axes[1], "3class", "(b) Three-class")):
        lo_, hi_ = xl[t]
        best = max(val[t, k][0] for _, k in rows if _ == "sys")
        for i, (kind, k) in enumerate(rows):
            if kind == "head":
                if i:
                    ax.axhline(i - 0.5, color="#BBBBBB", lw=0.5, zorder=1, clip_on=False, xmin=-0.0, xmax=1.0)
                continue
            m, lo, hi = val[t, k]
            assert lo_ < lo and hi < hi_, (t, k, lo, hi)
            ax.plot([lo, hi], [i, i], color="black", lw=0.9, zorder=2, solid_capstyle="butt")
            for x in (lo, hi):
                ax.plot([x, x], [i - .2, i + .2], color="black", lw=0.9, zorder=2)
            f = fam[k]
            ax.plot(m, i, marker=MARK[f], ms=5.2, color=FAM[f], mec="black", mew=0.6, zorder=3, ls="none")
            ax.text(1.02, i, f"{m:.2f}", ha="left", va="center", fontsize=7, transform=ax.get_yaxis_transform(),
                    fontweight="bold" if m == best else "normal")
        ax.text(1.02, -1.05, "F1", ha="left", va="center", fontsize=7, transform=ax.get_yaxis_transform())
        ax.set_xlim(lo_, hi_)
        ax.set_xticks(np.arange(np.ceil(lo_ / 5) * 5, hi_, 5))
        ax.set_title(ttl, fontsize=8, loc="left", pad=10)
        ax.set_xlabel("Test macro-F1 (%)")
        ax.grid(axis="x", color="#DDDDDD", lw=0.5, zorder=0)
        ax.set_axisbelow(True)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks([])
    axes[0].set_ylim(len(rows) - 0.4, -0.6)
    fig.subplots_adjust(left=0.205, right=0.945, top=0.92, bottom=0.115)
    tr = blend(fig.transFigure, axes[0].transData)
    for i, (kind, k) in enumerate(rows):
        if kind == "head":
            axes[0].text(0.008, i, k, transform=tr, ha="left", va="center", fontsize=7.5, fontweight="bold")
        else:
            axes[0].text(0.022, i, SYS_NAMES[k], transform=tr, ha="left", va="center", fontsize=7.5)
    for i, (kind, k) in enumerate(rows):  # group rules through the label column too
        if kind == "head" and i:
            fig.add_artist(plt.Line2D([0.008, 0.205], [i - 0.5] * 2, transform=tr, color="#BBBBBB", lw=0.5))
    save(fig, "fig_model_comparison.pdf")


def fig_label_source():
    """Label-source ablation as an annotated matrix per task: rows = training label source (five arms + two size
    controls), columns = test references (hybrid-label references, leave-one-source-out (LOSO) references, worst LOSO)."""
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Rectangle
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    d = load("a5_label_source_and_curves.json")
    arms = [("hybrid", "Hybrid labels"), ("gpt", "GPT-4o-mini"), ("llama", "Llama-3.1-70B-Instruct"),
            ("ws", "Weak supervision"), ("llm_consensus", "LLM consensus"),
            ("hybrid_matched_ws_voted", "Hybrid, 26,304 sentences"),
            ("hybrid_matched_llm_consensus", "Hybrid, 20,863 sentences")]
    cols = [("hybrid_full", "Full\ntest"), ("tier1", "Tier 1"), ("not_tier1", "Tiers\n2\u20133"),
            ("agree_gpt_llama", "WS\nheld out"), ("agree_ws_llama", "GPT\nheld out"), ("agree_ws_gpt", "Llama\nheld out"),
            ("worst", "Worst\nLOSO")]
    xs = [0, 1, 2, 3.25, 4.25, 5.25, 6.5]          # gaps between the column groups
    ys = [0, 1, 2, 3, 4, 5.35, 6.35]              # gap before the size controls
    base = plt.get_cmap("Blues")
    cmap = LinearSegmentedColormap.from_list("blues_t", base(np.linspace(0.05, 0.60, 256)))
    norm = Normalize(35, 100)
    fig, axes = plt.subplots(1, 2, figsize=(TXT, 2.75), gridspec_kw={"wspace": 0.06})
    for ax, task, ttl in ((axes[0], "binary", "(a) Binary"), (axes[1], "3class", "(b) Three-class")):
        A = d[task]["ablation"]
        V = np.zeros((len(arms), len(cols)))
        for r, (a, _) in enumerate(arms):
            t = A[a]["test"]
            for c, (k, _) in enumerate(cols[:-1]):
                V[r, c] = 100 * t[k]["macro_f1"]
            V[r, -1] = V[r, 3:6].min()
        colmax = V[:5].max(0)
        for r in range(len(arms)):
            for c in range(len(cols)):
                v = V[r, c]
                assert 35 <= v <= 100
                ax.add_patch(Rectangle((xs[c] - .5, ys[r] - .5), 1, 1, facecolor=cmap(norm(v)), edgecolor="white", lw=0.8))
                bold = r < 5 and np.isclose(v, colmax[c])
                ax.text(xs[c], ys[r], f"{v:.1f}", ha="center", va="center", fontsize=6.8, color="black",
                        fontweight="bold" if bold else "normal")
        ax.add_patch(Rectangle((xs[-1] - .5, -.5), 1, ys[-1] + 1, fill=False, edgecolor="black", lw=0.8, zorder=5))
        if task == "3class":
            assert [round(x, 1) for x in V[0]] == [72.2, 88.5, 63.1, 81.0, 79.2, 78.1, 78.1], V[0]
            assert [round(x, 1) for x in V[3]] == [56.9, 89.7, 39.2, 53.3, 91.2, 86.6, 53.3], V[3]
        else:
            assert [round(x, 1) for x in V[0]] == [80.0, 92.6, 71.7, 84.7, 89.2, 85.8, 84.7], V[0]
        ax.set_xlim(-0.55, xs[-1] + 0.55)
        ax.set_ylim(ys[-1] + 0.55, -0.55)
        ax.set_xticks(xs)
        ax.set_xticklabels([n for _, n in cols], fontsize=6.8, linespacing=1.0)
        ax.xaxis.tick_top()
        ax.tick_params(length=0, pad=2)
        ax.set_yticks(ys)
        ax.set_yticklabels([n for _, n in arms] if task == "binary" else [], fontsize=7.5)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_aspect("auto")
        # column-group brackets above the column heads
        for x0, x1, lab in ((xs[0], xs[2], "Hybrid-label reference"), (xs[3], xs[5], "Leave-one-source-out reference")):
            yb = -1.55
            ax.plot([x0 - .45, x1 + .45], [yb, yb], color="black", lw=0.5, clip_on=False)
            for xx in (x0 - .45, x1 + .45):
                ax.plot([xx, xx], [yb, yb + .18], color="black", lw=0.5, clip_on=False)
            ax.text((x0 + x1) / 2, yb - .12, lab, ha="center", va="bottom", fontsize=6.8, clip_on=False)
        ax.text(-0.55, -2.45, ttl, ha="left", va="bottom", fontsize=8, clip_on=False)
    fig.subplots_adjust(left=0.175, right=0.915, top=0.74, bottom=0.02)
    cax = fig.add_axes([0.93, 0.08, 0.011, 0.6])
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax)
    cb.outline.set_linewidth(0.5)
    cb.ax.tick_params(labelsize=6.8, width=0.5, length=2)
    cb.set_label("Test macro-F1 (%)", fontsize=7)
    save(fig, "fig_label_source.pdf")


# ---------------------------------------------------------------- Fig. agreement strata
def fig_strata():
    d = load("a4_extended_metrics.json")
    systems = [("base:marbertv2", "MARBERTv2"), ("base:xlm_roberta", "XLM-RoBERTa"), ("ensemble(val-selected)", "Ensemble")]
    groups = [("full_agreement", "Tier 1\nall agree"), ("majority_vote_dissent_ws", "Tier 2\nWS dissents"),
              ("majority_vote_dissent_llama", "Tier 2\nLlama dissents"), ("majority_vote_dissent_gpt", "Tier 2\nGPT dissents"),
              ("gpt_tiebreaker", "Tier 3\nGPT tie-break")]
    cols = ["#0072B2", "#E69F00", "#009E73"]
    hatches = ["", "////", "...."]
    fig, axes = plt.subplots(1, 2, figsize=(TXT, 2.35), sharey=True)
    for ax, task, ttl in ((axes[0], "binary", "(a) Binary"), (axes[1], "3class", "(b) Three-class")):
        S = d[task]["systems"]
        x = np.arange(len(groups))
        w = 0.26
        for i, ((k, lab), c, h) in enumerate(zip(systems, cols, hatches)):
            v = [S[k]["strata"][g]["macro_f1"]["mean"] * 100 for g, _ in groups]
            e = [S[k]["strata"][g]["macro_f1"]["sd"] * 100 for g, _ in groups]
            ax.bar(x + (i - 1) * w, v, w, color=c, edgecolor="black", lw=0.4, hatch=h, yerr=e, capsize=1.5,
                   error_kw=dict(lw=0.5), label=lab)
        n = [S[systems[0][0]]["strata"][g]["n_items"] for g, _ in groups]
        ax.set_xticks(x)
        ax.set_xticklabels([f"{lab}\n(n={k:,})" for (_, lab), k in zip(groups, n)], fontsize=6.6)
        ax.set_ylim(0, 100)
        ax.set_title(ttl, loc="left")
        ax.grid(axis="y", color="#dddddd", lw=0.4)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Test macro-F1 (%)")
    axes[1].legend(loc="upper right", ncol=1)
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig_agreement_strata.pdf")


# ---------------------------------------------------------------- Fig. learning curve + reliability diagram
def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def fig_curve_calibration():
    from scipy.optimize import minimize_scalar
    d = load("a5_label_source_and_curves.json")
    fig, axes = plt.subplots(1, 2, figsize=(TXT, 2.3))
    ax = axes[0]
    for task, c, lab, mk, ls in (("binary", "#0072B2", "Binary", "o", "-"), ("3class", "#D55E00", "Three-class", "s", "--")):
        lc = d[task]["learning_curve"]
        fr = sorted(lc, key=float)
        n = [lc[f]["n_train"] for f in fr]
        m = [lc[f]["test_macro_f1"]["mean"] * 100 for f in fr]
        s = [lc[f]["test_macro_f1"]["sd"] * 100 for f in fr]
        ax.errorbar(n, m, yerr=s, color=c, marker=mk, ms=3.5, mec="black", mew=0.4, lw=1.1, ls=ls, capsize=1.5, label=lab)
        for xi, yi in zip(n, m):
            ax.text(xi, yi + 0.9, f"{yi:.1f}", ha="center", fontsize=6.3)
    ax.set_xscale("log")
    ax.minorticks_off()
    ax.set_xticks([1566, 3131, 7828, 15656, 31312])
    ax.set_xticklabels(["5%", "10%", "25%", "50%", "100%"])
    ax.set_xlabel("Share of the 31,312 training sentences")
    ax.set_ylabel("Test macro-F1 (%)")
    ax.set_title("(a) Learning curves, char. n-gram SVM", loc="left")
    ax.legend(loc="lower right")
    ax.grid(color="#dddddd", lw=0.4)
    # reliability diagram, MARBERTv2 three-class, five seeds pooled, temperature fitted on validation per seed
    ax = axes[1]
    conf_raw, corr_raw, conf_ts, corr_ts = [], [], [], []
    for d_ in run_dirs("test__base__marbertv2__3class__s*"):
        z = load_preds(d_)
        tr = json.load(open(os.path.join(d_, "info.json")))["train_run"]
        v = load_preds(os.path.join(RUNS, tr), "val")
        nll = lambda t: -np.log(softmax(v["logits"] / t)[np.arange(len(v["y"])), v["y"]] + 1e-12).mean()  # noqa: E731
        t = minimize_scalar(nll, bounds=(0.05, 20), method="bounded").x
        for P, cc, rr in ((softmax(z["logits"]), conf_raw, corr_raw), (softmax(z["logits"] / t), conf_ts, corr_ts)):
            cc.extend(P.max(1))
            rr.extend(P.argmax(1) == z["y"])
    edges = np.linspace(1 / 3, 1, 9)
    for cc, rr, c, lab, mk, ls in ((conf_raw, corr_raw, "#D55E00", "Before scaling", "s", "--"),
                                   (conf_ts, corr_ts, "#0072B2", "After scaling", "o", "-")):
        cc, rr = np.asarray(cc), np.asarray(rr)
        xs, ys = [], []
        for a, b in zip(edges[:-1], edges[1:]):
            m = (cc > a) & (cc <= b)
            if m.sum() >= 20:
                xs.append(cc[m].mean())
                ys.append(rr[m].mean())
        ax.plot(xs, ys, marker=mk, ms=3.5, mec="black", mew=0.4, color=c, lw=1.1, ls=ls, label=lab)
    ax.plot([1 / 3, 1], [1 / 3, 1], color="black", lw=0.6, ls=":", label="Perfect calibration")
    ax.set_xlabel("Mean predicted confidence")
    ax.set_ylabel("Observed accuracy")
    ax.set_title("(b) Reliability, MARBERTv2 three-class", loc="left")
    ax.legend(loc="upper left")
    ax.grid(color="#dddddd", lw=0.4)
    fig.tight_layout(w_pad=1.5)
    save(fig, "fig_curve_calibration.pdf")


# ---------------------------------------------------------------- Fig. ensemble confusion matrices (seed-summed)
def fig_ensemble_cm():
    fig, axes = plt.subplots(1, 2, figsize=(COL, 1.75), gridspec_kw={"width_ratios": [2, 3]})
    for ax, task, names, ttl in ((axes[0], "binary", LB, "(a) Binary"), (axes[1], "3class", L3, "(b) Three-class")):
        C = len(names)
        M = np.zeros((C, C))
        for d_ in run_dirs(f"ens__{task}__s*"):
            z = load_preds(d_)
            for a, b in zip(z["y"], z["probs"].argmax(1)):
                M[a, b] += 1
        R = M / M.sum(1, keepdims=True) * 100
        ax.imshow(R, cmap="Blues", vmin=0, vmax=100)
        for i in range(C):
            for j in range(C):
                ax.text(j, i, f"{R[i, j]:.1f}", ha="center", va="center", fontsize=6.8,
                        color="white" if R[i, j] > 60 else "black")
        short = {"HARMFUL": "HARM.", "NEUTRAL": "NEUT.", "HATE": "HATE", "OFFENSIVE": "OFF."}
        ax.set_xticks(range(C))
        ax.set_xticklabels([short[n] for n in names], fontsize=6.6)
        ax.set_yticks(range(C))
        ax.set_yticklabels([short[n] for n in names], fontsize=6.6)
        ax.set_xlabel("Predicted", fontsize=7)
        ax.set_title(ttl, loc="left", fontsize=7.5)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0].set_ylabel("Reference", fontsize=7)
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig_ensemble_cm.pdf")

# ---------------------------------------------------------------- Fig. confusion matrices of all systems (seed-summed)
def _cm_counts(task):
    """key -> (seed-summed count matrix, list of per-seed macro-F1) from the test predictions; SVM from a3 (one run)."""
    from xcommon import hs_systems
    S = hs_systems(task)
    C = 3 if task == "3class" else 2
    out = {}
    for _, ks in GROUPS:
        for k in ks:
            if k == "classical":
                a3 = load(f"a3_classical_{task}.json")
                y, p = np.array(a3["y_test"]), np.array(a3["families"]["char25+linsvm"]["pred"])
                pairs = [(y, p)]
            else:
                dirs = run_dirs(S[k])
                assert len(dirs) == len(SEEDS), (k, dirs)
                pairs = []
                for d_ in dirs:
                    z = load_preds(d_)
                    assert len(z["y"]) == 3914
                    pairs.append((np.asarray(z["y"]).astype(int), z["probs"].argmax(1)))
            M = np.zeros((C, C), int)
            f1s = []
            for y, p in pairs:
                m = np.zeros((C, C), int)
                np.add.at(m, (y, p), 1)
                M += m
                tp = np.diag(m).astype(float)
                f1s.append(np.mean(2 * tp / (m.sum(0) + m.sum(1))))
            out[k] = (M, f1s)
    return out


def fig_confusion_grid():
    """Row-normalised confusion matrices (%) of all 15 systems of the model-comparison figure, summed over the five
    seeds (SVM: one deterministic run); binary block (a) and three-class block (b), same family order as the model comparison."""
    val = model_values()
    rep = json.load(open(os.path.join(RUNS, "_report", "summary.json")))
    short = {"HARMFUL": "HARM.", "NEUTRAL": "NEUT.", "HATE": "HATE", "OFFENSIVE": "OFF."}
    two = {"bilstm": "SudaBERT-v2 +\nBiLSTM+Attn", "distill": "SudaBERT-v2 +\ndistillation",
           "classical": "Character n-gram\n+ linear SVM"}
    fig = plt.figure(figsize=(TXT, 5.1))
    outer = fig.add_gridspec(2, 1, hspace=0.36, top=0.935, bottom=0.045, left=0.065, right=0.995)
    for b, (task, names, ttl) in enumerate((("binary", LB, "(a) Binary"), ("3class", L3, "(b) Three-class"))):
        C = len(names)
        cnt = _cm_counts(task)
        for k, (M, f1s) in cnt.items():  # integrity: per-seed F1 mean reproduces the reported mean
            ref = val[task, k][0]
            assert abs(100 * np.mean(f1s) - ref) < 0.01, (task, k, np.mean(f1s), ref)
            n = 3914 * (1 if k == "classical" else len(SEEDS))
            assert M.sum() == n
        rs = {k: tuple(M.sum(1)) for k, (M, _) in cnt.items()}
        if task == "binary":
            assert rs["base:marbertv2"] == (7880, 11690) and rs["classical"] == (1576, 2338)
            assert cnt["ensemble(val-selected)"][0].tolist() == [[6557, 1323], [1282, 10408]]
        else:
            assert rs["base:marbertv2"] == (3525, 4355, 11690) and rs["classical"] == (705, 871, 2338)
            assert cnt["ensemble(val-selected)"][0].tolist() == [[2665, 434, 426], [409, 3021, 925], [427, 799, 10464]]
        keys = [k for _, ks in GROUPS for k in ks]  # one fixed order in both blocks (family order of the model comparison)
        inner = outer[b].subgridspec(2, 8, wspace=0.12, hspace=0.62)
        for idx in range(16):
            ax = fig.add_subplot(inner[idx // 8, idx % 8])
            if idx >= len(keys):
                ax.axis("off")
                continue
            k = keys[idx]
            M = cnt[k][0]
            R = M / M.sum(1, keepdims=True) * 100
            ax.imshow(R, cmap="Blues", vmin=0, vmax=100)
            for i in range(C):
                for j in range(C):
                    ax.text(j, i, f"{R[i, j]:.1f}", ha="center", va="center", fontsize=6.3,
                            color="white" if R[i, j] > 60 else "black")
            ax.set_title(two.get(k, SYS_NAMES[k]), fontsize=6.5, pad=2.5, linespacing=1.0)
            ax.set_xticks(range(C))
            ax.set_xticklabels([short[n] for n in names], fontsize=6)
            ax.set_yticks(range(C))
            ax.set_yticklabels([short[n] for n in names] if idx % 8 == 0 else [], fontsize=6)
            if idx % 8 == 0:
                ax.set_ylabel("Reference", fontsize=6.5, labelpad=1.5)
            if idx // 8 == 1:
                ax.set_xlabel("Predicted", fontsize=6.5, labelpad=1.5)
            ax.tick_params(length=0, pad=1.5)
            for sp in ax.spines.values():
                sp.set_visible(False)
        fig.text(0.004, outer[b].get_position(fig).y1 + 0.036, ttl, fontsize=8, ha="left", va="bottom")
    save(fig, "fig_confusion_grid.pdf")


# ---------------------------------------------------------------- Fig. corpus analysis (descriptive statistics)
CLS = ["HATE", "OFFENSIVE", "NEUTRAL"]
CCOL = {"HATE": "#8E1B1B", "OFFENSIVE": "#E08214", "NEUTRAL": "#DCE9F5"}
CHAT = {"HATE": "////", "OFFENSIVE": "....", "NEUTRAL": ""}


def _stack(ax, labels, fracs, horizontal=True, annotate=True, total=None):
    left = np.zeros(len(labels))
    for c in CLS:
        v = np.array([f[c] for f in fracs])
        if horizontal:
            ax.barh(range(len(labels)), v, left=left, color=CCOL[c], hatch=CHAT[c], edgecolor="black", lw=0.4, label=c)
        else:
            ax.bar(range(len(labels)), v, bottom=left, color=CCOL[c], hatch=CHAT[c], edgecolor="black", lw=0.4, label=c)
        if annotate:
            for i, (l0, vi) in enumerate(zip(left, v)):
                if vi >= (11 if total is None else total * 0.12):
                    x, y = (l0 + vi / 2, i) if horizontal else (i, l0 + vi / 2)
                    ax.text(x, y, f"{vi:.0f}" if total is None else f"{vi / 1000:.1f}k", ha="center", va="center",
                            fontsize=5.6, color="black",
                            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.9))
        left = left + v


def fig_corpus_analysis():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from rv2.textnorm import preprocess
    df = hs_manifest()
    df["words"] = df.text.str.split().str.len()
    df["ws_novote"] = df.ws_novote.astype(int)
    src = {"old_twitter": "Twitter 2015-20", "old_telegram": "Telegram 2015-20", "war_corpus": "Telegram 2023-25"}
    df["src"] = df.source.map(src)
    df["kw"] = np.where(df.keyword_cat == "random_no_keyword", "Random", "Keyword")
    fig = plt.figure(figsize=(TXT, 7.0))
    gs = fig.add_gridspec(3, 3, hspace=0.62, wspace=0.62, top=0.925, bottom=0.07, left=0.13, right=0.99)
    def pct(sub):
        n = len(sub)
        return {c: 100 * (sub.label3 == c).sum() / n for c in CLS}
    # (a) corpus by source and sampling
    ax = fig.add_subplot(gs[0, 0])
    groups = [(s_, k) for s_ in src.values() for k in ("Keyword", "Random")]
    rows = [(f"{s_}, {k.lower()}", df[(df.src == s_) & (df.kw == k)]) for s_, k in groups]
    rows = [r for r in rows if len(r[1])]
    cnt = [{c: (r[1].label3 == c).sum() for c in CLS} for r in rows]
    _stack(ax, [r[0] for r in rows], cnt, total=max(sum(c.values()) for c in cnt))
    for i, c in enumerate(cnt):
        ax.text(sum(c.values()) + 150, i, f"{sum(c.values()):,}", va="center", fontsize=6)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows], fontsize=6.3); ax.invert_yaxis()
    ax.set_xlim(0, 19500); ax.set_xticks([0, 5000, 10000, 15000]); ax.set_xticklabels(["0", "5k", "10k", "15k"]); ax.set_xlabel("Sentences")
    ax.set_title("(a) Sentences by source and sampling", loc="left")
    # (b) class composition by subset
    ax = fig.add_subplot(gs[0, 1])
    subs = [("All", df), ("Train", df[df.split == "train"]), ("Validation", df[df.split == "val"]), ("Test", df[df.split == "test"]),
            ("Twitter 2015-20", df[df.src == "Twitter 2015-20"]), ("Telegram 2015-20", df[df.src == "Telegram 2015-20"]),
            ("Telegram 2023-25", df[df.src == "Telegram 2023-25"]), ("Keyword", df[df.kw == "Keyword"]), ("Random", df[df.kw == "Random"])]
    _stack(ax, [s_[0] for s_ in subs], [pct(s_[1]) for s_ in subs])
    ax.set_yticks(range(len(subs))); ax.set_yticklabels([s_[0] for s_ in subs], fontsize=6.3); ax.invert_yaxis()
    ax.axhline(3.5, color="black", lw=0.5); ax.axhline(6.5, color="black", lw=0.5)
    ax.set_xlim(0, 100); ax.set_xlabel("Share of sentences (%)")
    ax.set_title("(b) Hybrid-label composition", loc="left")
    # (c) sentence length by class
    ax = fig.add_subplot(gs[0, 2])
    data = [df.words[df.label3 == c].values for c in CLS]
    bp = ax.boxplot(data, widths=0.55, patch_artist=True, showfliers=False, whis=(5, 95),
                    medianprops=dict(color="black", lw=1.0), whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6))
    for b_, c in zip(bp["boxes"], CLS):
        b_.set(facecolor=CCOL[c], hatch=CHAT[c], edgecolor="black", lw=0.5)
    for i, d_ in enumerate(data):
        ax.text(i + 1, np.percentile(d_, 95) + 1.2, f"median {np.median(d_):.0f}", ha="center", fontsize=6)
    ax.set_xticks([1, 2, 3]); ax.set_xticklabels(["HATE", "OFF.", "NEUT."], fontsize=6.6)
    ax.set_ylabel("Words per sentence"); ax.set_ylim(0, 56)
    ax.set_title("(c) Sentence length (5th-95th pct.)", loc="left")
    # (d) label distribution of each source
    ax = fig.add_subplot(gs[1, 0])
    srcs = [("Weak supervision", df[df.ws_novote == 0].ws_v2 if "ws_novote" in df else df.ws_v2), ("GPT-4o-mini", df.gpt_label),
            ("Llama-3.1-70B", df.llama_label), ("Hybrid", df.label3)]
    fr = [{c: 100 * (v == c).sum() / len(df) for c in CLS} for _, v in srcs]
    _stack(ax, [x[0] for x in srcs], fr)
    nov = 100 * (df.ws_novote == 1).mean() if "ws_novote" in df else 0
    if nov:
        ax.barh([0], [nov], left=[100 - nov], color="white", edgecolor="black", lw=0.4, hatch="xxxx", label="No LF vote")
    ax.set_yticks(range(len(srcs))); ax.set_yticklabels([x[0] for x in srcs], fontsize=6.6); ax.invert_yaxis()
    ax.set_xlim(0, 100); ax.set_xlabel("Share of the 39,140 sentences (%)")
    ax.set_title("(d) Labels assigned by each source", loc="left")
    # (e) agreement tiers by hybrid class
    ax = fig.add_subplot(gs[1, 1])
    tiers = [("full_agreement", "Tier 1", "#2B5C8A", ""), ("majority_vote", "Tier 2", "#8DB4D9", "\\\\\\\\"), ("gpt_tiebreaker", "Tier 3", "#FFFFFF", "xxxx")]
    left = np.zeros(3)
    for t, lab, c, h in tiers:
        v = np.array([100 * ((df.label3 == k) & (df.method_v2 == t)).sum() / (df.label3 == k).sum() for k in CLS])
        ax.barh(range(3), v, left=left, color=c, hatch=h, edgecolor="black", lw=0.4, label=lab)
        for i, (l0, vi) in enumerate(zip(left, v)):
            if vi > 7:
                ax.text(l0 + vi / 2, i, f"{vi:.0f}", ha="center", va="center", fontsize=6, color="white" if t == "full_agreement" else "black",
                        bbox=dict(boxstyle="square,pad=0.08", fc=c, ec="none"))
        left += v
    ax.set_yticks(range(3)); ax.set_yticklabels(CLS, fontsize=6.6); ax.invert_yaxis()
    ax.set_xlim(0, 100); ax.set_xlabel("Share of class (%)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=3, fontsize=6.3, handlelength=1.4)
    ax.set_title("(e) Annotation tier by hybrid class", loc="left")
    # (f) GPT vs Llama
    ax = fig.add_subplot(gs[1, 2])
    M = np.array([[((df.gpt_label == a) & (df.llama_label == b)).sum() for b in CLS] for a in CLS])
    R = 100 * M / M.sum(1, keepdims=True)
    ax.imshow(R, cmap="Blues", vmin=0, vmax=125)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{M[i, j]:,}\n({R[i, j]:.0f}%)", ha="center", va="center", fontsize=6,
                    fontweight="bold" if i == j else "normal")
    ax.set_xticks(range(3)); ax.set_xticklabels(["HATE", "OFF.", "NEUT."], fontsize=6.6)
    ax.set_yticks(range(3)); ax.set_yticklabels(["HATE", "OFF.", "NEUT."], fontsize=6.6)
    ax.set_xlabel("Llama-3.1-70B label"); ax.set_ylabel("GPT-4o-mini label")
    ax.set_title("(f) GPT-4o-mini vs Llama-3.1-70B", loc="left")
    # (g) keyword category x class
    ax = fig.add_subplot(gs[2, 0])
    kc = df.keyword_cat.value_counts().index.tolist()
    nice = {"random_no_keyword": "random/no keyword", "hate_tribal": "tribal hate", "hate_political": "political hate",
            "violence_reporting": "violence reporting", "profanity": "profanity", "revolution_terms": "revolution terms",
            "neutral_news": "neutral news", "dehumanizing": "dehumanising", "violence_incitement": "violence incitement",
            "religious_sectarian": "religious/sectarian", "gender_hate": "gender hate", "threats": "threats", "humanitarian": "humanitarian"}
    _stack(ax, [nice.get(k, k) for k in kc], [pct(df[df.keyword_cat == k]) for k in kc])
    ax.set_yticks(range(len(kc))); ax.set_yticklabels([f"{nice.get(k, k)} ({(df.keyword_cat == k).sum():,})" for k in kc], fontsize=6.0)
    ax.invert_yaxis(); ax.set_xlim(0, 100); ax.set_xlabel("Share of category (%)")
    ax.set_title("(g) Sampling category by class", loc="left")
    # (h) agreement of each source with the hybrid label, per class
    ax = fig.add_subplot(gs[2, 1])
    S3 = [("WS", df.ws_v2), ("GPT", df.gpt_label), ("Llama", df.llama_label)]
    A = np.array([[100 * ((v == c) & (df.label3 == c)).sum() / (df.label3 == c).sum() for c in CLS] for _, v in S3])
    ax.imshow(A, cmap="Blues", vmin=0, vmax=125)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{A[i, j]:.1f}", ha="center", va="center", fontsize=6.6)
    ax.set_xticks(range(3)); ax.set_xticklabels(["HATE", "OFF.", "NEUT."], fontsize=6.6)
    ax.set_yticks(range(3)); ax.set_yticklabels([x[0] for x in S3], fontsize=6.6)
    ax.set_xlabel("Hybrid class")
    ax.set_title("(h) Source recall of hybrid class (%)", loc="left")
    # (i) nearest training neighbour of test sentences
    ax = fig.add_subplot(gs[2, 2])
    tr = df[df.split == "train"]; te = df[df.split == "test"]
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1, sublinear_tf=True)   # as in a2
    Xtr = vec.fit_transform([preprocess(t, "alg3") for t in tr.text])
    Xte = vec.transform([preprocess(t, "alg3") for t in te.text])
    nn = np.zeros(Xte.shape[0])
    for a in range(0, Xte.shape[0], 500):
        nn[a:a + 500] = (Xte[a:a + 500] @ Xtr.T).max(1).toarray().ravel()
    ax.hist(nn, bins=np.linspace(0, 1, 41), color="#8DB4D9", edgecolor="black", lw=0.3)
    for t, ls in ((0.8, "--"), (0.9, ":")):
        ax.axvline(t, color="black", lw=0.7, ls=ls)
        ax.text(t - 0.02, ax.get_ylim()[1] * 0.92, f"{(nn >= t).sum()} at ≥{t}", rotation=90, ha="right", va="top", fontsize=5.8)
    ax.set_xlabel("Cosine similarity to nearest training sentence"); ax.set_ylabel("Test sentences")
    ax.set_title(f"(i) Near-duplicates (median {np.median(nn):.2f})", loc="left")
    handles = [plt.Rectangle((0, 0), 1, 1, fc=CCOL[c], hatch=CHAT[c], ec="black", lw=0.4) for c in CLS]
    handles.append(plt.Rectangle((0, 0), 1, 1, fc="white", hatch="xxxx", ec="black", lw=0.4))
    fig.legend(handles, CLS + ["No LF vote"], loc="upper center", ncol=4, bbox_to_anchor=(0.55, 1.0))
    save(fig, "fig_corpus_analysis.pdf")
    dump_stats = {"nn_median": float(np.median(nn)), "nn_ge_08": int((nn >= 0.8).sum()), "nn_ge_09": int((nn >= 0.9).sum()),
                  "median_words": {c: float(np.median(d_)) for c, d_ in zip(CLS, data)}, "ws_novote_pct": float(nov)}
    json.dump(dump_stats, open(os.path.join(OUT, "f_corpus_stats.json"), "w"), indent=1)
    print(dump_stats)


if __name__ == "__main__":
    fig_model_comparison()
    fig_label_source()
    fig_strata()
    fig_curve_calibration()
    fig_confusion_grid()
    fig_corpus_analysis()
