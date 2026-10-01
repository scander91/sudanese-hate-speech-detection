"""LaTeX table of the external human-labelled evaluation from out/e2_external_metrics.json."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(HERE, "out", "e2_external_metrics.json")))
COLS = [("lhsab", "binary"), ("lhsab", "3class"), ("osact4", "binary"), ("osact4", "3class")]
ROWS = [("marbertv2", "MARBERTv2"), ("marbert", "MARBERT"), ("arabertv2", "AraBERTv2"), ("arbert", "ARBERT"),
        ("camelbert_da", "CAMeLBERT-DA"), ("qarib", "QARiB"), ("sudabert_v2", "SudaBERT-v2"),
        ("xlm_roberta", "XLM-RoBERTa"), ("mbert", "mBERT"), ("ensemble", "Ensemble"),
        ("char_svm", "Character\\ n-gram SVM"),
        None,
        ("indomain_marbertv2", "MARBERTv2 (in-domain)"), ("indomain_char_svm", "Character\\ n-gram SVM (in-domain)")]
best = {c: max((r[0] for r in ROWS[:12] if r and r[0] != "majority"),
               key=lambda k: d[c[0]][c[1]]["systems"][k]["macro_f1"]["mean"]) for c in COLS}
lines = []
for r in ROWS:
    if r is None:
        lines.append("\\midrule\n\\multicolumn{5}{l}{\\emph{Reference models trained on the external data (5-fold CV)}} \\\\")
        continue
    k, name = r
    cells = []
    for c in COLS:
        s = d[c[0]][c[1]]["systems"].get(k)
        if s is None:
            cells.append("--")
            continue
        m = s["macro_f1"]
        v = f"{m['mean']:.2f}" + (f" $\\pm$ {m['sd']:.2f}" if m["n"] > 1 else "")
        cells.append(f"\\textbf{{{v}}}" if best[c] == k else v)
    lines.append(f"{name} & " + " & ".join(cells) + " \\\\")
n = {ds: d[ds]["binary"]["n"] for ds in ("lhsab", "osact4")}
print(r"""\begin{table*}[!t]
\caption{External macro-F1 (\%, mean $\pm$ SD over five seeds for transferred neural models).}
\label{tab:external}
\centering
\footnotesize
\begin{tabular}{lcccc}
\toprule
 & \multicolumn{2}{c}{L-HSAB (NLH tweets)} & \multicolumn{2}{c}{OSACT4 training and development (NOS tweets)} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}
Model & Binary & Three-class & Binary & Three-class \\
\midrule
\multicolumn{5}{l}{\emph{Direct transfer from Sudanese hybrid labels}} \\""".replace("NLH", f"{n['lhsab']:,}").replace("NOS", f"{n['osact4']:,}"))
print("\n".join(lines))
print(r"""\bottomrule
\end{tabular}

\vspace{2pt}
\noindent{\footnotesize Bold marks the highest transfer score in each column. Each in-domain reference model is trained once per fold.}
\end{table*}""")
