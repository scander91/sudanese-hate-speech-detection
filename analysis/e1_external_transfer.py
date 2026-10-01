"""External human-labelled evaluation: zero-shot transfer of the stored checkpoints to L-HSAB and OSACT4,
and in-domain 5-fold reference models on each external dataset.

Phase 'predict' (GPU): every stored test__base__{model}__{task}__s{seed} checkpoint (HF format) predicts the
external texts; before that, each checkpoint re-predicts the first 512 sentences of our own test partition and the
result is compared with its stored preds_test.npz (sanity check of loading + preprocessing).
Phase 'indomain' (GPU): MARBERTv2 fine-tuned on each external task in stratified 5-fold CV (baseline hp, seed 42,
inner 10% validation split for checkpoint selection).  No external data is used by the 'predict' phase.
Outputs: out/ext/*.npz and out/ext/sanity.json.  Metrics are computed by e2_external_metrics.py (CPU).

usage: python e1_external_transfer.py predict --gpu 0 --models m1,m2   |   indomain --gpu 1
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from xcommon import CFG, RUNS, SEEDS, OUT, hs_manifest, load_preds, preprocess  # noqa: E402

EXT = os.path.join(CFG["project_root"], "external_data")   # see README: L-HSAB and OSACT4 download
OUTX = os.path.join(OUT, "ext")
os.makedirs(OUTX, exist_ok=True)
MODE = CFG["preprocessing"]["hs"]          # alg3, the frozen hate-speech preprocessing


def load_external():
    """Returns {name: DataFrame(text, label)}; labels kept as released strings."""
    rows = []
    with open(os.path.join(EXT, "lhsab", "L-HSAB.tsv"), encoding="utf-8", newline="") as f:
        r = csv.reader(f, delimiter="\t")
        head = next(r)
        assert head == ["Tweet", "Class"], head
        for row in r:
            if len(row) == 2 and row[1].strip() in ("hate", "abusive", "normal"):
                rows.append((row[0], row[1].strip()))
    lh = pd.DataFrame(rows, columns=["text", "label"])
    o = pd.concat([pd.read_parquet(os.path.join(EXT, "osact4", f"{s}.parquet")) for s in ("train", "validation")],
                  ignore_index=True)
    os4 = pd.DataFrame({"text": o.tweet, "off": o.offensive.astype(int), "hs": o.hate.astype(int)})
    return {"lhsab": lh, "osact4": os4}


def ckpt_dir(model, task, seed):
    return os.path.join(RUNS, f"test__base__{model}__{task}__s{seed}", "ckpt")


def predict_probs(model, tok, texts, dev, bs=128, max_len=128, fp16=True):
    import torch
    out = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            enc = tok(texts[i:i + bs], truncation=True, padding="max_length", max_length=max_len, return_tensors="pt")
            with torch.autocast("cuda", dtype=torch.float16, enabled=fp16):
                lo = model(input_ids=enc["input_ids"].to(dev), attention_mask=enc["attention_mask"].to(dev)).logits
            out.append(lo.float().cpu().numpy())
    return np.concatenate(out)


def phase_predict(models, gpu):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    dev = torch.device(f"cuda:{gpu}")
    ext = load_external()
    ext_txt = {k: [preprocess(t, MODE) for t in v.text] for k, v in ext.items()}
    df = hs_manifest()
    test = df[df.split == "test"]
    txt_by_uid = dict(zip(test.uid, test.text))
    fp16 = bool(CFG["baseline"]["fp16"])
    sanity = {}
    for m in models:
        for task in ("binary", "3class"):
            for s in SEEDS:
                cd = ckpt_dir(m, task, s)
                tag = f"{m}__{task}__s{s}"
                fn = os.path.join(OUTX, f"pred__{tag}.npz")
                if os.path.exists(fn):
                    continue
                t0 = time.time()
                tok = AutoTokenizer.from_pretrained(cd)
                mod = AutoModelForSequenceClassification.from_pretrained(cd).to(dev)
                # sanity: re-predict 512 of our own test sentences, compare with stored logits
                st = load_preds(os.path.dirname(cd), "test")
                u = list(st["uids"][:512])
                lo = predict_probs(mod, tok, [preprocess(txt_by_uid[x], MODE) for x in u], dev, fp16=fp16)
                ref = st["logits"][:512] if st["logits"] is not None else None
                agree = float((lo.argmax(1) == st["probs"][:512].argmax(1)).mean())
                maxdiff = float(np.abs(lo - ref).max()) if ref is not None else None
                sanity[tag] = {"argmax_agreement": agree, "max_abs_logit_diff": maxdiff}
                assert agree >= 0.99, (tag, agree)
                res = {k: predict_probs(mod, tok, v, dev, fp16=fp16) for k, v in ext_txt.items()}
                np.savez_compressed(fn, **{f"logits_{k}": v for k, v in res.items()})
                print(f"{tag} agree={agree:.4f} maxdiff={maxdiff} {time.time() - t0:.0f}s", flush=True)
                del mod
                torch.cuda.empty_cache()
    p = os.path.join(OUTX, f"sanity_gpu{gpu}.json")
    old = json.load(open(p)) if os.path.exists(p) else {}
    old.update(sanity)
    json.dump(old, open(p, "w"), indent=1)


def phase_indomain(gpu, only=None):
    """MARBERTv2 in-domain reference: stratified 5-fold CV on each external task (one seed)."""
    import math
    import torch
    import torch.nn.functional as F
    from sklearn.metrics import f1_score
    from sklearn.model_selection import StratifiedKFold, train_test_split
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
    dev = torch.device(f"cuda:{gpu}")
    hp = CFG["baseline"]
    ext = load_external()
    tasks = {
        "lhsab_3class": (ext["lhsab"].text, ext["lhsab"].label.map({"hate": 0, "abusive": 1, "normal": 2}).values, 3),
        "lhsab_binary": (ext["lhsab"].text, (ext["lhsab"].label == "normal").astype(int).values, 2),
        "osact4_off": (ext["osact4"].text, ext["osact4"].off.values, 2),
        "osact4_hs": (ext["osact4"].text, ext["osact4"].hs.values, 2),
        "osact4_3class": (ext["osact4"].text, np.where(ext["osact4"].hs == 1, 0, np.where(ext["osact4"].off == 1, 1, 2)), 3),
    }
    if only:
        tasks = {k: v for k, v in tasks.items() if k in only}
    name = "marbertv2"
    src = CFG["models"][name]
    rev = CFG["model_revisions"][name]
    for tname, (texts, y, C) in tasks.items():
        fn = os.path.join(OUTX, f"indomain__{name}__{tname}.npz")
        if os.path.exists(fn):
            continue
        X = [preprocess(t, MODE) for t in texts]
        y = np.asarray(y)
        oof = np.zeros((len(y), C), dtype=np.float32)
        fold = np.zeros(len(y), dtype=int)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        for k, (tr, te) in enumerate(skf.split(X, y)):
            torch.manual_seed(42); np.random.seed(42)
            tr, va = train_test_split(tr, test_size=0.1, stratify=y[tr], random_state=42)
            tok = AutoTokenizer.from_pretrained(src, revision=rev)
            mod = AutoModelForSequenceClassification.from_pretrained(src, revision=rev, num_labels=C).to(dev)
            enc = lambda idx: tok([X[i] for i in idx], truncation=True, padding="max_length",
                                  max_length=hp["max_len"], return_tensors="pt")
            etr = enc(tr)
            ytr = torch.tensor(y[tr])
            opt = torch.optim.AdamW(mod.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
            steps = math.ceil(len(tr) / hp["batch_size"]) * hp["epochs"]
            sch = get_linear_schedule_with_warmup(opt, math.ceil(hp["warmup_ratio"] * steps), steps)
            scaler = torch.amp.GradScaler()
            best, best_state, bad = -1, None, 0
            g = torch.Generator().manual_seed(42)
            for ep in range(hp["epochs"]):
                mod.train()
                perm = torch.randperm(len(tr), generator=g)
                for i in range(0, len(tr), hp["batch_size"]):
                    b = perm[i:i + hp["batch_size"]]
                    with torch.autocast("cuda", dtype=torch.float16):
                        lo = mod(input_ids=etr["input_ids"][b].to(dev), attention_mask=etr["attention_mask"][b].to(dev)).logits
                        loss = F.cross_entropy(lo.float(), ytr[b].to(dev))
                    opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0); scaler.step(opt); scaler.update(); sch.step()
                pv = predict_probs(mod, tok, [X[i] for i in va], dev)
                f = f1_score(y[va], pv.argmax(1), average="macro")
                if f > best:
                    best, bad = f, 0
                    best_state = {kk: vv.detach().cpu().clone() for kk, vv in mod.state_dict().items()}
                else:
                    bad += 1
                    if bad >= hp["patience"]:
                        break
            mod.load_state_dict(best_state)
            oof[te] = predict_probs(mod, tok, [X[i] for i in te], dev)
            fold[te] = k
            print(f"{tname} fold {k} val={best:.4f}", flush=True)
            del mod
            torch.cuda.empty_cache()
        np.savez_compressed(fn, logits=oof, y=y, fold=fold)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["predict", "indomain"])
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--models", default=",".join(CFG["models"]))
    ap.add_argument("--tasks", default="")
    a = ap.parse_args()
    if a.phase == "predict":
        phase_predict(a.models.split(","), a.gpu)
    else:
        phase_indomain(a.gpu, [t for t in a.tasks.split(",") if t])
