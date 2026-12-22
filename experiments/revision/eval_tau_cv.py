#!/usr/bin/env python3
"""Held-out evaluation of the Stage-3 reject threshold tau (revision Issue 9).

The thesis tunes tau on the 78 in-vocabulary + 36 OOV probe queries and reports the
F1 at the tuned tau on the SAME queries (in-sample). This script estimates the
out-of-sample behaviour of the identical tuning rule:

  * probe set, class vocabulary, embedding model (fastembed BAAI/bge-small-en-v1.5),
    unit-normalised cosine and decision rule are imported/replicated VERBATIM from
    bsc-cv/scripts/stage3_tau_eval.py (no new data);
  * tau grid: 0.000 ... 0.900 step 0.025, F1-optimal tau = first maximum (identical to
    max(rows, key=f1) in the original script);
  * fidelity gate: the in-sample sweep must reproduce stages_experiments/
    stage3_indexing_measurements/stage3_tau_eval.json (tau*, P, R, F1, OOV-reject);
  * CV-1: leave-one-out over all 114 queries (deterministic);
  * CV-2: stratified 2-fold (in-vocab / OOV strata), 200 repetitions, numpy
    default_rng(42); held-out confusion counts are pooled per repetition, metrics
    reported as median and 2.5/97.5 percentiles over repetitions.
Held-out precision/recall/F1/OOV-reject use the original definitions
(precision = TP / (TP + FP_wrong + FP_oov); recall = TP / #in-vocab).
Off-device, hardware-independent. Output: stages_experiments/revision/tau_cv.json
"""
import os, sys, json, datetime, importlib.util as ilu
import numpy as np
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
THESIS = os.environ.get("THESIS_ROOT", os.path.join(REPO, "results", "reference"))
CODE = os.path.expanduser(os.environ.get("BSC_CV_ROOT", "~/code/bsc-cv"))
spec = ilu.spec_from_file_location("stage3_tau_eval", os.path.join(CODE, "scripts", "stage3_tau_eval.py"))
te = ilu.module_from_spec(spec); spec.loader.exec_module(te)          # probe set + COCO_CLASSES
REF = os.path.join(THESIS, "stages_experiments", "stage3_indexing_measurements", "stage3_tau_eval.json")
OUT = os.path.join(THESIS, "stages_experiments", "revision", "tau_cv.json")
TAUS = [round(x, 3) for x in np.arange(0.0, 0.901, 0.025)]

def embed(model, texts):
    v = np.array(list(model.embed(list(texts))), dtype="float32")
    return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-12)

def counts(smax, best, tgt, is_iv, tau):
    acc = smax > tau
    tp = int(np.sum(acc & is_iv & (best == tgt)))
    fpw = int(np.sum(acc & is_iv & (best != tgt)))
    fn = int(np.sum(~acc & is_iv))
    fpo = int(np.sum(acc & ~is_iv))
    tn = int(np.sum(~acc & ~is_iv))
    return np.array([tp, fpw, fn, fpo, tn])

def metrics(c, n_iv, n_oov):
    tp, fpw, fn, fpo, tn = c
    p = tp / (tp + fpw + fpo) if (tp + fpw + fpo) else 0.0
    r = tp / n_iv if n_iv else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return dict(precision=p, recall=r, f1=f1, oov_reject_rate=(tn / n_oov if n_oov else 0.0))

def tune(smax, best, tgt, is_iv):
    n_iv, n_oov = int(is_iv.sum()), int((~is_iv).sum())
    f1s = [metrics(counts(smax, best, tgt, is_iv, t), n_iv, n_oov)["f1"] for t in TAUS]
    return TAUS[int(np.argmax(f1s))]          # first maximum == original max(rows, key=f1)

def main():
    from fastembed import TextEmbedding
    m = TextEmbedding(model_name=te.MODEL)
    cls = embed(m, te.COCO_CLASSES)
    q = [x for x, _ in te.IN_VOCAB] + list(te.OOV)
    tgt = np.array([te.COCO_CLASSES.index(t) for _, t in te.IN_VOCAB] + [-1] * len(te.OOV))
    is_iv = np.array([True] * len(te.IN_VOCAB) + [False] * len(te.OOV))
    sims = embed(m, q) @ cls.T
    best, smax = sims.argmax(1), sims.max(1)
    n_iv, n_oov = int(is_iv.sum()), int((~is_iv).sum())

    # fidelity gate vs stored in-sample result
    t_in = tune(smax, best, tgt, is_iv)
    ins = metrics(counts(smax, best, tgt, is_iv, t_in), n_iv, n_oov)
    ref = json.load(open(REF))["tau_star"]
    fid = (abs(t_in - ref["tau"]) < 1e-9 and all(abs(round(ins[k], 4) - ref[k]) < 1e-4
           for k in ("precision", "recall", "f1", "oov_reject_rate")))
    print("in-sample", t_in, {k: round(v, 4) for k, v in ins.items()}, "fidelity", fid)
    assert fid, "in-sample sweep does not reproduce stage3_tau_eval.json -> abort"

    # CV-1 leave-one-out
    n = len(q); loo = np.zeros(5, int); taus_loo = []
    for i in range(n):
        tr = np.ones(n, bool); tr[i] = False
        t = tune(smax[tr], best[tr], tgt[tr], is_iv[tr]); taus_loo.append(t)
        loo += counts(smax[~tr], best[~tr], tgt[~tr], is_iv[~tr], t)
    loo_m = metrics(loo, n_iv, n_oov)

    # CV-2 stratified 2-fold x 200
    rng = np.random.default_rng(42); reps = []; taus_2f = []
    iv_idx, oov_idx = np.where(is_iv)[0], np.where(~is_iv)[0]
    for _ in range(200):
        a = rng.permutation(iv_idx); b = rng.permutation(oov_idx)
        folds = [np.concatenate([a[: len(a) // 2], b[: len(b) // 2]]),
                 np.concatenate([a[len(a) // 2:], b[len(b) // 2:]])]
        c = np.zeros(5, int)
        for k in (0, 1):
            te_m = np.zeros(n, bool); te_m[folds[k]] = True; tr = ~te_m
            t = tune(smax[tr], best[tr], tgt[tr], is_iv[tr]); taus_2f.append(t)
            c += counts(smax[te_m], best[te_m], tgt[te_m], is_iv[te_m], t)
        reps.append(metrics(c, n_iv, n_oov))
    agg = {k: dict(median=float(np.median([r[k] for r in reps])),
                   p2_5=float(np.percentile([r[k] for r in reps], 2.5)),
                   p97_5=float(np.percentile([r[k] for r in reps], 97.5))) for k in reps[0]}
    out = dict(generated=datetime.datetime.now().isoformat(), script="scripts/revision/eval_tau_cv.py",
               model=te.MODEL, n_in_vocab=n_iv, n_oov=n_oov, tau_grid=[TAUS[0], TAUS[-1], 0.025],
               in_sample=dict(tau=t_in, **{k: round(v, 4) for k, v in ins.items()}), fidelity_ok=bool(fid),
               loo=dict(**{k: round(v, 4) for k, v in loo_m.items()}, counts=dict(zip(["tp", "fp_wrong", "fn", "fp_oov", "tn"], map(int, loo))),
                        tau_selected=dict(min=min(taus_loo), max=max(taus_loo),
                                          share_equal_in_sample=round(float(np.mean(np.array(taus_loo) == t_in)), 4))),
               stratified_2fold_x200=dict(seed=42, **{k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in agg.items()},
                                          tau_selected=dict(min=min(taus_2f), max=max(taus_2f),
                                                            median=float(np.median(taus_2f)))))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT, "w"), indent=2)
    print(json.dumps(out, indent=1))

if __name__ == "__main__":
    main()
