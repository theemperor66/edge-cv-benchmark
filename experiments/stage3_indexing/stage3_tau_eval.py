#!/usr/bin/env python3
"""
Stage-3 Retrieval-Qualitaet: empirische Kalibrierung des Reject-
Schwellwerts tau + Precision@k.

Ergaenzt Indexierungs-Overhead und Query-Latenz um die Retrieval-Guete
(P@k, tau-Kalibrierung).

Faithful: SAME embedding model as Stage 3 (fastembed BAAI/bge-small-en-v1.5,
384-D) and SAME vocabulary (the 80 COCO class names from edgebench.models.base, i.e.
exactly what the detection->indexing pipeline embeds). SAME tau rule as the
thesis: a query q is assigned to argmax_c cos(e(q),e(c)) only if that max
cosine exceeds tau, else rejected as out-of-vocabulary.

The only constructed artifact is a transparent labelled *probe set*: in-vocab
queries are natural paraphrases/synonyms with a known target COCO class;
out-of-vocab (OOV) queries are terms with no COCO class (expected: reject).
This is an evaluation set, not fabricated results -- it is fully listed here.
Accuracy/embeddings are hardware-independent -> valid off-Pi (the Pi embedding
latency in the thesis stays untouched).
"""
import os, sys, json, csv, datetime
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT); os.chdir(ROOT)
os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")
try:
    import certifi as _cf
    os.environ.setdefault("SSL_CERT_FILE", _cf.where())
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
except Exception:
    pass
from edgebench.models.base import COCO_CLASSES

MODEL = "BAAI/bge-small-en-v1.5"
OUT_DIR = "results/stage3"

# ---- transparent labelled probe set -----------------------------------------
# in-vocab: (query, target COCO class). target MUST be an exact COCO_CLASSES str.
IN_VOCAB = [
    ("a pedestrian walking on the street", "person"),
    ("a human being", "person"),
    ("automobile", "car"),
    ("a parked sedan", "car"),
    ("a bike leaning on a wall", "bicycle"),
    ("a motorbike", "motorcycle"),
    ("an aeroplane in the sky", "airplane"),
    ("a passenger jet", "airplane"),
    ("a city bus", "bus"),
    ("a freight lorry", "truck"),
    ("a sailing boat", "boat"),
    ("traffic signal lights", "traffic light"),
    ("a wooden park bench", "bench"),
    ("a small songbird", "bird"),
    ("a domestic kitten", "cat"),
    ("a puppy dog", "dog"),
    ("a galloping horse", "horse"),
    ("a flock of sheep", "sheep"),
    ("a dairy cow", "cow"),
    ("an elephant in the savanna", "elephant"),
    ("a grizzly bear", "bear"),
    ("a striped zebra", "zebra"),
    ("a tall giraffe", "giraffe"),
    ("a backpack rucksack", "backpack"),
    ("an open umbrella in the rain", "umbrella"),
    ("a leather handbag", "handbag"),
    ("a silk necktie", "tie"),
    ("a travel suitcase", "suitcase"),
    ("a flying frisbee disc", "frisbee"),
    ("a pair of skis", "skis"),
    ("a snowboard", "snowboard"),
    ("a sports ball football", "sports ball"),
    ("a flying kite", "kite"),
    ("a baseball bat", "baseball bat"),
    ("a skateboard", "skateboard"),
    ("a surfboard on the beach", "surfboard"),
    ("a tennis racquet", "tennis racket"),
    ("a glass bottle", "bottle"),
    ("a glass of wine", "wine glass"),
    ("a coffee mug", "cup"),
    ("a dinner fork", "fork"),
    ("a kitchen knife", "knife"),
    ("a soup spoon", "spoon"),
    ("a mixing bowl", "bowl"),
    ("a ripe banana", "banana"),
    ("a red apple", "apple"),
    ("a ham sandwich", "sandwich"),
    ("an orange fruit", "orange"),
    ("broccoli florets", "broccoli"),
    ("a carrot", "carrot"),
    ("a hot dog sausage", "hot dog"),
    ("a slice of pizza", "pizza"),
    ("a glazed donut", "donut"),
    ("a birthday cake", "cake"),
    ("an armchair", "chair"),
    ("a comfortable settee", "couch"),
    ("a potted houseplant", "potted plant"),
    ("a double bed", "bed"),
    ("a dining table", "dining table"),
    ("a flush toilet", "toilet"),
    ("a flat-screen television", "tv"),
    ("a laptop computer", "laptop"),
    ("a computer mouse", "mouse"),
    ("a remote control", "remote"),
    ("a computer keyboard", "keyboard"),
    ("a mobile phone", "cell phone"),
    ("a microwave oven", "microwave"),
    ("a kitchen oven", "oven"),
    ("a bread toaster", "toaster"),
    ("a kitchen sink", "sink"),
    ("a refrigerator fridge", "refrigerator"),
    ("a hardcover book", "book"),
    ("a wall clock", "clock"),
    ("a flower vase", "vase"),
    ("a pair of scissors", "scissors"),
    ("a plush teddy bear", "teddy bear"),
    ("a hair dryer", "hair drier"),
    ("a toothbrush", "toothbrush"),
]
OOV = [
    "volcano", "galaxy", "philosophy", "thunderstorm", "glacier", "economics",
    "helicopter", "tractor", "camel", "piano", "guitar", "mountain range",
    "river delta", "planet mars", "molecule", "democracy", "poetry",
    "spreadsheet software", "violin", "saxophone", "blockchain", "kangaroo",
    "penguin", "octopus", "waterfall", "desert dune", "constellation",
    "calculus", "submarine", "windmill", "lighthouse", "cathedral",
    "telescope", "microscope", "stethoscope", "chandelier",
]

def log(*a): print(f"[{datetime.datetime.now():%H:%M:%S}]", *a, flush=True)

def main():
    # sanity: every in-vocab target must be a real COCO class
    bad = sorted({t for _, t in IN_VOCAB if t not in COCO_CLASSES})
    assert not bad, f"in-vocab targets not in COCO_CLASSES: {bad}"
    # sanity: no OOV term equals a COCO class
    clash = sorted(set(OOV) & set(COCO_CLASSES))
    assert not clash, f"OOV clashes with COCO class: {clash}"

    log(f"loading fastembed {MODEL} ...")
    from fastembed import TextEmbedding
    emb = TextEmbedding(model_name=MODEL)

    def embed(texts):
        v = np.array(list(emb.embed(list(texts))), dtype="float32")
        v /= (np.linalg.norm(v, axis=1, keepdims=True) + 1e-12)
        return v

    cls_emb = embed(COCO_CLASSES)                       # (80,384)
    iv_q = [q for q, _ in IN_VOCAB]; iv_t = [t for _, t in IN_VOCAB]
    iv_emb = embed(iv_q); oov_emb = embed(OOV)
    log(f"  classes={len(COCO_CLASSES)} in_vocab={len(iv_q)} oov={len(OOV)} dim={cls_emb.shape[1]}")

    iv_sims = iv_emb @ cls_emb.T            # (Nq,80) cosine (unit vectors)
    oov_sims = oov_emb @ cls_emb.T
    iv_best = iv_sims.argmax(1); iv_smax = iv_sims.max(1)
    oov_smax = oov_sims.max(1)
    tgt_idx = np.array([COCO_CLASSES.index(t) for t in iv_t])

    # tau-independent retrieval quality (pure ranking): P@k
    order = np.argsort(-iv_sims, axis=1)
    pat = {k: float(np.mean([tgt_idx[i] in order[i, :k] for i in range(len(iv_q))]))
           for k in (1, 3, 5)}
    log(f"  P@1={pat[1]:.4f} P@3={pat[3]:.4f} P@5={pat[5]:.4f} (tau-unabhaengig)")

    rows = []
    taus = [round(x, 3) for x in np.arange(0.0, 0.901, 0.025)]
    for tau in taus:
        iv_acc = iv_smax > tau                       # accepted
        tp = int(np.sum(iv_acc & (iv_best == tgt_idx)))
        fp_wrong = int(np.sum(iv_acc & (iv_best != tgt_idx)))
        fn = int(np.sum(~iv_acc))                     # in-vocab rejected
        fp_oov = int(np.sum(oov_smax > tau))          # OOV wrongly accepted
        tn = len(OOV) - fp_oov
        prec = tp / (tp + fp_wrong + fp_oov) if (tp + fp_wrong + fp_oov) else 0.0
        rec = tp / len(IN_VOCAB)
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        oov_rej = tn / len(OOV)
        rows.append(dict(tau=tau, precision=round(prec, 4), recall=round(rec, 4),
                         f1=round(f1, 4), oov_reject_rate=round(oov_rej, 4),
                         tp=tp, fp_wrong=fp_wrong, fp_oov=fp_oov, fn=fn, tn=tn))
    best = max(rows, key=lambda r: r["f1"])
    log(f"  F1-optimal tau*={best['tau']}  P={best['precision']:.3f} "
        f"R={best['recall']:.3f} F1={best['f1']:.3f} OOV-rej={best['oov_reject_rate']:.3f}")

    os.makedirs(OUT_DIR, exist_ok=True)
    out = dict(model=MODEL, dim=int(cls_emb.shape[1]),
               n_classes=len(COCO_CLASSES), n_in_vocab=len(IN_VOCAB),
               n_oov=len(OOV), precision_at_k=pat,
               tau_sweep=rows, tau_star=best,
               in_vocab_probe=IN_VOCAB, oov_probe=OOV,
               note="off-Pi; accuracy/embeddings hardware-independent; "
                    "Pi embedding latency unchanged",
               timestamp=datetime.datetime.now().isoformat())
    json.dump(out, open(os.path.join(OUT_DIR, "stage3_tau_eval.json"), "w"), indent=2)
    with open(os.path.join(OUT_DIR, "stage3_tau_sweep.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    log(f"DONE -> {OUT_DIR}/stage3_tau_eval.json + stage3_tau_sweep.csv")

if __name__ == "__main__":
    main()
