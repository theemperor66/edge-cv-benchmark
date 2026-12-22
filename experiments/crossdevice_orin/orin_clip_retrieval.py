#!/usr/bin/env python3
"""
Quantitative retrieval-accuracy evaluation of the on-Orin visual CLIP index
against COCO val2017 ground truth.

The thesis Stage-3b feasibility demo built a CLIP visual index (7070 YOLOv8s
object crops from 2000 COCO-val2017 images, 512-d, persisted as embeddings.npy +
meta.json). This script turns that demo into a *measured* result:

  1. Each detected crop is labelled with its TRUE COCO class by IoU-matching its
     box to the ground-truth annotations of its image (IoU>=tau -> that class;
     else "background", i.e. a detector false positive -- kept in the index as
     realistic retrieval noise).
  2. For every COCO class with enough instances, the text query "a photo of a
     <class>" is embedded by the same CLIP text encoder and all 7070 crops are
     ranked by cosine similarity.
  3. Per-class Average Precision (full-ranking), Precision@k and Recall@k are
     computed; the macro-mean over classes is the retrieval mAP / P@k.

Also re-renders top-10 montages for a fixed ATTRIBUTE query set (colour/clothing)
so the attribute-granularity precision@10 can be adjudicated visually.

Everything runs on the target device (Jetson Orin Nano): the embeddings were
produced on-device, the text encoder runs on-device, the metric is deterministic.
"""
import argparse, csv, json, re
from pathlib import Path


def iou_xyxy(a, boxes):
    # a: [4] xyxy ; boxes: [M,4] xyxy  -> [M]
    import numpy as np
    if len(boxes) == 0:
        return np.zeros((0,), dtype=np.float32)
    x1 = np.maximum(a[0], boxes[:, 0]); y1 = np.maximum(a[1], boxes[:, 1])
    x2 = np.minimum(a[2], boxes[:, 2]); y2 = np.minimum(a[3], boxes[:, 3])
    iw = np.clip(x2 - x1, 0, None); ih = np.clip(y2 - y1, 0, None)
    inter = iw * ih
    aa = max(0.0, (a[2] - a[0])) * max(0.0, (a[3] - a[1]))
    ab = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    union = aa + ab - inter + 1e-9
    return inter / union


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default=str(Path.home() / "bench/results/clip_search2k"))
    ap.add_argument("--ann", default=str(Path.home() / "bench/instances_val2k.json"))
    ap.add_argument("--images", default=str(Path.home() / "bench/coco_val2k"))
    ap.add_argument("--clip", default="openai/clip-vit-base-patch32")
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--min-rel", type=int, default=10)   # min GT crops to evaluate a class
    ap.add_argument("--out", default=str(Path.home() / "bench/results/clip_retrieval"))
    ap.add_argument("--attr", default=(
        "a red car|a blue car|a white truck|a yellow bus|a black dog|"
        "a person wearing a red shirt|a red umbrella|a black and white cat"))
    args = ap.parse_args()

    import numpy as np, torch
    from transformers import CLIPModel, CLIPProcessor

    outd = Path(args.out).expanduser(); outd.mkdir(parents=True, exist_ok=True)
    idx = Path(args.index).expanduser()
    emb = np.load(idx / "embeddings.npy").astype(np.float32)         # [N,512] normalized
    emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9)  # ensure unit norm
    meta = json.load(open(idx / "meta.json"))
    N = len(meta); assert emb.shape[0] == N, (emb.shape, N)
    print(f"[load] {N} crops, dim={emb.shape[1]}")

    # ---- ground-truth label assignment via IoU matching ----
    A = json.load(open(Path(args.ann).expanduser()))
    catname = {c["id"]: c["name"] for c in A["categories"]}
    fname2id = {im["file_name"]: im["id"] for im in A["images"]}
    gt = {}  # image_id -> (boxes_xyxy [M,4], names [M])
    from collections import defaultdict
    tmp = defaultdict(list)
    for an in A["annotations"]:
        x, y, w, h = an["bbox"]
        tmp[an["image_id"]].append((x, y, x + w, y + h, catname[an["category_id"]]))
    for iid, lst in tmp.items():
        boxes = np.array([[b[0], b[1], b[2], b[3]] for b in lst], dtype=np.float32)
        names = [b[4] for b in lst]
        gt[iid] = (boxes, names)

    true_label = []
    matched = 0
    for m in meta:
        iid = fname2id.get(m["img"])
        lab = "background"
        if iid is not None and iid in gt:
            boxes, names = gt[iid]
            ious = iou_xyxy(np.array(m["box"], dtype=np.float32), boxes)
            if len(ious) and ious.max() >= args.iou:
                lab = names[int(ious.argmax())]; matched += 1
        true_label.append(lab)
    true_label = np.array(true_label, dtype=object)
    n_bg = int((true_label == "background").sum())
    print(f"[label] matched {matched}/{N} crops to GT (IoU>={args.iou}); "
          f"{n_bg} background/false-positive crops kept in index")

    # ---- class query set ----
    from collections import Counter
    cnt = Counter(true_label[true_label != "background"])
    classes = sorted([c for c, n in cnt.items() if n >= args.min_rel])
    print(f"[query] {len(classes)} classes with >= {args.min_rel} GT crops "
          f"(of {len(cnt)} present)")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    clip = CLIPModel.from_pretrained(args.clip).eval().to(device)
    proc = CLIPProcessor.from_pretrained(args.clip, use_fast=False)

    @torch.inference_mode()
    def embed_text(texts):
        inp = proc(text=texts, return_tensors="pt", padding=True).to(device)
        f = clip.get_text_features(**inp)
        f = torch.nn.functional.normalize(f, dim=-1)
        return f.cpu().numpy().astype(np.float32)

    prompts = [f"a photo of a {c}" for c in classes]
    T = embed_text(prompts)                  # [Q,512]
    S = emb @ T.T                            # [N,Q] cosine
    embt = torch.from_numpy(emb)

    def metrics_for(scores, relevant):
        order = np.argsort(-scores)
        rel = relevant[order].astype(np.float32)
        n_rel = float(rel.sum())
        cum = np.cumsum(rel)
        ranks = np.arange(1, len(rel) + 1)
        prec = cum / ranks
        ap = float((prec * rel).sum() / n_rel) if n_rel > 0 else float("nan")
        def P(k): return float(cum[k - 1] / k)
        def R(k): return float(cum[k - 1] / n_rel) if n_rel > 0 else float("nan")
        return ap, P(1), P(5), P(10), R(10), R(100), int(n_rel)

    rows = []
    for j, c in enumerate(classes):
        relevant = (true_label == c)
        ap, p1, p5, p10, r10, r100, n_rel = metrics_for(S[:, j], relevant)
        rows.append({"class": c, "n_rel": n_rel, "AP": round(ap, 4),
                     "P@1": round(p1, 4), "P@5": round(p5, 4), "P@10": round(p10, 4),
                     "R@10": round(r10, 4), "R@100": round(r100, 4)})

    def mean(key): return float(np.mean([r[key] for r in rows]))
    # instance-weighted ("micro-ish") AP too
    w = np.array([r["n_rel"] for r in rows], dtype=np.float64); w /= w.sum()
    wAP = float(np.sum(w * np.array([r["AP"] for r in rows])))
    summary = {
        "n_crops": N, "n_matched": matched, "n_background": n_bg,
        "iou_thresh": args.iou, "min_rel": args.min_rel,
        "n_classes_eval": len(classes),
        "mAP_macro": round(mean("AP"), 4),
        "mAP_weighted": round(wAP, 4),
        "meanP@1": round(mean("P@1"), 4),
        "meanP@5": round(mean("P@5"), 4),
        "meanP@10": round(mean("P@10"), 4),
        "meanR@10": round(mean("R@10"), 4),
        "clip": args.clip, "prompt": "a photo of a <class>",
    }
    rows.sort(key=lambda r: -r["AP"])
    with open(outd / "retrieval_classmetrics.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys())); wr.writeheader(); wr.writerows(rows)
    json.dump(summary, open(outd / "retrieval_summary.json", "w"), indent=2)
    print("\n[SUMMARY]", json.dumps(summary, indent=2))
    print("\n[top classes by AP]")
    for r in rows[:12]:
        print(f"   {r['class']:<16} n={r['n_rel']:<5} AP={r['AP']:.3f} P@5={r['P@5']:.2f} P@10={r['P@10']:.2f}")
    print("[bottom classes by AP]")
    for r in rows[-8:]:
        print(f"   {r['class']:<16} n={r['n_rel']:<5} AP={r['AP']:.3f} P@5={r['P@5']:.2f} P@10={r['P@10']:.2f}")

    # ---- attribute queries: top-10 montages for visual adjudication ----
    import cv2
    from PIL import Image, ImageDraw, ImageFont
    attrs = [a.strip() for a in args.attr.split("|") if a.strip()]
    Ta = embed_text(attrs)
    Sa = emb @ Ta.T
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 14)
    except Exception:
        font = ImageFont.load_default()
    arows = []
    imgdir = Path(args.images).expanduser()
    cache = {}
    def load_rgb(name):
        if name not in cache:
            im = cv2.imread(str(imgdir / name)); cache[name] = im
        return cache[name]
    for j, q in enumerate(attrs):
        order = np.argsort(-Sa[:, j])[:10]
        cell = 150
        mont = Image.new("RGB", (cell * 10, cell + 34), (255, 255, 255))
        d = ImageDraw.Draw(mont)
        d.text((6, 4), f'"{q}"  Top-10  (pred class shown; adjudicate colour/attribute)',
                fill=(0, 0, 0), font=font)
        for r, idx in enumerate(order):
            m = meta[idx]
            im = load_rgb(m["img"])
            x1, y1, x2, y2 = m["box"]
            crop = im[max(0, y1):y2, max(0, x1):x2]
            crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            th = Image.fromarray(crop).resize((cell - 6, cell - 6))
            mont.paste(th, (r * cell + 3, 30))
            d.text((r * cell + 5, 30), f"{r+1}.{m['cls']}", fill=(255, 255, 0), font=font)
            arows.append({"query": q, "rank": r + 1, "sim": round(float(Sa[idx, j]), 4),
                          "pred_cls": m["cls"], "true_cls": str(true_label[idx]),
                          "img": m["img"], "box": m["box"]})
        slug = re.sub(r"[^a-z0-9]+", "_", q.lower()).strip("_")
        mont.save(outd / f"attr_{slug}.png")
    with open(outd / "attr_topk.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["query", "rank", "sim", "pred_cls", "true_cls", "img", "box"])
        wr.writeheader(); wr.writerows(arows)
    print(f"\n[attr] {len(attrs)} attribute montages + attr_topk.csv -> {outd}")


if __name__ == "__main__":
    main()
