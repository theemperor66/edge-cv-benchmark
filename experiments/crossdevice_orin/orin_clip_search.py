#!/usr/bin/env python3
"""
Phase-3b (cross-device): on-Orin VISUAL embedding search over detected objects.

The thesis Stage 3 used class-LABEL text embeddings on the Pi (it could not afford per-object
visual embeddings on the CPU). This script realizes the richer pipeline the Pi had to forgo, on
the Jetson Orin Nano: YOLO detects objects -> each crop is embedded by CLIP (shared image-text
space) on the GPU -> free-text queries ("a red car", "a person in a red shirt") are embedded by
the CLIP text encoder and matched by cosine similarity. This enables INSTANCE/ATTRIBUTE-level
retrieval (colour, clothing) beyond the class vocabulary.

Measures: per-object CLIP image-embed latency (single + batched), text-embed latency, retrieval
latency, and tegrastats VDD_IN power during indexing. Saves a top-k montage per query for
qualitative verification.
"""
import argparse, csv, os, re, statistics, subprocess, threading, time
from pathlib import Path
from datetime import datetime

RAILS = ["VDD_IN", "VDD_CPU_GPU_CV", "VDD_SOC"]
RAIL_RE = {r: re.compile(r + r"\s+(\d+)mW") for r in RAILS}


class TegraSampler(threading.Thread):
    def __init__(self, interval_ms=50):
        super().__init__(daemon=True)
        self.interval_ms = interval_ms; self.samples = []; self.proc = None
        self._stop = threading.Event()
    def run(self):
        self.proc = subprocess.Popen(["tegrastats", "--interval", str(self.interval_ms)],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
        for line in self.proc.stdout:
            if self._stop.is_set(): break
            if not RAIL_RE["VDD_IN"].search(line): continue
            rec = {}
            for r in RAILS:
                m = RAIL_RE[r].search(line); rec[r] = int(m.group(1)) if m else 0
            self.samples.append((time.time(), rec))
    def stop(self):
        self._stop.set()
        if self.proc:
            try: self.proc.terminate(); self.proc.wait(timeout=2)
            except Exception:
                try: self.proc.kill()
                except Exception: pass
    def mean_w(self, t0, t1):
        sel = [rec for (t, rec) in self.samples if t0 <= t <= t1]
        if not sel: return None
        n = len(sel)
        out = {r: sum(s[r] for s in sel) / n / 1000.0 for r in RAILS}; out["n"] = n
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default=str(Path.home() / "bench/coco128/images/train2017"))
    ap.add_argument("--det-engine", default=str(Path.home() / "bench/engines/yolov8s_fp32.engine"))
    ap.add_argument("--clip", default="openai/clip-vit-base-patch32")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--max-images", type=int, default=0)  # 0 = all
    ap.add_argument("--min-box", type=int, default=40)     # min crop side (px)
    ap.add_argument("--topk", type=int, default=6)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--out", default=str(Path.home() / "bench/results/clip_search"))
    ap.add_argument("--queries", default="a red car|a person wearing a red shirt|a blue car|a dog|a person riding a bicycle|a white truck|a yellow bus|a black dog")
    ap.add_argument("--hero", default="a red car|a blue car|a person wearing a red shirt")
    args = ap.parse_args()

    os.environ.setdefault("YOLO_VERBOSE", "False")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    import cv2, numpy as np, torch
    from PIL import Image
    from ultralytics import YOLO
    from transformers import CLIPModel, CLIPProcessor

    outd = Path(args.out).expanduser(); outd.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    det = YOLO(args.det_engine, task="detect")
    clip = CLIPModel.from_pretrained(args.clip).eval().to(device)
    proc = CLIPProcessor.from_pretrained(args.clip, use_fast=False)
    names = det.names

    paths = sorted(Path(args.images).expanduser().glob("*.jpg"))
    if args.max_images: paths = paths[: args.max_images]

    # ---- index build: detect -> crop ----
    crops, meta = [], []   # crops: PIL images; meta: dict(img, cls, conf, box)
    t_det0 = time.time()
    for p in paths:
        im = cv2.imread(str(p))
        if im is None: continue
        res = det.predict(im, imgsz=640, conf=args.conf, device=0, verbose=False)[0]
        rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        for b in res.boxes:
            x1, y1, x2, y2 = (int(v) for v in b.xyxy[0].tolist())
            if (x2 - x1) < args.min_box or (y2 - y1) < args.min_box: continue
            crop = rgb[max(0, y1):y2, max(0, x1):x2]
            if crop.size == 0: continue
            crops.append(Image.fromarray(crop))
            meta.append({"img": p.name, "cls": names[int(b.cls[0])],
                         "conf": round(float(b.conf[0]), 3), "box": [x1, y1, x2, y2]})
    t_det = time.time() - t_det0
    if not crops:
        raise SystemExit("no crops detected")
    print(f"[index] {len(paths)} images -> {len(crops)} object crops in {t_det:.1f}s (detect+crop)")

    # ---- CLIP image-embed all crops (batched), measure power + latency ----
    sampler = TegraSampler(); sampler.start(); time.sleep(1.0)
    tb0 = time.time(); time.sleep(5.0); tb1 = time.time()
    base = sampler.mean_w(tb0, tb1) or {r: 0.0 for r in RAILS}

    @torch.inference_mode()
    def embed_images(imgs):
        inp = proc(images=imgs, return_tensors="pt").to(device)
        feat = clip.get_image_features(**inp)
        return torch.nn.functional.normalize(feat, dim=-1)

    # warmup
    _ = embed_images(crops[: min(8, len(crops))]); torch.cuda.synchronize()
    # single-crop latency (per-object cost)
    single = []
    for c in crops[: min(64, len(crops))]:
        s = time.perf_counter(); _ = embed_images([c]); torch.cuda.synchronize()
        single.append((time.perf_counter() - s) * 1000.0)
    # batched embedding of the whole index
    embs = []
    t0 = time.time()
    for i in range(0, len(crops), args.batch):
        embs.append(embed_images(crops[i:i + args.batch]))
    torch.cuda.synchronize(); t_embed = time.time() - t0
    sampler.stop()
    emb = torch.cat(embs, 0)  # [N,512] normalized
    act = sampler.mean_w(t0, time.time()) or {r: 0.0 for r in RAILS}
    p_idle, p_act = base["VDD_IN"], act["VDD_IN"]
    p_comp = max(0.0, p_act - p_idle)

    per_crop_single = statistics.mean(single)
    batched_per_crop = t_embed / len(crops) * 1000.0
    print(f"[embed] CLIP image-embed: single {per_crop_single:.2f} ms/crop | "
          f"batched {batched_per_crop:.2f} ms/crop ({len(crops)/t_embed:.0f} crops/s) | "
          f"VDD_IN act {p_act:.2f}W comp {p_comp:.2f}W")

    # ---- text queries ----
    queries = [q.strip() for q in args.queries.split("|") if q.strip()]

    @torch.inference_mode()
    def embed_text(texts):
        inp = proc(text=texts, return_tensors="pt", padding=True).to(device)
        feat = clip.get_text_features(**inp)
        return torch.nn.functional.normalize(feat, dim=-1)

    _ = embed_text(["warmup"]); torch.cuda.synchronize()
    tt = []
    for q in queries:
        s = time.perf_counter(); _ = embed_text([q]); torch.cuda.synchronize()
        tt.append((time.perf_counter() - s) * 1000.0)
    t_text = statistics.mean(tt)

    from PIL import Image as PImage, ImageDraw, ImageFont
    hero = [h.strip() for h in args.hero.split("|") if h.strip()]
    hero_rows = []  # (query, [PIL crops])
    rows = []
    search_ms = []
    for q in queries:
        qe = embed_text([q])
        s = time.perf_counter()
        sims = (emb @ qe.T).squeeze(1)  # cosine (normalized)
        topv, topi = sims.topk(min(args.topk, len(crops)))
        torch.cuda.synchronize(); search_ms.append((time.perf_counter() - s) * 1000.0)
        topi = topi.tolist(); topv = topv.tolist()
        thumbs = [crops[idx].convert("RGB").resize((160, 160)) for idx in topi]
        W = 160 * len(thumbs)
        mont = PImage.new("RGB", (W, 180), (20, 20, 20))
        for j, th in enumerate(thumbs):
            mont.paste(th, (j * 160, 10))
        qslug = re.sub(r"[^a-z0-9]+", "_", q.lower()).strip("_")
        mont.save(outd / f"q_{qslug}.png")
        if q in hero:
            hero_rows.append((q, [crops[idx].convert("RGB").resize((200, 200)) for idx in topi[:5]]))
        print(f"\n[query] \"{q}\"  (search {search_ms[-1]:.2f} ms)")
        for r, (idx, v) in enumerate(zip(topi, topv), 1):
            m = meta[idx]
            print(f"   #{r}  sim={v:.3f}  {m['cls']:<14} {m['img']}  box={m['box']}")
            rows.append({"query": q, "rank": r, "sim": round(v, 4), **m})

    # ---- clean composite figure for the thesis (hero queries) ----
    if hero_rows:
        pad, lbl_h, cell = 8, 30, 200
        ncols = 5
        rowH = lbl_h + cell + pad
        figW = ncols * (cell + pad) + pad
        figH = len(hero_rows) * rowH + pad
        fig = PImage.new("RGB", (figW, figH), (255, 255, 255))
        d = ImageDraw.Draw(fig)
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
        except Exception:
            font = ImageFont.load_default()
        for ri, (q, ths) in enumerate(hero_rows):
            y0 = pad + ri * rowH
            d.text((pad, y0), f'Anfrage: „{q}“  →  Top-5', fill=(0, 0, 0), font=font)
            for ci, th in enumerate(ths):
                fig.paste(th, (pad + ci * (cell + pad), y0 + lbl_h))
        fig.save(outd / "clip_figure.png")
        print(f"[figure] composite saved -> {outd / 'clip_figure.png'}")

    # persist embeddings for reproducible re-querying
    import numpy as _np
    _np.save(outd / "embeddings.npy", emb.cpu().numpy())
    import json as _json
    (outd / "meta.json").write_text(_json.dumps(meta))

    # ---- persist ----
    with open(outd / "clip_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["query", "rank", "sim", "img", "cls", "conf", "box"])
        w.writeheader(); w.writerows(rows)
    summ = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "clip": args.clip, "n_images": len(paths), "n_crops": len(crops),
        "det_crop_s": round(t_det, 2),
        "img_embed_ms_single": round(per_crop_single, 2),
        "img_embed_ms_batched": round(batched_per_crop, 2),
        "img_embed_crops_per_s": round(len(crops) / t_embed, 1),
        "text_embed_ms": round(t_text, 2),
        "search_ms_mean": round(statistics.mean(search_ms), 3),
        "p_idle_w": round(p_idle, 2), "p_active_w": round(p_act, 2), "p_compute_w": round(p_comp, 2),
        "power_mode": "MAXN_SUPER",
    }
    with open(outd / "clip_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summ.keys())); w.writeheader(); w.writerow(summ)
    print(f"\n[summary] {summ}")
    print(f"[out] montages + csv -> {outd}")


if __name__ == "__main__":
    main()
