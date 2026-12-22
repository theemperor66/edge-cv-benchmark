#!/usr/bin/env python3
"""
High-quality (n-rep + 95% CI) benchmark of the Phase-3b CLIP visual-embedding search on Orin.

Mirrors the rigor of orin_bench.py for the four cost components of the visual-retrieval pipeline:
  1. CLIP image-embed, single object  (batch=1)   -> ms/object
  2. CLIP image-embed, batched        (batch=32)  -> ms/object + objects/s
  3. CLIP text-query embed                         -> ms
  4. vector search (cosine top-k over the real index) -> ms
Each component: warmup + duration-based measured loop, repeated --reps times; tegrastats VDD_IN
power synced per measured window, incremental P_compute = P_active - P_idle. One idle baseline.
Per-rep rows -> CSV; aggregate (mean +/- 95% CI, t-dist) printed.
"""
import argparse, csv, math, os, re, statistics, subprocess, threading, time
from pathlib import Path
from datetime import datetime

RAILS = ["VDD_IN", "VDD_CPU_GPU_CV", "VDD_SOC"]
RAIL_RE = {r: re.compile(r + r"\s+(\d+)mW") for r in RAILS}
TCRIT = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262}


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
    def mean_vdd_in(self, t0, t1):
        sel = [rec["VDD_IN"] for (t, rec) in self.samples if t0 <= t <= t1]
        return (sum(sel) / len(sel) / 1000.0) if sel else 0.0


def ci95(xs):
    if len(xs) < 2: return 0.0
    return TCRIT.get(len(xs), 2.776) * statistics.stdev(xs) / math.sqrt(len(xs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default=str(Path.home() / "bench/coco_val2k"))
    ap.add_argument("--det-engine", default=str(Path.home() / "bench/engines/yolov8s_fp32.engine"))
    ap.add_argument("--clip", default="openai/clip-vit-base-patch32")
    ap.add_argument("--embeddings", default=str(Path.home() / "bench/results/clip_search2k/embeddings.npy"))
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--duration", type=float, default=8.0)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--n-crops", type=int, default=64)
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--out", default=str(Path.home() / "bench/results/clip_bench.csv"))
    args = ap.parse_args()

    os.environ.setdefault("YOLO_VERBOSE", "False"); os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    import cv2, numpy as np, torch
    from PIL import Image
    from ultralytics import YOLO
    from transformers import CLIPModel, CLIPProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    clip = CLIPModel.from_pretrained(args.clip).eval().to(device)
    proc = CLIPProcessor.from_pretrained(args.clip, use_fast=False)

    # crop pool (real detected objects)
    det = YOLO(args.det_engine, task="detect")
    crops = []
    for p in sorted(Path(args.images).expanduser().glob("*.jpg")):
        im = cv2.imread(str(p))
        if im is None: continue
        r = det.predict(im, imgsz=640, conf=0.35, device=0, verbose=False)[0]
        rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        for b in r.boxes:
            x1, y1, x2, y2 = (int(v) for v in b.xyxy[0].tolist())
            if (x2 - x1) < 40 or (y2 - y1) < 40: continue
            c = rgb[max(0, y1):y2, max(0, x1):x2]
            if c.size: crops.append(Image.fromarray(c))
            if len(crops) >= args.n_crops: break
        if len(crops) >= args.n_crops: break
    if len(crops) < args.batch:
        raise SystemExit("not enough crops")
    print(f"[pool] {len(crops)} real object crops")

    # index for search (real persisted embeddings if available, else random)
    try:
        idx = torch.from_numpy(np.load(args.embeddings)).to(device).float()
        idx = torch.nn.functional.normalize(idx, dim=-1)
    except Exception:
        idx = torch.nn.functional.normalize(torch.randn(7070, 512, device=device), dim=-1)
    print(f"[index] {idx.shape[0]} vectors for search")

    @torch.inference_mode()
    def emb_img(imgs):
        inp = proc(images=imgs, return_tensors="pt").to(device)
        f = clip.get_image_features(**inp); torch.cuda.synchronize(); return f
    @torch.inference_mode()
    def emb_txt(t):
        inp = proc(text=t, return_tensors="pt", padding=True).to(device)
        f = clip.get_text_features(**inp); torch.cuda.synchronize(); return f
    qvec = torch.nn.functional.normalize(emb_txt(["a red car"]), dim=-1)
    def search():
        s = (idx @ qvec.T).squeeze(1); _ = s.topk(args.topk); torch.cuda.synchronize()

    single = [crops[0]]
    batchimgs = (crops * ((args.batch // len(crops)) + 1))[: args.batch]
    comps = [
        ("img_embed_single", lambda: emb_img(single), 1),
        ("img_embed_batch", lambda: emb_img(batchimgs), args.batch),
        ("text_embed", lambda: emb_txt(["a person wearing a red shirt"]), 1),
        ("vector_search", search, 1),
    ]

    sampler = TegraSampler(); sampler.start(); time.sleep(1.0)
    tb0 = time.time(); time.sleep(8.0); p_idle = sampler.mean_vdd_in(tb0, time.time())
    print(f"[idle] VDD_IN {p_idle:.2f} W")

    rows = []
    for name, fn, unit in comps:
        for _ in range(10): fn()  # warmup
        for rep in range(1, args.reps + 1):
            n = 0; t0 = time.time(); lat = []
            while True:
                s = time.perf_counter(); fn(); lat.append((time.perf_counter() - s) * 1000.0); n += 1
                if (time.time() - t0) >= args.duration and n >= 20: break
            t1 = time.time()
            p_act = sampler.mean_vdd_in(t0, t1)
            per_call = statistics.mean(lat)
            per_unit = per_call / unit
            thr = unit * n / (t1 - t0)
            rows.append({"comp": name, "rep": rep, "n": n,
                         "ms_per_call": round(per_call, 3), "ms_per_unit": round(per_unit, 3),
                         "p95_ms": round(sorted(lat)[min(len(lat) - 1, int(0.95 * len(lat)))], 3),
                         "units_per_s": round(thr, 1),
                         "p_active_w": round(p_act, 3), "p_compute_w": round(max(0.0, p_act - p_idle), 3)})
    sampler.stop()

    outp = Path(args.out).expanduser(); outp.parent.mkdir(parents=True, exist_ok=True)
    with open(outp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

    print(f"\n=== AGGREGATE (n={args.reps} reps, mean +/- 95% CI) === idle {p_idle:.2f} W")
    for name, _, unit in comps:
        rr = [r for r in rows if r["comp"] == name]
        mu = [r["ms_per_unit"] for r in rr]; thr = [r["units_per_s"] for r in rr]
        pc = [r["p_compute_w"] for r in rr]; pa = [r["p_active_w"] for r in rr]
        print(f"{name:18} {statistics.mean(mu):8.3f} +/- {ci95(mu):.3f} ms"
              + (f" | {statistics.mean(thr):7.1f} +/- {ci95(thr):.1f} u/s" if unit > 1 else " " * 22)
              + f" | P_comp {statistics.mean(pc):5.2f} +/- {ci95(pc):.2f} W (act {statistics.mean(pa):.2f})")
    print(f"[out] {outp}")


if __name__ == "__main__":
    main()
