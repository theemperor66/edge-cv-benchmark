#!/usr/bin/env python3
"""Pi-5 CPU latency of the CLIP ViT-B/32 image encoder per object crop .

Purpose: replace the *estimate* in design decision (i) ("visual embedding per object would cost
hundreds of ms on the Pi CPU") by a measurement. Runs on the Raspberry Pi 5 (Sec. 4.3 and 5.3.4 of the thesis).

Protocol (mirrors the Orin CLIP benchmark orin_clip_bench.py, minus GPU specifics):
  * model: same HF checkpoint as on the Orin (default openai/clip-vit-base-patch32), FP32, CPU,
    torch threads = 4 (Pi 5 has 4 cores), torch.inference_mode
  * input: real object crops (>= 40x40 px) from COCO val2017 images detected by YOLOv8s (conf 0.35),
    falls back to deterministic random crops of the images if ultralytics is unavailable (seed 42)
  * components: image embed batch=1 (ms/object), image embed batch=8 and batch=32 (ms/object),
    text embed (ms/query, 'a person wearing a red shirt')
  * per component: warm-up 5 calls, then a duration-based loop (default 20 s), repeated --reps times
  * output: per-rep CSV + printed mean, median, p95 and t-based 95 % CI over reps
Governor: set 'performance' before the run (python3 scripts/set_cpu_governor.py performance) and
record it with --governor; the script logs the governor and CPU temperature it observes.

Run (on the Pi, inside the thesis conda env):
  pip install transformers pillow   # torch already present
  python3 pi_clip_latency.py --images ~/datasets/coco/val2017 --reps 5 --duration 20 \
          --out results/pi_clip_latency.csv
"""
import argparse, csv, glob, os, statistics, time, datetime, random

TCRIT = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262}

def read(path, default="n/a"):
    try:
        return open(path).read().strip()
    except Exception:
        return default

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", default="openai/clip-vit-base-patch32")
    ap.add_argument("--images", required=True, help="directory with COCO val2017 *.jpg")
    ap.add_argument("--n-crops", type=int, default=64)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--duration", type=float, default=20.0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--components", default="img_embed_b1,img_embed_b8,img_embed_b32,text_embed")
    ap.add_argument("--out", default="pi_clip_latency.csv")
    a = ap.parse_args()

    import numpy as np, torch
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor
    torch.set_num_threads(a.threads)
    random.seed(42); np.random.seed(42)
    clip = CLIPModel.from_pretrained(a.clip).eval()
    proc = CLIPProcessor.from_pretrained(a.clip, use_fast=False)

    paths = sorted(glob.glob(os.path.join(os.path.expanduser(a.images), "*.jpg")))[:200]
    crops = []
    try:
        from ultralytics import YOLO
        det = YOLO("yolov8s.pt")
        for p in paths:
            im = Image.open(p).convert("RGB")
            r = det.predict(np.array(im)[:, :, ::-1], imgsz=640, conf=0.35, verbose=False)[0]
            for b in r.boxes:
                x1, y1, x2, y2 = (int(v) for v in b.xyxy[0].tolist())
                if (x2 - x1) >= 40 and (y2 - y1) >= 40:
                    crops.append(im.crop((x1, y1, x2, y2)))
                if len(crops) >= a.n_crops: break
            if len(crops) >= a.n_crops: break
        crop_src = "yolov8s detections (conf 0.35, >=40 px)"
    except Exception as e:
        rng = random.Random(42)
        for p in paths:
            im = Image.open(p).convert("RGB"); w, h = im.size
            cw, ch = rng.randint(64, max(65, w // 2)), rng.randint(64, max(65, h // 2))
            x, y = rng.randint(0, max(0, w - cw)), rng.randint(0, max(0, h - ch))
            crops.append(im.crop((x, y, x + cw, y + ch)))
            if len(crops) >= a.n_crops: break
        crop_src = f"random crops (seed 42; ultralytics unavailable: {e})"
    assert len(crops) >= 32, "need >= 32 crops"

    @torch.inference_mode()
    def emb_img(imgs):
        return clip.get_image_features(**proc(images=imgs, return_tensors="pt"))
    @torch.inference_mode()
    def emb_txt(t):
        return clip.get_text_features(**proc(text=t, return_tensors="pt", padding=True))

    comps = [("img_embed_b1", lambda: emb_img(crops[:1]), 1),
             ("img_embed_b8", lambda: emb_img(crops[:8]), 8),
             ("img_embed_b32", lambda: emb_img(crops[:32]), 32),
             ("text_embed", lambda: emb_txt(["a person wearing a red shirt"]), 1)]
    comps = [c for c in comps if c[0] in a.components.split(",")]
    meta = dict(timestamp=datetime.datetime.now().isoformat(), model=a.clip, threads=a.threads, crops=crop_src,
                governor=read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
                kernel=os.uname().release, torch=torch.__version__)
    print("[meta]", meta)
    rows = []
    for name, fn, per_call in comps:
        for _ in range(a.warmup): fn()
        for rep in range(a.reps):
            lat = []; t_end = time.perf_counter() + a.duration
            while time.perf_counter() < t_end:
                t0 = time.perf_counter(); fn(); lat.append((time.perf_counter() - t0) * 1000.0)
            lat.sort()
            rows.append(dict(component=name, rep=rep, calls=len(lat), items_per_call=per_call,
                             mean_ms_per_item=statistics.mean(lat) / per_call,
                             median_ms_per_item=statistics.median(lat) / per_call,
                             p95_ms_per_item=lat[int(0.95 * (len(lat) - 1))] / per_call,
                             t_end_unix=time.time(), temp_c=int(read("/sys/class/thermal/thermal_zone0/temp", "0")) / 1000.0, **meta))
            print(name, rep, f"{rows[-1]['mean_ms_per_item']:.1f} ms/item", f"({len(lat)} calls)")
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    for name, _, _ in comps:
        x = [r["mean_ms_per_item"] for r in rows if r["component"] == name]
        m = statistics.mean(x); n = len(x)
        h = TCRIT.get(n, 2.0) * statistics.stdev(x) / n ** 0.5 if n > 1 else float("nan")
        print(f"[summary] {name}: mean {m:.1f} ms/item, 95% CI [{m-h:.1f}; {m+h:.1f}] over {n} reps")

if __name__ == "__main__":
    main()
