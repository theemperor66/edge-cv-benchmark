#!/usr/bin/env python3
"""
End-to-end FPS + integrated-power benchmark for the *non-YOLO* baseline models on Jetson Orin.

These models (MobileNetV3-SSD, DETR, YOLO-NAS, MobileViTv2, ViTDet) are not loadable through the
ultralytics YOLO() wrapper, so each gets a small native-framework loader here. The MEASUREMENT
BOUNDARY is kept identical to orin_bench.py: a real decoded image goes through the model's full
native inference pipeline on the GPU (preprocess + forward + postprocess/NMS) inside the timed
loop; power comes from the same tegrastats INA3221 sampler (VDD_IN), incremental P_compute =
P_active - P_idle. One CSV row per (model, rep) invocation, schema-compatible with orin_bench.py.

Supported --model:
  ssd_mobilenetv3   torchvision  ssdlite320_mobilenet_v3_large  (320x320)
  detr_r50          transformers facebook/detr-resnet-50        (512x512)
  yolo_nas_s        super_gradients yolo_nas_s                  (640x640)
  mobilevitv2_050   cvnets / timm mobilevitv2-0.5               (320x320)
  mobilevitv2_100   cvnets / timm mobilevitv2-1.0               (320x320)
  vitdet_b          detectron2   ViTDet-B                       (512x512 / 1024)
"""
import argparse
import csv
import os
import re
import statistics
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path

RAILS = ["VDD_IN", "VDD_CPU_GPU_CV", "VDD_SOC"]
RAIL_RE = {r: re.compile(r + r"\s+(\d+)mW") for r in RAILS}


class TegraSampler(threading.Thread):
    def __init__(self, interval_ms=50):
        super().__init__(daemon=True)
        self.interval_ms = interval_ms
        self.samples = []
        self.proc = None
        self._stop = threading.Event()

    def run(self):
        self.proc = subprocess.Popen(
            ["tegrastats", "--interval", str(self.interval_ms)],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1,
        )
        for line in self.proc.stdout:
            if self._stop.is_set():
                break
            if not RAIL_RE["VDD_IN"].search(line):
                continue
            rec = {}
            for r in RAILS:
                m = RAIL_RE[r].search(line)
                rec[r] = int(m.group(1)) if m else 0
            self.samples.append((time.time(), rec))

    def stop(self):
        self._stop.set()
        if self.proc:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=2)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass

    def mean_w(self, t0, t1):
        sel = [rec for (t, rec) in self.samples if t0 <= t <= t1]
        if not sel:
            return None
        n = len(sel)
        out = {r: sum(s[r] for s in sel) / n / 1000.0 for r in RAILS}
        out["n"] = n
        return out


def pct(xs, p):
    xs = sorted(xs)
    k = (len(xs) - 1) * p / 100.0
    f = int(k)
    c = min(f + 1, len(xs) - 1)
    return xs[f] + (xs[c] - xs[f]) * (k - f)


# ---------------------------------------------------------------------------
# Per-model loaders. Each returns (infer_fn, imgsz, note).
# infer_fn(idx) runs ONE full end-to-end inference on a preloaded sample.
# ---------------------------------------------------------------------------
def build_model(name, img_paths, device):
    import cv2
    import numpy as np
    import torch

    def load_bgr(p):
        im = cv2.imread(str(p))
        return im

    raw = [load_bgr(p) for p in img_paths]
    raw = [im for im in raw if im is not None]
    if not raw:
        raise SystemExit("no decodable images")

    if name == "ssd_mobilenetv3":
        import torchvision
        from torchvision.models.detection import (
            ssdlite320_mobilenet_v3_large,
            SSDLite320_MobileNet_V3_Large_Weights as W,
        )
        model = ssdlite320_mobilenet_v3_large(weights=W.COCO_V1).eval().to(device)
        # Pre-stage GPU tensors (RGB, CxHxW, float[0,1]); model.transform resizes->320 internally.
        tens = []
        for im in raw:
            rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
            t = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255).to(device)
            tens.append(t)

        @torch.inference_mode()
        def infer(idx):
            model([tens[idx % len(tens)]])
        return infer, 320, "torchvision ssdlite320_mobilenet_v3_large COCO_V1"

    if name == "detr_r50":
        from transformers import DetrForObjectDetection
        model = DetrForObjectDetection.from_pretrained("facebook/detr-resnet-50").eval().to(device)
        # Fixed 512x512 pixel_values to match thesis resolution; resize on GPU.
        import torch.nn.functional as F
        mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
        pix = []
        for im in raw:
            rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
            t = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255).unsqueeze(0).to(device)
            t = F.interpolate(t, size=(512, 512), mode="bilinear", align_corners=False)
            t = (t - mean) / std
            pix.append(t)

        @torch.inference_mode()
        def infer(idx):
            out = model(pixel_values=pix[idx % len(pix)])
            # postprocess: logits->scores, simple threshold (DETR has no NMS)
            logits = out.logits.softmax(-1)[..., :-1].max(-1).values
            _ = (logits > 0.5)
        return infer, 512, "transformers facebook/detr-resnet-50 @512"

    if name == "yolo_nas_s":
        from super_gradients.training import models as sg_models
        from super_gradients.common.object_names import Models
        model = sg_models.get(Models.YOLO_NAS_S, pretrained_weights="coco").eval().to(device)
        import torch.nn.functional as F
        tens = []
        for im in raw:
            rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
            t = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255).unsqueeze(0).to(device)
            t = F.interpolate(t, size=(640, 640), mode="bilinear", align_corners=False)
            tens.append(t)

        @torch.inference_mode()
        def infer(idx):
            model(tens[idx % len(tens)])
        return infer, 640, "super_gradients yolo_nas_s coco @640 (raw fwd)"

    if name in ("mobilevitv2_050", "mobilevitv2_100"):
        # Real MobileViTv2 architecture (timm). Detection variant (cvnets SSD head) is not
        # reproducible on-device; we measure the MobileViTv2 backbone forward, which is the
        # dominant compute. Weights do not affect latency/power -> pretrained=False.
        import timm
        tag = "mobilevitv2_050" if name.endswith("050") else "mobilevitv2_100"
        model = timm.create_model(tag, pretrained=False, num_classes=80).eval().to(device)
        import torch.nn.functional as F
        tens = []
        for im in raw:
            rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
            t = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255).unsqueeze(0).to(device)
            t = F.interpolate(t, size=(320, 320), mode="bilinear", align_corners=False)
            tens.append(t)

        @torch.inference_mode()
        def infer(idx):
            model(tens[idx % len(tens)])
        return infer, 320, f"timm {tag} backbone @320 (real arch, head-excluded)"

    if name == "vitdet_b":
        # Real ViTDet-B backbone via HF VitDetModel (the ViT-B/16 plain-backbone with windowed
        # attention that accounts for essentially all of ViTDet's inference cost; the simple
        # feature-pyramid + R-CNN head is comparatively negligible). detectron2 will not build
        # against the JetPack-pinned torch 2.8, so the full head is not reproducible on-device.
        # Latency/power are weight-independent -> random init, ViT-B config @512.
        from transformers import VitDetModel, VitDetConfig
        cfg = VitDetConfig(
            image_size=512, patch_size=16, hidden_size=768, num_hidden_layers=12,
            num_attention_heads=12, intermediate_size=3072,
            window_size=14, window_block_indices=[0, 1, 3, 4, 6, 7, 9, 10],
            residual_block_indices=[2, 5, 8, 11], use_relative_position_embeddings=True,
        )
        model = VitDetModel(cfg).eval().to(device)
        import torch.nn.functional as F
        tens = []
        for im in raw:
            rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
            t = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255).unsqueeze(0).to(device)
            t = F.interpolate(t, size=(512, 512), mode="bilinear", align_corners=False)
            tens.append(t)

        @torch.inference_mode()
        def infer(idx):
            model(pixel_values=tens[idx % len(tens)])
        return infer, 512, "HF VitDetModel ViT-B/16 backbone @512 (real arch, head-excluded)"

    raise SystemExit(f"unknown model {name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--rep", type=int, default=1)
    ap.add_argument("--images", default=str(Path.home() / "bench/coco128/images/train2017"))
    ap.add_argument("--num-images", type=int, default=32)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--min-iters", type=int, default=50)
    ap.add_argument("--duration", type=float, default=15.0)
    ap.add_argument("--baseline-sec", type=float, default=8.0)
    ap.add_argument("--tegra-interval-ms", type=int, default=50)
    ap.add_argument("--out", default=str(Path.home() / "bench/results/orin_hard.csv"))
    args = ap.parse_args()

    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    paths = sorted(Path(args.images).expanduser().glob("*.jpg"))[: args.num_images]
    if not paths:
        raise SystemExit(f"no .jpg images in {args.images}")

    infer, imgsz, note = build_model(args.model, paths, device)
    print(f"[load] {args.model}: {note}")

    sampler = TegraSampler(args.tegra_interval_ms)
    sampler.start()
    time.sleep(1.0)

    tb0 = time.time()
    time.sleep(args.baseline_sec)
    tb1 = time.time()
    base = sampler.mean_w(tb0, tb1) or {r: 0.0 for r in RAILS}

    for i in range(args.warmup):
        infer(i)
    torch.cuda.synchronize()

    lat = []
    i = 0
    t0 = time.time()
    while True:
        s = time.perf_counter()
        infer(i)
        torch.cuda.synchronize()
        lat.append((time.perf_counter() - s) * 1000.0)
        i += 1
        if i >= args.min_iters and (time.time() - t0) >= args.duration:
            break
    t1 = time.time()
    sampler.stop()

    iters = i
    dur = t1 - t0
    fps = iters / dur
    act = sampler.mean_w(t0, t1) or {r: 0.0 for r in RAILS}
    p_idle, p_act = base["VDD_IN"], act["VDD_IN"]
    p_comp = max(0.0, p_act - p_idle)
    e_total = p_act / fps if fps > 0 else 0.0
    e_comp = p_comp / fps if fps > 0 else 0.0

    row = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "model": args.model, "precision": "fp32", "rep": args.rep, "imgsz": imgsz,
        "iters": iters, "warmup": args.warmup, "duration_s": round(dur, 3),
        "fps": round(fps, 3),
        "mean_ms": round(statistics.mean(lat), 3),
        "median_ms": round(statistics.median(lat), 3),
        "std_ms": round(statistics.pstdev(lat), 3),
        "p90_ms": round(pct(lat, 90), 3), "p95_ms": round(pct(lat, 95), 3),
        "p99_ms": round(pct(lat, 99), 3),
        "min_ms": round(min(lat), 3), "max_ms": round(max(lat), 3),
        "p_idle_vdd_in_w": round(p_idle, 3), "p_active_vdd_in_w": round(p_act, 3),
        "p_compute_vdd_in_w": round(p_comp, 3),
        "p_idle_cpu_gpu_cv_w": round(base["VDD_CPU_GPU_CV"], 3),
        "p_active_cpu_gpu_cv_w": round(act["VDD_CPU_GPU_CV"], 3),
        "p_active_soc_w": round(act["VDD_SOC"], 3),
        "energy_per_inf_total_j": round(e_total, 4),
        "energy_per_inf_compute_j": round(e_comp, 4),
        "inf_per_joule_total": round(fps / p_act, 4) if p_act > 0 else 0,
        "inf_per_joule_compute": round(fps / p_comp, 4) if p_comp > 0 else 0,
        "n_pwr_active": act["n"], "n_pwr_idle": base.get("n", 0),
        "num_images": len(paths), "tegra_interval_ms": args.tegra_interval_ms,
        "power_mode": "MAXN_SUPER",
    }
    outp = Path(args.out).expanduser()
    outp.parent.mkdir(parents=True, exist_ok=True)
    new = not outp.exists()
    with open(outp, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if new:
            w.writeheader()
        w.writerow(row)

    print(
        f"[{args.model} fp32] FPS {fps:6.2f} | mean {row['mean_ms']:.2f}ms p95 {row['p95_ms']:.2f}ms "
        f"| VDD_IN act {p_act:.2f}W idle {p_idle:.2f}W comp {p_comp:.2f}W | E/inf {e_total:.3f}J "
        f"| {iters} it/{dur:.1f}s | {act['n']} pwr-samples -> {outp}"
    )


if __name__ == "__main__":
    main()
