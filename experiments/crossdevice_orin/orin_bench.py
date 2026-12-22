#!/usr/bin/env python3
"""
End-to-end FPS + integrated-power benchmark for YOLO TensorRT engines on Jetson Orin.

Power source = `tegrastats` (the Orin's on-board INA3221 rails: VDD_IN / VDD_CPU_GPU_CV /
VDD_SOC), sampled in a background thread and time-synced to the inference window. No external
meter. FPS is END-TO-END (image preprocess + TensorRT inference + NMS/decode) through the
ultralytics predict pipeline, so the numbers are comparable to the Raspberry-Pi LiteRT runs.

One CSV row is appended per (model, precision) invocation.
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
    """Run `tegrastats` and record timestamped instantaneous rail power (mW)."""

    def __init__(self, interval_ms=50):
        super().__init__(daemon=True)
        self.interval_ms = interval_ms
        self.samples = []  # (t_epoch, {rail: mW})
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--precision", required=True)
    ap.add_argument("--rep", type=int, default=1)
    ap.add_argument("--images", default=str(Path.home() / "bench/coco128/images/train2017"))
    ap.add_argument("--num-images", type=int, default=64)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--min-iters", type=int, default=200)
    ap.add_argument("--duration", type=float, default=20.0, help="min measured seconds")
    ap.add_argument("--baseline-sec", type=float, default=8.0)
    ap.add_argument("--tegra-interval-ms", type=int, default=50)
    ap.add_argument("--out", default=str(Path.home() / "bench/results/orin_fps_power.csv"))
    args = ap.parse_args()

    os.environ.setdefault("YOLO_VERBOSE", "False")
    import cv2
    import torch
    from ultralytics import YOLO

    paths = sorted(Path(args.images).expanduser().glob("*.jpg"))[: args.num_images]
    if not paths:
        raise SystemExit(f"no .jpg images found in {args.images}")
    imgs = [im for im in (cv2.imread(str(p)) for p in paths) if im is not None]
    if not imgs:
        raise SystemExit(f"failed to decode images in {args.images}")

    model = YOLO(args.engine, task="detect")

    def infer(im):
        model.predict(im, imgsz=args.imgsz, device=0, verbose=False)

    sampler = TegraSampler(args.tegra_interval_ms)
    sampler.start()
    time.sleep(1.0)  # let tegrastats spin up

    # --- idle baseline (no inference) ---
    tb0 = time.time()
    time.sleep(args.baseline_sec)
    tb1 = time.time()
    base = sampler.mean_w(tb0, tb1) or {r: 0.0 for r in RAILS}

    # --- warmup ---
    for i in range(args.warmup):
        infer(imgs[i % len(imgs)])
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    # --- measured loop: >= min-iters AND >= duration seconds ---
    lat = []
    i = 0
    t0 = time.time()
    while True:
        s = time.perf_counter()
        infer(imgs[i % len(imgs)])
        lat.append((time.perf_counter() - s) * 1000.0)
        i += 1
        if i >= args.min_iters and (time.time() - t0) >= args.duration:
            break
    if torch.cuda.is_available():
        torch.cuda.synchronize()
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
        "model": args.model, "precision": args.precision, "rep": args.rep, "imgsz": args.imgsz,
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
        "num_images": len(imgs), "tegra_interval_ms": args.tegra_interval_ms,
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
        f"[{args.model} {args.precision}] FPS {fps:6.2f} | mean {row['mean_ms']:.2f}ms "
        f"p95 {row['p95_ms']:.2f}ms | VDD_IN act {p_act:.2f}W idle {p_idle:.2f}W "
        f"comp {p_comp:.2f}W | E/inf {e_total:.3f}J | {iters} it/{dur:.1f}s "
        f"| {act['n']} pwr-samples -> {outp}"
    )


if __name__ == "__main__":
    main()
