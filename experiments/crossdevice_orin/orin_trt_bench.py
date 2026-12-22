#!/usr/bin/env python3
"""
Generic TensorRT-engine FPS + integrated-power benchmark on Jetson Orin.

For models whose native framework cannot run on-device (e.g. YOLO-NAS, whose official FP32
weights are no longer distributable after Deci's hub went offline) but for which an ONNX export
exists. Builds nothing — loads a prebuilt .engine, runs it with torch-allocated CUDA I/O buffers,
and times the GPU pipeline. Power = same tegrastats INA3221 (VDD_IN) sampler / incremental
P_compute method as orin_bench.py, so the row is schema-compatible.

NOTE on boundary: a real image is preprocessed (resize->letterbox-free bilinear, /255) on the GPU
once and pre-staged; the timed loop covers the full engine forward INCLUDING any in-graph NMS
(the YOLO-NAS ONNX has EfficientNMS baked in), but not per-frame CPU image decode. This matches
the in-graph-NMS engines as closely as the on-device toolchain allows; disclosed in the thesis.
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


TRT_TO_TORCH = None


def torch_dtype(trt, td):
    import torch
    m = {
        trt.DataType.FLOAT: torch.float32,
        trt.DataType.HALF: torch.float16,
        trt.DataType.INT32: torch.int32,
        trt.DataType.INT8: torch.int8,
    }
    if hasattr(trt.DataType, "BOOL"):
        m[trt.DataType.BOOL] = torch.bool
    if hasattr(trt.DataType, "INT64"):
        m[trt.DataType.INT64] = torch.int64
    return m.get(td, torch.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--precision", default="fp16")
    ap.add_argument("--rep", type=int, default=1)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--images", default=str(Path.home() / "bench/coco128/images/train2017"))
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--min-iters", type=int, default=200)
    ap.add_argument("--duration", type=float, default=15.0)
    ap.add_argument("--baseline-sec", type=float, default=8.0)
    ap.add_argument("--tegra-interval-ms", type=int, default=50)
    ap.add_argument("--out", default=str(Path.home() / "bench/results/orin_hard.csv"))
    args = ap.parse_args()

    import cv2
    import numpy as np
    import tensorrt as trt
    import torch

    logger = trt.Logger(trt.Logger.WARNING)
    trt.init_libnvinfer_plugins(logger, "")
    with open(args.engine, "rb") as f, trt.Runtime(logger) as rt:
        engine = rt.deserialize_cuda_engine(f.read())
    ctx = engine.create_execution_context()

    # I/O tensor discovery
    names = [engine.get_tensor_name(i) for i in range(engine.num_io_tensors)]
    inp_name = next(n for n in names if engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT)
    in_shape = tuple(engine.get_tensor_shape(inp_name))
    if any(d < 0 for d in in_shape):
        in_shape = (1, 3, args.imgsz, args.imgsz)
    ctx.set_input_shape(inp_name, in_shape)

    # one real preprocessed image -> input dtype on GPU
    p = sorted(Path(args.images).expanduser().glob("*.jpg"))[0]
    im = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
    im = cv2.resize(im, (in_shape[3], in_shape[2]))
    t_in = torch.from_numpy(im).permute(2, 0, 1).unsqueeze(0).float().div(255).cuda()
    t_in = t_in.to(torch_dtype(trt, engine.get_tensor_dtype(inp_name))).contiguous()

    buffers = {inp_name: t_in}
    for n in names:
        if engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT:
            shp = tuple(ctx.get_tensor_shape(n))
            shp = tuple(max(d, 1) for d in shp)  # resolve any 0/neg dims to >=1
            buffers[n] = torch.empty(shp, dtype=torch_dtype(trt, engine.get_tensor_dtype(n)), device="cuda")
    for n, b in buffers.items():
        ctx.set_tensor_address(n, int(b.data_ptr()))

    stream = torch.cuda.Stream()

    def infer():
        ctx.execute_async_v3(stream.cuda_stream)
        stream.synchronize()

    sampler = TegraSampler(args.tegra_interval_ms)
    sampler.start()
    time.sleep(1.0)

    tb0 = time.time()
    time.sleep(args.baseline_sec)
    tb1 = time.time()
    base = sampler.mean_w(tb0, tb1) or {r: 0.0 for r in RAILS}

    for _ in range(args.warmup):
        infer()
    torch.cuda.synchronize()

    lat = []
    i = 0
    t0 = time.time()
    while True:
        s = time.perf_counter()
        infer()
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
        "model": args.model, "precision": args.precision, "rep": args.rep, "imgsz": in_shape[2],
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
        "num_images": 1, "tegra_interval_ms": args.tegra_interval_ms,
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
        f"[{args.model} {args.precision}] FPS {fps:6.2f} | mean {row['mean_ms']:.2f}ms p95 {row['p95_ms']:.2f}ms "
        f"| VDD_IN act {p_act:.2f}W idle {p_idle:.2f}W comp {p_comp:.2f}W | E/inf {e_total:.3f}J "
        f"| {iters} it/{dur:.1f}s | {act['n']} pwr-samples -> {outp}"
    )


if __name__ == "__main__":
    main()
