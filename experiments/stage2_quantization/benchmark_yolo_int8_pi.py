#!/usr/bin/env python3
"""
Run FPS, Latency, and Energy benchmark for YOLOv8s and YOLO12s INT8 models on Pi.
Uses LiteRT runtime on the Pi and TC66C power meter on the host.
"""

import asyncio
import csv
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from edgebench.power import TC66CSerialMeter
from edgebench.power.energy_calculator import EnergyCalculator


# SSH keepalives so a dropped/frozen Pi makes ssh exit (~30s) instead of blocking forever.
SSH_OPTS = ["-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=10",
            "-o", "ServerAliveCountMax=3", "-o", "BatchMode=yes"]


def run_pi_worker(ssh_host, pi_root, pi_python, worker_args, await_ready=False, timeout=300):
    """Run pi_worker.py via SSH and return JSON payload. Hard timeout + SSH keepalives so a Pi
    drop/freeze returns an error dict in seconds instead of hanging the whole benchmark."""
    cmd = ["ssh", *SSH_OPTS, ssh_host, f"cd {pi_root} && {pi_python} -u {pi_root}/scripts/pi_worker.py " + " ".join(worker_args)]

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)

    if await_ready:
        t0 = time.time()
        while True:
            line = proc.stderr.readline()
            if line == "" or line.startswith("__READY__"):
                break
            if time.time() - t0 > timeout:
                proc.kill()
                return {"ok": False, "error": "timeout waiting for __READY__ (Pi unreachable?)"}
        proc.stdin.write("START\n")
        proc.stdin.flush()

    try:
        out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.communicate()
        return {"ok": False, "error": f"pi_worker timed out after {timeout}s (Pi frozen/unreachable?)"}

    last_json = ""
    for line in out.splitlines():
        if line.strip():
            last_json = line

    if not last_json:
        return {"ok": False, "error": f"No output from pi_worker. stderr: {err[-400:]}"}
    try:
        return json.loads(last_json)
    except Exception as e:
        return {"ok": False, "error": f"bad JSON from pi_worker: {e}: {last_json[:200]}"}


async def measure_baseline_power(meter, duration):
    """Measure baseline power consumption."""
    print(f"Measuring baseline power for {duration}s...")
    readings = []
    start = time.time()
    
    while (time.time() - start) < duration:
        reading = await meter.read_power_async(timeout=2.0)
        if reading and reading.power_w > 0:
            readings.append(reading.power_w)
        await asyncio.sleep(0.5)
    
    if not readings:
        raise RuntimeError("No baseline power readings")
    
    p_base = sum(readings) / len(readings)
    print(f"  Baseline power: {p_base:.2f} W ({len(readings)} samples)")
    return p_base


async def measure_energy(meter, ssh_host, pi_root, pi_python, model, variant, resolution, duration, warmup_iters, p_base):
    """Run throughput test and measure energy."""
    width, height = resolution
    worker_args = [
        "--task", "throughput",
        "--model", model,
        "--variant", variant,
        "--width", str(width),
        "--height", str(height),
        "--duration", str(duration),
        "--warmup-iters", str(warmup_iters),
        "--await-start",
    ]
    
    cmd = ["ssh", *SSH_OPTS, ssh_host, f"cd {pi_root} && {pi_python} -u {pi_root}/scripts/pi_worker.py " + " ".join(worker_args)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)

    # Wait for ready (bounded, so a dead Pi can't hang here)
    t0 = time.time()
    while True:
        line = proc.stderr.readline()
        if line == "" or line.startswith("__READY__"):
            break
        if time.time() - t0 > 120:
            proc.kill(); proc.communicate()
            return {"ok": False, "error": "timeout waiting for __READY__ (Pi unreachable?)"}

    # Start power logging
    readings = []
    meter.start_logging()
    try:
        proc.stdin.write("START\n")
        proc.stdin.flush()
        out, err = proc.communicate(timeout=duration + 180)
    except subprocess.TimeoutExpired:
        proc.kill(); proc.communicate()
        return {"ok": False, "error": "energy task timed out (Pi frozen/unreachable?)"}
    finally:
        try:
            readings = meter.stop_logging()
        except Exception:
            pass

    # Parse result
    last_json = ""
    for line in out.splitlines():
        if line.strip():
            last_json = line

    if not last_json:
        return {"ok": False, "error": "No output from pi_worker", "stderr": err}
    
    payload = json.loads(last_json)
    if not payload.get("ok"):
        return payload
    
    # Compute energy metrics
    valid_readings = [r.power_w for r in readings if r.power_w > 0]
    if not valid_readings:
        payload["energy"] = {"error": "No power readings"}
        return payload
    
    p_total = sum(valid_readings) / len(valid_readings)
    inference_info = payload.get("inference", {})
    num_inferences = inference_info.get("num_inferences", 0)
    meas_duration = payload.get("timing", {}).get("measurement_duration_sec", duration)
    
    calc = EnergyCalculator(p_base_w=p_base)
    metrics = calc.compute_metrics(p_total, meas_duration, num_inferences)
    
    payload["energy"] = {
        "p_base_w": p_base,
        "p_total_w": p_total,
        "p_compute_w": metrics.p_compute_w,
        "energy_per_inference_j": metrics.energy_per_inference_j,
        "inferences_per_joule": metrics.inferences_per_joule,
    }
    
    return payload


async def main():
    port = '/dev/cu.usbmodemTC661'
    ssh_host = 'pi@raspberrypi.local'
    pi_root = '~/edge-cv-benchmark'
    pi_python = '~/edge-cv-benchmark/.venv/bin/python'
    
    # yolo12s LAST: it is the known-degenerate INT8 file and the prime suspect for the run that
    # froze the Pi (NMS flood at conf 0.25). With incremental CSV saves the 5 healthy models are
    # safely on disk before it is attempted; the per-task timeout protects against another freeze.
    models_to_test = [
        ("yolov8s", "int8"),       # baseline (dynamic-range INT8, existing)
        ("yolov8s_ptq", "int8"),   # NEW: static PTQ INT8 (train2017 calib)
        ("yolov8s_qat", "int8"),   # NEW: QAT-seeded INT8 (Route B)
        ("yolo26n", "int8"),       # NEW
        ("yolo26s", "int8"),       # NEW
        ("yolo12s", "int8"),       # degenerate file, latency-only, attempted LAST
    ]
    resolution = (640, 640)
    output_file = "results_yolo_int8_pi_litert.csv"

    def _save_csv(rows):           # incremental: write after every model so a freeze can't wipe the run
        if not rows:
            return
        with open(output_file, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
    
    print("=" * 60)
    print(f"Starting Benchmark: YOLO INT8 (LiteRT) on Pi")
    print("=" * 60)
    
    # Connect to power meter
    meter = TC66CSerialMeter(port=port, baudrate=115200, sample_rate_hz=2.0)
    if not await meter.connect_async():
        print("Failed to connect to TC66C")
        return
    
    all_results = []
    
    try:
        # Measure baseline once (assuming idle state is stable)
        p_base = await measure_baseline_power(meter, 30.0)
        
        for model, variant in models_to_test:
            print(f"\n{'='*60}")
            print(f"Testing: {model} ({variant}) @ {resolution}")
            print(f"{'='*60}")
            
            try:
                # Latency test
                print(f"\n[1/2] Running latency test...")
                latency_result = run_pi_worker(
                    ssh_host, pi_root, pi_python,
                    ["--task", "latency", "--model", model, "--variant", variant,
                     "--width", str(resolution[0]), "--height", str(resolution[1]),
                     "--warmup-iters", "20", "--num-inferences", "200"]
                )
                
                if not latency_result.get("ok"):
                    print(f"  X Latency test failed: {latency_result.get('error')}")
                    print(f"  Traceback: {latency_result.get('traceback')}")
                    continue

                lat = latency_result.get("latency", {})
                print(f"  Mean latency: {lat.get('mean_latency_ms', 0):.2f} ms")
                print(f"  FPS: {lat.get('theoretical_fps', 0):.2f}")
                
                # Energy test
                print(f"\n[2/2] Running energy test (30s)...")
                energy_result = await measure_energy(
                    meter, ssh_host, pi_root, pi_python,
                    model, variant, resolution, 30.0, 20, p_base
                )
                
                if not energy_result.get("ok"):
                    print(f"  X Energy test failed: {energy_result.get('error')}")
                    continue

                eng = energy_result.get("energy", {})
                inf = energy_result.get("inference", {})
                print(f"  Inference rate: {inf.get('inference_rate', 0):.2f} inf/s")
                print(f"  Total power: {eng.get('p_total_w', 0):.2f} W")
                print(f"  Compute power: {eng.get('p_compute_w', 0):.2f} W")
                print(f"  Energy/inference: {eng.get('energy_per_inference_j', 0):.4f} J")
                
                # Save result
                result = {
                    "timestamp": datetime.now().isoformat(),
                    "model": model,
                    "variant": variant,
                    "resolution": f"{resolution[0]}x{resolution[1]}",
                    "mean_latency_ms": lat.get("mean_latency_ms", 0),
                    "median_latency_ms": lat.get("median_latency_ms", 0),
                    "std_latency_ms": lat.get("std_latency_ms", 0),
                    "p95_latency_ms": lat.get("p95_latency_ms", 0),
                    "theoretical_fps": lat.get("theoretical_fps", 0),
                    "inference_rate": inf.get("inference_rate", 0),
                    "p_base_w": eng.get("p_base_w", 0),
                    "p_total_w": eng.get("p_total_w", 0),
                    "p_compute_w": eng.get("p_compute_w", 0),
                    "energy_per_inference_j": eng.get("energy_per_inference_j", 0),
                    "inferences_per_joule": eng.get("inferences_per_joule", 0),
                }
                all_results.append(result)
                _save_csv(all_results)               # persist NOW, before the next (riskier) model
                print(f"  saved {len(all_results)} model(s) -> {output_file}")

            except Exception as e:
                print(f"  X Error benchmarking {model}: {e}")
                import traceback
                traceback.print_exc()
                _save_csv(all_results)               # keep whatever we have

        if all_results:
            print(f"\nFinal results ({len(all_results)} models) saved to {output_file}")
        else:
            print("\nNo results to save.")
        
    finally:
        await meter.disconnect_async()


if __name__ == "__main__":
    asyncio.run(main())
