#!/usr/bin/env python3
"""
Quick baseline experiment: energy, latency, FPS for all models (fp32 only).
Runs on Pi via SSH with TC66C power meter.
"""

import argparse
import asyncio
import csv
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).parent.parent))

from edgebench.power import TC66CSerialMeter, TC66C_SERIAL_AVAILABLE
from edgebench.power.energy_calculator import EnergyCalculator

# All models to test (fp32 only) - using recommended default resolutions
# For transformer models on Pi 5: 512x512 is minimum safe resolution per literature
BASELINE_MODELS = [
    # Pure CNN models
    ("mobilenetv3_ssd", (320, 320)),    # torchvision default
    ("yolov5n", (640, 640)),            # Ultralytics default
    ("yolov5s", (640, 640)),            # Ultralytics default
    ("yolov8n", (640, 640)),            # Ultralytics default
    ("yolov8s", (640, 640)),            # Ultralytics default
    ("yolo12n", (640, 640)),
    ("yolo26n", (640, 640)),            # NEW (FP32 .pt via ultralytics, matches family default)
    ("yolo26s", (640, 640)),            # NEW
    ("yolo_nas_s", (640, 640)),         # Deci default
    # Hybrid models (CNN + Transformer)
    ("mobilevitv2_ssd_0.5", (320, 320)),  # Apple CVNets default
    ("mobilevitv2_ssd_1.0", (320, 320)),  # Apple CVNets default
    ("detr", (512, 512)),                 # Reduced for Pi 5 (default 800x1333)
    ("rtdetr_l", (640, 640)),             # Ultralytics default
    # Pure Transformer models - 512x512 minimum for meaningful mAP
    ("vitdet_b", (512, 512)),             # Detectron2 (reduced from 800x1333)
]


def parse_args():
    parser = argparse.ArgumentParser(description='Quick baseline performance tests for all models')
    parser.add_argument('--port', type=str, default='/dev/cu.usbmodemTC661', help='TC66C serial port')
    parser.add_argument('--ssh-host', type=str, default='pi@raspberrypi.local')
    parser.add_argument('--pi-project-root', type=str, default='~/edge-cv-benchmark')
    parser.add_argument('--pi-python', type=str, default='~/edge-cv-benchmark/.venv/bin/python')
    parser.add_argument('--baseline-duration', type=float, default=30.0, help='Baseline measurement duration (sec)')
    parser.add_argument('--energy-duration', type=float, default=30.0, help='Energy measurement duration per model (sec)')
    parser.add_argument('--warmup-iters', type=int, default=10, help='Warmup iterations')
    parser.add_argument('--num-inferences', type=int, default=100, help='Number of inferences for latency test')
    parser.add_argument('--output', type=str, default='results/baseline_results.csv', help='Output CSV file')
    parser.add_argument('--skip-models', type=str, nargs='*', default=[], help='Models to skip')
    return parser.parse_args()


# SSH keepalives so a dropped/frozen Pi makes ssh exit (~30s) instead of hanging forever.
SSH_OPTS = ["-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=10",
            "-o", "ServerAliveCountMax=3", "-o", "BatchMode=yes"]


def build_ssh_command(ssh_host: str, pi_root: str, pi_python: str, worker_args: List[str]) -> List[str]:
    cmd = ["ssh", *SSH_OPTS, ssh_host]
    remote = f"cd {pi_root} && {pi_python} -u scripts/pi_worker.py " + " ".join(worker_args)
    cmd.append(remote)
    return cmd


def run_pi_worker(ssh_host: str, pi_root: str, pi_python: str, worker_args: List[str], await_ready: bool = False, stream_progress: bool = True, timeout: float = 600) -> Dict[str, Any]:
    """Run pi_worker.py via SSH and return JSON payload."""
    cmd = build_ssh_command(ssh_host, pi_root, pi_python, worker_args)
    
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    
    stderr_lines = []
    
    def stream_stderr():
        """Stream stderr to show progress."""
        import select
        import sys as _sys
        try:
            while proc.poll() is None:
                # Use select for non-blocking read on Unix
                try:
                    readable, _, _ = select.select([proc.stderr], [], [], 0.1)
                    if readable:
                        line = proc.stderr.readline()
                        if line:
                            stderr_lines.append(line)
                            if stream_progress:
                                _sys.stderr.write(f"    [Pi] {line}")
                                _sys.stderr.flush()
                except (ValueError, OSError):
                    # File closed, exit gracefully
                    break
            # Read remaining (with error handling for closed file)
            try:
                remaining = proc.stderr.read()
                if remaining:
                    stderr_lines.append(remaining)
            except (ValueError, OSError):
                pass  # File already closed, ignore
        except Exception:
            pass  # Thread cleanup, ignore errors
    
    if await_ready:
        t0 = time.time()
        while True:
            line = proc.stderr.readline()
            if line == "":
                break
            stderr_lines.append(line)
            if stream_progress:
                sys.stderr.write(f"    [Pi] {line}")
                sys.stderr.flush()
            if line.startswith("__READY__"):
                break
            if time.time() - t0 > timeout:
                proc.kill(); proc.communicate()
                return {"ok": False, "error": "timeout waiting for __READY__ (Pi unreachable?)"}

    proc.stdin.write("START\n")
    proc.stdin.flush()

    # Stream progress in a thread while waiting for completion, with a hard timeout.
    try:
        if stream_progress:
            import threading
            progress_thread = threading.Thread(target=stream_stderr, daemon=True)
            progress_thread.start()
            out, _ = proc.communicate(timeout=timeout)
            progress_thread.join(timeout=1.0)
        else:
            out, err = proc.communicate(timeout=timeout)
            stderr_lines.append(err)
    except subprocess.TimeoutExpired:
        proc.kill(); proc.communicate()
        return {"ok": False, "error": f"pi_worker timed out after {timeout}s (Pi frozen/unreachable?)"}

    # Parse last JSON line
    last_json = ""
    for line in out.splitlines():
        if line.strip():
            last_json = line

    if not last_json:
        return {"ok": False, "error": f"No output from pi_worker. stderr: {''.join(stderr_lines)[-400:]}"}
    try:
        return json.loads(last_json)
    except Exception as e:
        return {"ok": False, "error": f"bad JSON from pi_worker: {e}"}


async def measure_baseline_power(meter: TC66CSerialMeter, duration: float, sample_rate: float = 2.0) -> float:
    """Measure baseline power consumption (Pi idle)."""
    print(f"Measuring baseline power for {duration}s...")
    interval = 1.0 / sample_rate
    readings = []
    start = time.time()
    
    while (time.time() - start) < duration:
        elapsed = time.time() - start
        remaining = duration - elapsed
        reading = await meter.read_power_async(timeout=2.0)
        if reading and reading.power_w > 0:
            readings.append(reading.power_w)
            # Show progress every 5 seconds
            if len(readings) % int(5 * sample_rate) == 0:
                avg = sum(readings) / len(readings)
                print(f"  Progress: {elapsed:.0f}s/{duration:.0f}s | Avg power: {avg:.2f} W | Samples: {len(readings)}")
        await asyncio.sleep(interval)
    
    if not readings:
        raise RuntimeError("No baseline power readings")
    
    p_base = sum(readings) / len(readings)
    print(f"  Baseline power: {p_base:.2f} W ({len(readings)} samples)")
    return p_base


async def measure_energy(
    meter: TC66CSerialMeter,
    ssh_host: str,
    pi_root: str,
    pi_python: str,
    model: str,
    resolution: Tuple[int, int],
    duration: float,
    warmup_iters: int,
    p_base: float,
) -> Dict[str, Any]:
    """Run throughput test and measure energy."""
    width, height = resolution
    worker_args = [
        "--task", "throughput",
        "--model", model,
        "--variant", "fp32",
        "--width", str(width),
        "--height", str(height),
        "--duration", str(duration),
        "--warmup-iters", str(warmup_iters),
        "--await-start",
    ]
    
    cmd = build_ssh_command(ssh_host, pi_root, pi_python, worker_args)
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    
    # Wait for ready (bounded)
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
        out, err = proc.communicate(timeout=duration + 300)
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
        "num_power_samples": len(valid_readings),
    }
    
    return payload


def run_latency_test(
    ssh_host: str,
    pi_root: str,
    pi_python: str,
    model: str,
    resolution: Tuple[int, int],
    warmup_iters: int,
    num_inferences: int,
) -> Dict[str, Any]:
    """Run latency test."""
    width, height = resolution
    worker_args = [
        "--task", "latency",
        "--model", model,
        "--variant", "fp32",
        "--width", str(width),
        "--height", str(height),
        "--warmup-iters", str(warmup_iters),
        "--num-inferences", str(num_inferences),
    ]
    
    return run_pi_worker(ssh_host, pi_root, pi_python, worker_args, await_ready=False)


async def main():
    args = parse_args()
    
    # Prepare output
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Connect to power meter
    if not TC66C_SERIAL_AVAILABLE:
        print("Warning: TC66C serial not available. Energy measurements will be skipped.")
        meter = None
    else:
        meter = TC66CSerialMeter(port=args.port, baudrate=115200, sample_rate_hz=2.0)
        if not await meter.connect_async():
            print("Warning: Failed to connect to TC66C. Energy measurements will be skipped.")
            meter = None
    
    results = []
    p_base = None
    
    try:
        # Measure baseline power
        if meter:
            p_base = await measure_baseline_power(meter, args.baseline_duration)
        
        # Filter models to test
        models_to_test = [(m, r) for m, r in BASELINE_MODELS if m not in args.skip_models]
        total_models = len(models_to_test)
        
        # Test each model
        for model_idx, (model_name, default_res) in enumerate(models_to_test, 1):
            print(f"\n{'='*60}")
            print(f"[{model_idx}/{total_models}] Testing: {model_name} @ {default_res[0]}x{default_res[1]}")
            print(f"{'='*60}")
            
            result = {
                "timestamp": datetime.now().isoformat(),
                "model": model_name,
                "variant": "fp32",
                "resolution": f"{default_res[0]}x{default_res[1]}",
            }
            
            # Latency test
            print(f"  [1/2] Running latency test ({args.num_inferences} inferences)...")
            try:
                latency_result = run_latency_test(
                    args.ssh_host, args.pi_project_root, args.pi_python,
                    model_name, default_res, args.warmup_iters, args.num_inferences
                )
                
                if latency_result.get("ok"):
                    lat = latency_result.get("latency", {})
                    result["mean_latency_ms"] = lat.get("mean_latency_ms", 0)
                    result["median_latency_ms"] = lat.get("median_latency_ms", 0)
                    result["std_latency_ms"] = lat.get("std_latency_ms", 0)
                    result["min_latency_ms"] = lat.get("min_latency_ms", 0)
                    result["max_latency_ms"] = lat.get("max_latency_ms", 0)
                    result["p95_latency_ms"] = lat.get("p95_latency_ms", 0)
                    result["theoretical_fps"] = lat.get("theoretical_fps", 0)
                    print(f"    Mean latency: {result['mean_latency_ms']:.2f} ms")
                    print(f"    FPS: {result['theoretical_fps']:.2f}")
                else:
                    result["latency_error"] = latency_result.get("error", "Unknown error")
                    print(f"    Error: {result['latency_error']}")
            except Exception as e:
                result["latency_error"] = str(e)
                print(f"    Error: {e}")
            
            # Energy test
            if meter and p_base:
                print(f"  [2/2] Running energy test ({args.energy_duration}s)...")
                try:
                    energy_result = await measure_energy(
                        meter, args.ssh_host, args.pi_project_root, args.pi_python,
                        model_name, default_res, args.energy_duration, args.warmup_iters, p_base
                    )
                    
                    if energy_result.get("ok"):
                        inf = energy_result.get("inference", {})
                        eng = energy_result.get("energy", {})
                        result["inference_rate"] = inf.get("inference_rate", 0)
                        result["p_base_w"] = eng.get("p_base_w", 0)
                        result["p_total_w"] = eng.get("p_total_w", 0)
                        result["p_compute_w"] = eng.get("p_compute_w", 0)
                        result["energy_per_inference_j"] = eng.get("energy_per_inference_j", 0)
                        result["inferences_per_joule"] = eng.get("inferences_per_joule", 0)
                        print(f"    Inference rate: {result['inference_rate']:.2f} inf/s")
                        print(f"    Total power: {result['p_total_w']:.2f} W")
                        print(f"    Compute power: {result['p_compute_w']:.2f} W")
                        print(f"    Energy/inference: {result['energy_per_inference_j']:.4f} J")
                    else:
                        result["energy_error"] = energy_result.get("error", "Unknown error")
                        print(f"    Error: {result['energy_error']}")
                except Exception as e:
                    result["energy_error"] = str(e)
                    print(f"    Error: {e}")
            
            results.append(result)
            # incremental save after EVERY model so a Pi freeze can't wipe the whole run
            _op = Path(args.output); _op.parent.mkdir(parents=True, exist_ok=True)
            _keys = sorted({k for r in results for k in r.keys()})
            with open(_op, "w", newline="") as _f:
                _w = csv.DictWriter(_f, fieldnames=_keys); _w.writeheader(); _w.writerows(results)
            print(f"    saved {len(results)} model(s) -> {_op}")

    finally:
        if meter:
            await meter.disconnect_async()
    
    # Write results
    if results:
        fieldnames = list(results[0].keys())
        # Ensure all keys are present
        all_keys = set()
        for r in results:
            all_keys.update(r.keys())
        fieldnames = sorted(all_keys)
        
        with open(output_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(results)
        
        print(f"\n{'='*60}")
        print(f"Results saved to: {output_path}")
        print(f"{'='*60}")
        
        # Print summary table
        print(f"\n{'Model':<25} {'Latency(ms)':<12} {'FPS':<10} {'Power(W)':<10} {'E/inf(J)':<10}")
        print("-" * 67)
        for r in results:
            model = r.get("model", "?")
            lat = r.get("mean_latency_ms", "-")
            fps = r.get("theoretical_fps", "-")
            power = r.get("p_compute_w", "-")
            energy = r.get("energy_per_inference_j", "-")
            
            lat_str = f"{lat:.1f}" if isinstance(lat, (int, float)) else str(lat)
            fps_str = f"{fps:.1f}" if isinstance(fps, (int, float)) else str(fps)
            pow_str = f"{power:.2f}" if isinstance(power, (int, float)) else str(power)
            eng_str = f"{energy:.4f}" if isinstance(energy, (int, float)) else str(energy)
            
            print(f"{model:<25} {lat_str:<12} {fps_str:<10} {pow_str:<10} {eng_str:<10}")


if __name__ == "__main__":
    asyncio.run(main())
