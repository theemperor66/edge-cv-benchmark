#!/usr/bin/env python3
"""
Monitor CPU frequency, temperature, and governor state during benchmarks.
Logs metrics at regular intervals to correlate with performance measurements.
"""

import time
import json
import argparse
import signal
import sys
from pathlib import Path
from datetime import datetime
from typing import Dict, List


def read_cpu_freq(cpu_id: int = 0) -> int:
    """Read current CPU frequency in kHz."""
    try:
        with open(f"/sys/devices/system/cpu/cpu{cpu_id}/cpufreq/scaling_cur_freq", "r") as f:
            return int(f.read().strip())
    except FileNotFoundError:
        return -1


def read_cpu_temp() -> float:
    """Read CPU temperature in Celsius."""
    try:
        with open("/sys/class/thermal/thermal_zone0/temp", "r") as f:
            return int(f.read().strip()) / 1000.0
    except FileNotFoundError:
        return -1.0


def read_governor(cpu_id: int = 0) -> str:
    """Read current CPU governor."""
    try:
        with open(f"/sys/devices/system/cpu/cpu{cpu_id}/cpufreq/scaling_governor", "r") as f:
            return f.read().strip()
    except FileNotFoundError:
        return "unknown"


def read_min_max_freq(cpu_id: int = 0) -> tuple:
    """Read min and max CPU frequencies in kHz."""
    try:
        with open(f"/sys/devices/system/cpu/cpu{cpu_id}/cpufreq/scaling_min_freq", "r") as f:
            min_freq = int(f.read().strip())
        with open(f"/sys/devices/system/cpu/cpu{cpu_id}/cpufreq/scaling_max_freq", "r") as f:
            max_freq = int(f.read().strip())
        return min_freq, max_freq
    except FileNotFoundError:
        return -1, -1


def get_cpu_count() -> int:
    """Get number of CPU cores."""
    try:
        import os
        return os.cpu_count() or 4
    except:
        return 4


def monitor_cpu(interval: float = 0.1, duration: float = None, output_file: str = None) -> List[Dict]:
    """
    Monitor CPU metrics at regular intervals.
    
    Args:
        interval: Sampling interval in seconds
        duration: Total duration in seconds (None = run until interrupted)
        output_file: Path to save JSON log (None = print to stdout)
    
    Returns:
        List of metric samples
    """
    num_cpus = get_cpu_count()
    samples = []
    start_time = time.time()
    
    print(f"Monitoring {num_cpus} CPU cores at {interval}s intervals...", flush=True)
    print(f"Governor: {read_governor(0)}", flush=True)
    min_freq, max_freq = read_min_max_freq(0)
    print(f"Frequency range: {min_freq/1000:.0f} - {max_freq/1000:.0f} MHz", flush=True)
    print("Press Ctrl+C to stop\n", flush=True)
    
    # Register signal handler for graceful shutdown
    running = True
    def signal_handler(sig, frame):
        nonlocal running
        print(f"\nReceived signal {sig}, stopping...", flush=True)
        running = False
        
    signal.signal(signal.SIGTERM, signal_handler)
    signal.signal(signal.SIGINT, signal_handler)
    
    try:
        while running:
            current_time = time.time()
            elapsed = current_time - start_time
            
            if duration is not None and elapsed >= duration:
                break
            
            sample = {
                "timestamp": datetime.now().isoformat(),
                "elapsed_sec": elapsed,
                "temperature_c": read_cpu_temp(),
                "governor": read_governor(0),
                "cpu_frequencies_mhz": {}
            }
            
            for cpu_id in range(num_cpus):
                freq_khz = read_cpu_freq(cpu_id)
                if freq_khz > 0:
                    sample["cpu_frequencies_mhz"][f"cpu{cpu_id}"] = freq_khz / 1000.0
            
            samples.append(sample)
            
            # Save periodically (every 10 samples) to prevent data loss
            if len(samples) % 10 == 0:
                avg_freq = sum(sample["cpu_frequencies_mhz"].values()) / len(sample["cpu_frequencies_mhz"])
                print(f"[{elapsed:6.1f}s] Temp: {sample['temperature_c']:5.1f}°C  Avg Freq: {avg_freq:7.1f} MHz", flush=True)
                
                if output_file:
                    _save_json(output_file, samples, interval, start_time, num_cpus, min_freq, max_freq)
            
            time.sleep(interval)
            
    except KeyboardInterrupt:
        print("\nMonitoring stopped by user", flush=True)
    
    if output_file:
        _save_json(output_file, samples, interval, start_time, num_cpus, min_freq, max_freq)
        print(f"\nFinal save: {len(samples)} samples to {output_file}", flush=True)
    
    return samples


def _save_json(output_file, samples, interval, start_time, num_cpus, min_freq, max_freq):
    """Helper to save samples to JSON file."""
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Write to temp file first then rename to avoid corruption
    temp_path = output_path.with_suffix('.tmp')
    try:
        with open(temp_path, 'w') as f:
            json.dump({
                "metadata": {
                    "start_time": datetime.fromtimestamp(start_time).isoformat(),
                    "duration_sec": time.time() - start_time,
                    "num_samples": len(samples),
                    "interval_sec": interval,
                    "num_cpus": num_cpus,
                    "governor": "mixed", # Can change during run
                    "min_freq_mhz": min_freq / 1000.0 if min_freq > 0 else None,
                    "max_freq_mhz": max_freq / 1000.0 if max_freq > 0 else None
                },
                "samples": samples
            }, f, indent=2)
            f.flush()
            import os
            os.fsync(f.fileno())
        temp_path.replace(output_path)
    except Exception as e:
        print(f"Error saving JSON: {e}", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description="Monitor CPU frequency and temperature")
    parser.add_argument("--interval", type=float, default=0.1, help="Sampling interval in seconds (default: 0.1)")
    parser.add_argument("--duration", type=float, default=None, help="Duration in seconds (default: run until Ctrl+C)")
    parser.add_argument("--output", type=str, default=None, help="Output JSON file path")
    
    args = parser.parse_args()
    
    monitor_cpu(interval=args.interval, duration=args.duration, output_file=args.output)


if __name__ == "__main__":
    main()
