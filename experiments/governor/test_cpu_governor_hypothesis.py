#!/usr/bin/env python3
"""
Test the CPU governor hypothesis for indexing overhead measurements.
Runs benchmarks with and without fixed CPU frequency while monitoring CPU metrics.
"""

import subprocess
import time
import json
import argparse
from pathlib import Path
from datetime import datetime


def run_command(cmd: list, cwd: str = None) -> tuple:
    """Run a command and return (returncode, stdout, stderr)."""
    result = subprocess.run(cmd, capture_output=True, text=True, cwd=cwd)
    return result.returncode, result.stdout, result.stderr


def get_cpu_governor() -> str:
    """Get current CPU governor."""
    try:
        with open("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor", "r") as f:
            return f.read().strip()
    except:
        return "unknown"


def run_benchmark_with_monitoring(
    benchmark_script: str,
    benchmark_args: list,
    output_prefix: str,
    monitor_interval: float = 0.1
) -> dict:
    """
    Run benchmark while monitoring CPU metrics.
    
    Args:
        benchmark_script: Path to benchmark script
        benchmark_args: Arguments for benchmark script
        output_prefix: Prefix for output files
        monitor_interval: CPU monitoring interval in seconds
    
    Returns:
        Dictionary with results and paths
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    cpu_log_path = f"{output_prefix}_cpu_metrics_{timestamp}.json"
    benchmark_log_path = f"{output_prefix}_benchmark_{timestamp}.log"
    
    print(f"\n{'='*60}")
    print(f"Running benchmark: {Path(benchmark_script).name}")
    print(f"Governor: {get_cpu_governor()}")
    print(f"CPU log: {cpu_log_path}")
    print(f"Benchmark log: {benchmark_log_path}")
    print(f"{'='*60}\n")
    
    # Start CPU monitoring in background
    monitor_cmd = [
        "python3",
        "scripts/monitor_cpu_metrics.py",
        "--interval", str(monitor_interval),
        "--output", cpu_log_path
    ]
    
    print("Starting CPU monitor...")
    monitor_process = subprocess.Popen(
        monitor_cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True
    )
    
    time.sleep(1)  # Let monitor start
    
    # Run benchmark
    print("Starting benchmark...")
    benchmark_cmd = ["python3", benchmark_script] + benchmark_args
    
    start_time = time.time()
    returncode, stdout, stderr = run_command(benchmark_cmd)
    duration = time.time() - start_time
    
    # Save benchmark output
    with open(benchmark_log_path, 'w') as f:
        f.write(f"Command: {' '.join(benchmark_cmd)}\n")
        f.write(f"Duration: {duration:.2f}s\n")
        f.write(f"Return code: {returncode}\n")
        f.write(f"\n{'='*60}\nSTDOUT:\n{'='*60}\n")
        f.write(stdout)
        f.write(f"\n{'='*60}\nSTDERR:\n{'='*60}\n")
        f.write(stderr)
    
    print(f"Benchmark completed in {duration:.2f}s")
    
    # Stop CPU monitor
    print("Stopping CPU monitor...")
    monitor_process.terminate()
    try:
        monitor_process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        monitor_process.kill()
    
    time.sleep(1)  # Let monitor finish writing
    
    # Parse results
    results = {
        "timestamp": timestamp,
        "governor": get_cpu_governor(),
        "duration_sec": duration,
        "returncode": returncode,
        "cpu_log": cpu_log_path,
        "benchmark_log": benchmark_log_path,
        "success": returncode == 0
    }
    
    # Try to extract FPS from benchmark output
    for line in stdout.split('\n'):
        if 'FPS' in line or 'fps' in line:
            results["fps_info"] = line.strip()
            break
    
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Test CPU governor hypothesis for indexing overhead"
    )
    parser.add_argument(
        "--benchmark-script",
        default="experiments/stage3_indexing/benchmark_sqlite_vec.py",
        help="Path to the indexing-overhead benchmark run under each governor"
    )
    parser.add_argument(
        "--model",
        default="yolov8n",
        help="Model to test (default: yolov8n)"
    )
    parser.add_argument(
        "--variant",
        default="int8",
        help="Model variant (fp32 or int8, default: int8)"
    )
    parser.add_argument(
        "--resolution",
        default="640x480",
        help="Input resolution (default: 640x480)"
    )
    parser.add_argument(
        "--num-frames",
        type=int,
        default=100,
        help="Number of frames to process (default: 100)"
    )
    parser.add_argument(
        "--output-dir",
        default="results/governor",
        help="Output directory for results"
    )
    parser.add_argument(
        "--skip-default",
        action="store_true",
        help="Skip test with default governor"
    )
    parser.add_argument(
        "--skip-performance",
        action="store_true",
        help="Skip test with performance governor"
    )
    
    args = parser.parse_args()
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Benchmark arguments
    benchmark_args = [
        "--model", args.model,
        "--variant", args.variant,
        "--resolution", args.resolution,
        "--num-frames", str(args.num_frames)
    ]
    
    all_results = {
        "metadata": {
            "test_date": datetime.now().isoformat(),
            "model": args.model,
            "variant": args.variant,
            "resolution": args.resolution,
            "num_frames": args.num_frames
        },
        "tests": []
    }
    
    # Test 1: Default governor
    if not args.skip_default:
        print("\n" + "="*60)
        print("TEST 1: Default Governor (baseline)")
        print("="*60)
        
        current_gov = get_cpu_governor()
        print(f"Current governor: {current_gov}")
        
        output_prefix = str(output_dir / f"default_governor_{args.model}_{args.variant}_{args.resolution}")
        results = run_benchmark_with_monitoring(
            args.benchmark_script,
            benchmark_args,
            output_prefix
        )
        results["test_name"] = "default_governor"
        all_results["tests"].append(results)
    
    # Test 2: Performance governor (fixed frequency)
    if not args.skip_performance:
        print("\n" + "="*60)
        print("TEST 2: Performance Governor (fixed frequency)")
        print("="*60)
        
        print("Setting CPU governor to 'performance'...")
        returncode, stdout, stderr = run_command([
            "python3", "scripts/set_cpu_governor.py", "performance"
        ])
        
        if returncode != 0:
            print(f"ERROR: Failed to set governor to performance")
            print(stderr)
        else:
            print(f"Governor set to: {get_cpu_governor()}")
            time.sleep(2)  # Let system stabilize
            
            output_prefix = str(output_dir / f"performance_governor_{args.model}_{args.variant}_{args.resolution}")
            results = run_benchmark_with_monitoring(
                args.benchmark_script,
                benchmark_args,
                output_prefix
            )
            results["test_name"] = "performance_governor"
            all_results["tests"].append(results)
    
    # Save summary
    summary_path = output_dir / f"test_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(summary_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    
    print("\n" + "="*60)
    print("TEST SUMMARY")
    print("="*60)
    for test in all_results["tests"]:
        print(f"\n{test['test_name']}:")
        print(f"  Governor: {test['governor']}")
        print(f"  Duration: {test['duration_sec']:.2f}s")
        print(f"  Success: {test['success']}")
        if 'fps_info' in test:
            print(f"  FPS: {test['fps_info']}")
    
    print(f"\nSummary saved to: {summary_path}")
    print("\nNext steps:")
    print("1. Analyze CPU frequency logs to see scaling behavior")
    print("2. Compare FPS delta between default vs performance governor")
    print("3. Create visualization plots for thesis")


if __name__ == "__main__":
    main()
