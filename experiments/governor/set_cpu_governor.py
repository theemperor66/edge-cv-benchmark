#!/usr/bin/env python3
"""
Set CPU governor on Raspberry Pi and verify the change.
Requires sudo privileges.
"""

import subprocess
import sys
import argparse
from pathlib import Path


def get_cpu_count() -> int:
    """Get number of CPU cores."""
    try:
        import os
        return os.cpu_count() or 4
    except:
        return 4


def get_current_governor(cpu_id: int = 0) -> str:
    """Get current CPU governor."""
    try:
        with open(f"/sys/devices/system/cpu/cpu{cpu_id}/cpufreq/scaling_governor", "r") as f:
            return f.read().strip()
    except:
        return "unknown"


def get_available_governors(cpu_id: int = 0) -> list:
    """Get list of available governors."""
    try:
        with open(f"/sys/devices/system/cpu/cpu{cpu_id}/cpufreq/scaling_available_governors", "r") as f:
            return f.read().strip().split()
    except:
        return []


def set_governor(governor: str, verbose: bool = True) -> bool:
    """
    Set CPU governor for all cores.
    
    Args:
        governor: Governor name (e.g., 'performance', 'ondemand', 'powersave')
        verbose: Print status messages
    
    Returns:
        True if successful, False otherwise
    """
    num_cpus = get_cpu_count()
    
    if verbose:
        print(f"Current governor: {get_current_governor(0)}")
        print(f"Available governors: {', '.join(get_available_governors(0))}")
        print(f"\nSetting governor to '{governor}' for {num_cpus} CPU cores...")
    
    success = True
    for cpu_id in range(num_cpus):
        gov_path = f"/sys/devices/system/cpu/cpu{cpu_id}/cpufreq/scaling_governor"
        
        try:
            # Try to write directly (requires sudo)
            result = subprocess.run(
                ["sudo", "sh", "-c", f"echo {governor} > {gov_path}"],
                capture_output=True,
                text=True
            )
            
            if result.returncode != 0:
                if verbose:
                    print(f"  CPU{cpu_id}: FAILED - {result.stderr.strip()}")
                success = False
            else:
                if verbose:
                    print(f"  CPU{cpu_id}: OK")
        except Exception as e:
            if verbose:
                print(f"  CPU{cpu_id}: ERROR - {e}")
            success = False
    
    if verbose:
        print(f"\nVerifying...")
        current = get_current_governor(0)
        if current == governor:
            print(f"Governor successfully set to '{governor}'")
        else:
            print(f"Governor is '{current}', expected '{governor}'")
            success = False
    
    return success


def get_cpu_info(verbose: bool = True) -> dict:
    """Get current CPU frequency information."""
    info = {
        "governor": get_current_governor(0),
        "available_governors": get_available_governors(0),
        "num_cpus": get_cpu_count()
    }
    
    try:
        with open("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq", "r") as f:
            info["current_freq_mhz"] = int(f.read().strip()) / 1000.0
        with open("/sys/devices/system/cpu/cpu0/cpufreq/scaling_min_freq", "r") as f:
            info["min_freq_mhz"] = int(f.read().strip()) / 1000.0
        with open("/sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq", "r") as f:
            info["max_freq_mhz"] = int(f.read().strip()) / 1000.0
    except:
        pass
    
    if verbose:
        print(f"Governor: {info['governor']}")
        print(f"Available: {', '.join(info['available_governors'])}")
        if "current_freq_mhz" in info:
            print(f"Current frequency: {info['current_freq_mhz']:.0f} MHz")
            print(f"Frequency range: {info['min_freq_mhz']:.0f} - {info['max_freq_mhz']:.0f} MHz")
    
    return info


def main():
    parser = argparse.ArgumentParser(description="Set CPU governor on Raspberry Pi")
    parser.add_argument("governor", nargs="?", help="Governor to set (performance, ondemand, powersave, etc.)")
    parser.add_argument("--info", action="store_true", help="Show current CPU governor info")
    
    args = parser.parse_args()
    
    if args.info or args.governor is None:
        get_cpu_info(verbose=True)
        if args.governor is None:
            sys.exit(0)
    
    if args.governor:
        success = set_governor(args.governor, verbose=True)
        sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
