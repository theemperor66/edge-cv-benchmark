"""
System resource monitoring (CPU, RAM, temperature).
"""

import time
import threading
from dataclasses import dataclass
from typing import List, Optional
import psutil


@dataclass
class SystemSnapshot:
    """Snapshot of system resource usage."""
    timestamp: float
    cpu_percent: float
    ram_used_mb: float
    ram_percent: float
    cpu_temp_c: Optional[float] = None


class SystemMonitor:
    """
    Background thread that samples system metrics at regular intervals.
    Use as context manager for automatic start/stop.
    """
    
    def __init__(self, sample_interval_sec: float = 0.5):
        self.sample_interval = sample_interval_sec
        self.snapshots: List[SystemSnapshot] = []
        self._running = False
        self._thread: Optional[threading.Thread] = None
    
    def start(self):
        """Start monitoring in background thread."""
        self._running = True
        self.snapshots = []
        self._thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self._thread.start()
    
    def stop(self) -> List[SystemSnapshot]:
        """Stop monitoring and return collected snapshots."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=2.0)
        return self.snapshots
    
    def _monitor_loop(self):
        """Background monitoring loop."""
        while self._running:
            snapshot = self._take_snapshot()
            self.snapshots.append(snapshot)
            time.sleep(self.sample_interval)
    
    def _take_snapshot(self) -> SystemSnapshot:
        """Take a single system snapshot."""
        # CPU usage (across all cores)
        cpu_percent = psutil.cpu_percent(interval=None)
        
        # Memory
        mem = psutil.virtual_memory()
        ram_used_mb = mem.used / (1024 * 1024)
        ram_percent = mem.percent
        
        # Temperature (Raspberry Pi specific)
        cpu_temp = self._get_cpu_temp()
        
        return SystemSnapshot(
            timestamp=time.time(),
            cpu_percent=cpu_percent,
            ram_used_mb=ram_used_mb,
            ram_percent=ram_percent,
            cpu_temp_c=cpu_temp
        )
    
    def _get_cpu_temp(self) -> Optional[float]:
        """Get CPU temperature (works on Raspberry Pi)."""
        try:
            # Try psutil first
            temps = psutil.sensors_temperatures()
            if 'cpu_thermal' in temps:
                return temps['cpu_thermal'][0].current
            if 'coretemp' in temps:
                return temps['coretemp'][0].current
        except Exception:
            pass
        
        # Try reading from sysfs (Raspberry Pi)
        try:
            with open('/sys/class/thermal/thermal_zone0/temp', 'r') as f:
                return float(f.read().strip()) / 1000.0
        except Exception:
            pass
        
        return None
    
    def get_summary(self) -> dict:
        """Get summary statistics from collected snapshots."""
        if not self.snapshots:
            return {}
        
        cpu_values = [s.cpu_percent for s in self.snapshots]
        ram_values = [s.ram_used_mb for s in self.snapshots]
        ram_pct_values = [s.ram_percent for s in self.snapshots]
        
        summary = {
            'cpu_percent_mean': sum(cpu_values) / len(cpu_values),
            'cpu_percent_max': max(cpu_values),
            'cpu_percent_min': min(cpu_values),
            'ram_used_mb_mean': sum(ram_values) / len(ram_values),
            'ram_used_mb_max': max(ram_values),
            'ram_percent_mean': sum(ram_pct_values) / len(ram_pct_values),
            'num_samples': len(self.snapshots),
        }
        
        # Temperature stats if available
        temp_values = [s.cpu_temp_c for s in self.snapshots if s.cpu_temp_c is not None]
        if temp_values:
            summary['cpu_temp_c_mean'] = sum(temp_values) / len(temp_values)
            summary['cpu_temp_c_max'] = max(temp_values)
        
        return summary
    
    def __enter__(self):
        self.start()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()


def get_system_info() -> dict:
    """Get static system information."""
    import platform
    
    info = {
        'platform': platform.platform(),
        'processor': platform.processor(),
        'python_version': platform.python_version(),
        'cpu_count': psutil.cpu_count(),
        'cpu_count_physical': psutil.cpu_count(logical=False),
        'ram_total_gb': psutil.virtual_memory().total / (1024**3),
    }
    
    # Try to get Pi model
    try:
        with open('/proc/device-tree/model', 'r') as f:
            info['device_model'] = f.read().strip().rstrip('\x00')
    except Exception:
        pass
    
    return info


def set_cpu_governor(governor: str = 'performance') -> bool:
    """
    Set CPU governor (requires root).
    Returns True if successful.
    """
    import subprocess
    
    try:
        # Check current governor
        with open('/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor', 'r') as f:
            current = f.read().strip()
        
        if current == governor:
            return True
        
        # Try to set (needs root)
        for cpu in range(psutil.cpu_count()):
            path = f'/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_governor'
            subprocess.run(['sudo', 'tee', path], input=governor.encode(), 
                         capture_output=True, check=True)
        
        return True
    except Exception:
        return False


def get_cpu_governor() -> Optional[str]:
    """Get current CPU governor."""
    try:
        with open('/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor', 'r') as f:
            return f.read().strip()
    except Exception:
        return None
