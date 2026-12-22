"""
Power measurement interface for JT-TC66C USB power meter.

The JT-TC66C typically communicates via Bluetooth or USB.
This module provides both manual logging (reading display) and 
automated logging (if connected via Bluetooth/serial).
"""

import time
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Optional, Callable
from pathlib import Path
import csv


@dataclass
class PowerReading:
    """Single power meter reading."""
    timestamp: float  # Unix timestamp
    power_w: float
    voltage_v: float = 0.0
    current_a: float = 0.0
    energy_wh: float = 0.0  # Cumulative energy if available
    
    def to_dict(self) -> dict:
        return {
            'timestamp': self.timestamp,
            'datetime': datetime.fromtimestamp(self.timestamp).isoformat(),
            'power_w': self.power_w,
            'voltage_v': self.voltage_v,
            'current_a': self.current_a,
            'energy_wh': self.energy_wh,
        }


class PowerMeter(ABC):
    """Abstract base class for power meters."""
    
    def __init__(self, sample_rate_hz: float = 2.0):
        self.sample_rate = sample_rate_hz
        self.readings: List[PowerReading] = []
        self._running = False
        self._thread: Optional[threading.Thread] = None
    
    @abstractmethod
    def connect(self) -> bool:
        """Establish connection to power meter."""
        pass
    
    @abstractmethod
    def read_power(self) -> PowerReading:
        """Read current power measurement."""
        pass
    
    def start_logging(self) -> None:
        """Start background logging thread."""
        self._running = True
        self.readings = []
        self._thread = threading.Thread(target=self._log_loop, daemon=True)
        self._thread.start()
    
    def stop_logging(self) -> List[PowerReading]:
        """Stop logging and return collected readings."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=2.0)
        return self.readings
    
    def _log_loop(self) -> None:
        """Background logging loop."""
        interval = 1.0 / self.sample_rate
        while self._running:
            try:
                reading = self.read_power()
                self.readings.append(reading)
            except Exception as e:
                print(f"Power reading error: {e}")
            time.sleep(interval)
    
    def get_average_power(self) -> float:
        """Get average power from collected readings."""
        if not self.readings:
            return 0.0
        return sum(r.power_w for r in self.readings) / len(self.readings)
    
    def get_stats(self) -> dict:
        """Get statistics from collected readings."""
        if not self.readings:
            return {}
        
        powers = [r.power_w for r in self.readings]
        return {
            'num_samples': len(self.readings),
            'duration_sec': self.readings[-1].timestamp - self.readings[0].timestamp,
            'power_mean_w': sum(powers) / len(powers),
            'power_min_w': min(powers),
            'power_max_w': max(powers),
            'power_std_w': self._std(powers),
        }
    
    @staticmethod
    def _std(values: List[float]) -> float:
        """Calculate standard deviation."""
        if len(values) < 2:
            return 0.0
        mean = sum(values) / len(values)
        variance = sum((x - mean) ** 2 for x in values) / len(values)
        return variance ** 0.5
    
    def save_readings(self, filepath: str) -> None:
        """Save readings to CSV file."""
        with open(filepath, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['timestamp', 'datetime', 'power_w', 'voltage_v', 'current_a', 'energy_wh'])
            writer.writeheader()
            for reading in self.readings:
                writer.writerow(reading.to_dict())
    
    def __enter__(self):
        self.start_logging()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop_logging()


class ManualPowerMeter(PowerMeter):
    """
    Manual power logging when automated reading is not available.
    User enters readings from the JT-TC66C display.
    
    For actual experiments:
    1. Run the experiment for a fixed duration
    2. At the end, enter the average power shown on the meter
    3. Or log readings periodically during the experiment
    """
    
    def __init__(self, sample_rate_hz: float = 0.1):  # Lower rate for manual
        super().__init__(sample_rate_hz)
        self._manual_readings: List[float] = []
        self._last_manual_reading = 0.0
    
    def connect(self) -> bool:
        """Manual meter is always 'connected'."""
        print("Manual power meter mode active.")
        print("You will need to log readings from the JT-TC66C display.")
        return True
    
    def read_power(self) -> PowerReading:
        """Return the last manually entered reading."""
        return PowerReading(
            timestamp=time.time(),
            power_w=self._last_manual_reading
        )
    
    def add_reading(self, power_w: float, voltage_v: float = 0.0, current_a: float = 0.0) -> None:
        """Manually add a power reading."""
        reading = PowerReading(
            timestamp=time.time(),
            power_w=power_w,
            voltage_v=voltage_v,
            current_a=current_a
        )
        self.readings.append(reading)
        self._last_manual_reading = power_w
        self._manual_readings.append(power_w)
    
    def prompt_reading(self, message: str = "Enter power reading (W): ") -> float:
        """Prompt user to enter a reading."""
        while True:
            try:
                value = float(input(message))
                self.add_reading(value)
                return value
            except ValueError:
                print("Invalid input. Please enter a number.")
    
    def set_constant_power(self, power_w: float) -> None:
        """Set a constant power value for simulation/testing."""
        self._last_manual_reading = power_w


class SimulatedPowerMeter(PowerMeter):
    """
    Simulated power meter for testing the framework without hardware.
    Generates realistic-looking power readings.
    """
    
    def __init__(self, 
                 base_power_w: float = 3.5,
                 load_power_w: float = 6.0,
                 noise_std_w: float = 0.1,
                 sample_rate_hz: float = 2.0):
        super().__init__(sample_rate_hz)
        self.base_power = base_power_w
        self.load_power = load_power_w
        self.noise_std = noise_std_w
        self._is_under_load = False
        import random
        self._random = random.Random()
    
    def connect(self) -> bool:
        """Simulated connection always succeeds."""
        print("Simulated power meter connected (for testing).")
        return True
    
    def set_load(self, under_load: bool) -> None:
        """Set whether system is under compute load."""
        self._is_under_load = under_load
    
    def read_power(self) -> PowerReading:
        """Generate simulated power reading."""
        base = self.load_power if self._is_under_load else self.base_power
        noise = self._random.gauss(0, self.noise_std)
        power = max(0, base + noise)
        
        # Estimate V and I (assuming 5V USB)
        voltage = 5.0 + self._random.gauss(0, 0.05)
        current = power / voltage
        
        return PowerReading(
            timestamp=time.time(),
            power_w=power,
            voltage_v=voltage,
            current_a=current
        )


# Placeholder for future Bluetooth TC66C support
class TC66CBluetoothMeter(PowerMeter):
    """
    JT-TC66C via Bluetooth.
    
    Note: This requires reverse-engineering the TC66C Bluetooth protocol
    or using an existing library. The TC66C uses BLE and has a custom protocol.
    
    For now, this is a placeholder that falls back to manual mode.
    """
    
    def __init__(self, device_address: Optional[str] = None, sample_rate_hz: float = 2.0):
        super().__init__(sample_rate_hz)
        self.device_address = device_address
        self._connected = False
    
    def connect(self) -> bool:
        """
        Attempt to connect to TC66C via Bluetooth.
        
        Note: Full BLE implementation would require:
        - bleak library for async BLE
        - TC66C service/characteristic UUIDs
        - Protocol for reading power data
        """
        print("TC66C Bluetooth support not yet implemented.")
        print("Falling back to manual power logging mode.")
        print("\nTo use:")
        print("1. Connect TC66C between PSU and Pi")
        print("2. Read the power (W) from the TC66C display")
        print("3. Enter readings when prompted or log them manually")
        return False
    
    def read_power(self) -> PowerReading:
        """Read power via Bluetooth (not implemented)."""
        raise NotImplementedError("Bluetooth reading not implemented. Use ManualPowerMeter.")


def create_power_meter(
    meter_type: str = "manual",
    sample_rate_hz: float = 2.0,
    **kwargs
) -> PowerMeter:
    """
    Factory function to create power meter instances.
    
    Args:
        meter_type: 'manual', 'simulated', 'bluetooth', or 'tc66c'
        sample_rate_hz: Sampling rate in Hz
        **kwargs: Additional arguments for specific meter types
            - device_address: BLE MAC address for TC66C
            - base_power_w: Base power for simulated meter
            - load_power_w: Load power for simulated meter
    
    Returns:
        PowerMeter instance
    """
    if meter_type == "manual":
        return ManualPowerMeter(sample_rate_hz=sample_rate_hz)
    elif meter_type == "simulated":
        return SimulatedPowerMeter(
            base_power_w=kwargs.get('base_power_w', 3.5),
            load_power_w=kwargs.get('load_power_w', 6.0),
            sample_rate_hz=sample_rate_hz
        )
    elif meter_type in ("bluetooth", "tc66c"):
        # Import here to avoid circular import and make bleak optional
        try:
            from .tc66c_bluetooth import TC66CBluetoothMeter
            return TC66CBluetoothMeter(
                device_address=kwargs.get('device_address'),
                sample_rate_hz=sample_rate_hz
            )
        except ImportError:
            raise ImportError(
                "TC66C Bluetooth support requires 'bleak' library.\n"
                "Install with: pip install bleak"
            )
    else:
        raise ValueError(f"Unknown meter type: {meter_type}. "
                        f"Options: manual, simulated, bluetooth, tc66c")
