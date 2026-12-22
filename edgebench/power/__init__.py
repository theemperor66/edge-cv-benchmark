"""Power measurement modules."""

from .power_meter import PowerMeter, PowerReading, ManualPowerMeter, create_power_meter
from .energy_calculator import EnergyCalculator

# TC66C Bluetooth support (optional - requires bleak)
try:
    from .tc66c_bluetooth import TC66CBluetoothMeter, TC66CData, scan_tc66c
    TC66C_AVAILABLE = True
except ImportError:
    TC66C_AVAILABLE = False
    TC66CBluetoothMeter = None
    TC66CData = None
    scan_tc66c = None

# TC66C Serial support (optional - requires pyserial)
try:
    from .tc66c_serial import TC66CSerialMeter
    TC66C_SERIAL_AVAILABLE = True
except ImportError:
    TC66C_SERIAL_AVAILABLE = False
    TC66CSerialMeter = None

__all__ = [
    'PowerMeter',
    'PowerReading', 
    'ManualPowerMeter',
    'EnergyCalculator',
    'create_power_meter',
    'TC66CBluetoothMeter',
    'TC66CSerialMeter',
    'TC66CData',
    'scan_tc66c',
    'TC66C_AVAILABLE',
    'TC66C_SERIAL_AVAILABLE',
]
