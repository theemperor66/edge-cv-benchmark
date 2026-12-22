"""
JT-TC66C USB Power Meter - USB Serial Interface

The TC66C exposes a serial port when connected via USB.
"""

import time
import threading
import struct
import asyncio
from typing import Optional, List, Callable
from dataclasses import dataclass

try:
    from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
    CRYPTOGRAPHY_AVAILABLE = True
except ImportError:
    CRYPTOGRAPHY_AVAILABLE = False

try:
    import serial
    SERIAL_AVAILABLE = True
except ImportError:
    SERIAL_AVAILABLE = False
    print("Warning: pyserial not installed. Run: pip install pyserial")

from .power_meter import PowerMeter, PowerReading
from .tc66c_bluetooth import parse_tc66c_response, TC66CData

# Commands
CMD_GET_DATA = b"getva"

_TC66C_AES_KEY = bytes(
    [
        88, 33, 250, 86, 1, 178, 240, 38,
        135, 255, 18, 4, 98, 42, 79, 176,
        134, 244, 2, 96, 129, 111, 154, 11,
        167, 241, 6, 97, 154, 184, 114, 136,
    ]
)


def _decrypt_tc66c_payload(data: bytes) -> bytes:
    if not CRYPTOGRAPHY_AVAILABLE:
        raise ImportError("cryptography is required for TC66C USB decryption. Install with: pip install cryptography")

    cipher = Cipher(algorithms.AES(_TC66C_AES_KEY), modes.ECB())
    decryptor = cipher.decryptor()
    return decryptor.update(data) + decryptor.finalize()


def _decode_u32_le(buf: bytes, offset: int) -> int:
    return int(struct.unpack_from('<I', buf, offset)[0])


def _parse_tc66c_serial_response(data: bytes) -> Optional[TC66CData]:
    if len(data) < 192:
        return None

    try:
        dec = _decrypt_tc66c_payload(data[:192])

        voltage_v = _decode_u32_le(dec, 48) / 10000.0
        current_a = _decode_u32_le(dec, 52) / 100000.0
        power_w = _decode_u32_le(dec, 56) / 10000.0
        resistance_ohm = _decode_u32_le(dec, 68) / 10.0

        temp_sign_flag = _decode_u32_le(dec, 88)
        temp_multiplier = -1.0 if int(temp_sign_flag) == 1 else 1.0
        temp_c = (_decode_u32_le(dec, 92) * temp_multiplier)

        usb_dp_v = _decode_u32_le(dec, 96) / 100.0
        usb_dm_v = _decode_u32_le(dec, 100) / 100.0

        return TC66CData(
            voltage_v=float(voltage_v),
            current_a=float(current_a),
            power_w=float(power_w),
            resistance_ohm=float(resistance_ohm),
            energy_wh=0.0,
            energy_mah=0.0,
            usb_dp_v=float(usb_dp_v),
            usb_dm_v=float(usb_dm_v),
            temp_c=float(temp_c),
            timestamp=time.time(),
        )
    except Exception as e:
        print(f"Error parsing TC66C serial data: {e}")
        return None

class TC66CSerialMeter(PowerMeter):
    """
    JT-TC66C power meter via USB Serial.
    """
    
    def __init__(self, port: str = "/dev/cu.usbmodemTC661", baudrate: int = 115200, sample_rate_hz: float = 2.0):
        super().__init__(sample_rate_hz)
        
        if not SERIAL_AVAILABLE:
            raise ImportError("pyserial library required. Install with: pip install pyserial")
        
        self.port = port
        self.baudrate = baudrate
        self.serial: Optional[serial.Serial] = None
        self._lock = threading.Lock()
        
    @property
    def is_connected(self) -> bool:
        """Check if connected to serial port."""
        return self.serial is not None and self.serial.is_open

    def connect(self) -> bool:
        """Connect to TC66C via Serial."""
        print(f"Connecting to {self.port} @ {self.baudrate}...")
        try:
            self.serial = serial.Serial(
                self.port,
                self.baudrate,
                timeout=1.0,
                write_timeout=0
            )
            print("Connected to TC66C via Serial")
            return True
        except Exception as e:
            print(f"Serial connection failed: {e}")
            return False
            
    def disconnect(self) -> None:
        """Disconnect from serial port."""
        if self.serial and self.serial.is_open:
            self.serial.close()
        print("Disconnected from TC66C Serial")
        
    def read_power(self) -> PowerReading:
        """Read current power data."""
        data = self.read_tc66c_data()
        if data:
            return data.to_power_reading()
        return PowerReading(timestamp=time.time(), power_w=0.0)
        
    def read_tc66c_data(self) -> Optional[TC66CData]:
        """Read full TC66C data."""
        if not self.serial or not self.serial.is_open:
            return None
            
        with self._lock:
            try:
                self.serial.reset_input_buffer()
                self.serial.write(CMD_GET_DATA)

                response = self.serial.read(192)
                if len(response) < 192:
                    response += self.serial.read(192 - len(response))

                parsed = _parse_tc66c_serial_response(response)
                if parsed:
                    return parsed

                # Fallback removed: TC66C via serial is always encrypted. 
                # Attempting to parse as BLE struct results in garbage data.
                
            except Exception as e:
                print(f"Serial read error: {e}")
                
        return None
        
    # Async wrappers for compatibility with async callers.
    
    async def connect_async(self) -> bool:
        return self.connect()
        
    async def disconnect_async(self) -> None:
        self.disconnect()
        
    async def read_power_async(self, timeout: float = 2.0) -> Optional[PowerReading]:
        # Run in thread to avoid blocking loop
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self.read_power)
        
    async def read_tc66c_data_async(self) -> Optional[TC66CData]:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self.read_tc66c_data)
