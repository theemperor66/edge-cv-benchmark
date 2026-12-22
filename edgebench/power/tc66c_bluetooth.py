"""
JT-TC66C USB Power Meter - Bluetooth Low Energy Interface

Protocol based on:
- https://sigrok.org/wiki/RDTech_TC66C
- https://github.com/Ralim/TC66C
- https://github.com/thijsputman/tc66c-mqtt

The TC66C uses a Dialog Semiconductor BLE chip and responds to
serial-like commands over BLE.
"""

import asyncio
import struct
import time
import threading
from dataclasses import dataclass
from typing import Optional, List, Callable, Tuple
from datetime import datetime

try:
    from bleak import BleakClient, BleakScanner
    from bleak.backends.characteristic import BleakGATTCharacteristic
    BLEAK_AVAILABLE = True
except ImportError:
    BLEAK_AVAILABLE = False
    BleakClient = None
    BleakScanner = None
    BleakGATTCharacteristic = None
    print("Warning: bleak not installed. Run: pip install bleak")

from .power_meter import PowerMeter, PowerReading


# TC66C BLE Constants (from Sigrok wiki and reverse engineering)
# The TC66C uses a custom service with serial-like communication
TC66C_SERVICE_UUID = "0000ffe0-0000-1000-8000-00805f9b34fb"
TC66C_CHAR_UUID = "0000ffe1-0000-1000-8000-00805f9b34fb"

# Commands (send as ASCII with \r\n)
CMD_GET_DATA = b"bgetva\r\n"  # Get voltage/current/power data
CMD_GET_RECORD = b"bgetrec\r\n"  # Get recording data
CMD_ROTATE_SCREEN = b"brotate\r\n"  # Rotate display
CMD_NEXT_SCREEN = b"bnext\r\n"  # Next screen
CMD_PREV_SCREEN = b"bprev\r\n"  # Previous screen
CMD_CLEAR_RECORD = b"bclrrec\r\n"  # Clear recording


@dataclass
class TC66CData:
    """Parsed data from TC66C."""
    voltage_v: float
    current_a: float
    power_w: float
    resistance_ohm: float
    energy_wh: float
    energy_mah: float
    usb_dp_v: float
    usb_dm_v: float
    temp_c: float
    timestamp: float
    
    def to_power_reading(self) -> PowerReading:
        """Convert to standard PowerReading."""
        return PowerReading(
            timestamp=self.timestamp,
            power_w=self.power_w,
            voltage_v=self.voltage_v,
            current_a=self.current_a,
            energy_wh=self.energy_wh,
        )


def parse_tc66c_response(data: bytes, timestamp: float = None) -> Optional[TC66CData]:
    """
    Parse TC66C BLE response data.
    
    Response format (192 bytes total, but we care about first ~36):
    Offset  Size  Description
    0       4     Voltage (mV, little-endian uint32)
    4       4     Current (0.1mA, little-endian uint32)  
    8       4     Power (mW, little-endian uint32)
    12      4     Resistance (0.1 ohm, little-endian uint32)
    16      2     Group energy (mAh, little-endian uint16)
    18      2     Group energy (0.01Wh, little-endian uint16)
    20      2     USB D+ voltage (0.01V, little-endian uint16)
    22      2     USB D- voltage (0.01V, little-endian uint16)
    24      2     Temperature (°C, little-endian int16)
    ... additional data follows
    
    Note: Exact offsets may vary; this is based on community reverse engineering.
    """
    if timestamp is None:
        timestamp = time.time()
    
    if len(data) < 26:
        return None
    
    try:
        # Parse the binary data
        voltage_mv = struct.unpack_from('<I', data, 0)[0]
        current_01ma = struct.unpack_from('<I', data, 4)[0]
        power_mw = struct.unpack_from('<I', data, 8)[0]
        resistance_01ohm = struct.unpack_from('<I', data, 12)[0]
        energy_mah = struct.unpack_from('<H', data, 16)[0]
        energy_001wh = struct.unpack_from('<H', data, 18)[0]
        dp_001v = struct.unpack_from('<H', data, 20)[0]
        dm_001v = struct.unpack_from('<H', data, 22)[0]
        temp_c = struct.unpack_from('<h', data, 24)[0]
        
        return TC66CData(
            voltage_v=voltage_mv / 1000.0,
            current_a=current_01ma / 10000.0,
            power_w=power_mw / 1000.0,
            resistance_ohm=resistance_01ohm / 10.0,
            energy_wh=energy_001wh / 100.0,
            energy_mah=float(energy_mah),
            usb_dp_v=dp_001v / 100.0,
            usb_dm_v=dm_001v / 100.0,
            temp_c=float(temp_c),
            timestamp=timestamp,
        )
    except struct.error as e:
        print(f"Parse error: {e}")
        return None


class TC66CBluetoothMeter(PowerMeter):
    """
    JT-TC66C power meter via Bluetooth Low Energy.
    
    Usage:
        meter = TC66CBluetoothMeter()
        
        # Find device
        address = await meter.scan_for_device()
        
        # Connect and read
        await meter.connect_async(address)
        reading = await meter.read_power_async()
        
        # Or use synchronous wrapper
        meter.connect()
        reading = meter.read_power()
    """
    
    def __init__(self, device_address: Optional[str] = None, sample_rate_hz: float = 2.0):
        super().__init__(sample_rate_hz)
        
        if not BLEAK_AVAILABLE:
            raise ImportError("bleak library required. Install with: pip install bleak")
        
        self.device_address = device_address
        self.client: Optional[BleakClient] = None
        self._connected = False
        self._response_buffer = bytearray()
        self._last_data: Optional[TC66CData] = None
        self._notification_event = asyncio.Event()
        
        # For synchronous API
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._loop_thread: Optional[threading.Thread] = None
    
    async def scan_for_device(self, timeout: float = 10.0) -> Optional[str]:
        """
        Scan for TC66C device.
        
        Returns:
            Device address (MAC) if found, None otherwise.
        """
        print(f"Scanning for TC66C (timeout: {timeout}s)...")
        
        devices = await BleakScanner.discover(timeout=timeout)
        
        for device in devices:
            name = device.name or ""
            # TC66C typically advertises as "TC66C" or similar
            if "TC66" in name.upper() or "RD" in name.upper():
                print(f"Found TC66C: {device.name} [{device.address}]")
                self.device_address = device.address
                return device.address
        
        print("TC66C not found. Make sure:")
        print("  1. TC66C is powered on")
        print("  2. Bluetooth is enabled on TC66C (check settings)")
        print("  3. Device is not connected to another client")
        
        return None
    
    async def connect_async(self, address: Optional[str] = None) -> bool:
        """Connect to TC66C via BLE."""
        if address:
            self.device_address = address
        
        if not self.device_address:
            # Try to scan
            self.device_address = await self.scan_for_device()
            if not self.device_address:
                return False
        
        print(f"Connecting to {self.device_address}...")
        
        try:
            self.client = BleakClient(self.device_address)
            await self.client.connect()
            
            if self.client.is_connected:
                self._connected = True
                print("Connected to TC66C")
                
                # Subscribe to notifications
                await self.client.start_notify(
                    TC66C_CHAR_UUID,
                    self._notification_handler
                )
                
                return True
            else:
                print("Connection failed")
                return False
                
        except Exception as e:
            print(f"Connection error: {e}")
            return False
    
    async def disconnect_async(self) -> None:
        """Disconnect from TC66C."""
        if self.client and self.client.is_connected:
            try:
                await self.client.stop_notify(TC66C_CHAR_UUID)
            except:
                pass
            await self.client.disconnect()
        self._connected = False
        print("Disconnected from TC66C")
    
    def _notification_handler(self, sender: BleakGATTCharacteristic, data: bytearray):
        """Handle incoming BLE notifications."""
        self._response_buffer.extend(data)
        
        # TC66C sends data in chunks, wait for enough data
        if len(self._response_buffer) >= 36:
            parsed = parse_tc66c_response(bytes(self._response_buffer))
            if parsed:
                self._last_data = parsed
                self._notification_event.set()
            self._response_buffer.clear()
    
    async def read_power_async(self, timeout: float = 2.0) -> Optional[PowerReading]:
        """
        Read current power data from TC66C.
        
        Returns:
            PowerReading with current measurements.
        """
        if not self._connected or not self.client:
            return None
        
        try:
            # Clear previous data
            self._response_buffer.clear()
            self._notification_event.clear()
            
            # Send command to request data
            await self.client.write_gatt_char(TC66C_CHAR_UUID, CMD_GET_DATA)
            
            # Wait for response
            try:
                await asyncio.wait_for(self._notification_event.wait(), timeout=timeout)
            except asyncio.TimeoutError:
                print("Timeout waiting for TC66C response")
                return None
            
            if self._last_data:
                return self._last_data.to_power_reading()
            return None
            
        except Exception as e:
            print(f"Read error: {e}")
            return None
    
    async def read_tc66c_data_async(self) -> Optional[TC66CData]:
        """Read full TC66C data (including temperature, USB lines, etc.)."""
        if not self._connected or not self.client:
            return None
        
        self._response_buffer.clear()
        self._notification_event.clear()
        
        await self.client.write_gatt_char(TC66C_CHAR_UUID, CMD_GET_DATA)
        
        try:
            await asyncio.wait_for(self._notification_event.wait(), timeout=2.0)
            return self._last_data
        except asyncio.TimeoutError:
            return None
    
    # =========================================================================
    # Synchronous API (wraps async methods for compatibility with PowerMeter)
    # =========================================================================
    
    def _ensure_loop(self):
        """Ensure we have an event loop running in a background thread."""
        if self._loop is None or not self._loop.is_running():
            self._loop = asyncio.new_event_loop()
            self._loop_thread = threading.Thread(
                target=self._loop.run_forever,
                daemon=True
            )
            self._loop_thread.start()
    
    def _run_async(self, coro):
        """Run an async coroutine from sync code."""
        self._ensure_loop()
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return future.result(timeout=30)
    
    def connect(self) -> bool:
        """Synchronous connect method."""
        return self._run_async(self.connect_async())
    
    def disconnect(self) -> None:
        """Synchronous disconnect method."""
        self._run_async(self.disconnect_async())
    
    def read_power(self) -> PowerReading:
        """Synchronous read method (implements PowerMeter interface)."""
        reading = self._run_async(self.read_power_async())
        if reading:
            return reading
        # Return zero reading if failed
        return PowerReading(timestamp=time.time(), power_w=0.0)
    
    def get_full_data(self) -> Optional[TC66CData]:
        """Get full TC66C data synchronously."""
        return self._run_async(self.read_tc66c_data_async())
    
    # =========================================================================
    # Background logging (extends PowerMeter)
    # =========================================================================
    
    async def _async_log_loop(self, duration: float, callback: Optional[Callable] = None):
        """Async logging loop."""
        self.readings = []
        start_time = time.time()
        interval = 1.0 / self.sample_rate
        
        while time.time() - start_time < duration:
            reading = await self.read_power_async()
            if reading:
                self.readings.append(reading)
                if callback:
                    callback(reading)
            await asyncio.sleep(interval)
        
        return self.readings
    
    def log_for_duration(
        self, 
        duration_sec: float, 
        callback: Optional[Callable[[PowerReading], None]] = None
    ) -> List[PowerReading]:
        """
        Log power readings for a specific duration.
        
        Args:
            duration_sec: How long to log.
            callback: Optional function called for each reading.
        
        Returns:
            List of PowerReading objects.
        """
        return self._run_async(self._async_log_loop(duration_sec, callback))


async def scan_tc66c() -> Optional[str]:
    """Standalone function to scan for TC66C device."""
    meter = TC66CBluetoothMeter()
    return await meter.scan_for_device()


async def test_tc66c_connection(address: Optional[str] = None) -> bool:
    """Test TC66C connection and read a sample."""
    meter = TC66CBluetoothMeter(address)
    
    if not await meter.connect_async():
        return False
    
    print("\nReading TC66C data...")
    data = await meter.read_tc66c_data_async()
    
    if data:
        print(f"\n{'='*40}")
        print("TC66C Reading:")
        print(f"{'='*40}")
        print(f"  Voltage:     {data.voltage_v:.3f} V")
        print(f"  Current:     {data.current_a:.4f} A")
        print(f"  Power:       {data.power_w:.3f} W")
        print(f"  Resistance:  {data.resistance_ohm:.1f} Ω")
        print(f"  Energy:      {data.energy_wh:.3f} Wh / {data.energy_mah:.0f} mAh")
        print(f"  USB D+:      {data.usb_dp_v:.2f} V")
        print(f"  USB D-:      {data.usb_dm_v:.2f} V")
        print(f"  Temperature: {data.temp_c:.0f} °C")
        print(f"{'='*40}")
    
    await meter.disconnect_async()
    return data is not None


# CLI for testing
if __name__ == "__main__":
    import sys
    
    async def main():
        if len(sys.argv) > 1:
            address = sys.argv[1]
        else:
            address = None
        
        success = await test_tc66c_connection(address)
        return 0 if success else 1
    
    sys.exit(asyncio.run(main()))
