"""
JT-TC66C power meter over Bluetooth Low Energy (tested 2026-12-21, firmware 1.18, advertised as "BT24-M").

Replaces tc66c_bluetooth.TC66CBluetoothMeter, which cannot work with this meter: it looks for a different device name and parses
the packet without decrypting it. Same interface as TC66CSerialMeter, so the measurement scripts can use either.
Differences on purpose: packets are accepted only if all three block markers and checksums are valid, and a failed reading is
skipped and counted (`failed_reads`) instead of being logged as 0 W.
"""
import asyncio
import struct
import threading
import time
from typing import Optional

from bleak import BleakClient, BleakScanner

from .power_meter import PowerMeter, PowerReading
from .tc66c_serial import _decrypt_tc66c_payload, _parse_tc66c_serial_response

CHAR_UUID = "0000ffe1-0000-1000-8000-00805f9b34fb"
CMD_GET_DATA = b"bgetva\r\n"
NAMES = ("BT24-M", "TC66")


def _crc16(b: bytes) -> int:
    c = 0xFFFF
    for x in b:
        c ^= x
        for _ in range(8):
            c = (c >> 1) ^ 0xA001 if c & 1 else c >> 1
    return c


def packet_is_valid(raw: bytes) -> bool:
    if len(raw) != 192:
        return False
    p = _decrypt_tc66c_payload(bytes(raw))
    return all(p[i:i + 4] == tag and _crc16(p[i:i + 60]) == struct.unpack_from("<I", p, i + 60)[0]
               for i, tag in ((0, b"pac1"), (64, b"pac2"), (128, b"pac3")))


class TC66CBleMeter(PowerMeter):
    def __init__(self, port: Optional[str] = None, baudrate: Optional[int] = None, sample_rate_hz: float = 20.0):
        """port/baudrate are accepted for compatibility and ignored. One reading takes about 0.33 s, so the effective rate is about 2.6 Hz."""
        super().__init__(max(float(sample_rate_hz), 20.0))
        self.failed_reads = 0
        self.reconnects = 0
        self._client: Optional[BleakClient] = None
        self._buf = bytearray()
        self._full: Optional[asyncio.Event] = None
        self._io = threading.Lock()
        self._loop = asyncio.new_event_loop()
        threading.Thread(target=self._loop.run_forever, daemon=True).start()

    def _run(self, coro, timeout):
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result(timeout)

    def _on_data(self, _, data):
        self._buf.extend(data)
        if len(self._buf) >= 192:
            self._full.set()

    async def _open(self) -> bool:
        dev = await BleakScanner.find_device_by_filter(lambda d, a: (d.name or a.local_name or "").startswith(NAMES), timeout=15)
        if dev is None:
            return False
        self._full = asyncio.Event()
        self._client = BleakClient(dev, timeout=20)
        await self._client.connect()
        await self._client.start_notify(CHAR_UUID, self._on_data)
        return True

    async def _query(self) -> bytes:
        self._buf.clear()
        self._full.clear()
        await self._client.write_gatt_char(CHAR_UUID, CMD_GET_DATA, response=False)
        await asyncio.wait_for(self._full.wait(), 1.5)
        return bytes(self._buf)

    @property
    def is_connected(self) -> bool:
        return self._client is not None and self._client.is_connected

    def connect(self) -> bool:
        try:
            ok = self._run(self._open(), 45)
        except Exception as e:
            print(f"BLE connection failed: {type(e).__name__}: {e}")
            return False
        if ok:
            ok = any(self.read_tc66c_data() is not None for _ in range(3))
            self.failed_reads = 0
        print("Connected to TC66C via Bluetooth" if ok else "TC66C not found or not answering")
        return ok

    def disconnect(self) -> None:
        if self._client is not None:
            try:
                self._run(self._client.disconnect(), 10)
            except Exception:
                pass

    def read_tc66c_data(self):
        with self._io:
            try:
                if not self.is_connected:
                    self.reconnects += 1
                    self._run(self._open(), 45)
                raw = self._run(self._query(), 5)
                t = time.time()
                if packet_is_valid(raw):
                    data = _parse_tc66c_serial_response(raw)
                    data.timestamp = t
                    return data
            except Exception:
                pass
            self.failed_reads += 1
            return None

    def read_power(self) -> Optional[PowerReading]:
        data = self.read_tc66c_data()
        return data.to_power_reading() if data is not None else None

    def _log_loop(self) -> None:
        """Like the base class, but a failed reading is left out instead of being stored as None."""
        while self._running:
            reading = self.read_power()
            if reading is not None:
                self.readings.append(reading)
            time.sleep(1.0 / self.sample_rate)

    async def connect_async(self) -> bool:
        return await asyncio.get_running_loop().run_in_executor(None, self.connect)

    async def disconnect_async(self) -> None:
        await asyncio.get_running_loop().run_in_executor(None, self.disconnect)

    async def read_power_async(self, timeout: float = 2.0) -> Optional[PowerReading]:
        return await asyncio.get_running_loop().run_in_executor(None, self.read_power)

    async def read_tc66c_data_async(self):
        return await asyncio.get_running_loop().run_in_executor(None, self.read_tc66c_data)
