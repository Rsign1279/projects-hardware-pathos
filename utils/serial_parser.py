"""
serial_parser.py — Serial protocol for ESP32-C3 + BME280.

Firmware protocol (pathos_esp32.ino):
    HELLO:PATHOS_v2,<sensor_list>      — sent once on boot
    SAMPLE:<millis>,<temp_c>,<hum_pct>,<pres_hpa>   — sent at 1 Hz
    PING:<millis>                      — keepalive every 10 s
    ERR:<code>                         — sensor error

Label meaning for upstream consumers:
    'hello'  — firmware identification, sensor inventory
    'sample' — BME280 reading (temperature, humidity, pressure)
    'ping'   — keepalive
    'error'  — firmware reported an error

NOTE ON MODEL COMPATIBILITY
─────────────────────────────────────────────────────────────────────────────
The WESAD stress model requires 132 features derived from 6 physiological
signals (ECG, EDA, EMG, Respiration, Temperature, ACC) recorded at 700 Hz.
The BME280 sensor provides only ambient temperature, humidity, and pressure.

These three ambient measurements cannot be mapped to any WESAD feature.
Live model inference is therefore NOT available with the current hardware.
See FINALAPP.py and README.md for the hardware upgrade path.
─────────────────────────────────────────────────────────────────────────────
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from typing import Optional

import serial
import serial.tools.list_ports


# ── Dataclasses ───────────────────────────────────────────────────────────────

@dataclass
class SensorReading:
    """One BME280 sample from the firmware."""
    millis      : int
    temperature : float   # °C
    humidity    : float   # %RH
    pressure    : float   # hPa

    def in_range(self) -> bool:
        """Sanity-check sensor values against BME280 operating ranges."""
        return (
            -40.0 <= self.temperature <= 85.0
            and 0.0  <= self.humidity    <= 100.0
            and 300.0 <= self.pressure   <= 1100.0
        )


@dataclass
class FirmwareHello:
    version  : str
    sensors  : list = field(default_factory=list)


# ── Port discovery ─────────────────────────────────────────────────────────────

def discover_ports() -> list[str]:
    """Return likely ESP32 USB serial ports on macOS/Linux/Windows."""
    candidates = []
    for p in serial.tools.list_ports.comports():
        dev = p.device.lower()
        if any(k in dev for k in ('usbmodem', 'usbserial', 'ttyusb', 'ttyacm', 'cu.usbmodem')):
            candidates.append(p.device)
    return candidates


def release_port(port: str) -> None:
    """Kill any process holding the port open (macOS helper)."""
    try:
        result = subprocess.run(
            ['lsof', '-t', port], capture_output=True, text=True
        )
        for pid in result.stdout.strip().splitlines():
            subprocess.run(['kill', '-9', pid], capture_output=True)
    except Exception:
        pass


def open_port(port: str, baudrate: int = 115200) -> tuple:
    """Open a serial connection, returning (serial.Serial or None, error str or None)."""
    release_port(port)
    try:
        ser = serial.Serial(
            port=port, baudrate=baudrate,
            timeout=2, write_timeout=2,
        )
        import time
        time.sleep(2)
        ser.reset_input_buffer()
        return ser, None
    except serial.SerialException as exc:
        return None, str(exc)


# ── Protocol parsing ──────────────────────────────────────────────────────────

def parse_line(line: str) -> Optional[dict]:
    """Parse one line of the PATHOS serial protocol.

    Returns a dict with key 'type' and type-specific fields, or None on failure.
    """
    line = line.strip()
    if not line:
        return None

    try:
        if line.startswith('HELLO:'):
            # HELLO:PATHOS_v2,BME280
            parts   = line[6:].split(',')
            version = parts[0] if parts else 'unknown'
            sensors = [s.strip() for s in parts[1:]] if len(parts) > 1 else []
            return {'type': 'hello', 'version': version, 'sensors': sensors}

        if line.startswith('SAMPLE:'):
            # SAMPLE:<millis>,<temp_c>,<hum_pct>,<pres_hpa>
            parts = line[7:].split(',')
            if len(parts) != 4:
                return None
            ms, temp, hum, pres = (float(p) for p in parts)
            reading = SensorReading(
                millis=int(ms),
                temperature=temp,
                humidity=hum,
                pressure=pres,
            )
            if not reading.in_range():
                return None
            return {'type': 'sample', 'reading': reading}

        if line.startswith('PING:'):
            return {'type': 'ping', 'millis': int(line[5:])}

        if line.startswith('ERR:'):
            return {'type': 'error', 'code': line[4:]}

        # Legacy CSV format from the old firmware: "CSV:<temp>,<hum>,<pres>"
        if line.startswith('CSV:'):
            parts = line[4:].split(',')
            if len(parts) == 3:
                temp, hum, pres = (float(p) for p in parts)
                reading = SensorReading(millis=0, temperature=temp,
                                        humidity=hum, pressure=pres)
                if reading.in_range():
                    return {'type': 'sample', 'reading': reading}

    except (ValueError, IndexError):
        pass

    return None


def read_sample(ser: serial.Serial, max_attempts: int = 30) -> Optional[SensorReading]:
    """Block until a valid SAMPLE line is received (or max_attempts lines tried)."""
    for _ in range(max_attempts):
        try:
            raw  = ser.readline()
            line = raw.decode('utf-8', errors='replace')
        except serial.SerialException:
            return None

        parsed = parse_line(line)
        if parsed and parsed['type'] == 'sample':
            return parsed['reading']

    return None
