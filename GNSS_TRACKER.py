#!/usr/bin/env python3
"""
GNSS_TRACKER.py — Standalone GNSS MAVLink Transmitter
=====================================================

Reads live GNSS data from a serial GPS module (NMEA 0183),
parses $GPGGA and $GPRMC sentences, and transmits position
via MAVLink GLOBAL_POSITION_INT to a flight controller.

This script runs 100% independently of DRONE_TRACKER.py.
Launch it in its own terminal alongside your tracker.

Usage:
  python GNSS_TRACKER.py
  python GNSS_TRACKER.py --serial /dev/ttyUSB0 --baud 9600
  python GNSS_TRACKER.py --serial /dev/ttyACM0 --baud 115200
  python GNSS_TRACKER.py --mavlink udpin:127.0.0.1:14550
  python GNSS_TRACKER.py --serial /dev/ttyUSB0 --mavlink udpout:192.168.1.10:14550

Dependencies:
  pip install pymavlink pynmea2 pyserial
"""

import argparse
import sys
import time
import threading
import signal
import struct
from datetime import datetime, timezone

# ── Dependency checks ─────────────────────────────────────────────────────────
try:
    import serial
except ImportError:
    print("ERROR: pyserial not installed. Run: pip install pyserial")
    sys.exit(1)

try:
    import pynmea2
except ImportError:
    print("ERROR: pynmea2 not installed. Run: pip install pynmea2")
    sys.exit(1)

try:
    from pymavlink import mavutil
except ImportError:
    print("ERROR: pymavlink not installed. Run: pip install pymavlink")
    sys.exit(1)


# ═══════════════════════════════════════════════════════════════════════════════
# Configuration defaults
# ═══════════════════════════════════════════════════════════════════════════════
DEFAULT_SERIAL_PORT = "/dev/ttyUSB0"
DEFAULT_BAUD_RATE   = 9600
DEFAULT_MAV_CONN    = "udpin:127.0.0.1:14550"
SEND_RATE_HZ        = 5       # How often we push MAVLink messages (max)
LOG_INTERVAL_SEC     = 2.0    # Console status print interval


# ═══════════════════════════════════════════════════════════════════════════════
# GNSS State — thread-safe container for the latest parsed fix
# ═══════════════════════════════════════════════════════════════════════════════
class GNSSState:
    """Thread-safe container for the most recent GNSS fix."""

    def __init__(self):
        self._lock = threading.Lock()
        # Position
        self.lat          = 0.0       # decimal degrees, + = North
        self.lon          = 0.0       # decimal degrees, + = East
        self.alt_msl      = 0.0       # metres above mean sea level
        # Velocity (from GPRMC)
        self.speed_mps    = 0.0       # ground speed, metres/sec
        self.course_deg   = 0.0       # true course over ground, degrees
        # Quality
        self.fix_quality  = 0         # 0=invalid, 1=GPS, 2=DGPS, 4=RTK...
        self.num_sats     = 0
        self.hdop         = 99.9
        # Timestamp
        self.utc_time     = None      # datetime.time object from GPS
        self.last_update  = 0.0       # monotonic timestamp of last valid parse
        self.sentence_cnt = 0         # total sentences parsed
        self.valid        = False     # True once we have at least one valid fix

    def update_gga(self, msg):
        """Update state from a parsed $GPGGA / $GNGGA sentence."""
        with self._lock:
            try:
                if msg.latitude and msg.longitude:
                    self.lat = msg.latitude
                    self.lon = msg.longitude
                if msg.altitude:
                    self.alt_msl = float(msg.altitude)
                if msg.gps_qual is not None:
                    self.fix_quality = int(msg.gps_qual)
                if msg.num_sats:
                    self.num_sats = int(msg.num_sats)
                if msg.horizontal_dil:
                    self.hdop = float(msg.horizontal_dil)
                if msg.timestamp:
                    self.utc_time = msg.timestamp
                self.last_update = time.monotonic()
                self.sentence_cnt += 1
                if self.fix_quality >= 1 and self.lat != 0.0:
                    self.valid = True
            except (ValueError, TypeError, AttributeError):
                pass  # Corrupt field — skip silently

    def update_rmc(self, msg):
        """Update state from a parsed $GPRMC / $GNRMC sentence."""
        with self._lock:
            try:
                if msg.latitude and msg.longitude:
                    self.lat = msg.latitude
                    self.lon = msg.longitude
                if msg.spd_over_grnd:
                    self.speed_mps = float(msg.spd_over_grnd) * 0.514444
                if msg.true_course:
                    self.course_deg = float(msg.true_course)
                if msg.timestamp:
                    self.utc_time = msg.timestamp
                self.last_update = time.monotonic()
                self.sentence_cnt += 1
                if msg.status == 'A' and self.lat != 0.0:
                    self.valid = True
            except (ValueError, TypeError, AttributeError):
                pass

    def snapshot(self):
        """Return a thread-safe copy of current state."""
        with self._lock:
            return {
                "lat":         self.lat,
                "lon":         self.lon,
                "alt_msl":     self.alt_msl,
                "speed_mps":   self.speed_mps,
                "course_deg":  self.course_deg,
                "fix_quality": self.fix_quality,
                "num_sats":    self.num_sats,
                "hdop":        self.hdop,
                "utc_time":    self.utc_time,
                "last_update": self.last_update,
                "valid":       self.valid,
                "sentences":   self.sentence_cnt,
            }


# ═══════════════════════════════════════════════════════════════════════════════
# Serial NMEA Reader Thread
# ═══════════════════════════════════════════════════════════════════════════════
class NMEAReader(threading.Thread):
    """
    Continuously reads NMEA sentences from serial port.
    Robust against corrupt bytes, partial lines, and USB disconnects.
    """

    def __init__(self, port, baud, gnss_state: GNSSState):
        super().__init__(daemon=True, name="NMEAReader")
        self.port = port
        self.baud = baud
        self.state = gnss_state
        self._stop_event = threading.Event()
        self.error_count = 0
        self.line_count = 0

    def stop(self):
        self._stop_event.set()

    def run(self):
        while not self._stop_event.is_set():
            try:
                self._read_loop()
            except serial.SerialException as e:
                print(f"[NMEA] Serial error: {e} — retrying in 3s...")
                time.sleep(3.0)
            except Exception as e:
                print(f"[NMEA] Unexpected error: {e} — retrying in 3s...")
                time.sleep(3.0)

    def _read_loop(self):
        """Open serial port and read NMEA sentences line by line."""
        print(f"[NMEA] Opening {self.port} @ {self.baud} baud...")
        with serial.Serial(
            port=self.port,
            baudrate=self.baud,
            timeout=2.0,
            bytesize=serial.EIGHTBITS,
            parity=serial.PARITY_NONE,
            stopbits=serial.STOPBITS_ONE,
        ) as ser:
            print(f"[NMEA] ✓ Serial port opened: {self.port}")
            ser.reset_input_buffer()

            while not self._stop_event.is_set():
                try:
                    # Read one line; decode with error handling for corrupt bytes
                    raw = ser.readline()
                    if not raw:
                        continue

                    line = raw.decode("ascii", errors="replace").strip()
                    if not line:
                        continue

                    self.line_count += 1

                    # Only process standard NMEA sentences starting with $
                    if not line.startswith("$"):
                        continue

                    # Parse with pynmea2
                    try:
                        msg = pynmea2.parse(line, check=True)
                    except pynmea2.ChecksumError:
                        self.error_count += 1
                        continue
                    except pynmea2.ParseError:
                        self.error_count += 1
                        continue
                    except pynmea2.SentenceTypeError:
                        # Unknown sentence type — not an error, just skip
                        continue

                    # Route to appropriate handler
                    if isinstance(msg, pynmea2.types.talker.GGA):
                        self.state.update_gga(msg)
                    elif isinstance(msg, pynmea2.types.talker.RMC):
                        self.state.update_rmc(msg)

                except UnicodeDecodeError:
                    self.error_count += 1
                except serial.SerialException:
                    raise  # Re-raise to trigger reconnect
                except Exception:
                    self.error_count += 1


# ═══════════════════════════════════════════════════════════════════════════════
# MAVLink Transmitter
# ═══════════════════════════════════════════════════════════════════════════════
class MAVLinkTransmitter:
    """
    Connects to a flight controller via MAVLink and sends
    GLOBAL_POSITION_INT messages with GNSS coordinates.

    CRITICAL FORMAT RULES:
      - lat/lon are int32, multiplied by 1e7  (degE7)
      - alt is int32, in millimetres
      - velocities are int16, in cm/s
      - heading is uint16, in centidegrees (cdeg)
    """

    def __init__(self, connection_string):
        self.conn_str = connection_string
        self.mav = None
        self.connected = False
        self.tx_count = 0

    def connect(self, timeout_sec=30):
        """Establish MAVLink connection and wait for heartbeat."""
        print(f"[MAV] Connecting to {self.conn_str} ...")
        self.mav = mavutil.mavlink_connection(self.conn_str)
        print(f"[MAV] Waiting for heartbeat (timeout={timeout_sec}s)...")
        hb = self.mav.wait_heartbeat(timeout=timeout_sec)
        if hb is None:
            print("[MAV] ✗ No heartbeat received! Check connection.")
            return False
        print(f"[MAV] ✓ Heartbeat from system {self.mav.target_system}, "
              f"component {self.mav.target_component}")
        self.connected = True
        return True

    def send_position(self, snap: dict):
        """
        Send GLOBAL_POSITION_INT (Message ID 33).

        Field format per MAVLink spec:
          time_boot_ms : uint32  (ms since boot, we use system uptime)
          lat          : int32   (degE7 — latitude * 1e7)
          lon          : int32   (degE7 — longitude * 1e7)
          alt          : int32   (mm above MSL)
          relative_alt : int32   (mm above ground — set equal to alt)
          vx           : int16   (cm/s, North)
          vy           : int16   (cm/s, East)
          vz           : int16   (cm/s, Down — positive = descending)
          hdg          : uint16  (centidegrees, 0..35999, UINT16_MAX if unknown)
        """
        if not self.connected or self.mav is None:
            return False

        # ── Convert lat/lon to degE7 (int32) ──────────────────────────────
        lat_e7 = int(snap["lat"] * 1e7)
        lon_e7 = int(snap["lon"] * 1e7)

        # Clamp to int32 range for safety
        lat_e7 = max(-2147483647, min(2147483647, lat_e7))
        lon_e7 = max(-2147483647, min(2147483647, lon_e7))

        # ── Altitude in millimetres ───────────────────────────────────────
        alt_mm = int(snap["alt_msl"] * 1000)
        rel_alt_mm = alt_mm  # No terrain model; assume AGL ≈ MSL

        # ── Velocity decomposition (ground speed + course → North/East) ──
        import math
        speed = snap["speed_mps"]
        course_rad = math.radians(snap["course_deg"])
        vx_cmps = int(speed * math.cos(course_rad) * 100)  # North cm/s
        vy_cmps = int(speed * math.sin(course_rad) * 100)  # East cm/s
        vz_cmps = 0  # No vertical speed from NMEA

        # ── Heading in centidegrees ───────────────────────────────────────
        if snap["course_deg"] > 0:
            hdg_cdeg = int(snap["course_deg"] * 100) % 36000
        else:
            hdg_cdeg = 65535  # UINT16_MAX = unknown

        # ── Timestamp (ms since system start) ─────────────────────────────
        boot_ms = int(time.monotonic() * 1000) & 0xFFFFFFFF

        # ── SEND IT ───────────────────────────────────────────────────────
        self.mav.mav.global_position_int_send(
            boot_ms,
            lat_e7,
            lon_e7,
            alt_mm,
            rel_alt_mm,
            vx_cmps,
            vy_cmps,
            vz_cmps,
            hdg_cdeg,
        )
        self.tx_count += 1
        return True


# ═══════════════════════════════════════════════════════════════════════════════
# Main loop
# ═══════════════════════════════════════════════════════════════════════════════
def main(args):
    print("=" * 60)
    print("  GNSS_TRACKER — Standalone MAVLink GNSS Transmitter")
    print("=" * 60)
    print(f"  Serial  : {args.serial} @ {args.baud} baud")
    print(f"  MAVLink : {args.mavlink}")
    print(f"  Rate    : {args.rate} Hz")
    print("=" * 60)

    # ── Shared GNSS state ─────────────────────────────────────────────────
    gnss = GNSSState()

    # ── Start NMEA reader thread ──────────────────────────────────────────
    reader = NMEAReader(args.serial, args.baud, gnss)
    reader.start()

    # ── Connect MAVLink ───────────────────────────────────────────────────
    mav_tx = MAVLinkTransmitter(args.mavlink)
    if not mav_tx.connect(timeout_sec=args.timeout):
        print("[MAIN] WARNING: No heartbeat. Will keep trying in background...")

    # ── Graceful shutdown handler ─────────────────────────────────────────
    shutdown = threading.Event()

    def signal_handler(sig, frame):
        print("\n[MAIN] Shutdown signal received. Cleaning up...")
        shutdown.set()

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    # ── Main transmit loop ────────────────────────────────────────────────
    period = 1.0 / args.rate
    last_log = 0.0
    print("\n[MAIN] Entering transmit loop. Press Ctrl+C to stop.\n")

    while not shutdown.is_set():
        loop_start = time.monotonic()
        snap = gnss.snapshot()

        # Retry MAVLink connection if lost
        if not mav_tx.connected:
            try:
                mav_tx.connect(timeout_sec=5)
            except Exception:
                pass

        # Only send if we have a valid fix
        if snap["valid"] and mav_tx.connected:
            mav_tx.send_position(snap)

        # Periodic console status
        now = time.monotonic()
        if now - last_log >= LOG_INTERVAL_SEC:
            last_log = now
            age = now - snap["last_update"] if snap["last_update"] > 0 else -1
            fix_str = {0: "NONE", 1: "GPS", 2: "DGPS", 4: "RTK-FIX",
                       5: "RTK-FLOAT"}.get(snap["fix_quality"], f"Q{snap['fix_quality']}")

            if snap["valid"]:
                print(
                    f"[GPS] FIX={fix_str}  SAT={snap['num_sats']:2d}  "
                    f"HDOP={snap['hdop']:.1f}  "
                    f"LAT={snap['lat']:+.7f}  LON={snap['lon']:+.7f}  "
                    f"ALT={snap['alt_msl']:.1f}m  "
                    f"SPD={snap['speed_mps']:.1f}m/s  "
                    f"AGE={age:.1f}s  TX={mav_tx.tx_count}"
                )
            else:
                print(
                    f"[GPS] Waiting for fix... "
                    f"(sentences={snap['sentences']}  "
                    f"errors={reader.error_count}  "
                    f"lines={reader.line_count})"
                )

        # Sleep to maintain target rate
        elapsed = time.monotonic() - loop_start
        sleep_time = period - elapsed
        if sleep_time > 0:
            shutdown.wait(sleep_time)

    # ── Cleanup ───────────────────────────────────────────────────────────
    reader.stop()
    print(f"\n[MAIN] Final stats:")
    print(f"  NMEA sentences parsed : {gnss.sentence_cnt}")
    print(f"  NMEA parse errors     : {reader.error_count}")
    print(f"  MAVLink packets sent  : {mav_tx.tx_count}")
    print(f"  Last position         : {gnss.lat:+.7f}, {gnss.lon:+.7f}")
    print("[MAIN] Goodbye.")


# ═══════════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="GNSS_TRACKER — Standalone GNSS-to-MAVLink transmitter",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python GNSS_TRACKER.py --serial /dev/ttyUSB0 --baud 9600
  python GNSS_TRACKER.py --serial /dev/ttyACM0 --baud 115200
  python GNSS_TRACKER.py --mavlink udpout:192.168.1.50:14550
  python GNSS_TRACKER.py --serial /dev/ttyUSB0 --mavlink tcp:127.0.0.1:5760
        """,
    )
    p.add_argument("--serial",  default=DEFAULT_SERIAL_PORT,
                   help=f"GPS serial port (default: {DEFAULT_SERIAL_PORT})")
    p.add_argument("--baud",    type=int, default=DEFAULT_BAUD_RATE,
                   help=f"Serial baud rate (default: {DEFAULT_BAUD_RATE})")
    p.add_argument("--mavlink", default=DEFAULT_MAV_CONN,
                   help=f"MAVLink connection string (default: {DEFAULT_MAV_CONN})")
    p.add_argument("--rate",    type=int, default=SEND_RATE_HZ,
                   help=f"MAVLink send rate in Hz (default: {SEND_RATE_HZ})")
    p.add_argument("--timeout", type=int, default=30,
                   help="Heartbeat wait timeout in seconds (default: 30)")

    main(p.parse_args())
