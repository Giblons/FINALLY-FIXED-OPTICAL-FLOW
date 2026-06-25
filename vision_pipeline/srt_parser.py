"""
vision_pipeline/srt_parser.py — DJI/Custom SRT Telemetry Parser and Interpolator.
"""

import os
import re
import bisect
import logging
from dataclasses import dataclass
from typing import List, Optional

logger = logging.getLogger(__name__)

_ALT_MIN_M = 5.0
_ALT_MAX_M = 500.0
_pitch_roll_warned = False


@dataclass
class SRTEntry:
    timestamp_ms: float
    lat: float
    lon: float
    alt_m: float       # Relative altitude (AGL) when available
    rel_alt: Optional[float]
    msl_alt: Optional[float]
    heading: Optional[float]
    pitch: Optional[float]
    roll: Optional[float]
    ground_speed_ms: Optional[float]
    air_speed_ms: Optional[float]
    start_ms: float
    end_ms: float


class SRTTelemetrySource:
    """
    Parses an SRT file and provides interpolated telemetry values at any timestamp.
    """
    def __init__(self, srt_path: str) -> None:
        self.srt_path = srt_path
        self.entries: List[SRTEntry] = []
        if not os.path.exists(srt_path):
            raise FileNotFoundError(f"SRT file not found: {srt_path}")
        self._parse()

    def _parse_time_to_ms(self, time_str: str) -> float:
        match = re.match(r"(\d+):(\d+):(\d+)[,\.](\d+)", time_str)
        if not match:
            raise ValueError(f"Invalid time format: {time_str}")
        h, m, s, ms = map(int, match.groups())
        return ((h * 3600 + m * 60 + s) * 1000) + ms

    @staticmethod
    def _clamp_alt(value: Optional[float], field_name: str) -> Optional[float]:
        if value is None:
            return None
        if value < _ALT_MIN_M or value > _ALT_MAX_M:
            clamped = max(_ALT_MIN_M, min(_ALT_MAX_M, value))
            logger.warning(
                "SRT %s %.1fm outside [%.1f, %.1f] — clamped to %.1fm",
                field_name, value, _ALT_MIN_M, _ALT_MAX_M, clamped,
            )
            return clamped
        return value

    def _parse(self) -> None:
        global _pitch_roll_warned
        with open(self.srt_path, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()

        blocks = re.split(r"\n\s*\n", content.strip())

        for block in blocks:
            lines = [l.strip() for l in block.split("\n") if l.strip()]
            if len(lines) < 3:
                continue

            time_match = re.match(r"([0-9:,\.]+)\s*-->\s*([0-9:,\.]+)", lines[1])
            if not time_match:
                continue

            try:
                start_ms = self._parse_time_to_ms(time_match.group(1))
                end_ms = self._parse_time_to_ms(time_match.group(2))
                timestamp_ms = (start_ms + end_ms) / 2.0
            except Exception as e:
                logger.debug("Failed to parse time range in SRT block: %s", e)
                continue

            text = " ".join(lines[2:])

            lat = lon = alt = heading = pitch = roll = None
            rel_alt = msl_alt = None
            ground_speed_ms = air_speed_ms = None

            # Pattern 1: LAT / LON / REL / PITCH / ROLL / HDG (Chiayi format)
            lat_match = re.search(r"LAT\s+([\d\.-]+)", text, re.IGNORECASE)
            lon_match = re.search(r"LON\s+([\d\.-]+)", text, re.IGNORECASE)
            rel_alt_match = re.search(r"REL\s+([\d\.-]+)m", text, re.IGNORECASE)
            msl_alt_match = re.search(r"ALT\(MSL\)\s+([\d\.-]+)m", text, re.IGNORECASE)
            pitch_match = re.search(r"PITCH\s+([\+\-\d\.]+)", text, re.IGNORECASE)
            roll_match = re.search(r"ROLL\s+([\+\-\d\.]+)", text, re.IGNORECASE)
            hdg_match = re.search(r"HDG\s+([\d\.]+)", text, re.IGNORECASE)

            if lat_match and lon_match:
                lat = float(lat_match.group(1))
                lon = float(lon_match.group(1))

            if rel_alt_match:
                rel_alt = float(rel_alt_match.group(1))
            if msl_alt_match:
                msl_alt = float(msl_alt_match.group(1))

            if rel_alt is not None:
                alt = rel_alt
            elif msl_alt is not None:
                alt = msl_alt

            if pitch_match:
                pitch = float(pitch_match.group(1))
            if roll_match:
                roll = float(roll_match.group(1))
            if hdg_match:
                heading = float(hdg_match.group(1))

            gs_match = re.search(r"\bGS\s+([\d\.]+)\s*m/s", text, re.IGNORECASE)
            as_match = re.search(r"\bAS\s+([\d\.]+)\s*m/s", text, re.IGNORECASE)
            if gs_match:
                ground_speed_ms = float(gs_match.group(1))
            if as_match:
                air_speed_ms = float(as_match.group(1))

            # Pattern 2: GPS (lon, lat), D alt, H heading
            if lat is None or lon is None:
                gps_a = re.search(r"GPS\s*\(([\d\.-]+),\s*([\d\.-]+)", text, re.IGNORECASE)
                if gps_a:
                    lon = float(gps_a.group(1))
                    lat = float(gps_a.group(2))

            if alt is None:
                d_match = re.search(r"\bD\s+([\d\.-]+)m", text, re.IGNORECASE)
                if d_match:
                    rel_alt = float(d_match.group(1))
                    alt = rel_alt

            if heading is None:
                h_match = re.search(r"\bH\s+([\d\.-]+)deg", text, re.IGNORECASE)
                if h_match:
                    heading = float(h_match.group(1))

            # Pattern 3: $$GPS / $$ALT / $$HDG
            if lat is None or lon is None:
                gps_b = re.search(r"\$\$GPS:\s*([\d\.-]+),\s*([\d\.-]+)", text, re.IGNORECASE)
                if gps_b:
                    val1 = float(gps_b.group(1))
                    val2 = float(gps_b.group(2))
                    if abs(val1) < abs(val2):
                        lat, lon = val1, val2
                    else:
                        lon, lat = val1, val2

            if alt is None:
                alt_b = re.search(r"\$\$ALT:\s*([\d\.-]+)", text, re.IGNORECASE)
                if alt_b:
                    rel_alt = float(alt_b.group(1))
                    alt = rel_alt

            if heading is None:
                hdg_b = re.search(r"\$\$HDG:\s*([\d\.-]+)", text, re.IGNORECASE)
                if hdg_b:
                    heading = float(hdg_b.group(1))

            # Pattern 4: latitude: / longitude: / altitude: / heading:
            if lat is None or lon is None:
                lat_c = re.search(r"latitude\s*:\s*([\d\.-]+)", text, re.IGNORECASE)
                lon_c = re.search(r"longitude\s*:\s*([\d\.-]+)", text, re.IGNORECASE)
                if lat_c and lon_c:
                    lat = float(lat_c.group(1))
                    lon = float(lon_c.group(2))

            if alt is None:
                rel_alt_c = re.search(r"relative_alt\s*:\s*([\d\.-]+)", text, re.IGNORECASE)
                alt_c = re.search(r"\baltitude\s*:\s*([\d\.-]+)", text, re.IGNORECASE)
                if rel_alt_c:
                    rel_alt = float(rel_alt_c.group(1))
                    alt = rel_alt
                elif alt_c:
                    msl_alt = float(alt_c.group(1))
                    alt = msl_alt

            if heading is None:
                hdg_c = re.search(r"(?:heading|yaw)\s*:\s*([\d\.-]+)", text, re.IGNORECASE)
                if hdg_c:
                    heading = float(hdg_c.group(1))

            # Pattern 5: GPS$ / HEADING:
            if lat is None or lon is None:
                gps_d = re.search(r"GPS\$([\d\.-]+),\s*([\d\.-]+)", text, re.IGNORECASE)
                if gps_d:
                    lat = float(gps_d.group(1))
                    lon = float(gps_d.group(2))

            if heading is None:
                hdg_d = re.search(r"HEADING\s*:\s*([\d\.-]+)", text, re.IGNORECASE)
                if hdg_d:
                    heading = float(hdg_d.group(1))

            if pitch is None or roll is None:
                if not _pitch_roll_warned:
                    logger.warning(
                        "SRT block missing pitch/roll — leaving absent axes as None"
                    )
                    _pitch_roll_warned = True

            if lat is None or lon is None or alt is None:
                continue

            if abs(lat) > 90.0 or abs(lon) > 180.0:
                continue
            if abs(lat) < 0.1 and abs(lon) < 0.1:
                continue

            if heading is not None:
                heading = heading % 360.0

            entry = SRTEntry(
                timestamp_ms=timestamp_ms,
                lat=lat,
                lon=lon,
                alt_m=alt,
                rel_alt=rel_alt if rel_alt is not None else alt,
                msl_alt=msl_alt,
                heading=heading,
                pitch=pitch,
                roll=roll,
                ground_speed_ms=ground_speed_ms,
                air_speed_ms=air_speed_ms,
                start_ms=start_ms,
                end_ms=end_ms,
            )
            self.entries.append(entry)

        self.entries.sort(key=lambda x: x.timestamp_ms)
        logger.info("Parsed %d telemetry entries from %s", len(self.entries), self.srt_path)

    def get_takeoff_fix(self) -> Optional[SRTEntry]:
        """
        First SRT block — simulates the last Pixhawk GPS fix before GNSS jamming.
        Used once to seed navigation; not used for continuous position updates.
        """
        if not self.entries:
            return None
        return self.entries[0]

    def detect_armed_transition(
        self,
        prev_rel_alt: Optional[float],
        curr_rel_alt: Optional[float],
        prev_heading: Optional[float],
        curr_heading: Optional[float],
        is_first_sample: bool,
    ) -> bool:
        """
        Infer ARMED state from telemetry transitions.

        ARMED when:
          - rel_alt transitions 0.0 → > 0.5 m
          - heading transitions 0.0 → non-zero (first time)
          - first sample already airborne (rel_alt > 0.5 m)
        """
        if is_first_sample and curr_rel_alt is not None and curr_rel_alt > 0.5:
            return True
        if (
            prev_rel_alt is not None
            and curr_rel_alt is not None
            and prev_rel_alt <= 0.0
            and curr_rel_alt > 0.5
        ):
            return True
        if (
            prev_heading is not None
            and curr_heading is not None
            and prev_heading == 0.0
            and curr_heading != 0.0
        ):
            return True
        return False

    def get_block_by_index(self, index: int) -> Optional["SRTEntryWithSource"]:
        if not self.entries:
            return None
        if index < 1 or index > len(self.entries):
            return None
        entry = self.entries[index - 1]
        return SRTEntryWithSource(entry, "SRT")

    def get(self, ts_ms: float) -> Optional["SRTEntryWithSource"]:
        """Get telemetry at exact or interpolated timestamp (30 Hz from 1–2 Hz blocks)."""
        if not self.entries:
            return None

        timestamps = [e.timestamp_ms for e in self.entries]
        idx = bisect.bisect_left(timestamps, ts_ms)

        if idx == 0:
            entry = self.entries[0]
            return SRTEntryWithSource(self._clamp_entry(entry), "SRT")
        if idx >= len(self.entries):
            entry = self.entries[-1]
            return SRTEntryWithSource(self._clamp_entry(entry), "SRT")

        e1 = self.entries[idx - 1]
        e2 = self.entries[idx]

        span = e2.timestamp_ms - e1.timestamp_ms
        if span <= 0:
            t = 0.0
        else:
            t = (ts_ms - e1.timestamp_ms) / span
            t = max(0.0, min(1.0, t))

        lat = e1.lat + t * (e2.lat - e1.lat)
        lon = e1.lon + t * (e2.lon - e1.lon)
        alt_m = e1.alt_m + t * (e2.alt_m - e1.alt_m)
        rel_alt = None
        if e1.rel_alt is not None and e2.rel_alt is not None:
            rel_alt = e1.rel_alt + t * (e2.rel_alt - e1.rel_alt)
        msl_alt = None
        if e1.msl_alt is not None and e2.msl_alt is not None:
            msl_alt = e1.msl_alt + t * (e2.msl_alt - e1.msl_alt)
        pitch = e1.pitch + t * (e2.pitch - e1.pitch) if e1.pitch is not None and e2.pitch is not None else e1.pitch
        roll = e1.roll + t * (e2.roll - e1.roll) if e1.roll is not None and e2.roll is not None else e1.roll

        ground_speed_ms = None
        if e1.ground_speed_ms is not None and e2.ground_speed_ms is not None:
            ground_speed_ms = e1.ground_speed_ms + t * (e2.ground_speed_ms - e1.ground_speed_ms)
        elif e1.ground_speed_ms is not None:
            ground_speed_ms = e1.ground_speed_ms

        air_speed_ms = None
        if e1.air_speed_ms is not None and e2.air_speed_ms is not None:
            air_speed_ms = e1.air_speed_ms + t * (e2.air_speed_ms - e1.air_speed_ms)
        elif e1.air_speed_ms is not None:
            air_speed_ms = e1.air_speed_ms

        heading = None
        if e1.heading is not None and e2.heading is not None:
            delta = ((e2.heading - e1.heading + 540.0) % 360.0) - 180.0
            heading = (e1.heading + t * delta) % 360.0
        elif e1.heading is not None:
            heading = e1.heading
        elif e2.heading is not None:
            heading = e2.heading

        res = SRTEntry(
            timestamp_ms=ts_ms,
            lat=lat,
            lon=lon,
            alt_m=alt_m,
            rel_alt=rel_alt if rel_alt is not None else alt_m,
            msl_alt=msl_alt,
            heading=heading,
            pitch=pitch,
            roll=roll,
            ground_speed_ms=ground_speed_ms,
            air_speed_ms=air_speed_ms,
            start_ms=e1.start_ms + t * (e2.start_ms - e1.start_ms),
            end_ms=e1.end_ms + t * (e2.end_ms - e1.end_ms),
        )
        return SRTEntryWithSource(self._clamp_entry(res), "SRT")

    def get_at_ms(self, ts_ms: float) -> Optional["SRTEntryWithSource"]:
        """Alias for get() — interpolated telemetry at media timestamp."""
        return self.get(ts_ms)

    def _clamp_entry(self, entry: SRTEntry) -> SRTEntry:
        alt_m = self._clamp_alt(entry.alt_m, "altitude")
        rel_alt = self._clamp_alt(entry.rel_alt, "rel_alt") if entry.rel_alt is not None else alt_m
        msl_alt = self._clamp_alt(entry.msl_alt, "msl_alt") if entry.msl_alt is not None else None
        if alt_m is None:
            return entry
        return SRTEntry(
            timestamp_ms=entry.timestamp_ms,
            lat=entry.lat,
            lon=entry.lon,
            alt_m=alt_m,
            rel_alt=rel_alt,
            msl_alt=msl_alt,
            heading=entry.heading,
            pitch=entry.pitch,
            roll=entry.roll,
            ground_speed_ms=entry.ground_speed_ms,
            air_speed_ms=entry.air_speed_ms,
            start_ms=entry.start_ms,
            end_ms=entry.end_ms,
        )


class SRTEntryWithSource:
    """Wrapper to add source attribute required by main.py."""
    def __init__(self, entry: SRTEntry, source: str) -> None:
        self.timestamp_ms = entry.timestamp_ms
        self.lat = entry.lat
        self.lon = entry.lon
        self.alt_m = entry.alt_m
        self.rel_alt = entry.rel_alt
        self.msl_alt = entry.msl_alt
        self.heading = entry.heading
        self.pitch = entry.pitch
        self.roll = entry.roll
        self.ground_speed_ms = entry.ground_speed_ms
        self.air_speed_ms = entry.air_speed_ms
        self.source = source
        self.start_ms = entry.start_ms
        self.end_ms = entry.end_ms
