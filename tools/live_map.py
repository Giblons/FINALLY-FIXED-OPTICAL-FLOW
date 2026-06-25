#!/usr/bin/env python3
"""
tools/live_map.py — Live & Post-Flight Map Visualization (OSM-based, no API key needed).

TWO MODES:
----------
1. LIVE MODE (called from simulate_flight.py during simulation):
   Updates an HTML map file every N frames. Open the HTML in a browser and
   it will auto-refresh to show the drone's current position moving in real-time.

2. POST-FLIGHT MODE (standalone CLI):
   Reads an existing sim_results.csv and generates a complete interactive HTML
   map with the full flight path, colored by confidence, with clickable markers
   for EVERY frame (clustered via MarkerCluster for performance).

Usage:
------
  # Post-flight (view existing CSV on a map):
  python tools/live_map.py --csv test_results.csv --output flight_map.html

  # Post-flight with frame sampling (faster for large CSVs):
  python tools/live_map.py --csv test_results.csv --every 10 --output flight_map.html

  # The live mode is used programmatically from simulate_flight.py:
  from tools.live_map import LiveMapTracker
  tracker = LiveMapTracker("live_flight.html")
  tracker.update(lat, lon, frame_id, confidence, heading)
"""

import argparse
import csv
import math
import os
import sys
import time
from typing import Optional

import folium
from folium import plugins


def _parse_mission_waypoints(path: str) -> list[tuple[float, float, str]]:
    wps: list[tuple[float, float, str]] = []
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line.startswith("QGC "):
                    continue
                parts = line.split()
                if len(parts) < 11:
                    continue
                try:
                    idx = int(parts[1])
                    cmd = int(parts[3])
                    lat = float(parts[8])
                    lon = float(parts[9])
                except (ValueError, IndexError):
                    continue
                if cmd not in {16, 21, 22}:
                    continue
                if lat == 0.0 and lon == 0.0:
                    continue
                label = {16: "WAYPOINT", 21: "LAND", 22: "TAKEOFF"}.get(cmd, f"WP {idx}")
                wps.append((lat, lon, label))
    except Exception as e:
        print(f"WARNING: Could not parse mission waypoints: {e}")
    return wps


def _add_tile_layers(m):
    """Add OSM, Esri Satellite, and Google Satellite tile layers to a map."""
    folium.TileLayer(
        tiles="https://tile.openstreetmap.org/{z}/{x}/{y}.png",
        attr="OpenStreetMap",
        name="OSM Street Map",
    ).add_to(m)

    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri World Imagery",
        name="Satellite (Esri)",
    ).add_to(m)

    folium.TileLayer(
        tiles="https://mt1.google.com/vt/lyrs=s&x={x}&y={y}&z={z}",
        attr="Google Satellite",
        name="Satellite (Google)",
    ).add_to(m)

    folium.LayerControl().add_to(m)


def _parse_optional_float(value: str) -> Optional[float]:
    """Parse a CSV field to float; return None if empty or invalid."""
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        v = float(text)
    except ValueError:
        return None
    if math.isnan(v):
        return None
    return v


def _error_to_color(error_m: float) -> tuple[str, int]:
    """Return (color_hex, marker_radius) based on position error vs ground truth."""
    if error_m < 10.0:
        return "#00cc44", 5
    if error_m < 30.0:
        return "#ffaa00", 4
    if error_m < 100.0:
        return "#ff6633", 4
    return "#ff2222", 5


def _make_frame_popup(
    frame_id,
    lat,
    lon,
    conf,
    strategy="",
    heading=0.0,
    alt=0.0,
    loop_ms=0.0,
    *,
    error_m: Optional[float] = None,
    gt_lat: Optional[float] = None,
    gt_lon: Optional[float] = None,
):
    """Build a rich HTML popup string with Google Maps link for a single frame."""
    gmaps_url = f"https://www.google.com/maps?q={lat:.7f},{lon:.7f}"

    # Color the confidence badge
    if conf >= 0.45:
        conf_color = "#00ff44"
        strat_label = "MAP LOCK ✅"
    elif conf >= 0.2:
        conf_color = "#ffaa00"
        strat_label = "WEAK MATCH ⚠️"
    else:
        conf_color = "#ff4444"
        strat_label = "VO FALLBACK 🔴"

    if strategy:
        strat_label = strategy

    if error_m is not None:
        err_color, _ = _error_to_color(error_m)
        err_line = (
            f'<div><b>ERR:</b> <span style="color:{err_color}; font-weight:700;">'
            f"{error_m:.2f} m</span></div>\n"
        )
    else:
        err_line = ""

    html = f"""
    <div style="font-family:'Segoe UI',Arial,sans-serif; font-size:12px; min-width:180px;">
        <div style="font-size:14px; font-weight:700; margin-bottom:4px; color:#333;">
            Frame {frame_id}
        </div>
        <div><b>Est:</b> {lat:.7f}, {lon:.7f}</div>
    """
    if gt_lat is not None and gt_lon is not None:
        html += f"    <div><b>GT:</b> {gt_lat:.7f}, {gt_lon:.7f}</div>\n"
    html += err_line
    html += f"""        <div><b>Conf:</b> <span style="color:{conf_color}; font-weight:700;">{conf:.3f}</span></div>
        <div><b>Strategy:</b> {strat_label}</div>
    """
    if heading != 0.0:
        html += f"    <div><b>Heading:</b> {heading:.1f}°</div>\n"
    if alt != 0.0:
        html += f"    <div><b>Alt:</b> {alt:.1f}m</div>\n"
    if loop_ms != 0.0:
        html += f"    <div><b>Loop:</b> {loop_ms:.1f}ms</div>\n"

    html += f"""
        <div style="margin-top:6px;">
            <a href="{gmaps_url}" target="_blank"
               style="color:#1a73e8; text-decoration:none; font-weight:600;">
               📍 Open in Google Maps →
            </a>
        </div>
    </div>
    """
    return html


def _frame_tooltip(frame_id, conf: float, error_m: Optional[float] = None) -> str:
    """Short hover label for a map marker."""
    if error_m is not None:
        return f"Frame {frame_id} | ERR: {error_m:.1f}m | Conf: {conf:.3f}"
    return f"Frame {frame_id} | Conf: {conf:.3f}"


def _conf_to_color(conf, strategy=""):
    """Return (color_hex, marker_radius) based on confidence/strategy."""
    if strategy == "absolute_lock" or conf >= 0.45:
        return "#00ff44", 5
    elif conf >= 0.2:
        return "#ffaa00", 4
    else:
        return "#ff4444", 3


def _frame_display_color(
    conf: float,
    *,
    error_m: Optional[float] = None,
    strategy: str = "",
) -> tuple[str, int]:
    """Prefer error-based coloring when ground truth is available."""
    if error_m is not None:
        return _error_to_color(error_m)
    return _conf_to_color(conf, strategy)


# ═══════════════════════════════════════════════════════════════════════════════
# LIVE MAP TRACKER — used by simulate_flight.py during simulation
# ═══════════════════════════════════════════════════════════════════════════════

class LiveMapTracker:
    """
    Generates an auto-refreshing HTML map during live simulation.
    
    The HTML file includes a <meta http-equiv="refresh"> tag so the browser
    reloads automatically every few seconds to show updated drone position.
    
    Usage from simulate_flight.py:
        tracker = LiveMapTracker("live_flight.html", update_every=30)
        # In the simulation loop:
        tracker.update(lat, lon, frame_id, confidence, heading, altitude, strategy)
        # After simulation:
        tracker.finalize()
    """

    def __init__(self, output_path: str = "live_flight.html",
                 update_every: int = 30,
                 auto_refresh_sec: int = 3):
        """
        Args:
            output_path: Path to the HTML file to write.
            update_every: Write the HTML file every N frames (to avoid I/O spam).
            auto_refresh_sec: Browser auto-refresh interval in seconds.
        """
        self.output_path = output_path
        self.update_every = update_every
        self.auto_refresh_sec = auto_refresh_sec
        self._positions = []  # List of (lat, lon, frame_id, confidence, heading, alt, strategy)
        self._frame_count = 0
        self._last_write_time = 0.0
        self._start_time = time.time()

    def update(self, lat: float, lon: float,
               frame_id: str = "",
               confidence: float = 0.0,
               heading: float = 0.0,
               altitude: float = 0.0,
               strategy: str = "unknown") -> None:
        """
        Record a new position and periodically write the HTML map.
        
        Args:
            lat: Current latitude (WGS84).
            lon: Current longitude (WGS84).
            frame_id: Frame identifier string.
            confidence: Match confidence (0.0 - 1.0).
            heading: Current heading in degrees.
            altitude: Current altitude in meters.
            strategy: Position strategy (e.g., "absolute_lock", "visual_odometry").
        """
        if lat is None or lon is None:
            return
        if math.isnan(lat) or math.isnan(lon):
            return

        self._positions.append((lat, lon, frame_id, confidence, heading, altitude, strategy))
        self._frame_count += 1

        # Write HTML every N frames or every 2 seconds minimum
        now = time.time()
        if (self._frame_count % self.update_every == 0 or
                now - self._last_write_time > 2.0):
            self._write_map(is_final=False)
            self._last_write_time = now

    def finalize(self) -> str:
        """
        Write the final map (no auto-refresh) and return the path.
        Call this after the simulation loop ends.
        """
        self._write_map(is_final=True)
        return self.output_path

    def _write_map(self, is_final: bool = False) -> None:
        """Generate the folium HTML map file."""
        if not self._positions:
            return

        latest = self._positions[-1]
        center_lat, center_lon = latest[0], latest[1]

        # Create base map centered on latest position — zoom 19 for close-up detail
        m = folium.Map(
            location=[center_lat, center_lon],
            zoom_start=19,
            tiles=None,
            prefer_canvas=True,  # Fixes SVG DOM crash with 6,000+ lines
        )
        _add_tile_layers(m)

        # ── Flight path polyline (color-coded by confidence) ──
        path_coords = [(p[0], p[1]) for p in self._positions]
        
        if len(path_coords) >= 2:
            for i in range(1, len(self._positions)):
                p0 = self._positions[i - 1]
                p1 = self._positions[i]
                color, _ = _conf_to_color(p1[3], p1[6])

                weight = 4 if p1[3] >= 0.45 else (3 if p1[3] >= 0.2 else 2)
                folium.PolyLine(
                    [(p0[0], p0[1]), (p1[0], p1[1])],
                    color=color,
                    weight=weight,
                    opacity=0.8,
                ).add_to(m)

        # ── Clickable markers for EVERY frame (direct addition to m) ──
        for p in self._positions:
            lat, lon, fid, conf, hdg, alt, strat = p
            color, radius = _conf_to_color(conf, strat)
            popup_html = _make_frame_popup(fid, lat, lon, conf, strat, hdg, alt)
            
            folium.CircleMarker(
                [lat, lon],
                radius=radius,
                color=color,
                fill=True,
                fill_color=color,
                fill_opacity=0.85,
                popup=folium.Popup(popup_html, max_width=250),
                tooltip=f"Frame {fid} | Conf: {conf:.3f}",
            ).add_to(m)

        # ── Start marker ──
        start = self._positions[0]
        folium.Marker(
            [start[0], start[1]],
            popup=folium.Popup(
                _make_frame_popup(start[2], start[0], start[1], start[3], start[6], start[4], start[5]),
                max_width=250,
            ),
            tooltip="START",
        ).add_to(m)

        # ── Current position marker (pulsing ant path during live) ──
        if not is_final:
            plugins.AntPath(
                path_coords[-min(50, len(path_coords)):],
                color="#00ccff",
                weight=5,
                opacity=0.7,
                delay=800,
            ).add_to(m)

        # ── Latest / End marker ──
        end = self._positions[-1]
        marker_label = "CURRENT" if not is_final else "END"
        
        folium.Marker(
            [end[0], end[1]],
            popup=folium.Popup(
                _make_frame_popup(end[2], end[0], end[1], end[3], end[6], end[4], end[5]),
                max_width=250,
            ),
            tooltip=f"{marker_label} — Frame {end[2]}",
        ).add_to(m)

        # ── Status info box ──
        status = "🔴 LIVE" if not is_final else "✅ COMPLETE"
        info_html = f"""
        <div style="position:fixed; top:10px; left:60px; z-index:9999;
                    background:rgba(0,0,0,0.85); color:white;
                    padding:12px 18px; border-radius:10px;
                    font-family:'Segoe UI',Arial,sans-serif; font-size:13px;
                    box-shadow: 0 2px 12px rgba(0,0,0,0.4);
                    border: 1px solid rgba(255,255,255,0.15);">
            <div style="font-size:16px; font-weight:700; margin-bottom:6px;">
                VGPS Flight Tracker {status}
            </div>
            <div>Frames: <b>{len(self._positions)}</b></div>
            <div>Current: <b>{end[0]:.6f}°N, {end[1]:.6f}°E</b></div>
            <div>Confidence: <b>{end[3]:.3f}</b></div>
            <div>Strategy: <b>{end[6]}</b></div>
            <div>Heading: <b>{end[4]:.1f}°</b> | Alt: <b>{end[5]:.1f}m</b></div>
            <div style="margin-top:6px; font-size:11px; color:#aaa;">
                🟢 = Map Lock &nbsp; 🟡 = Weak Match &nbsp; 🔴 = VO Fallback
            </div>
        </div>
        """
        m.get_root().html.add_child(folium.Element(info_html))

        # ── Auto-refresh meta tag (only during live mode) ──
        if not is_final:
            refresh_tag = f'<meta http-equiv="refresh" content="{self.auto_refresh_sec}">'
            m.get_root().header.add_child(folium.Element(refresh_tag))

        # ── Google Maps link for the current position ──
        gmaps_link = f"""
        <div style="position:fixed; bottom:10px; left:60px; z-index:9999;
                    background:rgba(0,0,0,0.8); padding:8px 14px;
                    border-radius:8px; font-family:Arial,sans-serif;">
            <a href="https://www.google.com/maps?q={end[0]:.7f},{end[1]:.7f}"
               target="_blank"
               style="color:#4dabf7; text-decoration:none; font-size:13px;">
               📍 Open in Google Maps →
            </a>
        </div>
        """
        m.get_root().html.add_child(folium.Element(gmaps_link))

        # Write the file
        m.save(self.output_path)


# ═══════════════════════════════════════════════════════════════════════════════
# POST-FLIGHT MAP — standalone CLI to visualize existing CSV results
# ═══════════════════════════════════════════════════════════════════════════════

def generate_postflight_map(csv_path: str,
                            output_path: str = "flight_map.html",
                            every: int = 1,
                            waypoints_path: Optional[str] = None) -> str:
    """
    Read a sim_results.csv and generate a full interactive flight path map.
    
    Every frame gets a clickable marker with a popup showing coordinates,
    confidence, strategy, and a direct Google Maps link. Markers are grouped
    via MarkerCluster so the browser stays fast even with thousands of frames.
    When zoomed in (zoom >= 19), all individual markers become visible.
    
    Args:
        csv_path: Path to the simulation results CSV.
        output_path: Path for the output HTML file.
        every: Sample every Nth frame (1 = all frames, 10 = every 10th frame).
        waypoints_path: Optional path to Mission Planner waypoint file for overlay.
    
    Returns:
        Path to the generated HTML file.
    """
    positions = []
    
    with open(csv_path, newline="") as fh:
        reader = csv.DictReader(fh)
        for idx, row in enumerate(reader):
            if idx % every != 0:
                continue
            
            clat = row.get("computed_lat", row.get("est_lat", "")).strip()
            clon = row.get("computed_lon", row.get("est_lon", "")).strip()
            
            if not clat or not clon:
                continue
            
            try:
                lat = float(clat)
                lon = float(clon)
            except ValueError:
                continue
            
            if math.isnan(lat) or math.isnan(lon):
                continue
            
            conf_str = row.get("confidence", row.get("map_confidence", "0.0"))
            conf = float(conf_str or "0.0")
            frame_id = row.get("frame_id", row.get("frame_index", str(idx)))
            loop_ms = float(row.get("loop_ms", "0.0") or "0.0")
            error_m = _parse_optional_float(row.get("error_m", ""))
            gt_lat = _parse_optional_float(row.get("gt_lat", ""))
            gt_lon = _parse_optional_float(row.get("gt_lon", ""))
            gt_alt = _parse_optional_float(row.get("gt_alt", ""))
            gt_heading = _parse_optional_float(row.get("gt_heading", ""))
            nav_state = row.get("nav_state", "").strip()

            positions.append({
                "lat": lat,
                "lon": lon,
                "frame_id": frame_id,
                "confidence": conf,
                "loop_ms": loop_ms,
                "error_m": error_m,
                "gt_lat": gt_lat,
                "gt_lon": gt_lon,
                "gt_alt": gt_alt,
                "gt_heading": gt_heading,
                "nav_state": nav_state,
            })

    if not positions:
        print(f"ERROR: No valid coordinates found in {csv_path}")
        sys.exit(1)

    print(f"Loaded {len(positions)} valid positions from {csv_path}")
    
    # Center on the median position
    mid = len(positions) // 2
    center_lat = positions[mid]["lat"]
    center_lon = positions[mid]["lon"]

    # Zoom 19 for close-up detail — you can see individual buildings/roads
    m = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=19,
        tiles=None,
        prefer_canvas=True,  # Fixes SVG DOM crash with 6,000+ lines
    )
    _add_tile_layers(m)

    errors = [p["error_m"] for p in positions if p["error_m"] is not None]
    has_gt = len(errors) > 0
    gt_points = [
        (p["gt_lat"], p["gt_lon"])
        for p in positions
        if p["gt_lat"] is not None and p["gt_lon"] is not None
    ]

    if len(gt_points) > 1:
        folium.PolyLine(
            gt_points,
            color="#00ccff",
            weight=3,
            opacity=0.75,
            dash_array="6, 8",
            tooltip="Ground truth (SRT)",
        ).add_to(m)

    # ── Estimated flight path (color-coded by ERR or confidence) ──
    if len(positions) > 1:
        current_path = [(positions[0]["lat"], positions[0]["lon"])]
        p1 = positions[1]
        current_color, _ = _frame_display_color(
            p1["confidence"], error_m=p1["error_m"],
        )
        current_weight = 4 if (p1["error_m"] or 0) < 10 or p1["confidence"] >= 0.45 else (
            3 if (p1["error_m"] or 999) < 30 or p1["confidence"] >= 0.2 else 2
        )

        for i in range(1, len(positions)):
            p = positions[i]
            color, _ = _frame_display_color(p["confidence"], error_m=p["error_m"])
            weight = 4 if (p["error_m"] or 0) < 10 or p["confidence"] >= 0.45 else (
                3 if (p["error_m"] or 999) < 30 or p["confidence"] >= 0.2 else 2
            )

            current_path.append((p["lat"], p["lon"]))

            if color != current_color or weight != current_weight or i == len(positions) - 1:
                folium.PolyLine(
                    current_path,
                    color=current_color,
                    weight=current_weight,
                    opacity=0.8,
                ).add_to(m)

                current_path = [(p["lat"], p["lon"])]
                current_color = color
                current_weight = weight

    waypoints = []
    if waypoints_path and os.path.isfile(waypoints_path):
        waypoints = _parse_mission_waypoints(waypoints_path)
    if waypoints:
        wp_coords = [(lat, lon) for lat, lon, _ in waypoints] + [waypoints[0]]
        folium.PolyLine(
            wp_coords,
            color="#0066ff",
            weight=3,
            opacity=0.9,
            dash_array="8, 8",
        ).add_to(m)
        folium.Marker(
            [waypoints[0][0], waypoints[0][1]],
            tooltip="Mission waypoints",
            icon=folium.Icon(color="blue", icon="info-sign"),
        ).add_to(m)

    # ── Clickable markers for sampled frames (direct addition to m) ──
    marker_step = max(1, len(positions) // 500)
    for idx, p in enumerate(positions):
        if idx % marker_step != 0 and idx != len(positions) - 1:
            continue
            
        conf = p["confidence"]
        color, radius = _frame_display_color(conf, error_m=p["error_m"])
        popup_html = _make_frame_popup(
            p["frame_id"], p["lat"], p["lon"], conf,
            loop_ms=p["loop_ms"],
            error_m=p["error_m"],
            gt_lat=p["gt_lat"],
            gt_lon=p["gt_lon"],
            heading=p["gt_heading"] or 0.0,
            alt=p["gt_alt"] or 0.0,
        )

        folium.CircleMarker(
            [p["lat"], p["lon"]],
            radius=radius,
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.85,
            popup=folium.Popup(popup_html, max_width=280),
            tooltip=_frame_tooltip(p["frame_id"], conf, p["error_m"]),
        ).add_to(m)

    # ── Start marker ──
    s = positions[0]
    folium.Marker(
        [s["lat"], s["lon"]],
        popup=folium.Popup(
            _make_frame_popup(
                s["frame_id"], s["lat"], s["lon"], s["confidence"],
                loop_ms=s["loop_ms"],
                error_m=s["error_m"],
                gt_lat=s["gt_lat"],
                gt_lon=s["gt_lon"],
                heading=s["gt_heading"] or 0.0,
                alt=s["gt_alt"] or 0.0,
            ),
            max_width=280,
        ),
        tooltip="START",
    ).add_to(m)

    # ── End marker ──
    e = positions[-1]
    folium.Marker(
        [e["lat"], e["lon"]],
        popup=folium.Popup(
            _make_frame_popup(
                e["frame_id"], e["lat"], e["lon"], e["confidence"],
                loop_ms=e["loop_ms"],
                error_m=e["error_m"],
                gt_lat=e["gt_lat"],
                gt_lon=e["gt_lon"],
                heading=e["gt_heading"] or 0.0,
                alt=e["gt_alt"] or 0.0,
            ),
            max_width=280,
        ),
        tooltip="END",
        icon=folium.Icon(color="red", icon="stop", prefix="fa"),
    ).add_to(m)

    # ── Summary info box ──
    total_dist = 0.0
    for i in range(1, len(positions)):
        dlat = positions[i]["lat"] - positions[i-1]["lat"]
        dlon = positions[i]["lon"] - positions[i-1]["lon"]
        total_dist += math.sqrt(
            (dlat * 111111) ** 2 +
            (dlon * 111111 * math.cos(math.radians(positions[i]["lat"]))) ** 2
        )
    
    avg_conf = sum(p["confidence"] for p in positions) / len(positions)
    high_conf = sum(1 for p in positions if p["confidence"] >= 0.45)
    high_conf_pct = high_conf / len(positions) * 100

    err_stats_html = ""
    legend_err_html = ""
    if has_gt:
        mean_err = sum(errors) / len(errors)
        max_err = max(errors)
        final_err = errors[-1]
        within_10 = sum(1 for e in errors if e < 10) / len(errors) * 100
        err_stats_html = f"""
        <div style="margin-top:8px; padding-top:8px; border-top:1px solid rgba(255,255,255,0.15);">
            <div>Mean ERR: <b>{mean_err:.2f} m</b></div>
            <div>Max ERR: <b>{max_err:.2f} m</b></div>
            <div>Final ERR: <b>{final_err:.2f} m</b></div>
            <div>Within 10 m: <b>{within_10:.1f}%</b></div>
        </div>"""
        legend_err_html = """
            🟢 ERR &lt;10 m &nbsp; 🟡 10–30 m &nbsp; 🟠 30–100 m &nbsp; 🔴 &gt;100 m<br>
            <span style="color:#00ccff;">━━</span> Cyan dashed = ground truth (SRT)<br>"""

    info_html = f"""
    <div style="position:fixed; top:10px; left:60px; z-index:9999;
                background:rgba(0,0,0,0.88); color:white;
                padding:14px 20px; border-radius:12px;
                font-family:'Segoe UI',Arial,sans-serif; font-size:13px;
                box-shadow: 0 2px 16px rgba(0,0,0,0.5);
                border: 1px solid rgba(255,255,255,0.12);
                max-width: 340px;">
        <div style="font-size:16px; font-weight:700; margin-bottom:8px;">
            ✅ VGPS Post-Flight Analysis
        </div>
        <div>Total Frames: <b>{len(positions)}</b> (sampled every {every})</div>
        <div>Flight Distance: <b>{total_dist:.0f} m</b></div>
        <div>Avg Confidence: <b>{avg_conf:.3f}</b></div>
        <div>Map Lock Rate: <b>{high_conf_pct:.1f}%</b> ({high_conf}/{len(positions)})</div>
        {err_stats_html}
        <div style="margin-top:8px;">
            Start: <b>{s['lat']:.6f}°N, {s['lon']:.6f}°E</b><br>
            End: <b>{e['lat']:.6f}°N, {e['lon']:.6f}°E</b>
        </div>
        <div style="margin-top:8px; font-size:11px; color:#aaa;">
            {legend_err_html}
            🟢 = Map Lock (&ge;0.45) &nbsp;
            🟡 = Weak Match (&ge;0.2) &nbsp;
            🔴 = VO Fallback<br>
            💡 Click any dot for ERR, GT coords, and GMaps link.
        </div>
    </div>
    """
    m.get_root().html.add_child(folium.Element(info_html))

    # Google Maps links
    gmaps_html = f"""
    <div style="position:fixed; bottom:10px; left:60px; z-index:9999;
                background:rgba(0,0,0,0.8); padding:8px 14px;
                border-radius:8px; font-family:Arial,sans-serif;">
        <a href="https://www.google.com/maps?q={s['lat']:.7f},{s['lon']:.7f}"
           target="_blank"
           style="color:#4dabf7; text-decoration:none; font-size:13px;">
           📍 Start in GMaps
        </a>
        &nbsp;&nbsp;|&nbsp;&nbsp;
        <a href="https://www.google.com/maps?q={e['lat']:.7f},{e['lon']:.7f}"
           target="_blank"
           style="color:#f76d6d; text-decoration:none; font-size:13px;">
           📍 End in GMaps
        </a>
    </div>
    """
    m.get_root().html.add_child(folium.Element(gmaps_html))

    m.save(output_path)
    print(f"✅ Map saved to: {output_path}")
    print(f"   Open in browser: file://{os.path.abspath(output_path)}")
    return output_path


# ═══════════════════════════════════════════════════════════════════════════════
# CLI Entry Point
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="VGPS Flight Map Visualizer — plot simulation results on OSM map."
    )
    parser.add_argument("--csv", required=True, help="Path to sim_results.csv.")
    parser.add_argument("--output", default="flight_map.html", help="Output HTML file.")
    parser.add_argument("--every", type=int, default=1,
                        help="Sample every Nth frame (default: 1 = all frames).")
    parser.add_argument("--waypoints", default=None,
                        help="Path to Mission Planner waypoint file for overlay.")
    
    args = parser.parse_args()
    
    if not os.path.isfile(args.csv):
        print(f"ERROR: CSV file not found: {args.csv}")
        sys.exit(1)
    
    generate_postflight_map(args.csv, args.output, args.every, waypoints_path=args.waypoints)


if __name__ == "__main__":
    main()
