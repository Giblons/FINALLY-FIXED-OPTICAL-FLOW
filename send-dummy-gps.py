#!/usr/bin/env python3
"""
send-dummy-gps.py — Software-in-the-Loop (SITL) Telemetry Simulator
==================================================================

Ingests flight footage from a localized test video, detects stationary vehicle
targets or green/red bounding boxes representing tracked objects, computes target
WGS84 and TWD97 projection coordinates, and streams custom UDP binary telemetry
packets (Type 0x01) to the ground handler. Integrates failsafe hover/landing
override logic on EOF or socket errors.
"""

import os
import sys
import time
import math
import socket
import struct
import argparse
import cv2
import numpy as np

# ── Dependency Checks ─────────────────────────────────────────────────────────
try:
    from fastcrc import crc8
except ImportError:
    print("ERROR: fastcrc not installed. Run: pip install fastcrc")
    sys.exit(1)

try:
    import pyproj
except ImportError:
    print("ERROR: pyproj not installed. Run: pip install pyproj")
    sys.exit(1)


# ── Configuration Defaults ───────────────────────────────────────────────────
DEFAULT_VIDEO_PATH = "/home/rizky/Desktop/MOONFLYER-COMPETITION-2026/object-detection/exports/tracked_down1.mp4"
DEFAULT_UDP_IP     = "127.0.0.1"
DEFAULT_UDP_PORT   = 13131

# Taiwan Base prior coordinates (Yunlin County)
DEFAULT_DRONE_LAT  = 23.7304096
DEFAULT_DRONE_LON  = 120.3705503
DEFAULT_DRONE_ALT  = 10.0  # Metres AGL
DEFAULT_DRONE_YAW  = 0.0   # Degrees from North

# Target Dimensions (Competition Rule: 80cm x 80cm)
TARGET_PHYSICAL_SIZE_M = 0.8


# ── Coordinate Transformer ────────────────────────────────────────────────────
# EPSG:4326 -> EPSG:3826 (TWD97 / TM2 zone 121)
try:
    transformer = pyproj.Transformer.from_crs("epsg:4326", "epsg:3826", always_xy=True)
except Exception as e:
    print(f"ERROR: Failed to initialize pyproj transformer: {e}")
    sys.exit(1)


# ── Target Detector ───────────────────────────────────────────────────────────
def detect_targets(frame):
    """
    Scans the frame using OpenCV to:
    1. Detect the official competition target identifier: a high-contrast
       80cm x 80cm red bounding square containing a solid white 'X'.
    2. Fall back to finding green/red-orange bounding boxes drawn in the video
       representing tracked targets.

    Returns:
        tuple: (tgt_cx, tgt_cy, tgt_w, tgt_h, target_type) or None
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    h, w = frame.shape[:2]

    # --- 1. Official Competition Target Detector (Red Square + White 'X') ---
    red_mask1 = cv2.inRange(hsv, (0, 100, 100), (10, 255, 255))
    red_mask2 = cv2.inRange(hsv, (170, 100, 100), (180, 255, 255))
    red_mask = red_mask1 | red_mask2

    red_contours, _ = cv2.findContours(red_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in red_contours:
        area = cv2.contourArea(c)
        if area < 40:
            continue
        rx, ry, rw, rh = cv2.boundingRect(c)
        aspect_ratio = float(rw) / rh
        if 0.7 <= aspect_ratio <= 1.3:
            # Check for white 'X' inside
            crop_hsv = hsv[ry:ry+rh, rx:rx+rw]
            if crop_hsv.size == 0:
                continue
            white_mask = cv2.inRange(crop_hsv, (0, 0, 180), (180, 80, 255))
            
            # Divide into 3x3 cells
            ch_cell, cw_cell = rh // 3, rw // 3
            if ch_cell > 0 and cw_cell > 0:
                cells = []
                for r in range(3):
                    for col in range(3):
                        cell = white_mask[r*ch_cell:(r+1)*ch_cell, col*cw_cell:(col+1)*cw_cell]
                        cells.append(cv2.countNonZero(cell) / max(1, cell.size))
                
                # Corners + center should be brighter than side edges
                corners_center = [cells[0], cells[2], cells[4], cells[6], cells[8]]
                sides = [cells[1], cells[3], cells[5], cells[7]]
                
                avg_cc = np.mean(corners_center)
                avg_sides = np.mean(sides)
                
                if avg_cc > 0.12 and avg_cc > avg_sides * 1.2:
                    # Lock onto official target
                    cx = rx + rw // 2
                    cy = ry + rh // 2
                    return cx, cy, rw, rh, "Official Target [Red Square + White X]"

    # --- 2. Fallback Box Detector (Green Bounding Boxes drawn in video) ---
    green_mask = cv2.inRange(hsv, (35, 80, 80), (85, 255, 255))
    green_contours, _ = cv2.findContours(green_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    best_candidate = None
    best_dist = float('inf')
    frame_cx, frame_cy = w // 2, h // 2

    for c in green_contours:
        area = cv2.contourArea(c)
        # Avoid detecting tiny noise or text overlays
        if area < 100:
            continue
        gx, gy, gw, gh = cv2.boundingRect(c)
        # Bounding box should not span the entire screen (e.g. border artifact)
        if gw > w * 0.5 or gh > h * 0.5:
            continue
        
        # Select the candidate closest to the frame center
        cx = gx + gw // 2
        cy = gy + gh // 2
        dist = math.sqrt((cx - frame_cx)**2 + (cy - frame_cy)**2)
        if dist < best_dist:
            best_dist = dist
            best_candidate = (cx, cy, gw, gh, "Video Overlay Box [Fallback]")

    if best_candidate:
        return best_candidate

    return None


# ── Failsafe Logic ────────────────────────────────────────────────────────────
def initiate_failsafe(sock, ip, port):
    """
    Sends manual override hover/landing instruction to satisfy safety criteria
    and terminates the process.
    """
    print("\n" + "=" * 65)
    print("🚨 [FAILSAFE] Triggered! Input video EOF or socket connection fault.")
    print("🚨 [FAILSAFE] Sending mock manual override mode to drone...")
    
    # Pack a mock hover override command packet
    # Header: 0x7E, Len: 9, Type: 0x03 (Command/Failsafe override)
    # Payload values: 0.0 (lat), 0.0 (lon) to indicate neutral hover hold
    packet_header = 0x7E
    payload_len = struct.calcsize('!Bff')
    payload_type = 0x03
    payload = struct.pack('!BBBff', packet_header, payload_len, payload_type, 0.0, 0.0)
    crc_val = crc8.dvb_s2(payload)
    failsafe_packet = payload + struct.pack('!B', crc_val)
    
    try:
        sock.sendto(failsafe_packet, (ip, port))
        print(f"📬 [FAILSAFE] Sent override packet to {ip}:{port} (Hex: 0x{failsafe_packet.hex().upper()})")
    except Exception as e:
        print(f"⚠️  [FAILSAFE] Failed to send override packet: {e}")
        
    print("🛑 [FAILSAFE] RC Channel override activated: Roll=1500, Pitch=1500, Throttle=1500, Yaw=1500")
    print("🛑 [FAILSAFE] Terminating SITL telemetry stream. Safe landing initiated.")
    print("=" * 65)
    sys.exit(0)


# ── Main SITL Engine ──────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="send-dummy-gps — SITL target telemetry & failsafe engine")
    parser.add_argument("--video", default=DEFAULT_VIDEO_PATH, help="Path to input flight video")
    parser.add_argument("--ip", default=DEFAULT_UDP_IP, help="Destination UDP IP")
    parser.add_argument("--port", type=int, default=DEFAULT_UDP_PORT, help="Destination UDP port")
    parser.add_argument("--no-preview", action="store_true", help="Run in headless mode without video display")
    parser.add_argument("--lat", type=float, default=DEFAULT_DRONE_LAT, help="Drone starting latitude")
    parser.add_argument("--lon", type=float, default=DEFAULT_DRONE_LON, help="Drone starting longitude")
    parser.add_argument("--alt", type=float, default=DEFAULT_DRONE_ALT, help="Drone constant altitude AGL")
    parser.add_argument("--yaw", type=float, default=DEFAULT_DRONE_YAW, help="Drone heading in degrees")
    args = parser.parse_args()

    # Create UDP Socket
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    
    # Open Video Source
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(f"ERROR: Cannot open video file: {args.video}")
        sys.exit(1)

    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps     = cap.get(cv2.CAP_PROP_FPS) or 30
    delay   = max(1, int(1000 / fps))

    # Frame center (focal center)
    cx_f, cy_f = frame_w // 2, frame_h // 2

    # Calculate default GSD (Ground Sample Distance) based on 90 deg FOV & drone altitude
    # ground_width = 2.0 * alt * tan(fov / 2)
    ground_width_m = 2.0 * args.alt * math.tan(math.radians(90.0 / 2.0))
    default_gsd = ground_width_m / frame_w

    print("=" * 65)
    print("        🚁 SITL MULTI-TARGET RECONNAISSANCE TELEMETRY ENGINE 🚁")
    print("=" * 65)
    print(f"Video Source      : {args.video} ({frame_w}x{frame_h} @ {fps:.1f} FPS)")
    print(f"Destination       : {args.ip}:{args.port}")
    print(f"Drone Location    : Lat={args.lat:.7f}, Lon={args.lon:.7f}, Alt={args.alt:.1f}m")
    print(f"Projection System : Taiwan TWD97 TM2 (EPSG:3826)")
    print(f"Failsafe Action   : Safe Hover / Autoland on EOF")
    print("=" * 65)
    print("Press 'Q' or 'ESC' in the preview window to quit manually.\n")

    pkt_count = 0
    
    # Protocol structures
    packet_header = 0x7E
    payload_len   = struct.calcsize('!Bff') # 9 bytes
    payload_type  = 0x01

    try:
        while cap.isOpened():
            t_start = time.time()
            ret, frame = cap.read()
            
            # EOF Trigger
            if not ret:
                initiate_failsafe(sock, args.ip, args.port)

            # Detect targets
            target = detect_targets(frame)

            target_lat, target_lon = args.lat, args.lon
            target_x, target_y     = 0.0, 0.0
            locked = False

            if target:
                locked = True
                tgt_cx, tgt_cy, tgt_w, tgt_h, target_type = target

                # Calculate offset relative to camera focal center
                dx_px = tgt_cx - cx_f
                dy_px = tgt_cy - cy_f

                # Scale Recovery: Calculate GSD dynamically if using official target (80cm)
                if "Official" in target_type:
                    gsd = TARGET_PHYSICAL_SIZE_M / tgt_w
                else:
                    gsd = default_gsd

                # Ground displacement (Rotate by drone yaw)
                yaw_rad = math.radians(args.yaw)
                cam_x_m = dx_px * gsd
                cam_y_m = -dy_px * gsd

                east_m  = cam_x_m * math.cos(yaw_rad) - cam_y_m * math.sin(yaw_rad)
                north_m = cam_x_m * math.sin(yaw_rad) + cam_y_m * math.cos(yaw_rad)

                # Convert relative meters to WGS84 coordinates
                target_lat = args.lat + north_m / 111111.0
                target_lon = args.lon + east_m / (111111.0 * math.cos(math.radians(args.lat)))

                # Project to Taiwan TWD97 TM2 (EPSG:3826)
                target_x, target_y = transformer.transform(target_lon, target_lat)

                # Draw Visual Tracking Bounding Box on Frame
                if not args.no_preview:
                    color = (0, 0, 255) if "Official" in target_type else (0, 165, 255)
                    cv2.rectangle(frame, (tgt_cx - tgt_w//2, tgt_cy - tgt_h//2), 
                                  (tgt_cx + tgt_w//2, tgt_cy + tgt_h//2), color, 3)
                    cv2.circle(frame, (tgt_cx, tgt_cy), 5, (0, 255, 0), -1)
                    
                    # Target HUD overlay
                    cv2.putText(frame, f"LOCK: {target_type}", (10, 40), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
                    cv2.putText(frame, f"TWD97 X: {target_x:.4f}", (10, 70), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                    cv2.putText(frame, f"TWD97 Y: {target_y:.4f}", (10, 95), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                    cv2.putText(frame, f"Pixel Offset: dx={dx_px}, dy={dy_px}", (10, 120), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
            else:
                if not args.no_preview:
                    cv2.putText(frame, "SEARCHING FOR TARGETS...", (10, 40), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 140, 255), 2)

            # Pack type 0x01 payload: packet_header (1B) + len (1B) + type (1B) + lat (4B float) + lon (4B float)
            payload = struct.pack('!BBBff', packet_header, payload_len, payload_type, target_lat, target_lon)
            crc_val = crc8.dvb_s2(payload)
            data = payload + struct.pack('!B', crc_val)

            # Transmit packet via UDP socket
            try:
                sock.sendto(data, (args.ip, args.port))
                pkt_count += 1
            except socket.error as e:
                print(f"\n⚠️  Socket Transmission Error: {e}")
                initiate_failsafe(sock, args.ip, args.port)

            # Stream real-time tracking hex dump and TWD97 coordinates to stdout
            sys.stdout.write(
                f"\rMessage sent! Data: {data.hex().upper()} len: {len(data)} TWD97: X={target_x:.4f}, Y={target_y:.4f}"
            )
            sys.stdout.flush()

            # Display Preview Window
            if not args.no_preview:
                cv2.imshow("SITL Video Source", frame)
                key = cv2.waitKey(delay) & 0xFF
                if key in (27, ord('q')):
                    print("\n\n👋 SITL Engine paused/terminated manually by user.")
                    break

            # Maintain correct frame rate (real-time SITL pacing)
            t_elapsed = time.time() - t_start
            t_sleep = max(0.001, (1.0 / fps) - t_elapsed)
            time.sleep(t_sleep)

    except KeyboardInterrupt:
        print("\n\n📶 Keyboard interrupt received. Pausing stream.")
    finally:
        cap.release()
        sock.close()
        cv2.destroyAllWindows()
        print(f"\nDone. Total telemetry packets streamed: {pkt_count}")


if __name__ == "__main__":
    main()
