#!/usr/bin/env bash
# setup.sh — One-time SBC Setup Script for UAV GNSS-Denied Navigation
#
# Run as root or with sudo:
#   sudo bash setup.sh
#
# What this does:
#   1. Updates system packages
#   2. Installs Python 3.11+ and pip
#   3. Creates a virtual environment
#   4. Installs Python dependencies
#   5. Enables UART serial ports (Radxa / RPi specific)
#   6. Sets UART port permissions

set -e

echo "============================================================"
echo "  UAV GNSS-Denied Navigation — SBC Setup"
echo "============================================================"

# ── 1. System packages ────────────────────────────────────────────────────────
echo "[1/6] Updating system packages…"
apt-get update -qq
apt-get install -y --no-install-recommends \
    python3 python3-pip python3-venv \
    libopencv-dev python3-opencv \
    libserial-dev \
    ffmpeg \
    git \
    v4l-utils

# ── 2. Virtual environment ───────────────────────────────────────────────────
echo "[2/6] Creating Python virtual environment…"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${SCRIPT_DIR}/.venv"

if [ ! -d "${VENV_DIR}" ]; then
    python3 -m venv "${VENV_DIR}"
fi
source "${VENV_DIR}/bin/activate"

# ── 3. Python dependencies ───────────────────────────────────────────────────
echo "[3/6] Installing Python dependencies…"
pip install --upgrade pip wheel
pip install -r "${SCRIPT_DIR}/requirements.txt"

# ── 4. UART / Serial port configuration (Radxa Cubie A7Z) ────────────────────
echo "[4/6] Configuring serial ports…"

# Add user to dialout group for UART access
if id -nG "$SUDO_USER" | grep -qw dialout; then
    echo "  User already in dialout group."
else
    usermod -aG dialout "${SUDO_USER:-$USER}"
    echo "  Added ${SUDO_USER:-$USER} to dialout group (re-login required)."
fi

# Disable serial console on /dev/ttyAMA0 (if using it for MAVLink)
if systemctl is-enabled serial-getty@ttyAMA0.service &>/dev/null; then
    systemctl disable --now serial-getty@ttyAMA0.service
    echo "  Disabled serial-getty on ttyAMA0."
fi

# ── 5. Frame output directory for simulation ─────────────────────────────────
echo "[5/6] Creating test directories…"
mkdir -p "${SCRIPT_DIR}/tests/frames"
mkdir -p "${SCRIPT_DIR}/logs"

# ── 6. Permissions ──────────────────────────────────────────────────────────
echo "[6/6] Setting permissions…"
chmod +x "${SCRIPT_DIR}/main.py"
chmod +x "${SCRIPT_DIR}/tools/mbtiles_to_pkl.py"
chmod +x "${SCRIPT_DIR}/tools/verify_pkl.py"
chmod +x "${SCRIPT_DIR}/tests/simulate_flight.py"

echo ""
echo "============================================================"
echo "  Setup complete!"
echo ""
echo "  NEXT STEPS:"
echo "  1. Copy your .mbtiles file to this directory."
echo "  2. Edit config.py — update FLIGHT_TEST_BBOX."
echo "  3. Convert database:"
echo "     python tools/mbtiles_to_pkl.py \\"
echo "         --input source_map.mbtiles \\"
echo "         --output flight_area_db.pkl \\"
echo "         --zoom 18 \\"
echo "         --bbox 'north=3.2,south=3.0,east=101.8,west=101.5'"
echo "  4. Verify:"
echo "     python tools/verify_pkl.py flight_area_db.pkl --check-coverage"
echo "  5. Run:"
echo "     python main.py --sim-mavlink --sim-nmea"
echo "============================================================"
