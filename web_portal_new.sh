#!/usr/bin/env bash
set -euo pipefail

# Starts both halves of the Unitree RL real-hardware Web Control Portal together
# (for Go2, uses go2_ctrl_new with automatic MotionSwitcherClient release/restore;
# for other robots, launches their built controller binary):
#   1. websocketd, exposing the selected robot controller on port 8888
#   2. a plain HTTP server for index.html + 3D URDF Digital Twin on port 8889
#
# Supported robots: go2 (default), go2w, b2, h1, g1_23dof, g1_29dof
# NOTE: Tested on Go2 only. Non-Go2 C++ controllers use standard Unitree CLI/joystick
#       input by default unless adapted to the JSON WebSocket bridge in deploy/robots/go2/main_new.cpp.
#
# Usage:
#   ./web_portal_new.sh [robot] [network_interface]   (default: go2 eth0)
#   ./web_portal_new.sh [network_interface]           (shorthand for go2)
# Ctrl+C stops both.
#
# IMPORTANT: websocketd forks a *new* controller process per websocket connection
# and kills it when that connection closes. --maxforks=1 caps it at one instance at
# a time, but reloading the browser tab still kills the running process -- taking
# DDS/FSM state with it -- and starts a fresh one. Keep the physical controller
# within reach as your real emergency stop.

ROBOT="go2"
NETWORK_IFACE="eth0"

is_known_robot() {
    case "$1" in
        go2|go2w|b2|h1|g1_23dof|g1_29dof) return 0 ;;
        *) return 1 ;;
    esac
}

if [[ $# -eq 1 ]]; then
    if is_known_robot "$1"; then
        ROBOT="$1"
    else
        NETWORK_IFACE="$1"
    fi
elif [[ $# -ge 2 ]]; then
    ROBOT="$1"
    NETWORK_IFACE="$2"
fi

case "${ROBOT}" in
    go2)      ROBOT_DIR="deploy/robots/go2";      BIN="./${ROBOT_DIR}/build/go2_ctrl_new" ;;
    go2w)     ROBOT_DIR="deploy/robots/go2w";     BIN="./${ROBOT_DIR}/build/go2w_ctrl" ;;
    b2)       ROBOT_DIR="deploy/robots/b2";       BIN="./${ROBOT_DIR}/build/b2_ctrl" ;;
    h1)       ROBOT_DIR="deploy/robots/h1";       BIN="./${ROBOT_DIR}/build/h1_ctrl" ;;
    g1_23dof) ROBOT_DIR="deploy/robots/g1_23dof"; BIN="./${ROBOT_DIR}/build/g1_ctrl" ;;
    g1_29dof) ROBOT_DIR="deploy/robots/g1_29dof"; BIN="./${ROBOT_DIR}/build/g1_ctrl" ;;
    *)
        echo "Unsupported robot '${ROBOT}'. Choose one of: go2, go2w, b2, h1, g1_23dof, g1_29dof" >&2
        exit 1
        ;;
esac

if [[ ! -x "${BIN}" ]]; then
    echo "Controller binary not found: ${BIN}" >&2
    echo "Build it first:" >&2
    echo "  cd ${ROBOT_DIR} && mkdir -p build && cd build && cmake .. && make -j" >&2
    exit 1
fi

if [[ "${ROBOT}" != "go2" ]]; then
    echo "NOTE: Web portal has been tested on Go2 only."
    echo "      Automatic MotionSwitcherClient + JSON WebSocket bridge is currently implemented in deploy/robots/go2/main_new.cpp."
fi

WS_PORT=8888
UI_PORT=8889
UI_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

pids=()

cleanup() {
    echo ""
    echo "Shutting down..."
    for pid in "${pids[@]}"; do
        kill "$pid" 2>/dev/null || true
    done
    wait 2>/dev/null || true
}
trap cleanup EXIT INT TERM

echo "Starting websocketd on port ${WS_PORT} -> ${BIN} --network ${NETWORK_IFACE}"
websocketd --port="${WS_PORT}" --maxforks=1 -- "${BIN}" --network "${NETWORK_IFACE}" &
pids+=($!)

echo "Serving UI from ${UI_DIR} on port ${UI_PORT}"
python3 -m http.server "${UI_PORT}" --directory "${UI_DIR}" &
pids+=($!)

echo ""
echo "Robot: ${ROBOT} (tested on Go2 only)"
echo "Open:  http://localhost:${UI_PORT}/index.html?robot=${ROBOT}"
echo "Press Ctrl+C to stop both."

wait
