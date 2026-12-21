#!/bin/bash
# Start standalone Unitree As2 sport_raw_bridge (UDP 127.0.0.1:9998 -> DDS rt/api/sport/request).
# Shared by both as2_nav and as2_follow without mutual interference.
set -u

NAV="${AS2_NAV_DIR:-/home/unitree/ros2_ws/as2_nav}"
BRIDGE="${AS2_SPORT_BRIDGE_BIN:-$NAV/host_tools/bin/sport_raw_bridge}"
PID_FILE="${AS2_SPORT_BRIDGE_PID:-/tmp/sport_raw_bridge.pid}"
LOG_FILE="${AS2_SPORT_BRIDGE_LOG:-/tmp/sport_raw_bridge.log}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

CHECK_SCRIPT="$SCRIPT_DIR/check_sport_bridge.sh"
[ -f "$CHECK_SCRIPT" ] || CHECK_SCRIPT="$NAV/scripts/check_sport_bridge.sh"

if [ -f "$CHECK_SCRIPT" ] && bash "$CHECK_SCRIPT" >/dev/null 2>&1; then
  echo "[start_sport_bridge] sport_raw_bridge already healthy."
  exit 0
fi

# Clean up stale/unhealthy instance only if process exists without healthy UDP 9998
if [ -f "$PID_FILE" ]; then
  OLD_PID="$(cat "$PID_FILE" 2>/dev/null || true)"
  if [ -n "$OLD_PID" ] && kill -0 "$OLD_PID" 2>/dev/null; then
    kill -TERM "$OLD_PID" 2>/dev/null || true
    sleep 0.3
    kill -KILL "$OLD_PID" 2>/dev/null || true
  fi
  rm -f "$PID_FILE"
fi
pkill -x sport_raw_bridg 2>/dev/null || true
sleep 0.2

if [ ! -x "$BRIDGE" ]; then
  if [ -f "$NAV/host_tools/build.sh" ]; then
    bash "$NAV/host_tools/build.sh"
  else
    echo "[start_sport_bridge] ERROR: missing binary $BRIDGE and build.sh" >&2
    exit 1
  fi
fi

mkdir -p "$(dirname "$LOG_FILE")"
nohup env LD_LIBRARY_PATH="/home/unitree/sdk_fresh/lib:${LD_LIBRARY_PATH:-}" GCOV_PREFIX=/tmp/gcov "$BRIDGE" > "$LOG_FILE" 2>&1 &
BRIDGE_PID=$!
echo "$BRIDGE_PID" > "$PID_FILE"

for _ in $(seq 1 20); do
  if ! kill -0 "$BRIDGE_PID" 2>/dev/null; then
    echo "[start_sport_bridge] ERROR: sport_raw_bridge exited prematurely. Log:" >&2
    tail -n 30 "$LOG_FILE" >&2 || true
    rm -f "$PID_FILE"
    exit 1
  fi
  if [ -f "$CHECK_SCRIPT" ] && bash "$CHECK_SCRIPT" >/dev/null 2>&1; then
    echo "[start_sport_bridge] started (pid=$BRIDGE_PID, udp=127.0.0.1:9998)."
    exit 0
  fi
  sleep 0.2
done

if kill -0 "$BRIDGE_PID" 2>/dev/null; then
  echo "[start_sport_bridge] started (pid=$BRIDGE_PID); waiting for UDP 9998 check timed out."
  exit 0
fi

echo "[start_sport_bridge] ERROR: failed to start sport_raw_bridge." >&2
rm -f "$PID_FILE"
exit 1
