#!/bin/bash
# Stop standalone Unitree As2 sport_raw_bridge cleanly.
set -u

PID_FILE="${AS2_SPORT_BRIDGE_PID:-/tmp/sport_raw_bridge.pid}"

if [ -f "$PID_FILE" ]; then
  PID="$(cat "$PID_FILE" 2>/dev/null || true)"
  if [ -n "$PID" ] && kill -0 "$PID" 2>/dev/null; then
    kill -TERM "$PID" 2>/dev/null || true
    for _ in $(seq 1 10); do
      kill -0 "$PID" 2>/dev/null || break
      sleep 0.1
    done
    if kill -0 "$PID" 2>/dev/null; then
      kill -KILL "$PID" 2>/dev/null || true
    fi
  fi
  rm -f "$PID_FILE"
fi

pkill -TERM -x sport_raw_bridg 2>/dev/null || true
sleep 0.2
pkill -KILL -x sport_raw_bridg 2>/dev/null || true

echo "[stop_sport_bridge] sport_raw_bridge stopped."
