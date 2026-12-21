#!/bin/bash
# Health check for standalone sport_raw_bridge: process alive AND UDP 9998 bound.
set -u

PID_FILE="${AS2_SPORT_BRIDGE_PID:-/tmp/sport_raw_bridge.pid}"
PROC_OK=0

if [ -f "$PID_FILE" ]; then
  PID="$(cat "$PID_FILE" 2>/dev/null || true)"
  if [ -n "$PID" ] && kill -0 "$PID" 2>/dev/null; then
    PROC_OK=1
  fi
fi

if [ "$PROC_OK" -eq 0 ] && pgrep -x sport_raw_bridg >/dev/null 2>&1; then
  PROC_OK=1
fi

if [ "$PROC_OK" -eq 0 ]; then
  echo "[check_sport_bridge] NOT running" >&2
  exit 1
fi

if command -v ss >/dev/null 2>&1; then
  if ! ss -ulnp 2>/dev/null | grep -qE '(:|\b)9998\b'; then
    echo "[check_sport_bridge] process running but UDP 9998 not bound" >&2
    exit 1
  fi
fi

echo "[check_sport_bridge] healthy (UDP 9998)"
exit 0
