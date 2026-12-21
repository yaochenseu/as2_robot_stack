#!/bin/bash
# Stop Unitree As2 host-only accompaniment stack cleanly (zero velocity first).
set -u

BASE="/home/unitree/as2_follow"

if command -v curl >/dev/null 2>&1; then
    curl -s -m 1 -X POST http://127.0.0.1:8090/follow/stop >/dev/null 2>&1 || true
fi

sleep 0.2
pkill -f "as2_follow.*follow[_]service.py" >/dev/null 2>&1 || true
pkill -f "as2_follow.*vision_person[_]node.py" >/dev/null 2>&1 || true
pkill -f "as2_follow.*d435[_]grabber" >/dev/null 2>&1 || true
pkill -f "as2_follow.*sensor[_]bridge" >/dev/null 2>&1 || true
for _ in 1 2 3 4 5 6 7 8; do
    if ! pgrep -f "as2_follow.*d435[_]grabber" >/dev/null 2>&1; then
        break
    fi
    sleep 0.2
done

if [ -f "$BASE/as2_follow_host/scan_adapter/stop_scan_adapter.sh" ]; then
    bash "$BASE/as2_follow_host/scan_adapter/stop_scan_adapter.sh"
fi

echo "[stop_follow] stopped accompaniment processes (sport_raw_bridge & as2_nav untouched)."
