#!/bin/bash
# Stop ONLY /follow_scan namespace SCAN-Planner adapter processes inside as2_slam container cleanly.
# NEVER kills root-namespace as2_nav scan_planner_node or closed_loop_controller processes.
set -u
if echo 123 | sudo -S docker ps --format '{{.Names}}' | grep -qx as2_slam; then
    if ! echo 123 | sudo -S docker exec as2_slam bash -c '
        for pidf in /tmp/follow_scan_bridge.pid /tmp/follow_scan_ctrl.pid /tmp/follow_scan_planner.pid; do
            if [ -f "$pidf" ]; then
                PID="$(cat "$pidf" 2>/dev/null || true)"
                [ -n "$PID" ] && kill -TERM "$PID" >/dev/null 2>&1 || true
            fi
        done
        pkill -TERM -f "follow_scan[_]bridge.py.*__ns:=/follow_scan" >/dev/null 2>&1 || true
        pkill -TERM -f "closed_loop_controller.*__ns:=/follow_scan" >/dev/null 2>&1 || true
        pkill -TERM -f "scan_planner_node.*__ns:=/follow_scan" >/dev/null 2>&1 || true

        for _ in $(seq 1 10); do
            if ! pgrep -f "(follow_scan[_]bridge\.py|closed_loop_controller|scan_planner_node).*__ns:=/follow_scan" >/dev/null 2>&1; then
                rm -f /tmp/follow_scan_bridge.pid /tmp/follow_scan_ctrl.pid /tmp/follow_scan_planner.pid
                exit 0
            fi
            sleep 0.2
        done

        for pidf in /tmp/follow_scan_bridge.pid /tmp/follow_scan_ctrl.pid /tmp/follow_scan_planner.pid; do
            if [ -f "$pidf" ]; then
                PID="$(cat "$pidf" 2>/dev/null || true)"
                [ -n "$PID" ] && kill -KILL "$PID" >/dev/null 2>&1 || true
                rm -f "$pidf"
            fi
        done
        pkill -KILL -f "follow_scan[_]bridge.py.*__ns:=/follow_scan" >/dev/null 2>&1 || true
        pkill -KILL -f "closed_loop_controller.*__ns:=/follow_scan" >/dev/null 2>&1 || true
        pkill -KILL -f "scan_planner_node.*__ns:=/follow_scan" >/dev/null 2>&1 || true
        sleep 0.2

        if pgrep -f "(follow_scan[_]bridge\.py|closed_loop_controller|scan_planner_node).*__ns:=/follow_scan" >/dev/null 2>&1; then
            echo "[stop_scan_adapter] ERROR: lingering /follow_scan processes remain inside as2_slam:" >&2
            pgrep -af "(follow_scan[_]bridge\.py|closed_loop_controller|scan_planner_node).*__ns:=/follow_scan" >&2 || true
            exit 1
        fi
        exit 0
    '; then
        exit 1
    fi
fi
echo "[stop_scan_adapter] stopped /follow_scan SCAN-Planner adapter processes."
