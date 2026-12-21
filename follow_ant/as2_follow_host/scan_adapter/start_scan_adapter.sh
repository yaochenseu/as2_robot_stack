#!/bin/bash
# Start real map-free SCAN-Planner + closed_loop_controller + follow_scan_bridge inside as2_slam container,
# strictly isolated in ROS 2 namespace /follow_scan (__ns:=/follow_scan).
# Zero modifications to /home/unitree/ros2_ws/ or original PCT-SCAN-ROS2 code.
set -e

BASE="/home/unitree/as2_follow"
ADAPTER="$BASE/as2_follow_host/scan_adapter"
LOG="$BASE/logs"
mkdir -p "$LOG"

# 1. Start existing as2_slam container if not running
if ! echo 123 | sudo -S docker ps --format '{{.Names}}' | grep -qx as2_slam; then
    echo 123 | sudo -S docker start as2_slam >/dev/null
    sleep 1
fi

# 2. Copy our isolated adapter configs & bridge into container /tmp/as2_follow_scan ONLY
echo 123 | sudo -S docker exec as2_slam mkdir -p /tmp/as2_follow_scan
echo 123 | sudo -S docker cp "$ADAPTER/follow_scan_planner.yaml" as2_slam:/tmp/as2_follow_scan/
echo 123 | sudo -S docker cp "$ADAPTER/follow_scan_controller.yaml" as2_slam:/tmp/as2_follow_scan/
echo 123 | sudo -S docker cp "$ADAPTER/follow_scan_bridge.py" as2_slam:/tmp/as2_follow_scan/

# 3. Clean up ONLY stale /follow_scan processes inside container (NEVER touch as2_nav root-ns nodes)
echo 123 | sudo -S docker exec as2_slam bash -c '
for pidf in /tmp/follow_scan_bridge.pid /tmp/follow_scan_ctrl.pid /tmp/follow_scan_planner.pid; do
    if [ -f "$pidf" ]; then
        PID="$(cat "$pidf" 2>/dev/null || true)"
        [ -n "$PID" ] && kill -TERM "$PID" 2>/dev/null || true
        rm -f "$pidf"
    fi
done
pkill -f "follow_scan[_]bridge.py.*__ns:=/follow_scan" >/dev/null 2>&1 || true
pkill -f "scan_planner_node.*__ns:=/follow_scan" >/dev/null 2>&1 || true
pkill -f "closed_loop_controller.*__ns:=/follow_scan" >/dev/null 2>&1 || true
'
sleep 0.3

# 4. Launch SCAN-Planner + closed_loop_controller + follow_scan_bridge strictly under __ns:=/follow_scan
#    Using relative remappings (cloud:=cloud_world, sensor_pose:=body_pose) -> /follow_scan/cloud_world, /follow_scan/body_pose
echo 123 | sudo -S docker exec -d as2_slam bash -c '
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI=file:///home/unitree/cyclonedds_ws/cyclonedds.xml
source /opt/ros/humble/setup.bash
source /home/unitree/ros2_ws/src/PCT-SCAN-ROS2/install/setup.bash
nohup ros2 run scan_planner scan_planner_node --ros-args -r __ns:=/follow_scan --params-file /tmp/as2_follow_scan/follow_scan_planner.yaml -r cloud:=cloud_world -r sensor_pose:=body_pose </dev/null >/tmp/as2_follow_scan/scan_planner.log 2>&1 &
echo $! > /tmp/follow_scan_planner.pid
nohup ros2 run scan_planner closed_loop_controller --ros-args -r __ns:=/follow_scan --params-file /tmp/as2_follow_scan/follow_scan_controller.yaml </dev/null >/tmp/as2_follow_scan/controller.log 2>&1 &
echo $! > /tmp/follow_scan_ctrl.pid
nohup python3 /tmp/as2_follow_scan/follow_scan_bridge.py --ros-args -r __ns:=/follow_scan </dev/null >/tmp/as2_follow_scan/bridge.log 2>&1 &
echo $! > /tmp/follow_scan_bridge.pid
'

sleep 2.0

check_proc() {
    local pattern="$1"
    local label="$2"
    local logfile="$3"
    if ! echo 123 | sudo -S docker exec as2_slam pgrep -f "$pattern" >/dev/null 2>&1; then
        echo "[start_scan_adapter] ERROR: $label crashed or failed to start inside as2_slam! Log tail ($logfile):" >&2
        echo 123 | sudo -S docker exec as2_slam tail -n 40 "$logfile" >&2 || true
        return 1
    fi
}

FAILED=0
check_proc "scan_planner_node.*__ns:=/follow_scan" "scan_planner_node (/follow_scan)" "/tmp/as2_follow_scan/scan_planner.log" || FAILED=1
check_proc "closed_loop_controller.*__ns:=/follow_scan" "closed_loop_controller (/follow_scan)" "/tmp/as2_follow_scan/controller.log" || FAILED=1
check_proc "follow_scan[_]bridge.py.*__ns:=/follow_scan" "follow_scan_bridge.py (/follow_scan)" "/tmp/as2_follow_scan/bridge.log" || FAILED=1
if [ "$FAILED" -ne 0 ]; then
    exit 1
fi

echo "[start_scan_adapter] /follow_scan SCAN-Planner + closed_loop_controller + follow_scan_bridge started in as2_slam."
