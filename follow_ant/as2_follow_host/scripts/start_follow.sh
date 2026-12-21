#!/bin/bash
# Start Unitree As2 host-only accompaniment stack under /home/unitree/as2_follow/.
# Safe default: dry_run=true (computes & logs velocity intents without sending Move commands).
set -e

BASE="/home/unitree/as2_follow"
LOG="$BASE/logs"
CFG_FILE="$BASE/as2_follow_host/config/follow_host.json"
mkdir -p "$LOG"

CAM_SERIAL="$(python3 -c 'import json, sys; d=json.load(open(sys.argv[1])) if len(sys.argv)>1 else {}; print(d.get("camera_serial", "263122303545"))' "$CFG_FILE" 2>/dev/null || echo "263122303545")"
USE_SCAN_PLANNER="$(python3 -c 'import json, sys; d=json.load(open(sys.argv[1])) if len(sys.argv)>1 else {}; print("true" if d.get("use_scan_planner", True) else "false")' "$CFG_FILE" 2>/dev/null || echo "true")"

# 1. Raise host UDP buffers so 2 MB PointCloud2 IP fragments never silently drop
if command -v sudo >/dev/null 2>&1; then
    echo 123 | sudo -S sysctl -w \
        net.core.rmem_max=26214400 \
        net.core.rmem_default=8388608 \
        net.ipv4.ipfrag_high_thresh=67108864 >/dev/null 2>&1 || true
fi

# 2. Clean up any stale accompaniment processes (bracket-escaped pkill) and wait for V4L2 release
pkill -f "as2_follow.*sensor[_]bridge" >/dev/null 2>&1 || true
pkill -f "as2_follow.*d435[_]grabber" >/dev/null 2>&1 || true
pkill -f "as2_follow.*vision_person[_]node.py" >/dev/null 2>&1 || true
pkill -f "as2_follow.*follow[_]service.py" >/dev/null 2>&1 || true
for _ in 1 2 3 4 5 6 7 8 9 10; do
    if ! pgrep -f "as2_follow.*d435[_]grabber" >/dev/null 2>&1; then
        break
    fi
    sleep 0.2
done
sleep 1.2

# 3. Launch C++ DDS -> UDP sensor_bridge
export LD_LIBRARY_PATH="/home/unitree/sdk_fresh/lib:/usr/local/lib:${LD_LIBRARY_PATH:-}"
nohup "$BASE/as2_follow_host/sdk_tools/bin/sensor_bridge" --udp-port 9996 >"$LOG/sensor_bridge.log" 2>&1 &

# 3b. Launch head D455/D435i grabber (when present) + YOLOv8-Pose vision node (.engine or .pt fallback)
VISION_MODEL=""
if [ -f "$BASE/models/yolov8n_pose_fp16.engine" ]; then
    VISION_MODEL="$BASE/models/yolov8n_pose_fp16.engine"
elif [ -f "$BASE/models/yolov8n-pose.pt" ]; then
    VISION_MODEL="$BASE/models/yolov8n-pose.pt"
elif [ -f "$BASE/models/yolov8n_fp16.engine" ]; then
    VISION_MODEL="$BASE/models/yolov8n_fp16.engine"
fi

if [ -x "$BASE/as2_follow_host/sdk_tools/bin/d435_grabber" ] && [ -n "$VISION_MODEL" ]; then
    nohup bash -c '
        for attempt in 1 2 3 4 5; do
            "'"$BASE"'/as2_follow_host/sdk_tools/bin/d435_grabber" --serial "'"$CAM_SERIAL"'" --width 640 --height 480 --fps 15 && exit 0
            echo "[d435_grabber] retry $attempt/5 after USB busy..."
            sleep 1.2
        done
    ' >"$LOG/d435_grabber.log" 2>&1 &
    sleep 0.8
fi

if [ -n "$VISION_MODEL" ] || [ -e "/dev/shm/as2_head_rgbd.bin" ]; then
    VISION_ARG="${VISION_MODEL:-$BASE/models/yolov8n-pose.pt}"
    nohup python3 "$BASE/as2_follow_host/vision_person_node.py" --engine "$VISION_ARG" --udp-port 9997 >"$LOG/vision_person_node.log" 2>&1 &
fi

# 3c. Launch isolated map-free SCAN-Planner adapter inside as2_slam when enabled
if [ "$USE_SCAN_PLANNER" = "true" ]; then
    bash "$BASE/as2_follow_host/scan_adapter/start_scan_adapter.sh"
fi

# 4. Launch Python 3.8 accompaniment HTTP Skill service (default --dry-run)
MODE_FLAG="${1:---dry-run}"
AUTOSTART_FLAG="--autostart"
if [ "$MODE_FLAG" = "--live" ]; then
    AUTOSTART_FLAG=""
fi
export PYTHONPATH="$BASE:${PYTHONPATH:-}"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
nohup python3 "$BASE/as2_follow_host/follow_service.py" "$MODE_FLAG" $AUTOSTART_FLAG >"$LOG/follow_service.log" 2>&1 &

sleep 1
echo "[start_follow] running ($MODE_FLAG). HTTP API: http://127.0.0.1:8090/follow/status"
echo "[start_follow] logs: $LOG/sensor_bridge.log & $LOG/follow_service.log"
