#!/bin/bash
# Deploy mv_follow/ and as2_follow_host/ from workstation to dog:/home/unitree/as2_follow/.
# Strictly isolated from /home/unitree/ros2_ws/ and as2_slam container.
set -e

SRC_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
TARGET_HOST="${1:-dog}"
TARGET_DIR="/home/unitree/as2_follow"

ssh "$TARGET_HOST" "mkdir -p $TARGET_DIR/logs $TARGET_DIR/sdk_tools/bin"
rsync -av --delete --exclude "__pycache__" "$SRC_ROOT/mv_follow/" "$TARGET_HOST:$TARGET_DIR/mv_follow/"
rsync -av --delete --exclude "__pycache__" --exclude "bin/*" "$SRC_ROOT/as2_follow_host/" "$TARGET_HOST:$TARGET_DIR/as2_follow_host/"
cp_cmd="cp $TARGET_DIR/as2_follow_host/sdk_tools/sensor_bridge.cpp $TARGET_DIR/as2_follow_host/sdk_tools/d435_grabber.cpp $TARGET_DIR/as2_follow_host/sdk_tools/build.sh $TARGET_DIR/sdk_tools/ && chmod +x $TARGET_DIR/sdk_tools/build.sh $TARGET_DIR/as2_follow_host/scripts/*.sh $TARGET_DIR/as2_follow_host/scan_adapter/*.sh"
ssh "$TARGET_HOST" "$cp_cmd"
echo "[deploy] synced to $TARGET_HOST:$TARGET_DIR"
