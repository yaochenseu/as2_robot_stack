#!/bin/bash
# 从 SOR 后 PCD 生成 PCT tomogram（参数为本项目调参结果）
set -e
PCT=/home/unitree/ros2_ws/src/PCT-SCAN-ROS2
DATA=/home/unitree/ros2_ws/as2_nav/data
"$PCT/.venv-tomography/bin/python" "$PCT/scripts/generate_pct_tomogram.py" \
  --input  "$DATA/maps/as2_map_sor_full.pcd" \
  --output "$DATA/maps/as2_tomogram.pickle" \
  --resolution 0.2 \
  --ground-height -0.65 \
  --interval-min 0.1 \
  --slope-max 0.6 \
  --step-max 0.3 \
  --safe-margin 0.2 \
  --inflation 0.1 \
  --force
echo "tomogram 输出: $DATA/maps/as2_tomogram.pickle"
