#!/bin/bash
# AS2 导航体检脚本：看服务/节点/话题/位姿/机器人/网页，给出结论
# 用法: bash ~/check_nav.sh    （或 bash /home/unitree/ros2_ws/as2_nav/scripts/check_nav.sh）
set -u
PW="${AS2_SUDO_PW:-123}"
D() { echo "$PW" | sudo -S docker "$@" 2>/dev/null; }
NAV=/home/unitree/ros2_ws/as2_nav
LOG=$NAV/data/logs
PCT=/home/unitree/ros2_ws/src/PCT-SCAN-ROS2
ROS_ENV="source /opt/ros/humble/setup.bash; source $PCT/install/setup.bash; source /home/unitree/ros2_ws/install/setup.bash; export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp; export CYCLONEDDS_URI=file:///home/unitree/cyclonedds_ws/cyclonedds.xml"

echo "================= AS2 导航体检 $(date '+%F %T') ================="
echo
echo "[1] 网络地址（网页地址用带 8080 的）"
for ip in $(hostname -I); do echo "    - $ip"; done

echo
echo "[2] 容器与进程"
D exec -u 1000 as2_slam true >/dev/null 2>&1 && echo "    - 容器 as2_slam: 运行中" || echo "    - 容器 as2_slam: 未运行(需先 start)"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BRIDGE_SCRIPTS="$SCRIPT_DIR"
[ -f "$BRIDGE_SCRIPTS/check_sport_bridge.sh" ] || BRIDGE_SCRIPTS="$NAV/scripts"
echo -n "    - 宿主机控制桥 sport_raw_bridge: "; bash "$BRIDGE_SCRIPTS/check_sport_bridge.sh" 2>/dev/null || echo "未运行或 UDP 9998 未就绪"
COUNT=$(D exec -u 0 as2_slam bash -c 'echo "reloc=$(pgrep -cf "/relocation[_]node") hmi=$(pgrep -cf "as2_hmi/hmi[_]server") scan=$(pgrep -af "scan_planner/scan_planner[_]node" | grep -vc "__ns:=/follow_scan") ctrl=$(pgrep -af "scan_planner/closed_loop[_]controller" | grep -vc "__ns:=/follow_scan") pct=$(pgrep -cf "pct_planner/lib/pct_planner/planner[_]node") filter=$(pgrep -cf "as2_scan_cloud[_]filter") relay=$(pgrep -cf "as2_pose[_]relay")"' | tr -d '\r')
echo "    - 容器节点: ${COUNT:-读取失败}"

echo
echo "[3] 关键话题频率与位姿（采样 6 秒）"
D exec -u 1000 as2_slam bash -c "$ROS_ENV; timeout 20 python3 $NAV/scripts/check_topics.py" 2>/dev/null | sed 's/^/    /'

echo
echo "[4] 机器人状态"
READ=$(timeout 5 env LD_LIBRARY_PATH=/home/unitree/sdk_fresh/lib $NAV/host_tools/bin/read_state 2>/dev/null | head -1)
echo "    - ${READ:-读取失败(宿主机 sdk_fresh 工具)}"

echo
echo "[5] 定位状态"
if grep -q "KF init done" $LOG/localize_old.log 2>/dev/null || grep -q "KF init done" $LOG/localize_old2.log 2>/dev/null; then
  FIN=$(grep -h "Converged Succeed" $LOG/localize_old.log $LOG/localize_old2.log 2>/dev/null | tail -1 | sed 's/.*Converged Succeed! //' | sed 's/\x1b\[[0-9;]*m//g')
  echo "    - 最近 ICP: 收敛成功 ${FIN:-(无记录)}"
else
  echo "    - 定位: 尚未完成 ICP（启动后需等 1~2 分钟）"
fi
for f in localize_old.log localize_old2.log; do
  [ -f "$LOG/$f" ] || continue
  LAST=$(grep -oE "Converged (Succeed|Fail)" "$LOG/$f" 2>/dev/null | tail -1)
  [ -n "$LAST" ] && echo "    - $f 最近一次: $LAST"
done

echo
echo "[6] 网页 HMI"
CODE=$(curl -s -o /dev/null -m 3 -w "%{http_code}" http://127.0.0.1:8080/ 2>/dev/null)
if [ "$CODE" = "200" ]; then
  echo "    - 本机 http:200 ✅"
  for ip in $(hostname -I); do
    case "$ip" in
      127.*) continue;;
    esac
    echo "      可能的网页地址: http://$ip:8080"
  done
else
  echo "    - 本机访问失败（HMI 未启动？）"
fi

echo
echo "[7] 最近日志告警统计（仅供参考）"
for f in nav.log localize_old.log localize_old2.log bridge.log; do
  [ -f "$LOG/$f" ] || continue
  T=$(grep -c "inside an obstacle" "$LOG/$f" 2>/dev/null || true)
  O=$(grep -c "Obstacle discovered" "$LOG/$f" 2>/dev/null || true)
  echo "    - $f: 机器人在障碍里=${T:-0} 次, 发现障碍=${O:-0} 次"
done

echo
echo "[8] 结论"
if [ "$CODE" = "200" ] && [ -n "${COUNT:-}" ] && echo "$COUNT" | grep -q "hmi=[1-9]"; then
  echo "    ✅ 导航服务在运行：请在浏览器打开上面 [6] 里的 http://<IP>:8080"
else
  echo "    ❌ 服务不完整：先执行 bash ~/start_nav.sh，等出现「位姿已就绪」再使用网页"
fi
echo "=================================================================="
