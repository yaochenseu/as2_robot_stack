#!/bin/bash
# AS2 导航一键启动（A 模式：已验证的 Super-LIO 定位 + PCT/SCAN 导航）
# 用法：bash ~/start_nav.sh        （A 模式，默认）
#       bash ~/start_nav_lidar.sh  （B 模式：新定位栈，独立一套，互不影响）
set -u
PW="${AS2_SUDO_PW:-123}"
D() { echo "$PW" | sudo -S docker "$@" 2>/dev/null; }

NAV=/home/unitree/ros2_ws/as2_nav
WS=/home/unitree/ros2_ws
PCT=$WS/src/PCT-SCAN-ROS2
LOG=$NAV/data/logs
BRIDGE=$NAV/host_tools/bin/sport_raw_bridge
INST=$WS/install
mkdir -p "$LOG"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BRIDGE_SCRIPTS="$SCRIPT_DIR"
[ -f "$BRIDGE_SCRIPTS/check_sport_bridge.sh" ] || BRIDGE_SCRIPTS="$NAV/scripts"

ROS_ENV="source /opt/ros/humble/setup.bash; source $PCT/install/setup.bash; source $WS/install/setup.bash; export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp; export CYCLONEDDS_URI=file:///home/unitree/cyclonedds_ws/cyclonedds.xml; export LD_LIBRARY_PATH=$PCT/.deps/install/gtsam-4.2/lib:$PCT/.deps/install/osqp-1.0.0/lib:\$LD_LIBRARY_PATH"

echo "== 1/6 容器 =="
D start as2_slam >/dev/null 2>&1 || true
for i in $(seq 1 20); do D exec -u 1000 as2_slam true >/dev/null 2>&1 && break; sleep 1; done
D exec -u 1000 as2_slam true || { echo "容器启动失败"; exit 1; }

echo "== 2/6 清理旧进程 =="
python3 - <<'PY' 2>/dev/null
import json, os, socket, struct, time
lease_path = os.environ.get("AS2_MOTION_LEASE_PATH", "/tmp/as2_motion_lease.json")
yield_udp = False
try:
    with open(lease_path, "r", encoding="utf-8") as f:
        d = json.load(f)
    owner = str(d.get("owner", "") or "")
    exp = float(d.get("expires_at", 0.0))
    if owner and owner not in ("IDLE", "NAV") and exp > time.time():
        yield_udp = True
except Exception:
    pass
if not yield_udp:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    for _ in range(30):
        s.sendto(struct.pack('fff?3x', 0.0, 0.0, 0.0, False), ('127.0.0.1', 9998)); time.sleep(0.02)
PY
D exec -u 0 as2_slam bash -c '
kill_non_follow() {
  local pat="$1"
  for p in $(pgrep -f "$pat" 2>/dev/null || true); do
    if ! tr "\0" " " < "/proc/$p/cmdline" 2>/dev/null | grep -q "__ns:=/follow_scan"; then
      kill -9 "$p" 2>/dev/null || true
    fi
  done
}
pkill -9 -f "ros2 launch as2_[b]ringup"
pkill -9 -f "static_transform[_]publisher"
pkill -9 -f "lidar_localization[_]node"
pkill -9 -f "start_lifecycle[_]node"
pkill -9 -f "global_localization[_]node"
pkill -9 -f "as2_cloud[_]filter"
pkill -9 -f "as2_localization[_]bridge"
pkill -9 -f "/relocation[_]node"
pkill -9 -f "as2_pose[_]relay"
pkill -9 -f "pct_planner/planner[_]node"
pkill -9 -f "as2_pct_path[_]relay"
kill_non_follow "scan_planner/scan_planner[_]node"
kill_non_follow "scan_planner/closed_loop[_]controller"
pkill -9 -f "as2_cmd_vel[_]udp"
pkill -9 -f "as2_hmi/hmi[_]server"
' >/dev/null 2>&1
sleep 2

echo "== 3/6 检查安装与数据 =="
if ! D exec -u 1000 as2_slam bash -c "$ROS_ENV; ros2 pkg prefix super_lio" >/dev/null 2>&1; then
  echo "   缺少 super_lio，请先构建"; exit 1
fi
for f in "$NAV/data/maps/as2_map_sor_full.pcd" "$NAV/data/maps/as2_tomogram.pickle" "$NAV/data/map.png" "$NAV/data/map_meta.json"; do
  [ -e "$f" ] || echo "   警告：缺少 $f"
done

echo "== 4/6 控制桥 =="
bash "$BRIDGE_SCRIPTS/check_sport_bridge.sh" || bash "$BRIDGE_SCRIPTS/start_sport_bridge.sh"
sleep 1

echo "== 5/6 定位（Super-LIO 重定位，ICP 约 1-2 分钟）=="
D exec -u 1000 -d as2_slam bash -c "$ROS_ENV; ros2 launch as2_bringup localize.launch.py > $LOG/localize_old.log 2>&1"
# 冷启动偶发收不到点云：若 30s 内没进入 ICP 阶段，重启定位节点一次
echo -n "   检查点云接收"
GOT_DATA=0
for i in $(seq 1 10); do
  if grep -q "INIT start" "$LOG/localize_old.log" 2>/dev/null; then GOT_DATA=1; break; fi
  sleep 3; printf "."
done
echo
if [ "$GOT_DATA" = "0" ]; then
  echo "   定位节点未收到点云（冷启动偶发问题），重启一次"
  D exec -u 0 as2_slam bash -c 'pkill -9 -f "/relocation[_]node"' >/dev/null 2>&1
  sleep 2
  D exec -u 1000 -d as2_slam bash -c "$ROS_ENV; ros2 run super_lio relocation_node --ros-args --params-file $INST/as2_bringup/share/as2_bringup/params/as2_reloc.yaml > $LOG/localize_old2.log 2>&1"
  RLOG="$LOG/localize_old2.log"
else
  RLOG="$LOG/localize_old.log"
fi
echo -n "   等待 ICP"
ICP_OK=0
for i in $(seq 1 90); do
  if grep -q "KF init done" "$RLOG" 2>/dev/null; then ICP_OK=1; break; fi
  sleep 3; printf "."
done
echo
if [ "$ICP_OK" = "1" ]; then
  sed 's/\x1b\[[0-9;]*m//g' "$RLOG" | grep -E "Converged Succeed|Converged Fail" | tail -1
else
  echo "   ICP 未完成（可查看 $RLOG）"
fi

echo "== 6/6 导航节点 =="
D exec -u 1000 -d as2_slam bash -c "$ROS_ENV; ros2 launch as2_bringup nav.launch.py > $LOG/nav.log 2>&1"
sleep 8

echo -n "   等待位姿"
POSE_OK=0
for i in $(seq 1 20); do
  if D exec -u 1000 as2_slam bash -c "$ROS_ENV; timeout 3 ros2 topic echo /body_pose --once" >/dev/null 2>&1; then
    POSE_OK=1; break
  fi
  sleep 3; printf "."
done
echo
[ "$POSE_OK" = "1" ] && echo "   位姿已就绪" || echo "   尚未有定位：查看 $LOG/localize_old.log"

IP=$(ip -4 addr show wlan0 2>/dev/null | grep -oP 'inet \K[\d.]+' | head -1)
[ -z "$IP" ] && IP=$(hostname -I | awk '{print $1}')
echo "   HMI:    http://$IP:8080"
if [ -x "$NAV/host_tools/bin/read_state" ]; then
  echo "   机器人状态: $(timeout 5 env LD_LIBRARY_PATH=/home/unitree/sdk_fresh/lib $NAV/host_tools/bin/read_state 2>/dev/null | head -1)"
fi
echo "   节点: reloc=$(D exec -u 0 as2_slam bash -c 'pgrep -cf "/relocation[_]node"') hmi=$(D exec -u 0 as2_slam bash -c 'pgrep -cf hmi_server') pct=$(D exec -u 0 as2_slam bash -c 'pgrep -cf "pct_planner/lib/pct_planner/planner_node"') scan=$(D exec -u 0 as2_slam bash -c 'pgrep -cf scan_planner_node') ctrl=$(D exec -u 0 as2_slam bash -c 'pgrep -cf closed_loop_controller')"
echo "   （B 模式新定位栈用 ~/start_nav_lidar.sh，互不影响）"
