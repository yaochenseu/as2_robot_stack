#!/bin/bash
# AS2 导航一键启动（B 模式：新定位栈 lidar_localization + G2）
# 定位：lidar_localization_ros2（3D NDT）+ G2 全局重定位
# 规划：PCT（全局）+ SCAN（局部）+ 控制器；接口由桥保持旧栈兼容
# 注意：所有节点独立启动（不用 ros2 launch），日志写文件，避免 launch 输出管道阻塞回调
set -u
PW="${AS2_SUDO_PW:-123}"
D() { echo "$PW" | sudo -S docker "$@" 2>/dev/null; }

NAV=/home/unitree/ros2_ws/as2_nav
WS=/home/unitree/ros2_ws
PCT=$WS/src/PCT-SCAN-ROS2
LOG=$NAV/data/logs
BRIDGE=$NAV/host_tools/bin/sport_raw_bridge
INST=$WS/install
SHARE=$INST/as2_bringup/share/as2_bringup/params
FLOORS_CONFIG="${FLOORS_CONFIG:-$NAV/data/maps/floors_registry.yaml}"
INIT_FLOOR="${INIT_FLOOR:-}"
mkdir -p "$LOG"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BRIDGE_SCRIPTS="$SCRIPT_DIR"
[ -f "$BRIDGE_SCRIPTS/check_sport_bridge.sh" ] || BRIDGE_SCRIPTS="$NAV/scripts"

ROS_ENV="source /opt/ros/humble/setup.bash; source $PCT/install/setup.bash; source $WS/install/setup.bash; export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp; export CYCLONEDDS_URI=file:///home/unitree/cyclonedds_ws/cyclonedds.xml; export LD_LIBRARY_PATH=$PCT/.deps/install/gtsam-4.2/lib:$PCT/.deps/install/osqp-1.0.0/lib:\$LD_LIBRARY_PATH"

start_node() {  # $1=log name, $2=cmd
  D exec -u 1000 -d as2_slam bash -c "$ROS_ENV; exec $2 > $LOG/$1.log 2>&1"
}

echo "== 1/6 容器 =="
D start as2_slam >/dev/null 2>&1 || true
for i in $(seq 1 20); do D exec -u 1000 as2_slam true >/dev/null 2>&1 && break; sleep 1; done
D exec -u 1000 as2_slam true || { echo "容器启动失败"; exit 1; }
echo "$PW" | sudo -S sysctl -w net.core.rmem_max=26214400 net.core.rmem_default=8388608 net.ipv4.ipfrag_high_thresh=67108864 >/dev/null 2>&1 || true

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
pkill -9 -f "pct_planner/planner[_]node"
pkill -9 -f "as2_pct_path[_]relay"
kill_non_follow "scan_planner/scan_planner[_]node"
kill_non_follow "scan_planner/closed_loop[_]controller"
pkill -9 -f "as2_cmd_vel[_]udp"
pkill -9 -f "as2_hmi/hmi[_]server"
pkill -9 -f "/relocation[_]node"
pkill -9 -f "as2_pose[_]relay"
pkill -9 -f "as2_scan[_]cloud[_]filter"
pkill -9 -f "as2_elevator[_]fsm"
pkill -9 -f "as2_pct_floor[_]reloader"
' >/dev/null 2>&1
sleep 2

echo "== 3/6 检查安装与数据 =="
if ! D exec -u 1000 as2_slam bash -c "$ROS_ENV; ros2 pkg prefix lidar_localization_ros2" >/dev/null 2>&1; then
  echo "   缺少 lidar_localization_ros2，请先构建"; exit 1
fi
if ! D exec -u 1000 as2_slam bash -c "$ROS_ENV; ros2 pkg prefix as2_bringup" >/dev/null 2>&1; then
  echo "   缺少 as2_bringup，请先构建"; exit 1
fi
INIT_PCD="$NAV/data/maps/as2_map_sor_full.pcd"
INIT_TOMO="$NAV/data/maps/as2_tomogram.pickle"
INIT_OCC="$NAV/data/maps/occupancy/as2_occ.yaml"
INIT_IMG="$NAV/data/map.png"
INIT_META="$NAV/data/map_meta.json"
INIT_PTS="$NAV/data/points.json"
RESOLVED_INIT_FLOOR="$INIT_FLOOR"

if [ -f "$FLOORS_CONFIG" ]; then
  mapfile -t _FL_RES < <(D exec -u 1000 as2_slam python3 -c '
import os, sys
cfg_path, req_floor = sys.argv[1], sys.argv[2]
d_pcd, d_tomo, d_occ, d_img, d_meta, d_pts = sys.argv[3:9]
res_floor = req_floor
pcd, tomo, occ, img, meta, pts = d_pcd, d_tomo, d_occ, d_img, d_meta, d_pts
try:
    import yaml
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    floors = cfg.get("floors") or {}
    enabled = (cfg.get("enabled") is True) and bool(floors)
    if req_floor and req_floor in floors:
        res_floor = req_floor
    else:
        df = str(cfg.get("default_floor", "") or "")
        if df in floors:
            res_floor = df
        elif floors:
            res_floor = next(iter(floors))
    if enabled and res_floor in floors:
        fcfg = floors[res_floor] or {}
        fdir = str(fcfg.get("dir", "") or "").strip()
        def resolve(key, fallback):
            val = str(fcfg.get(key, "") or "").strip()
            if not val:
                return fallback
            p = val if os.path.isabs(val) else (os.path.join(fdir, val) if fdir else val)
            return p if os.path.isfile(p) else fallback
        pcd = resolve("map_pcd", d_pcd)
        tomo = resolve("tomogram", d_tomo)
        occ = resolve("occupancy_yaml", d_occ)
        img = resolve("map_image", d_img)
        meta = resolve("map_meta", d_meta)
        pts = resolve("points_file", d_pts)
except Exception:
    pass
for v in (res_floor, pcd, tomo, occ, img, meta, pts):
    print(v)
' "$FLOORS_CONFIG" "$INIT_FLOOR" "$INIT_PCD" "$INIT_TOMO" "$INIT_OCC" "$INIT_IMG" "$INIT_META" "$INIT_PTS") || true
  if [ "${#_FL_RES[@]}" -eq 7 ]; then
    RESOLVED_INIT_FLOOR="${_FL_RES[0]}"
    INIT_PCD="${_FL_RES[1]}"
    INIT_TOMO="${_FL_RES[2]}"
    INIT_OCC="${_FL_RES[3]}"
    INIT_IMG="${_FL_RES[4]}"
    INIT_META="${_FL_RES[5]}"
    INIT_PTS="${_FL_RES[6]}"
  fi
fi

for f in "$INIT_PCD" "$INIT_TOMO" "$INIT_OCC" "$INIT_IMG" "$INIT_META"; do
  [ -e "$f" ] || echo "   警告：缺少 $f"
done

echo "== 4/6 控制桥 =="
bash "$BRIDGE_SCRIPTS/check_sport_bridge.sh" || bash "$BRIDGE_SCRIPTS/start_sport_bridge.sh"
sleep 1

echo "== 5/6 定位节点 =="
rm -f "$LOG"/{tf_static,localizer,lifecycle,g2,filter,loc_bridge,pct,path_relay,scan_filter,scan,ctrl,cmd_udp,hmi,fsm,reloader}.log
start_node tf_static "ros2 run tf2_ros static_transform_publisher --x 0.283 --y 0.0 --z 0.078 --qx 0.508508 --qy 0.555133 --qz 0.444604 --qw 0.485360 --frame-id base_link --child-frame-id hesai_lidar"
start_node localizer "$INST/lidar_localization_ros2/lib/lidar_localization_ros2/lidar_localization_node --ros-args --params-file $SHARE/as2_localization.yaml -r /cloud:=/utlidar/cloud_livox_mid360 -r /imu:=/utlidar/imu_livox_mid360 -p map_path:=$INIT_PCD"
sleep 3
start_node lifecycle "python3 $INST/lidar_localization_ros2/lib/lidar_localization_ros2/start_lifecycle_node.py lidar_localization"
echo -n "   等待定位节点激活"
for i in $(seq 1 30); do
  if grep -q "Activating end" "$LOG/localizer.log" 2>/dev/null || grep -q "active" "$LOG/lifecycle.log" 2>/dev/null; then
    break
  fi
  sleep 2; printf "."
done
echo

check_filter() {
  local c1="" c2=""
  for _ in $(seq 1 8); do
    c1=$(grep -oE 'in=[0-9]+' "$LOG/filter.log" 2>/dev/null | tail -1 | cut -d= -f2)
    [ -n "$c1" ] && break
    sleep 1
  done
  [ -z "$c1" ] && return 1
  sleep 3
  c2=$(grep -oE 'in=[0-9]+' "$LOG/filter.log" 2>/dev/null | tail -1 | cut -d= -f2)
  [ -n "$c2" ] && [ "$c2" -gt "$c1" ]
}

start_node filter "python3 $INST/as2_nav_tools/lib/as2_nav_tools/as2_cloud_filter"
if ! check_filter; then
  echo "   过滤节点未持续接收点云，重启一次"
  D exec -u 0 as2_slam bash -c 'pkill -9 -f "as2_cloud[_]filter"' >/dev/null 2>&1
  sleep 1
  start_node filter "python3 $INST/as2_nav_tools/lib/as2_nav_tools/as2_cloud_filter"
  check_filter || echo "   警告：过滤节点仍未持续接收点云，请检查 $LOG/filter.log"
fi

start_node g2 "python3 $INST/lidar_localization_ros2/lib/lidar_localization_ros2/global_localization_node.py --ros-args -p occupancy_yaml:=$INIT_OCC -p map_path:=$INIT_PCD -p global_search_engine:=bbs3d -p cloud_topic:=/filtered_cloud -p global_frame_id:=world -p base_frame_id:=base_link -p max_candidates:=16 -p sparse_band_min_points:=512 -p bbs3d_min_level_res_m:=0.25 -p bbs3d_scan_leaf_m:=0.4 -p bbs3d_top_k:=5 -p bbs3d_min_separation_m:=2.0 -p bbs3d_timeout_sec:=5.0 -p enable_registration_scoring:=True -p registration_refine_candidates:=True -p registration_score_gate:=6.0 -p ndt_resolution:=0.5 -p ndt_scan_voxel_leaf_size:=0.2 -p ndt_target_voxel_leaf_size:=0.2 -p ndt_local_map_radius:=0.0 -p ndt_max_iterations:=40 -p ndt_num_threads:=2 -p bbs3d_num_threads:=4"
for _ in $(seq 1 20); do
  grep -q "global localization service ready" "$LOG/g2.log" 2>/dev/null && break
  sleep 1
done
start_node loc_bridge "$INST/as2_nav_tools/lib/as2_nav_tools/as2_localization_bridge"
sleep 2
echo "   定位节点已启动；重定位由 HMI 自动触发"

echo "== 6/6 导航节点 =="
start_node pct "$PCT/install/pct_planner/lib/pct_planner/planner_node --ros-args -p rsg_root:=$PCT -p tomogram_path:=$INIT_TOMO -p frame_id:=world -p publish_tomogram:=False -p optimize_path:=False -p start_topic:=/pct_start_pose -p enable_interactive_markers:=False"
start_node path_relay "python3 $INST/as2_nav_tools/lib/as2_nav_tools/as2_pct_path_relay"
start_node scan_filter "python3 $INST/as2_nav_tools/lib/as2_nav_tools/as2_scan_cloud_filter --ros-args -p input_topic:=/lio/cloud_world -p output_topic:=/lio/cloud_world_filtered -p pose_topic:=/body_pose -p robot_radius:=0.55"
start_node scan "$PCT/install/scan_planner/lib/scan_planner/scan_planner_node --ros-args --params-file $SHARE/as2_scan.yaml -r cloud:=/lio/cloud_world_filtered -r sensor_pose:=/lio/odom"
start_node ctrl "$PCT/install/scan_planner/lib/scan_planner/closed_loop_controller --ros-args --params-file $SHARE/as2_controller.yaml"
start_node cmd_udp "python3 $INST/as2_nav_tools/lib/as2_nav_tools/as2_cmd_vel_udp"
start_node hmi "python3 $INST/as2_hmi/lib/as2_hmi/hmi_server --ros-args -p points_file:=$INIT_PTS -p map_image:=$INIT_IMG -p map_meta:=$INIT_META -p http_port:=8080 -p pct_start_topic:=/pct_start_pose"
start_node reloader "python3 $INST/as2_nav_tools/lib/as2_nav_tools/as2_pct_floor_reloader --ros-args -p initial_tomogram:=$INIT_TOMO -p log_path:=$LOG/pct.log -p manage_g2:=True -p initial_map_pcd:=$INIT_PCD -p initial_occupancy_yaml:=$INIT_OCC -p g2_log_path:=$LOG/g2.log"
FSM_ARGS="--ros-args -p floors_config:=$FLOORS_CONFIG"
[ -n "$RESOLVED_INIT_FLOOR" ] && FSM_ARGS="$FSM_ARGS -p initial_floor:=$RESOLVED_INIT_FLOOR"
start_node fsm "python3 $INST/as2_nav_tools/lib/as2_nav_tools/as2_elevator_fsm $FSM_ARGS"
sleep 8

echo -n "   等待位姿"
POSE_OK=0
for i in $(seq 1 40); do
  if D exec -u 1000 as2_slam bash -c "$ROS_ENV; timeout 3 ros2 topic echo /body_pose --once" >/dev/null 2>&1; then
    POSE_OK=1; break
  fi
  sleep 3; printf "."
done
echo
[ "$POSE_OK" = "1" ] && echo "   位姿已就绪" || echo "   尚未有定位：请在 HMI 点『自动重定位』或查看 $LOG/localizer.log / $LOG/hmi.log"

IP=$(ip -4 addr show wlan0 2>/dev/null | grep -oP 'inet \K[\d.]+' | head -1)
[ -z "$IP" ] && IP=$(hostname -I | awk '{print $1}')
echo "   HMI:    http://$IP:8080"
if [ -x "$NAV/host_tools/bin/read_state" ]; then
  echo "   机器人状态: $(timeout 5 env LD_LIBRARY_PATH=/home/unitree/sdk_fresh/lib $NAV/host_tools/bin/read_state 2>/dev/null | head -1)"
fi
echo "   节点: loc=$(D exec -u 0 as2_slam bash -c 'pgrep -cf "lidar_localization[_]node"') g2=$(D exec -u 0 as2_slam bash -c 'pgrep -cf "global_localization[_]node"') bridge=$(D exec -u 0 as2_slam bash -c 'pgrep -cf "as2_localization[_]bridge"') filter=$(D exec -u 0 as2_slam bash -c 'pgrep -cf "as2_cloud[_]filter"') scan_filter=$(D exec -u 0 as2_slam bash -c 'pgrep -cf "as2_scan_cloud[_]filter"') hmi=$(D exec -u 0 as2_slam bash -c 'pgrep -cf "hmi[_]server"') pct=$(D exec -u 0 as2_slam bash -c 'pgrep -cf "pct_planner/planner[_]node"') scan=$(D exec -u 0 as2_slam bash -c 'pgrep -cf "scan_planner[_]node"') ctrl=$(D exec -u 0 as2_slam bash -c 'pgrep -cf "closed_loop[_]controller"') fsm=$(D exec -u 0 as2_slam bash -c 'pgrep -cf "as2_elevator[_]fsm"') reloader=$(D exec -u 0 as2_slam bash -c 'pgrep -cf "as2_pct_floor[_]reloader"')"
echo "   完成。日志: $LOG/"
