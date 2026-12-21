#!/usr/bin/env bash
# 启动 "伴随模式" 完整仿真栈 (后台)：MuJoCo + 真实 follow_ant(:8090) + YOLOv8-Pose 视觉节点
# 用法: scripts/start_stroll_stack.sh [场景名: floor1_hybrid(真实一层地图,默认)|corridor|doorway|glass_barrier]
#       scripts/start_stroll_stack.sh stop   # 全部停止
set -uo pipefail
ROOT=/home/yzc/as2_mind
PY=$ROOT/.venv/bin/python
FOLLOW=/media/yzc/F/DOGcode/my/follow/follow_ant
RUN=$ROOT/data/stroll_run
mkdir -p "$RUN"

stop_all() {
  for n in sim vision follow; do
    [ -f "$RUN/$n.pid" ] && kill "$(cat "$RUN/$n.pid")" 2>/dev/null; rm -f "$RUN/$n.pid"
  done
  rm -f /tmp/as2_motion_lease.json
  echo "stroll stack stopped"
}
if [ "${1:-}" = "stop" ]; then stop_all; exit 0; fi
stop_all >/dev/null

SCENE="${1:-floor1_hybrid}"
case "$SCENE" in
  floor1_hybrid|corridor|doorway|glass_barrier) ;;
  *) echo "unknown scene: $SCENE (expected floor1_hybrid|corridor|doorway|glass_barrier)"; exit 1 ;;
esac
export MUJOCO_GL=egl
unset PYTHONPATH AMENT_PREFIX_PATH ALL_PROXY all_proxy
export PYTHONPATH="$ROOT:$FOLLOW"

# 1. 仿真 (真实 UDP 9996/9998 桥接 + 对抗性 UWB 角度, Arm/NPC HTTP :8091, Web :8088, HMI ws :8080)
nohup $PY $ROOT/sim/sim_daemon.py --floor floor1 --scene-xml $ROOT/sim/scenes/stroll_${SCENE}.xml \
  --port-follow 0 --real-follow-bridge --adversarial-uwb > $RUN/sim.log 2>&1 &
echo $! > $RUN/sim.pid
for i in $(seq 1 60); do
  curl -s --noproxy '*' -m 1 http://127.0.0.1:8091/arm/state >/dev/null 2>&1 && [ -e /dev/shm/as2_head_rgbd.bin ] && break
  sleep 0.5
done

# 2. 真实 vision_person_node (YOLOv8-Pose + 3D 几何) -> UDP 9997
nohup $PY $FOLLOW/as2_follow_host/vision_person_node.py --engine $ROOT/data/models/yolov8n-pose.pt \
  --shm /dev/shm/as2_head_rgbd.bin --udp-port 9997 --conf 0.42 \
  --cam-tx 0.2966 --cam-ty 0.0421 --cam-tz 0.3048 --cam-yaw-deg -1.25 > $RUN/vision.log 2>&1 &
echo $! > $RUN/vision.pid

# 3. 真实 follow_service :8090 (leash_lead, 无 ROS SCAN, 实发速度, 自动拿租约)
$PY - <<PYEOF
import json
c = json.load(open("$FOLLOW/as2_follow_host/config/follow_host.json"))
c.update(use_scan_planner=False, dry_run=False, camera_enabled=True, http_host="127.0.0.1", http_port=8090,
         camera_extrinsic={"tx": 0.0, "ty": 0.0, "yaw_deg": 0.0})
json.dump(c, open("$RUN/follow_host_sim.json", "w"), indent=1)
PYEOF
nohup $PY $FOLLOW/as2_follow_host/follow_service.py --config $RUN/follow_host_sim.json --live --autostart > $RUN/follow.log 2>&1 &
echo $! > $RUN/follow.pid
sleep 2
# 手动测试模式：冻结默认自动巡逻，主人由 owner_ctl.sh 或 Web 面板 WASD 控制
for n in human_owner human_crowd_0 human_crowd_1; do
  curl -s --noproxy '*' -m 2 -H 'Content-Type: application/json' -X POST http://127.0.0.1:8091/sim/npc_pose \
    -d "{\"name\":\"$n\",\"waypoints\":[]}" >/dev/null 2>&1 || true
done
echo "stack up. Web: http://127.0.0.1:8088/   follow: http://127.0.0.1:8090/follow/rua/state"
echo "scene: $SCENE (floor1_hybrid = 真实重建的一层 SLAM 地图)"
echo "主人控制：Web 面板按 W/A/S/D（空格停，1/2/3/4 手势），或 scripts/owner_ctl.sh walk/pose/gesture"
echo "logs: $RUN/{sim,vision,follow}.log"
