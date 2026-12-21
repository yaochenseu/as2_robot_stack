#!/usr/bin/env bash
# 控制仿真里的虚拟主人 / 路人 (手动测试用)
#   owner_ctl.sh pose X Y [YAW_DEG] [GESTURE]   瞬移主人
#   owner_ctl.sh walk X Y [SPEED]                主人走向点 (默认 0.45m/s)
#   owner_ctl.sh gesture NAME                    idle|pointing_left|pointing_right|pointing_forward|looking_down_phone ...
#   owner_ctl.sh crowd X Y                       把路人 human_crowd_0 放到某处
#   owner_ctl.sh rua                             看 /follow/rua/state
#   owner_ctl.sh start|stop|force_estop          (follow 起停)
P() { curl -s --noproxy '*' -H 'Content-Type: application/json' -m 10 "$@"; }
npc() { P -X POST http://127.0.0.1:8091/sim/npc_pose -d "$1"; echo; }
case "${1:-}" in
  pose)    npc "{\"name\":\"human_owner\",\"x\":$2,\"y\":$3,\"yaw_deg\":${4:-0},\"gesture\":\"${5:-idle}\",\"teleport\":true}" ;;
  walk)    npc "{\"name\":\"human_owner\",\"waypoints\":[[$2,$3]],\"speed\":${4:-0.45},\"teleport\":false}" ;;
  gesture) npc "{\"name\":\"human_owner\",\"gesture\":\"$2\",\"teleport\":false}" ;;
  crowd)   npc "{\"name\":\"human_crowd_0\",\"x\":$2,\"y\":$3,\"teleport\":true}" ;;
  rua)     curl -s --noproxy '*' http://127.0.0.1:8090/follow/rua/state | python3 -m json.tool | head -n 60 ;;
  start|stop) curl -s --noproxy '*' -X POST http://127.0.0.1:8090/follow/$1; echo ;;
  *) sed -n 2,9p "$0" ;;
esac
