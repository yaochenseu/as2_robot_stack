#!/bin/bash
# 停止 AS2 导航（A/B 两种模式都清理；不停止共享的 sport_raw_bridge 与 /follow_scan 伴随节点）
set -u
PW="${AS2_SUDO_PW:-123}"
D() { echo "$PW" | sudo -S docker "$@" 2>/dev/null; }
NAV=/home/unitree/ros2_ws/as2_nav
LOG=$NAV/data/logs

echo "== 发零速度（仅当租约空闲或为 NAV 时） =="
python3 - <<'PY' 2>/dev/null
import json, os, socket, struct, time
lease_path = os.environ.get("AS2_MOTION_LEASE_PATH", "/tmp/as2_motion_lease.json")
owner = ""
exp = 0.0
try:
    with open(lease_path, "r", encoding="utf-8") as f:
        d = json.load(f)
    owner = str(d.get("owner", "") or "")
    exp = float(d.get("expires_at", 0.0))
except Exception:
    pass

active_other = bool(owner and owner not in ("IDLE", "NAV") and exp > time.time())
if not active_other:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    for _ in range(40):
        s.sendto(struct.pack('fff?3x', 0.0, 0.0, 0.0, False), ('127.0.0.1', 9998))
        time.sleep(0.02)

if owner == "NAV":
    tmp = f"{lease_path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({
            "owner": "IDLE",
            "updated_at": time.time(),
            "expires_at": 0.0,
            "pid": os.getpid(),
            "reason": "stop_nav",
            "seq": int(d.get("seq", 0)) + 1 if isinstance(d, dict) else 1,
        }, f)
    os.replace(tmp, lease_path)
    try:
        os.chmod(lease_path, 0o666)
    except OSError:
        pass
PY

echo "== 停止节点（保留 sport_raw_bridge 与 /follow_scan） =="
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
pkill -9 -f "as2_cloud[_]filter"; pkill -9 -f "as2_scan[_]cloud[_]filter"
pkill -9 -f "as2_localization[_]bridge"
pkill -9 -f "/relocation[_]node"
pkill -9 -f "as2_pose[_]relay"
pkill -9 -f "pct_planner/planner[_]node"
pkill -9 -f "as2_pct_path[_]relay"
kill_non_follow "scan_planner/scan_planner[_]node"
kill_non_follow "scan_planner/closed_loop[_]controller"
pkill -9 -f "as2_cmd_vel[_]udp"
pkill -9 -f "as2_hmi/hmi[_]server"
pkill -9 -f "as2_elevator[_]fsm"
pkill -9 -f "as2_pct_floor[_]reloader"
' >/dev/null 2>&1
echo "   已停止（A/B 模式导航节点；sport_raw_bridge 保持常驻）"
