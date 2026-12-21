#!/usr/bin/env python3
"""Unit tests for cmd_vel_udp.py motion lease yield, estop penetration, and shell scripts."""
import importlib.util
import json
import os
import pathlib
import struct
import subprocess
import sys
import types
from unittest import mock

WS_ROOT = pathlib.Path(__file__).resolve().parents[3]
CMD_VEL_UDP_PATH = WS_ROOT / "src" / "as2_nav_tools" / "as2_nav_tools" / "cmd_vel_udp.py"
SCRIPTS_DIR = WS_ROOT / "as2_nav" / "scripts"


def _load_cmd_vel_udp_stubbed():
    class _FakeTime:
        def __init__(self, ns=1_000_000_000):
            self.nanoseconds = ns

        def __sub__(self, other):
            return _FakeTime(self.nanoseconds - other.nanoseconds)

    class _FakeClock:
        def __init__(self):
            self.now_ns = 10_000_000_000

        def now(self):
            return _FakeTime(self.now_ns)

    class _FakeLogger:
        def info(self, _msg):
            return None

    class _FakeNode:
        def __init__(self, name):
            self.node_name = name
            self._clock = _FakeClock()

        def create_subscription(self, *_args, **_kwargs):
            return None

        def create_timer(self, *_args, **_kwargs):
            return None

        def get_clock(self):
            return self._clock

        def get_logger(self):
            return _FakeLogger()

    rclpy_mod = types.ModuleType("rclpy")
    rclpy_mod.init = lambda: None
    rclpy_mod.spin = lambda _n: None
    rclpy_mod.shutdown = lambda: None

    rclpy_node_mod = types.ModuleType("rclpy.node")
    rclpy_node_mod.Node = _FakeNode

    rclpy_qos_mod = types.ModuleType("rclpy.qos")
    rclpy_qos_mod.qos_profile_sensor_data = object()

    geom_mod = types.ModuleType("geometry_msgs")
    geom_msg = types.ModuleType("geometry_msgs.msg")
    geom_msg.Twist = type("Twist", (), {})
    geom_mod.msg = geom_msg

    std_mod = types.ModuleType("std_msgs")
    std_msg = types.ModuleType("std_msgs.msg")
    std_msg.Bool = type("Bool", (), {})
    std_msg.Float32 = type("Float32", (), {})
    std_mod.msg = std_msg

    stubs = {
        "rclpy": rclpy_mod,
        "rclpy.node": rclpy_node_mod,
        "rclpy.qos": rclpy_qos_mod,
        "geometry_msgs": geom_mod,
        "geometry_msgs.msg": geom_msg,
        "std_msgs": std_mod,
        "std_msgs.msg": std_msg,
    }
    with mock.patch.dict(sys.modules, stubs):
        spec = importlib.util.spec_from_file_location("_test_cmd_vel_udp", str(CMD_VEL_UDP_PATH))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    return mod


class _FakeUdpSocket:
    def __init__(self):
        self.sent = []

    def sendto(self, data, addr):
        self.sent.append((data, addr))
        return len(data)


def test_cmd_vel_udp_yields_to_follow_lease_and_penetrates_estop(tmp_path, monkeypatch):
    lease_file = tmp_path / "lease.json"
    monkeypatch.setenv("AS2_MOTION_LEASE_PATH", str(lease_file))
    mod = _load_cmd_vel_udp_stubbed()

    fake_sock = _FakeUdpSocket()
    with mock.patch.object(mod.socket, "socket", return_value=fake_sock):
        node = mod.Sender()

    node.vx = 0.4
    node.last = node.get_clock().now()

    # 1. Active FOLLOW lease -> silently yields, ZERO UDP 9998 packets sent
    lease_file.write_text(json.dumps({"owner": "FOLLOW", "expires_at": 9e12}), encoding="utf-8")
    node.tick()
    assert fake_sock.sent == []

    # Even when align_enabled=True, non-estop yields to FOLLOW
    node.align_enabled = True
    node.align_cmd = (0.1, 0.0, 0.2)
    node.align_t = node.get_clock().now().nanoseconds / 1e9
    node.tick()
    assert fake_sock.sent == []

    # 2. estop=True ALWAYS penetrates even while FOLLOW holds active lease
    node.estop = True
    node.tick()
    assert len(fake_sock.sent) == 1
    raw, addr = fake_sock.sent[-1]
    assert addr == ("127.0.0.1", 9998)
    assert len(raw) == 16
    assert struct.unpack("<fff?3x", raw) == (0.0, 0.0, 0.0, True)

    # 3. NAV / IDLE / expired / missing / corrupt lease -> sends normally
    node.estop = False
    node.align_enabled = False
    fake_sock.sent.clear()
    lease_file.write_text(json.dumps({"owner": "NAV", "expires_at": 9e12}), encoding="utf-8")
    node.tick()
    assert len(fake_sock.sent) == 1
    vx, vy, wz, estop = struct.unpack("<fff?3x", fake_sock.sent[-1][0])
    assert abs(vx - 0.4) < 1e-5 and not estop

    fake_sock.sent.clear()
    lease_file.write_text(json.dumps({"owner": "IDLE", "expires_at": 0.0}), encoding="utf-8")
    node.tick()
    assert len(fake_sock.sent) == 1

    fake_sock.sent.clear()
    lease_file.write_text("{corrupt", encoding="utf-8")
    node.tick()
    assert len(fake_sock.sent) == 1


def test_as2_nav_shell_scripts_syntax_and_sport_bridge_isolation():
    for name in (
        "start_sport_bridge.sh",
        "stop_sport_bridge.sh",
        "check_sport_bridge.sh",
        "start_nav.sh",
        "start_nav_lidar.sh",
        "stop_nav.sh",
        "check_nav.sh",
    ):
        p = SCRIPTS_DIR / name
        assert p.is_file(), f"Missing script: {p}"
        subprocess.run(["bash", "-n", str(p)], check=True)

    start_nav_txt = (SCRIPTS_DIR / "start_nav.sh").read_text(encoding="utf-8")
    start_lidar_txt = (SCRIPTS_DIR / "start_nav_lidar.sh").read_text(encoding="utf-8")
    stop_nav_txt = (SCRIPTS_DIR / "stop_nav.sh").read_text(encoding="utf-8")

    for txt in (start_nav_txt, start_lidar_txt):
        assert "check_sport_bridge.sh" in txt
        assert "start_sport_bridge.sh" in txt
        assert "pkill -x sport_raw_bridg" not in txt
        assert "pkill -9 -f \"scan_planner/scan_planner[_]node\"" not in txt
        assert "pkill -9 -f \"scan_planner/closed_loop[_]controller\"" not in txt

    assert "pkill -x sport_raw_bridg" not in stop_nav_txt
    assert "pkill -9 -f \"scan_planner/scan_planner[_]node\"" not in stop_nav_txt
    assert "pkill -9 -f \"scan_planner/closed_loop[_]controller\"" not in stop_nav_txt
    assert "AS2_MOTION_LEASE_PATH" in stop_nav_txt
