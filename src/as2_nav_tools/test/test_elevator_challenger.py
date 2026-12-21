#!/usr/bin/env python3
"""Gate 2 adversarial & regression tests for elevator_detectors, elevator_fsm, pct_floor_reloader, and offline script."""
import importlib.util
import json
import math
import os
import sqlite3
import struct
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

PKG_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
REPO_ROOT = os.path.abspath(os.path.join(PKG_ROOT, "..", ".."))
TEST_DIR = os.path.dirname(__file__)
for p in (PKG_ROOT, TEST_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import test_elevator_fsm as base_tests  # noqa: E402
from test_elevator_fsm import make_fsm_node  # noqa: F401, E402
from std_msgs.msg import Bool, String  # noqa: E402
from as2_nav_tools.elevator_detectors import (  # noqa: E402
    CabinDoorDetector,
    DEFAULT_R_BL,
    DEFAULT_T_BL,
    ElevatorExitNavigator,
    ElevatorZuptEstimator,
    rank_candidate_floors,
)
import as2_nav_tools.elevator_fsm as fsm_mod  # noqa: E402
import as2_nav_tools.pct_floor_reloader as reloader_mod  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Detector & ZUPT adversarial probes
# ---------------------------------------------------------------------------

def test_cabin_door_detector_80k_latency_and_f32_vs_f64_precision():
    det32 = CabinDoorDetector()
    det64 = CabinDoorDetector()

    angles = np.linspace(0.0, 2.0 * math.pi, 80_000, endpoint=False)
    pts_base = np.column_stack([1.8 * np.cos(angles), 1.8 * np.sin(angles), np.full(80_000, 0.7)])
    pts_64 = (pts_base - DEFAULT_T_BL) @ DEFAULT_R_BL
    pts_32 = pts_64.astype(np.float32)

    obs32 = det32.update(1.0, pts_32)
    obs64 = det64.update(1.0, pts_64)
    assert abs(obs32.r_p95 - obs64.r_p95) < 1e-4

    # 80k-point frame latency must stay well below 100ms (@ 10Hz)
    t0 = time.perf_counter()
    for i in range(10):
        det32.update(2.0 + i * 0.1, pts_32)
    avg_ms = (time.perf_counter() - t0) * 1000.0 / 10.0
    assert avg_ms < 50.0, f"80k frame latency too slow: {avg_ms:.2f}ms"


def test_alternating_cabin_open_flicker_must_not_confirm_both_simultaneously():
    """Regression probe: rapid 1-frame open/cabin flicker must not confirm both in_cabin and door_open at once."""
    det = CabinDoorDetector(cabin_confirm_sec=1.5, door_open_confirm_sec=0.5)
    cabin_pts = base_tests._base_to_lidar_pts(base_tests._make_ring_points(200, radius=1.2, z_val=0.6))
    open_pts = base_tests._base_to_lidar_pts(base_tests._make_ring_points(200, radius=5.0, z_val=0.6))

    for i in range(40):
        obs = det.update(10.0 + i * 0.1, cabin_pts if (i % 2 == 0) else open_pts)
        assert not (obs.in_cabin_confirmed and obs.door_open_confirmed), (
            f"Simultaneous in_cabin_confirmed and door_open_confirmed at frame {i} "
            f"(cabin_sec={obs.cabin_closed_sec:.2f}, open_sec={obs.door_open_sec:.2f})"
        )


def test_zupt_long_cruise_with_short_post_static_and_standing_vibration():
    """Regression probe: 30s cruise + 0.6s post-stop + 0.04 m/s^2 standing vibration must not slice into cruise."""
    zupt = ElevatorZuptEstimator(pre_buffer_sec=4.0)
    dz_true, _, _ = base_tests._simulate_elevator_imu(
        zupt,
        pre_static_s=2.0,
        accel_s=2.5,
        cruise_s=30.0,
        decel_s=2.5,
        post_static_s=0.6,
        accel_mps2=0.4,
        static_jitter=0.04,
        include_pre_sec=2.0,
    )
    assert dz_true > 30.0
    res = zupt.finalize_transit()
    assert res.valid is True
    assert res.saw_motion is True
    assert res.dz_m == pytest.approx(dz_true, abs=2.0)


def test_zupt_noisy_imu_and_stationary_dog_vibration():
    rng = np.random.default_rng(7)
    g_body = np.array([-0.83, 9.63, -1.07], dtype=np.float64)
    g_mag = float(np.linalg.norm(g_body))
    u0 = g_body / g_mag
    dt = 0.005

    # Stationary dog with 5Hz trot vibration + IMU noise -> saw_motion False, |dz| small
    zupt = ElevatorZuptEstimator()
    t = 50.0
    for k in range(2000):
        vib = 0.12 * math.sin(2.0 * math.pi * 5.0 * k * dt)
        acc = (g_mag + vib) * u0 + rng.normal(0.0, 0.03, size=3)
        gyro = rng.normal(0.0, 0.01, size=3)
        zupt.add_imu(t, acc, gyro)
        if k == 400:
            zupt.start_transit(include_pre_sec=2.0)
        t += dt
    res = zupt.finalize_transit()
    assert res.valid is True
    assert res.saw_motion is False
    assert abs(res.dz_m) < 0.2


# ---------------------------------------------------------------------------
# 2. FSM concurrency & state edge cases
# ---------------------------------------------------------------------------

def test_manual_floor_must_wait_map_switch_settle_before_publishing_initialpose(make_fsm_node):
    """Regression probe: on_manual_floor sets _abort_reloc=True, which must not abort its own settle sleep."""
    node = make_fsm_node(enabled=True)
    node.map_switch_settle_sec = 0.5
    node.on_cloud(base_tests._make_pc2_msg(base_tests._make_ring_points(60, 1.2), t_sec=100.0))

    t0 = time.time()
    node.on_manual_floor(String(data=json.dumps({"floor_id": "floor5", "use_prior": True})))

    deadline = time.time() + 2.0
    while time.time() < deadline and len(node._test_pubs["/initialpose"].messages) == 0:
        time.sleep(0.01)
    elapsed = time.time() - t0

    assert len(node._test_pubs["/initialpose"].messages) == 1
    assert elapsed >= 0.45, (
        f"Expected >= 0.45s map_switch_settle_sec before /initialpose, got {elapsed:.4f}s "
        f"(node._abort_reloc={node._abort_reloc})"
    )


def test_s_recovery_worker_must_not_yank_already_recovered_s0_back_to_s5(make_fsm_node):
    """Regression probe: S_RECOVERY -> _apply_floor_worker settle must not race with on_tick S_RECOVERY -> S0."""
    node = make_fsm_node(enabled=True, verify_consecutive_frames=3)
    node.map_switch_settle_sec = 0.5
    node.current_floor = "floor1"
    node.loaded_map_pcd = "/tmp/nonexistent_other_map.pcd"
    node._set_state(fsm_mod.S_RECOVERY, "in recovery")

    node.on_pose(base_tests._make_odom_msg(0.0, 0.0, 0.0, yaw=0.0))
    for _ in range(3):
        node.on_alignment_status(base_tests._make_diag_msg(0, fitness=0.01, rejected=0))
    node.on_tick()

    time.sleep(0.1)
    for _ in range(3):
        node.on_alignment_status(base_tests._make_diag_msg(0, fitness=0.01, rejected=0))
    node.on_tick()

    # Wait for _apply_floor_worker's 0.5s settle to finish
    time.sleep(0.65)
    assert node.fsm_state == fsm_mod.S0_NORMAL_NAV, (
        f"FSM was yanked to {node.fsm_state} (in_transit={node.in_transit}) by stale S_RECOVERY worker!"
    )


def test_racing_manual_floor_during_s4_sleeping_worker(make_fsm_node):
    node = make_fsm_node(enabled=True)
    node.candidate_eval_sec = 1.5
    node.map_switch_settle_sec = 0.05
    node.on_cloud(base_tests._make_pc2_msg(base_tests._make_ring_points(60, 1.2), t_sec=100.0))
    node._set_state(fsm_mod.S4_DOOR_OPEN_RELOCALIZING, "s4")
    with node._lock:
        node._worker_gen += 1
        g = node._worker_gen
        node._reloc_worker_gen = g
        node._reloc_thread_busy = True
        node._abort_reloc = False
    res = SimpleNamespace(dz_m=15.6, dyaw_deg=0.0, saw_motion=True)
    threading.Thread(target=node._reloc_candidates_worker, args=(res, g), daemon=True).start()
    time.sleep(0.1)

    node.on_manual_floor(String(data=json.dumps({"floor_id": "floor1", "use_prior": True})))
    deadline = time.time() + 2.0
    while time.time() < deadline and node.fsm_state != fsm_mod.S5_EXITING_AND_VERIFY:
        time.sleep(0.02)

    assert node.fsm_state == fsm_mod.S5_EXITING_AND_VERIFY
    assert node.current_floor == "floor1"


def test_s5_to_s0_cooldown_prevents_immediate_direct_reentry(make_fsm_node):
    node = make_fsm_node(
        enabled=True,
        auto_entry_enabled=True,
        allow_direct_cabin_entry=True,
        verify_consecutive_frames=2,
        exit_clear_distance_m=2.0,
    )
    node.post_exit_cooldown_sec = 0.4
    node._commit_floor_transition("floor5", dz_m=15.6, msg="exit")
    node.on_pose(base_tests._make_odom_msg(2.5, 0.0, 0.35, 0.0))
    for _ in range(2):
        node.on_alignment_status(base_tests._make_diag_msg(0, fitness=0.01, rejected=0))
    node.on_tick()
    assert node.fsm_state == fsm_mod.S0_NORMAL_NAV

    cabin_pts = base_tests._base_to_lidar_pts(base_tests._make_ring_points(120, 1.2, 0.6))
    for i in range(4):
        node.on_cloud(base_tests._make_pc2_msg(cabin_pts, 200.0 + i * 0.1))
    assert node.fsm_state == fsm_mod.S0_NORMAL_NAV
    assert node.detector._cabin_sec == 0.0


# ---------------------------------------------------------------------------
# 3. PctFloorReloader edge cases
# ---------------------------------------------------------------------------

def test_pct_floor_reloader_missing_binary_and_liveness(tmp_path, monkeypatch):
    import rclpy.node
    tomo1 = tmp_path / "f1.pickle"
    tomo5 = tmp_path / "f5.pickle"
    tomo1.write_text("1")
    tomo5.write_text("5")
    fake_bin = tmp_path / "planner_node"
    fake_bin.write_text("#!/bin/sh\nexit 0\n")

    params = {
        "pct_root": str(tmp_path),
        "pct_bin": str(tmp_path / "missing_bin"),
        "log_path": str(tmp_path / "logs" / "pct.log"),
        "initial_tomogram": str(tomo1),
    }
    monkeypatch.setattr(rclpy.node.Node, "__init__", lambda self, *a, **k: None)
    monkeypatch.setattr(rclpy.node.Node, "declare_parameter", lambda self, n, d: SimpleNamespace(value=params.get(n, d)), raising=False)
    monkeypatch.setattr(rclpy.node.Node, "create_subscription", lambda self, mt, t, cb, q: cb, raising=False)
    monkeypatch.setattr(rclpy.node.Node, "get_logger", lambda self: SimpleNamespace(info=lambda *a: None, warn=lambda *a: None, error=lambda *a: None), raising=False)

    rel = reloader_mod.PctFloorReloader()
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: calls.append(("run", cmd)) or SimpleNamespace(returncode=1))
    monkeypatch.setattr(subprocess, "Popen", lambda cmd, **kw: calls.append(("popen", cmd)))

    # Missing binary must refuse to kill or spawn
    rel.on_floor_switch(String(data=json.dumps({"floor_id": "floor5", "tomogram": str(tomo5)})))
    assert calls == []

    # Valid binary + valid tomogram -> restarts and updates current_tomogram
    rel.pct_bin = str(fake_bin)
    rel.on_floor_switch(String(data=json.dumps({"floor_id": "floor5", "tomogram": str(tomo5)})))
    assert any(c[0] == "popen" for c in calls)
    assert rel.current_tomogram == str(tomo5)


def test_pct_floor_reloader_g2_reload_guards_and_liveness(tmp_path, monkeypatch):
    import rclpy.node

    tomo1 = tmp_path / "f1.pickle"
    tomo1.write_text("1")
    pcd1 = tmp_path / "f1.pcd"
    pcd5 = tmp_path / "f5.pcd"
    occ1 = tmp_path / "f1_occ.yaml"
    occ5 = tmp_path / "f5_occ.yaml"
    for p in (pcd1, pcd5, occ1, occ5):
        p.write_text("data")
    fake_pct = tmp_path / "planner_node"
    fake_g2 = tmp_path / "global_localization_node.py"
    fake_pct.write_text("#!/bin/sh\nexit 0\n")
    fake_g2.write_text("#!/usr/bin/env python3\n")

    params = {
        "pct_root": str(tmp_path),
        "pct_bin": str(fake_pct),
        "log_path": str(tmp_path / "logs" / "pct.log"),
        "initial_tomogram": str(tomo1),
        "manage_g2": True,
        "g2_script": str(tmp_path / "missing_g2.py"),
        "g2_cloud_topic": "/filtered_cloud",
        "g2_log_path": str(tmp_path / "logs" / "g2.log"),
        "initial_map_pcd": str(pcd1),
        "initial_occupancy_yaml": str(occ1),
    }
    monkeypatch.setattr(rclpy.node.Node, "__init__", lambda self, *a, **k: None)
    monkeypatch.setattr(
        rclpy.node.Node,
        "declare_parameter",
        lambda self, n, d: SimpleNamespace(value=params.get(n, d)),
        raising=False,
    )
    monkeypatch.setattr(rclpy.node.Node, "create_subscription", lambda self, mt, t, cb, q: cb, raising=False)
    monkeypatch.setattr(
        rclpy.node.Node,
        "get_logger",
        lambda self: SimpleNamespace(info=lambda *a: None, warn=lambda *a: None, error=lambda *a: None),
        raising=False,
    )

    rel = reloader_mod.PctFloorReloader()
    calls = []
    alive_map = {"pct": True, "g2": True}

    def fake_run(cmd, **kw):
        calls.append(("run", cmd))
        if cmd[:2] == ["pgrep", "-f"]:
            pat = cmd[2]
            is_alive = alive_map["pct"] if "pct_planner" in pat else alive_map["g2"]
            return SimpleNamespace(returncode=0 if is_alive else 1)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(subprocess, "Popen", lambda cmd, **kw: calls.append(("popen", cmd)))
    monkeypatch.setattr(reloader_mod.time, "sleep", lambda _s: None)

    # 1. Missing g2_script must refuse to kill or spawn G2
    rel.on_floor_switch(
        String(data=json.dumps({
            "floor_id": "floor5",
            "tomogram": str(tomo1),
            "map_pcd": str(pcd5),
            "occupancy_yaml": str(occ5),
        }))
    )
    assert not any(c[0] == "popen" for c in calls)
    assert rel.current_map_pcd == str(pcd1)

    # 2. Missing occupancy_yaml must refuse to kill or spawn G2 even when g2_script exists
    rel.g2_script = str(fake_g2)
    calls.clear()
    rel.on_floor_switch(
        String(data=json.dumps({
            "floor_id": "floor5",
            "tomogram": str(tomo1),
            "map_pcd": str(pcd5),
            "occupancy_yaml": str(tmp_path / "missing_occ.yaml"),
        }))
    )
    assert not any(c[0] == "popen" for c in calls)
    assert rel.current_map_pcd == str(pcd1)

    # 3. Valid map_pcd + occ_yaml reloads G2 even though tomogram is unchanged (and PCT alive)
    calls.clear()
    rel.on_floor_switch(
        String(data=json.dumps({
            "floor_id": "floor5",
            "tomogram": str(tomo1),
            "map_pcd": str(pcd5),
            "occupancy_yaml": str(occ5),
        }))
    )
    popens = [c[1] for c in calls if c[0] == "popen"]
    assert len(popens) == 1
    assert str(fake_g2) in popens[0]
    assert f"map_path:={pcd5}" in popens[0]
    assert f"occupancy_yaml:={occ5}" in popens[0]
    assert rel.current_map_pcd == str(pcd5)
    assert rel.current_occ_yaml == str(occ5)

    # 4. Same (map_pcd, occ_yaml) while G2 alive -> skip restart
    calls.clear()
    alive_map["g2"] = True
    rel.on_floor_switch(
        String(data=json.dumps({
            "floor_id": "floor5",
            "tomogram": str(tomo1),
            "map_pcd": str(pcd5),
            "occupancy_yaml": str(occ5),
        }))
    )
    assert not any(c[0] == "popen" for c in calls)

    # 5. Same (map_pcd, occ_yaml) while G2 dead -> restarts G2
    calls.clear()
    alive_map["g2"] = False
    rel.on_floor_switch(
        String(data=json.dumps({
            "floor_id": "floor5",
            "tomogram": str(tomo1),
            "map_pcd": str(pcd5),
            "occupancy_yaml": str(occ5),
        }))
    )
    assert len([c for c in calls if c[0] == "popen"]) == 1


# ---------------------------------------------------------------------------
# 4. Stage 2 Defect Fix Regression Tests
# ---------------------------------------------------------------------------

def test_manual_floor_in_s3_races_with_open_door_clouds_and_tick(make_fsm_node):
    """Fix 1: on_manual_floor in S3 must not be preempted by concurrent open-door on_cloud or on_tick."""
    node = make_fsm_node(enabled=True, auto_entry_enabled=True, allow_direct_cabin_entry=True)
    node.map_switch_settle_sec = 0.25
    node.detector.cabin_confirm_sec = 0.4
    node.detector.door_open_confirm_sec = 0.3

    # Feed static IMU and closed-cabin clouds to enter S3_IN_ELEVATOR_TRANSIT
    g_body = np.array([-0.83, 9.63, -1.07], dtype=np.float64)
    for k in range(40):
        node.on_imu(base_tests._make_imu_msg(100.0 + k * 0.005, g_body, np.zeros(3)))

    cabin_pts = base_tests._base_to_lidar_pts(base_tests._make_ring_points(120, 1.2, 0.6))
    for i in range(22):
        node.on_cloud(base_tests._make_pc2_msg(cabin_pts, 100.0 + i * 0.1))
    assert node.fsm_state == fsm_mod.S3_IN_ELEVATOR_TRANSIT

    # Trigger manual floor switch to floor5 while in S3
    node.on_manual_floor(String(data=json.dumps({"floor_id": "floor5", "use_prior": True})))
    assert node.fsm_state == fsm_mod.S_RECOVERY

    # Immediately hammer on_cloud with > door_open_confirm_sec open-door clouds + on_tick during settle
    open_pts = base_tests._base_to_lidar_pts(base_tests._make_ring_points(120, 6.0, 0.6))
    for i in range(8):
        node.on_cloud(base_tests._make_pc2_msg(open_pts, 103.0 + i * 0.1))
        node.on_pose(base_tests._make_odom_msg(0.0, 0.0, 0.35, 0.0))
        node.on_alignment_status(base_tests._make_diag_msg(0, fitness=0.01, rejected=0))
        node.on_tick()
        time.sleep(0.02)

    deadline = time.time() + 2.0
    while time.time() < deadline and node.fsm_state != fsm_mod.S5_EXITING_AND_VERIFY:
        time.sleep(0.01)

    assert node.fsm_state == fsm_mod.S5_EXITING_AND_VERIFY
    assert node.current_floor == "floor5"
    assert node.last_dz_m is None, "S3->S4 _trigger_door_open_reloc must not fire during manual override"
    assert len(node._test_pubs["/elevator_fsm/floor_switch"].messages) == 1
    switched = json.loads(node._test_pubs["/elevator_fsm/floor_switch"].messages[0].data)
    assert switched["floor_id"] == "floor5"
    assert len(node._test_pubs["/initialpose"].messages) == 1


def test_zupt_edge_footsteps_and_long_cruise_accurately_ranks_target_floor():
    """Fix 2: edge footsteps in [0..0.75s] and [T-0.75s..T] + long cruise must not corrupt ZUPT dz_m."""
    floors = {
        "floor1": {"elevation_m": 0.000},
        "floor2": {"elevation_m": 3.906},
        "floor3": {"elevation_m": 7.812},
        "floor4": {"elevation_m": 11.718},
        "floor5": {"elevation_m": 15.625},
    }
    zupt = ElevatorZuptEstimator(pre_buffer_sec=4.0)

    g_body = np.array([-0.83, 9.63, -1.07], dtype=np.float64)
    g_mag = float(np.linalg.norm(g_body))
    u0 = g_body / g_mag
    dt = 0.005  # 200 Hz

    # Build 1F -> 5F ride (dz_true = 15.625m) with edge footsteps at start (<0.75s) and end (>T-0.75s)
    # Timeline after start_transit(include_pre_sec=2.0):
    #   [0.00..0.45s]: start edge footsteps inside cabin
    #   [0.45..2.00s]: quiet pre-motion window
    #   [2.00..4.00s]: accel (+0.78125 m/s^2 avg -> v = +1.5625 m/s)
    #   [4.00..12.00s]: 8.0s constant-velocity cruise
    #   [12.00..14.00s]: decel (-0.78125 m/s^2 avg -> v = 0)
    #   [14.00..15.55s]: quiet post-stop window
    #   [15.55..16.00s]: end edge footsteps (> T - 0.75s)
    t = 100.0
    pre_s = 2.0
    accel_s = 2.0
    cruise_s = 8.0
    decel_s = 2.0
    post_s = 2.0
    a_peak_avg = 15.625 / (accel_s * (cruise_s + accel_s))  # 15.625 / 20 = 0.78125 m/s^2

    # Feed 2s of pre-window (edge footsteps in first 0.45s, quiet in 0.45..2.00s)
    for k in range(int(round(pre_s / dt))):
        tk = k * dt
        if tk < 0.45:
            a_step = 1.4 * math.sin(2.0 * math.pi * 6.0 * tk)
            w_step = np.array([0.45 * math.sin(2.0 * math.pi * 4.0 * tk), 0.35, -0.25])
        else:
            a_step = 0.0
            w_step = np.zeros(3)
        zupt.add_imu(t, (g_mag + a_step) * u0, w_step)
        t += dt

    zupt.start_transit(include_pre_sec=2.0)

    v_true = 0.0
    dz_true = 0.0
    for phase, dur, a_avg in (
        ("accel", accel_s, a_peak_avg),
        ("cruise", cruise_s, 0.0),
        ("decel", decel_s, -a_peak_avg),
        ("post", post_s, 0.0),
    ):
        steps = int(round(dur / dt))
        for k in range(steps):
            tk = k * dt
            if phase in ("accel", "decel"):
                a_inst = a_avg * (1.0 - math.cos(2.0 * math.pi * (k + 0.5) / steps))
                w_vec = np.zeros(3)
            elif phase == "post" and tk >= (post_s - 0.45):
                a_inst = 1.6 * math.sin(2.0 * math.pi * 6.0 * tk)
                w_vec = np.array([0.55 * math.cos(2.0 * math.pi * 5.0 * tk), -0.4, 0.3])
            else:
                a_inst = 0.0
                w_vec = np.zeros(3)
            zupt.add_imu(t, (g_mag + a_inst) * u0, w_vec)
            if phase != "post":
                v_true += a_inst * dt
                dz_true += v_true * dt
            t += dt

    res = zupt.finalize_transit()
    assert res.valid is True
    assert res.saw_motion is True
    assert abs(res.dz_m - dz_true) < 0.5, f"Expected |dz_m - {dz_true:.2f}| < 0.5, got {res.dz_m:.2f}"
    cands = rank_candidate_floors("floor1", res.dz_m, res.saw_motion, floors)
    assert cands[0][0] == "floor5"


def _encode_imu_cdr(t_sec: float, acc, gyro) -> bytes:
    sec = int(math.floor(t_sec))
    nsec = int(round((t_sec - sec) * 1e9))
    if nsec >= 1_000_000_000:
        sec += 1
        nsec -= 1_000_000_000
    frame_b = b"hesai_lidar\x00"
    buf = bytearray(b"\x00\x01\x00\x00")
    buf += struct.pack("<iI", sec, nsec)
    buf += struct.pack("<I", len(frame_b)) + frame_b
    rel = ((len(buf) - 4) + 7) & ~7
    buf += b"\x00" * ((4 + rel) - len(buf))
    buf += struct.pack("<4d", 0.0, 0.0, 0.0, 1.0)
    buf += b"\x00" * 72  # orientation_covariance
    buf += struct.pack("<3d", float(gyro[0]), float(gyro[1]), float(gyro[2]))
    buf += b"\x00" * 72  # angular_velocity_covariance
    buf += struct.pack("<3d", float(acc[0]), float(acc[1]), float(acc[2]))
    buf += b"\x00" * 72  # linear_acceleration_covariance
    return bytes(buf)


def _encode_pc2_cdr(t_sec: float, pts: np.ndarray) -> bytes:
    sec = int(math.floor(t_sec))
    nsec = int(round((t_sec - sec) * 1e9))
    if nsec >= 1_000_000_000:
        sec += 1
        nsec -= 1_000_000_000
    frame_b = b"hesai_lidar\x00"
    buf = bytearray(b"\x00\x01\x00\x00")
    buf += struct.pack("<iI", sec, nsec)
    buf += struct.pack("<I", len(frame_b)) + frame_b
    while len(buf) & 3:
        buf.append(0)
    n = len(pts)
    buf += struct.pack("<III", 1, n, 3)
    for idx, fname in enumerate((b"x\x00", b"y\x00", b"z\x00")):
        while len(buf) & 3:
            buf.append(0)
        buf += struct.pack("<I", len(fname)) + fname
        while len(buf) & 3:
            buf.append(0)
        buf += struct.pack("<IB", idx * 4, 7)
        while len(buf) & 3:
            buf.append(0)
        buf += struct.pack("<I", 1)
    buf += struct.pack("<B", 0)
    while len(buf) & 3:
        buf.append(0)
    raw_pts = np.asarray(pts, dtype="<f4").tobytes()
    buf += struct.pack("<III", 12, 12 * n, len(raw_pts)) + raw_pts
    return bytes(buf)


def test_offline_script_cooldown_and_natural_db3_sort(tmp_path, capsys):
    """Fix 3: test_elevator_fsm_offline natural multi-db3 sort + post_exit_cooldown suppresses bounce."""
    script_path = os.path.join(REPO_ROOT, "as2_nav", "scripts", "test_elevator_fsm_offline.py")
    spec = importlib.util.spec_from_file_location("test_elevator_fsm_offline", script_path)
    offline_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(offline_mod)

    # 1. Multi-db3 natural numeric sort (_0, _1, _2, _10)
    split_dir = tmp_path / "split_bag"
    split_dir.mkdir()
    for idx in (10, 2, 0, 1):
        (split_dir / f"ALL_bag_{idx}.db3").write_bytes(b"")
    sorted_files = [os.path.basename(p) for p in offline_mod.resolve_db3_files(str(split_dir))]
    assert sorted_files == ["ALL_bag_0.db3", "ALL_bag_1.db3", "ALL_bag_2.db3", "ALL_bag_10.db3"]

    # 2. Synthetic SQLite bag: enter cabin -> ride 1F->5F -> door opens -> immediate 2.5s re-close within 5s cooldown
    db3_path = tmp_path / "bounce_test_0.db3"
    conn = sqlite3.connect(str(db3_path))
    cur = conn.cursor()
    cur.execute("CREATE TABLE topics (id INTEGER PRIMARY KEY, name TEXT, type TEXT, serialization_format TEXT)")
    cur.execute("CREATE TABLE messages (id INTEGER PRIMARY KEY, topic_id INTEGER, timestamp INTEGER, data BLOB)")
    cur.execute("INSERT INTO topics VALUES (1, '/utlidar/imu_livox_mid360', 'sensor_msgs/msg/Imu', 'cdr')")
    cur.execute("INSERT INTO topics VALUES (2, '/utlidar/cloud_livox_mid360', 'sensor_msgs/msg/PointCloud2', 'cdr')")

    g_body = np.array([-0.83, 9.63, -1.07], dtype=np.float64)
    g_mag = float(np.linalg.norm(g_body))
    u0 = g_body / g_mag
    cabin_pts = base_tests._base_to_lidar_pts(base_tests._make_ring_points(80, 1.2, 0.6))
    open_pts = base_tests._base_to_lidar_pts(base_tests._make_ring_points(80, 6.0, 0.6))

    msgs = []
    # IMU at 200 Hz from t=0..16s; elevator ride at t=3..11s (dz = +15.625m)
    accel_s, cruise_s, decel_s = 2.0, 4.0, 2.0
    a_avg = 15.625 / (accel_s * (cruise_s + accel_s))  # 15.625 / 12
    dt_imu = 0.005
    for k in range(int(round(16.0 / dt_imu))):
        t = k * dt_imu
        if 3.0 <= t < 5.0:
            u = (t - 3.0) / accel_s
            a_inst = a_avg * (1.0 - math.cos(2.0 * math.pi * u))
        elif 9.0 <= t < 11.0:
            u = (t - 9.0) / decel_s
            a_inst = -a_avg * (1.0 - math.cos(2.0 * math.pi * u))
        else:
            a_inst = 0.0
        msgs.append((1, int(round(t * 1e9)), _encode_imu_cdr(t, (g_mag + a_inst) * u0, np.zeros(3))))

    # Clouds at 10 Hz:
    #   [0.0..12.0s): cabin closed (enters S3 at ~2.0s)
    #   [12.0..13.0s): door open (triggers S3->S4->floor5 at ~12.5s)
    #   [13.0..15.6s): immediate re-close for 2.6s (within 5.0s cooldown)
    for k in range(156):
        t = k * 0.1
        pts = open_pts if (12.0 <= t < 13.0) else cabin_pts
        msgs.append((2, int(round(t * 1e9)), _encode_pc2_cdr(t, pts)))

    cur.executemany("INSERT INTO messages (topic_id, timestamp, data) VALUES (?, ?, ?)", msgs)
    conn.commit()
    conn.close()

    cfg_path = os.path.join(REPO_ROOT, "as2_nav", "data", "maps", "floors_registry.yaml")
    old_argv = sys.argv
    try:
        # With default 5.0s cooldown: bounce in [13.0..15.6s] must be suppressed (transitions=2)
        sys.argv = [
            script_path, str(db3_path), "--init-floor", "floor1",
            "--config", cfg_path, "--progress-every", "0", "--post-exit-cooldown", "5.0",
        ]
        offline_mod.main()
        out_cool = capsys.readouterr().out
        assert "S3 -> S4_DOOR_OPEN -> floor5" in out_cool
        assert "transitions=2" in out_cool

        # Contrast check with 0.0s cooldown: bounce re-triggers S0 -> S3 (transitions=3)
        sys.argv = [
            script_path, str(db3_path), "--init-floor", "floor1",
            "--config", cfg_path, "--progress-every", "0", "--post-exit-cooldown", "0.0",
        ]
        offline_mod.main()
        out_nocool = capsys.readouterr().out
        assert "transitions=3" in out_nocool
    finally:
        sys.argv = old_argv


# ---------------------------------------------------------------------------
# 5. Autonomous Obstacle-Avoiding Exit + Stationary G2 Relocalization Tests
# ---------------------------------------------------------------------------

def _make_doorway_cloud_base(
    front_wall_x=5.0,
    left_y=0.65,
    right_y=-0.65,
    door_center_y=0.0,
    door_half_w=0.55,
    obstacle_xy=None,
):
    """Synthesize a base_link 3D point cloud of an elevator cabin doorway + lobby wall."""
    pts = []
    # Side walls inside cabin / doorframe
    xs = np.linspace(0.05, 1.2, 25)
    zs = np.linspace(0.2, 1.2, 6)
    for x in xs:
        for z in zs:
            pts.append([x, left_y, z])
            pts.append([x, right_y, z])
    # Door jambs at x=1.0 outside [door_center_y - door_half_w, door_center_y + door_half_w]
    for y in np.linspace(-1.5, 1.5, 61):
        if abs(y - door_center_y) > door_half_w:
            for z in zs:
                pts.append([1.0, y, z])
    # Lobby opposite wall at front_wall_x
    for y in np.linspace(-2.5, 2.5, 60):
        for z in zs:
            pts.append([front_wall_x, y, z])
    # Optional dynamic obstacle (e.g., person standing in front)
    if obstacle_xy is not None:
        ox, oy = obstacle_xy
        for dx in np.linspace(-0.08, 0.08, 4):
            for dy in np.linspace(-0.12, 0.12, 5):
                for z in np.linspace(0.3, 1.2, 4):
                    pts.append([ox + dx, oy + dy, z])
    return np.asarray(pts, dtype=np.float32)


def test_exit_navigator_clean_exit_and_skewed_gap_centering():
    nav = ElevatorExitNavigator(target_exit_dist_m=2.0, cruise_vx_mps=0.28)
    # Doorway shifted slightly left (+0.35m) to test gap steering
    pts_lidar = base_tests._base_to_lidar_pts(
        _make_doorway_cloud_base(front_wall_x=5.0, left_y=0.90, right_y=-0.40, door_center_y=0.35, door_half_w=0.50)
    )
    out0 = nav.step(10.0, pts_lidar, is_cabin_frame=False)
    assert out0.status == "MOVING"
    assert out0.vx > 0.10
    assert out0.wz > 0.0, "should steer left toward open gap center"
    assert out0.vy > 0.0, "closer right wall should push robot left (+y)"

    # Advance straight to completion (2.0 m)
    pts_straight = base_tests._base_to_lidar_pts(_make_doorway_cloud_base(front_wall_x=5.0))
    nav.reset()
    t = 100.0
    final_out = None
    for _ in range(100):
        final_out = nav.step(t, pts_straight, is_cabin_frame=False)
        if final_out.status == "EXIT_DONE":
            break
        t += 0.1
    assert final_out.status == "EXIT_DONE"
    assert final_out.vx == 0.0 and final_out.vy == 0.0 and final_out.wz == 0.0
    assert final_out.traveled_m >= 2.0


def test_exit_navigator_stops_cleanly_at_floor5_opposite_wall():
    """Simulates floor5 lobby where opposite wall is ~2.0m ahead."""
    nav = ElevatorExitNavigator(target_exit_dist_m=2.0, min_exit_dist_m=1.5, front_wall_done_dist_m=0.95)
    t = 200.0
    wall_start_x = 2.45  # wall starts 2.45m ahead; after moving ~1.55m wall is 0.90m ahead -> EXIT_DONE!
    out = None
    for _ in range(100):
        wall_x = max(0.5, wall_start_x - nav.traveled_m)
        pts = base_tests._base_to_lidar_pts(_make_doorway_cloud_base(front_wall_x=wall_x))
        out = nav.step(t, pts, is_cabin_frame=False)
        if out.status == "EXIT_DONE":
            break
        t += 0.1
    assert out.status == "EXIT_DONE"
    assert 1.5 <= out.traveled_m < 2.0
    assert out.front_clear_m <= 0.95
    assert out.vx == 0.0


def test_exit_navigator_dynamic_obstacle_hard_stop_and_resume():
    nav = ElevatorExitNavigator(target_exit_dist_m=2.0, emergency_stop_dist_m=0.72)
    clear_pts = base_tests._base_to_lidar_pts(_make_doorway_cloud_base(front_wall_x=5.0))
    blocked_pts = base_tests._base_to_lidar_pts(
        _make_doorway_cloud_base(front_wall_x=5.0, obstacle_xy=(0.55, 0.0))
    )

    # Walk ~0.5m
    t = 300.0
    for _ in range(20):
        o = nav.step(t, clear_pts)
        assert o.status == "MOVING"
        t += 0.1
    dist_before = nav.traveled_m
    assert 0.4 < dist_before < 0.8

    # Person steps right in front at 0.55m -> immediate WAIT_OBSTACLE, vx == 0
    for _ in range(5):
        o = nav.step(t, blocked_pts)
        assert o.status == "WAIT_OBSTACLE"
        assert o.vx == 0.0 and o.vy == 0.0 and o.wz == 0.0
        t += 0.1
    # Robot must not advance while blocked (beyond the single dt of entering block)
    assert nav.traveled_m - dist_before < 0.05

    # Person leaves -> resumes MOVING automatically
    o_resume = nav.step(t, clear_pts)
    assert o_resume.status == "MOVING"
    assert o_resume.vx > 0.15


def test_exit_navigator_door_reclose_and_timeout_guards():
    nav = ElevatorExitNavigator(door_reclose_abort_dist_m=0.80, exit_timeout_sec=3.0)
    clear_pts = base_tests._base_to_lidar_pts(_make_doorway_cloud_base(front_wall_x=5.0))
    nav.step(10.0, clear_pts, is_cabin_frame=False)
    o_close = nav.step(10.4, clear_pts, is_cabin_frame=True)
    assert o_close.status == "DOOR_RECLOSED"
    assert o_close.vx == 0.0

    # Timeout while persistently blocked
    nav.reset()
    blocked_pts = base_tests._base_to_lidar_pts(
        _make_doorway_cloud_base(front_wall_x=5.0, obstacle_xy=(0.55, 0.0))
    )
    t = 20.0
    o = None
    for _ in range(35):
        o = nav.step(t, blocked_pts)
        if o.status == "TIMEOUT":
            break
        t += 0.1
    assert o.status == "TIMEOUT"
    assert o.vx == 0.0


def test_fsm_auto_exit_fallback_to_stationary_g2_and_recovery(make_fsm_node):
    """prior_then_exit_g2: when cabin prior fails, FSM switches floor -> S5_AUTO_EXITING -> S5_STATIONARY_RELOC -> G2 -> S0."""
    node = make_fsm_node(
        enabled=True,
        verify_consecutive_frames=3,
        exit_params={
            "auto_exit_enabled": True,
            "mode": "prior_then_exit_g2",
            "min_floor_change_dz_m": 1.80,
            "target_exit_dist_m": 0.60,
            "cruise_vx_mps": 0.30,
            "stationary_settle_sec": 0.05,
            "g2_reloc_timeout_sec": 10.0,
        },
    )
    node.latest_cloud_stamp = base_tests._make_pc2_msg(np.zeros((1, 3), dtype=np.float32), 200.0).header.stamp
    node.fsm_state = fsm_mod.S4_DOOR_OPEN_RELOCALIZING

    # ZUPT result going floor1 -> floor5 (+15.0m), NO healthy pose during S4 so cabin prior fails!
    res = SimpleNamespace(dz_m=15.5, dyaw_deg=0.0, saw_motion=True)
    node._reloc_candidates_worker(res, gen=node._worker_gen)

    assert node.current_floor == "floor5"
    assert node.fsm_state == fsm_mod.S5_AUTO_EXITING
    assert node._exit_needs_g2 is True
    assert len(node._test_pubs["/elevator_fsm/floor_switch"].messages) == 1

    # Feed open-doorway clouds until exit completes -> S5_STATIONARY_RELOC
    pts = base_tests._base_to_lidar_pts(_make_doorway_cloud_base(front_wall_x=5.0))
    t = 210.0
    for _ in range(30):
        node.on_cloud(base_tests._make_pc2_msg(pts, t))
        if node.fsm_state == fsm_mod.S5_STATIONARY_RELOC:
            break
        t += 0.1
    assert node.fsm_state == fsm_mod.S5_STATIONARY_RELOC
    # Verify non-zero forward velocity was issued during exit and zero at stop
    cmd_msgs = node._test_pubs["/align_cmd_vel"].messages
    assert any(m.linear.x > 0.15 for m in cmd_msgs)
    assert cmd_msgs[-1].linear.x == 0.0

    # After stationary settle, on_tick must publish /elevator_fsm/request_relocalize
    time.sleep(0.08)
    node.on_tick()
    req_msgs = node._test_pubs["/elevator_fsm/request_relocalize"].messages
    assert len(req_msgs) == 1
    assert json.loads(req_msgs[0].data)["floor_id"] == "floor5"

    # Simulate G2 succeeding -> lidar_localization publishes healthy pose + alignment -> S0_NORMAL_NAV
    for _ in range(3):
        node.on_pose(base_tests._make_odom_msg(1.5, 0.0, 0.25, 0.0))
        node.on_alignment_status(base_tests._make_diag_msg(0, fitness=0.005, rejected=0))
    node.on_tick()
    assert node.fsm_state == fsm_mod.S0_NORMAL_NAV


def test_fsm_auto_exit_estop_and_same_floor_no_auto_exit(make_fsm_node):
    """Safety guards: /estop immediately aborts auto-exit, and same-floor door open NEVER triggers auto-exit."""
    node = make_fsm_node(
        enabled=True,
        exit_params={
            "auto_exit_enabled": True,
            "mode": "exit_then_g2",
            "min_floor_change_dz_m": 1.80,
        },
    )
    node.latest_cloud_stamp = base_tests._make_pc2_msg(np.zeros((1, 3), dtype=np.float32), 300.0).header.stamp

    # 1. Same-floor door open (dz = -0.18m) must NOT enter S5_AUTO_EXITING
    node.fsm_state = fsm_mod.S4_DOOR_OPEN_RELOCALIZING
    res_same = SimpleNamespace(dz_m=-0.18, dyaw_deg=0.0, saw_motion=True)
    node._reloc_candidates_worker(res_same, gen=node._worker_gen)
    assert node.fsm_state != fsm_mod.S5_AUTO_EXITING
    assert len(node._test_pubs["/align_cmd_vel"].messages) == 0

    # 2. Cross-floor enters S5_AUTO_EXITING, then /estop=True aborts immediately to S_RECOVERY with (0,0,0)
    node.fsm_state = fsm_mod.S4_DOOR_OPEN_RELOCALIZING
    res_cross = SimpleNamespace(dz_m=15.1, dyaw_deg=0.0, saw_motion=True)
    node._reloc_candidates_worker(res_cross, gen=node._worker_gen)
    assert node.fsm_state == fsm_mod.S5_AUTO_EXITING

    estop_msg = Bool()
    estop_msg.data = True
    node.on_estop(estop_msg)
    assert node.fsm_state == fsm_mod.S_RECOVERY
    last_cmd = node._test_pubs["/align_cmd_vel"].messages[-1]
    assert last_cmd.linear.x == 0.0 and last_cmd.linear.y == 0.0 and last_cmd.angular.z == 0.0
