"""Offline unit tests for M2: 3D pose geometry, SHM 48B/52B + tear guard, lease yield, RUA APIs, and /follow_scan."""

from __future__ import annotations

import ast
import json
import math
import os
import pathlib
import struct
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple
from unittest import mock

import cv2
import numpy as np

FOLLOW_ANT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(FOLLOW_ANT_ROOT) not in sys.path:
    sys.path.insert(0, str(FOLLOW_ANT_ROOT))

from as2_follow_host import person_pose_geometry as ppg  # noqa: E402
from as2_follow_host.follow_service import create_http_server  # noqa: E402
from as2_follow_host.host_runtime import (  # noqa: E402
    FollowHostRuntime,
    HostObstacleGrid,
    HostRuntimeConfig,
    MotionLeaseArbiter,
    VelocitySink,
)
from as2_follow_host.leash_lead_controller import LeashConfig, LeashLeadController  # noqa: E402
from as2_follow_host.vision_person_node import (  # noqa: E402
    SHM_MAGIC,
    SHM_VERSION,
    _SimpleCamTracker,
    decode_yolov8_pose_persons,
    process_rgbd_frame,
    read_shm_frame,
)
from mv_follow.types import MVConfig, RobotState, TrackedPerson, TrackedWorld  # noqa: E402
from tests.test_scan_planner_bridge import (  # noqa: E402
    _FakeGoalSocket,
    _FakeSportSocket,
    _load_mocked_bridge_module,
)


def _http_req(url: str, method: str = "GET", payload: Optional[Dict[str, Any]] = None) -> Tuple[int, Dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=3.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


def _project_base_to_pixel_and_z(
    p_base: Tuple[float, float, float],
    intrinsics: Tuple[float, float, float, float] = (600.0, 600.0, 320.0, 240.0),
    cam_extrinsic: Tuple[float, float, float, float] = (0.30, 0.0, 0.30, 0.0),
) -> Tuple[float, float, float]:
    """Inverse of optical_to_base_link (for zero-pitch synthetic tests)."""
    tx, ty, tz, yaw_deg = cam_extrinsic
    yr = math.radians(yaw_deg)
    cy, sy = math.cos(yr), math.sin(yr)
    dx, dy, dz = p_base[0] - tx, p_base[1] - ty, p_base[2] - tz
    lx = cy * dx + sy * dy
    ly = -sy * dx + cy * dy
    lz = dz
    z_opt = lx
    x_opt = -ly
    y_opt = -lz
    fx, fy, cx, cy_px = intrinsics
    u = cx + fx * x_opt / z_opt
    v = cy_px + fy * y_opt / z_opt
    return u, v, z_opt


def _build_synthetic_pose_frame(
    joints_base: Dict[int, Tuple[float, float, float]],
    *,
    intrinsics: Tuple[float, float, float, float] = (600.0, 600.0, 320.0, 240.0),
    cam_extrinsic: Tuple[float, float, float, float] = (0.30, 0.0, 0.30, 0.0),
    depth_scale: float = 0.001,
    drop_depth_kps: Tuple[int, ...] = (),
) -> Tuple[np.ndarray, np.ndarray]:
    kps = np.zeros((17, 3), dtype=np.float32)
    depth = np.zeros((480, 640), dtype=np.uint16)
    for idx, p3 in joints_base.items():
        u, v, z_opt = _project_base_to_pixel_and_z(p3, intrinsics, cam_extrinsic)
        kps[idx] = [u, v, 0.92]
        if idx in drop_depth_kps:
            continue
        ui, vi = int(round(u)), int(round(v))
        mm = int(round(z_opt / depth_scale))
        x0, x1 = max(0, ui - 4), min(640, ui + 5)
        y0, y1 = max(0, vi - 4), min(480, vi + 5)
        depth[y0:y1, x0:x1] = mm
    return kps, depth


def _standing_person_joints(
    cx: float = 2.30,
    cy: float = 0.0,
    yaw_deg: float = 180.0,
    *,
    left_arm_dir: Optional[Tuple[float, float, float]] = None,
    right_arm_dir: Optional[Tuple[float, float, float]] = None,
    nose_dz: float = 0.24,
) -> Dict[int, Tuple[float, float, float]]:
    """Build 3D base_link COCO joints for a person centered at (cx, cy) facing yaw_deg."""
    yr = math.radians(yaw_deg)
    fwd = np.array([math.cos(yr), math.sin(yr), 0.0])
    left = np.array([-math.sin(yr), math.cos(yr), 0.0])
    up = np.array([0.0, 0.0, 1.0])
    base = np.array([cx, cy, 0.0])

    sh_c = base + 0.55 * up
    hip_c = base + 0.05 * up
    ls = sh_c + 0.20 * left
    rs = sh_c - 0.20 * left
    lh = hip_c + 0.14 * left
    rh = hip_c - 0.14 * left
    nose = sh_c + nose_dz * up + 0.10 * fwd
    le = ls - 0.26 * up
    lw = ls - 0.52 * up
    re = rs - 0.26 * up
    rw = rs - 0.52 * up

    if left_arm_dir is not None:
        d = np.asarray(left_arm_dir, dtype=np.float64)
        d = d / max(1e-6, float(np.linalg.norm(d)))
        le = ls + 0.28 * d
        lw = ls + 0.56 * d
    if right_arm_dir is not None:
        d = np.asarray(right_arm_dir, dtype=np.float64)
        d = d / max(1e-6, float(np.linalg.norm(d)))
        re = rs + 0.28 * d
        rw = rs + 0.56 * d

    return {
        ppg.KP_NOSE: tuple(nose.tolist()),
        ppg.KP_L_EYE: tuple((nose + 0.03 * up + 0.03 * left).tolist()),
        ppg.KP_R_EYE: tuple((nose + 0.03 * up - 0.03 * left).tolist()),
        ppg.KP_L_SHOULDER: tuple(ls.tolist()),
        ppg.KP_R_SHOULDER: tuple(rs.tolist()),
        ppg.KP_L_ELBOW: tuple(le.tolist()),
        ppg.KP_R_ELBOW: tuple(re.tolist()),
        ppg.KP_L_WRIST: tuple(lw.tolist()),
        ppg.KP_R_WRIST: tuple(rw.tolist()),
        ppg.KP_L_HIP: tuple(lh.tolist()),
        ppg.KP_R_HIP: tuple(rh.tolist()),
    }


def _write_shm_file(
    path: pathlib.Path,
    img_arr: np.ndarray,
    depth_u16: np.ndarray,
    *,
    seq: int = 1,
    wall_t: float = 1234.5,
    intr: Tuple[float, float, float, float] = (600.0, 600.0, 320.0, 240.0),
    use_52b: bool = False,
    depth_scale: float = 0.001,
) -> None:
    h, w = depth_u16.shape
    fx, fy, cx, cy = intr
    if use_52b:
        hdr = struct.pack(
            "<IIQdIIfffff",
            SHM_MAGIC,
            SHM_VERSION,
            int(seq),
            float(wall_t),
            int(w),
            int(h),
            float(fx),
            float(fy),
            float(cx),
            float(cy),
            float(depth_scale),
        )
    else:
        hdr = struct.pack(
            "<IIQdIIffff",
            SHM_MAGIC,
            SHM_VERSION,
            int(seq),
            float(wall_t),
            int(w),
            int(h),
            float(fx),
            float(fy),
            float(cx),
            float(cy),
        )
    path.write_bytes(hdr + img_arr.tobytes() + depth_u16.tobytes())


class _RecordingSink(VelocitySink):
    def __init__(self) -> None:
        self.calls: List[Tuple[float, float, float, bool]] = []

    def send(self, vx: float, vy: float, wz: float, estop: bool = False) -> None:
        self.calls.append((float(vx), float(vy), float(wz), bool(estop)))


class TestPersonPoseGeometryOffline(unittest.TestCase):
    def test_pure_python38_and_zero_ros_torch_imports(self) -> None:
        src_path = FOLLOW_ANT_ROOT / "as2_follow_host" / "person_pose_geometry.py"
        src = src_path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(src_path), feature_version=(3, 8))
        forbidden = {"rclpy", "torch", "tensorrt", "ultralytics", "cv2"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    self.assertNotIn(a.name.split(".")[0], forbidden)
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertNotIn(node.module.split(".")[0], forbidden)

    def test_torso_yaw_all_directions_and_nose_disambiguation(self) -> None:
        intr = (600.0, 600.0, 320.0, 240.0)
        ext = (0.30, 0.0, 0.30, 0.0)

        for target_yaw in (0.0, 180.0, 90.0, -90.0):
            joints = _standing_person_joints(2.30, 0.0, yaw_deg=target_yaw)
            kps, depth = _build_synthetic_pose_frame(joints, intrinsics=intr, cam_extrinsic=ext)
            feat = ppg.extract_person_pose_features(
                keypoints_xyc=kps,
                depth_u16=depth,
                intrinsics=intr,
                depth_scale=0.001,
                cam_extrinsic=ext,
            )
            self.assertIsNotNone(feat["torso_yaw_base_deg"])
            err = abs(ppg.wrap_deg(feat["torso_yaw_base_deg"] - target_yaw))
            self.assertLess(err, 12.0, f"target={target_yaw}, got={feat['torso_yaw_base_deg']}")

        # Swapped L/R shoulder labels while facing toward dog -> nose 3D disambiguates to ~180 deg
        joints_swapped = _standing_person_joints(2.30, 0.0, yaw_deg=180.0)
        joints_swapped[ppg.KP_L_SHOULDER], joints_swapped[ppg.KP_R_SHOULDER] = (
            joints_swapped[ppg.KP_R_SHOULDER],
            joints_swapped[ppg.KP_L_SHOULDER],
        )
        kps_sw, depth_sw = _build_synthetic_pose_frame(joints_swapped, intrinsics=intr, cam_extrinsic=ext)
        feat_sw = ppg.extract_person_pose_features(
            keypoints_xyc=kps_sw, depth_u16=depth_sw, intrinsics=intr, depth_scale=0.001, cam_extrinsic=ext
        )
        self.assertGreater(abs(feat_sw["torso_yaw_base_deg"]), 160.0)

    def test_pointing_directions_missing_wrist_depth_fallback_and_hold(self) -> None:
        intr = (600.0, 600.0, 320.0, 240.0)
        ext = (0.30, 0.0, 0.30, 0.0)
        hist = ppg.PoseHistoryTracker(vel_window_s=0.40, pointing_hold_s=0.35)

        # 1. Left pointing (+90 deg) WITH missing wrist depth -> fallback to shoulder/torso Z!
        j_left = _standing_person_joints(2.30, 0.0, yaw_deg=180.0, left_arm_dir=(0.0, 1.0, 0.0))
        kps_l, depth_l = _build_synthetic_pose_frame(
            j_left, intrinsics=intr, cam_extrinsic=ext, drop_depth_kps=(ppg.KP_L_WRIST,)
        )
        feat_l = ppg.extract_person_pose_features(
            keypoints_xyc=kps_l,
            depth_u16=depth_l,
            intrinsics=intr,
            depth_scale=0.001,
            cam_extrinsic=ext,
            history=hist,
            track_id=1,
            now=10.0,
        )
        self.assertTrue(feat_l["pointing_active"])
        self.assertLess(abs(ppg.wrap_deg(feat_l["pointing_yaw_base_deg"] - 90.0)), 12.0)
        self.assertEqual(feat_l["posture_hint"], "pointing_left")

        # 2. Brief dropout at t=10.20 (< 0.35s hold) keeps pointing_active=True, expires at t=10.45
        j_idle = _standing_person_joints(2.30, 0.0, yaw_deg=180.0)
        kps_i, depth_i = _build_synthetic_pose_frame(j_idle, intrinsics=intr, cam_extrinsic=ext)
        feat_hold = ppg.extract_person_pose_features(
            keypoints_xyc=kps_i, depth_u16=depth_i, intrinsics=intr, depth_scale=0.001,
            cam_extrinsic=ext, history=hist, track_id=1, now=10.20,
        )
        self.assertTrue(feat_hold["pointing_active"])
        self.assertEqual(feat_hold["posture_hint"], "pointing_left")

        feat_expired = ppg.extract_person_pose_features(
            keypoints_xyc=kps_i, depth_u16=depth_i, intrinsics=intr, depth_scale=0.001,
            cam_extrinsic=ext, history=hist, track_id=1, now=10.45,
        )
        self.assertFalse(feat_expired["pointing_active"])
        self.assertEqual(feat_expired["posture_hint"], "standing_still")

        # 3. Right pointing (-90 deg)
        j_right = _standing_person_joints(2.30, 0.0, yaw_deg=180.0, right_arm_dir=(0.0, -1.0, 0.0))
        kps_r, depth_r = _build_synthetic_pose_frame(j_right, intrinsics=intr, cam_extrinsic=ext)
        feat_r = ppg.extract_person_pose_features(
            keypoints_xyc=kps_r, depth_u16=depth_r, intrinsics=intr, depth_scale=0.001, cam_extrinsic=ext
        )
        self.assertTrue(feat_r["pointing_active"])
        self.assertLess(abs(ppg.wrap_deg(feat_r["pointing_yaw_base_deg"] + 90.0)), 12.0)
        self.assertEqual(feat_r["posture_hint"], "pointing_right")

        # 4. Forward pointing (0 deg)
        j_fwd = _standing_person_joints(2.30, 0.0, yaw_deg=0.0, right_arm_dir=(1.0, 0.0, 0.0))
        kps_f, depth_f = _build_synthetic_pose_frame(j_fwd, intrinsics=intr, cam_extrinsic=ext)
        feat_f = ppg.extract_person_pose_features(
            keypoints_xyc=kps_f, depth_u16=depth_f, intrinsics=intr, depth_scale=0.001, cam_extrinsic=ext
        )
        self.assertTrue(feat_f["pointing_active"])
        self.assertLess(abs(ppg.wrap_deg(feat_f["pointing_yaw_base_deg"] - 0.0)), 15.0)
        self.assertEqual(feat_f["posture_hint"], "pointing_forward")

    def test_velocity_window_and_walking_vs_looking_down(self) -> None:
        intr = (600.0, 600.0, 320.0, 240.0)
        ext = (0.30, 0.0, 0.30, 0.0)
        hist = ppg.PoseHistoryTracker(vel_window_s=0.40, pointing_hold_s=0.35)

        # Walking along +X at 0.60 m/s over 0.40 s window
        feat_w: Dict[str, Any] = {}
        for i in range(6):
            t = 1.0 + i * 0.08
            j = _standing_person_joints(2.0 + 0.60 * (t - 1.0), 0.0, yaw_deg=0.0)
            kps, depth = _build_synthetic_pose_frame(j, intrinsics=intr, cam_extrinsic=ext)
            feat_w = ppg.extract_person_pose_features(
                keypoints_xyc=kps, depth_u16=depth, intrinsics=intr, depth_scale=0.001,
                cam_extrinsic=ext, history=hist, track_id=2, now=t,
            )
        self.assertAlmostEqual(feat_w["vel_xy"][0], 0.60, delta=0.12)
        self.assertEqual(feat_w["posture_hint"], "walking")

        # Stationary looking down at phone (nose dz = 0.07 m above shoulders)
        j_ld = _standing_person_joints(2.30, 0.0, yaw_deg=180.0, nose_dz=0.07)
        kps_ld, depth_ld = _build_synthetic_pose_frame(j_ld, intrinsics=intr, cam_extrinsic=ext)
        feat_ld = ppg.extract_person_pose_features(
            keypoints_xyc=kps_ld, depth_u16=depth_ld, intrinsics=intr, depth_scale=0.001,
            cam_extrinsic=ext, history=hist, track_id=3, now=2.0,
        )
        self.assertEqual(feat_ld["posture_hint"], "looking_down")
        self.assertIn(feat_ld["posture_hint"], ppg.CANONICAL_POSTURE_HINTS)

    def test_nan_and_inf_keypoints_do_not_raise(self) -> None:
        intr = (600.0, 600.0, 320.0, 240.0)
        ext = (0.30, 0.0, 0.30, 0.0)
        depth = np.full((480, 640), 2000, dtype=np.uint16)

        self.assertIsNone(ppg.sample_keypoint_depth_m(float("nan"), 240.0, depth))
        self.assertIsNone(ppg.sample_keypoint_depth_m(320.0, float("inf"), depth))
        self.assertIsNone(ppg.unproject_pixel_to_base(float("nan"), 240.0, 2.0, intr, ext))
        self.assertIsNone(ppg.unproject_pixel_to_base(320.0, 240.0, float("nan"), intr, ext))
        self.assertIsNone(ppg.unproject_pixel_to_base(320.0, 240.0, float("inf"), intr, ext))

        kps_bad = np.full((17, 3), np.nan, dtype=np.float32)
        kps_bad[:, 2] = 0.95
        kps_bad[ppg.KP_L_SHOULDER] = [np.inf, 200.0, 0.95]
        kps_bad[ppg.KP_R_SHOULDER] = [300.0, -np.inf, 0.95]
        self.assertIsNone(
            ppg.estimate_torso_xyz_base(
                kps_bad, depth, intr, cam_extrinsic=ext, bbox_xyxy=[np.nan, 100.0, 400.0, 400.0]
            )
        )
        feat = ppg.extract_person_pose_features(
            keypoints_xyc=kps_bad,
            depth_u16=depth,
            intrinsics=intr,
            cam_extrinsic=ext,
            bbox_xyxy=[np.nan, 100.0, 400.0, 400.0],
        )
        self.assertIsNone(feat["torso_xyz_base"])
        self.assertIsNone(feat["torso_yaw_base_deg"])
        self.assertFalse(feat["pointing_active"])
        self.assertIn(feat["posture_hint"], ppg.CANONICAL_POSTURE_HINTS)


class TestShmCompatibilityAndVisionNode(unittest.TestCase):
    def test_shm_48b_52b_color_format_and_tear_guards(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            shm_p = pathlib.Path(tmpdir) / "head.bin"
            depth = np.full((60, 80), 1500, dtype=np.uint16)

            # 1. 48B RGB8 (ShmRGBDWriter layout): pure red in RGB -> (R=220, G=10, B=30) -> BGR (30, 10, 220)
            rgb = np.zeros((60, 80, 3), dtype=np.uint8)
            rgb[:, :] = (220, 10, 30)
            _write_shm_file(shm_p, rgb, depth, seq=5, use_52b=False)
            fr48 = read_shm_frame(str(shm_p))
            self.assertIsNotNone(fr48)
            seq48, _, img48, d48, _, ds48 = fr48  # type: ignore[misc]
            self.assertEqual(seq48, 5)
            self.assertAlmostEqual(ds48, 0.001, places=6)
            self.assertEqual(tuple(int(v) for v in img48[0, 0]), (30, 10, 220))
            self.assertEqual(int(d48[0, 0]), 1500)

            rt = FollowHostRuntime(HostRuntimeConfig(lease_file=str(pathlib.Path(tmpdir) / "lease.json")), MVConfig())
            jpg48, meta48 = rt.get_rua_frame_jpeg(str(shm_p))
            self.assertIsNotNone(jpg48)
            self.assertEqual(meta48["seq"], 5)
            dec48 = cv2.imdecode(np.frombuffer(jpg48, dtype=np.uint8), cv2.IMREAD_COLOR)
            # Red channel should dominate blue channel in decoded BGR image
            self.assertGreater(int(dec48[30, 40, 2]), int(dec48[30, 40, 0]) + 100)

            # 2. 52B BGR8 (d435_grabber layout): pure red in BGR -> (30, 10, 220), depth_scale=0.002
            bgr = np.zeros((60, 80, 3), dtype=np.uint8)
            bgr[:, :] = (30, 10, 220)
            _write_shm_file(shm_p, bgr, depth, seq=6, use_52b=True, depth_scale=0.002)
            fr52 = read_shm_frame(str(shm_p))
            self.assertIsNotNone(fr52)
            seq52, _, img52, _, _, ds52 = fr52  # type: ignore[misc]
            self.assertEqual(seq52, 6)
            self.assertAlmostEqual(ds52, 0.002, places=6)
            self.assertEqual(tuple(int(v) for v in img52[0, 0]), (30, 10, 220))

            # 3. Tear guard: seq == 0 MUST be rejected by both readers
            _write_shm_file(shm_p, rgb, depth, seq=0, use_52b=False)
            self.assertIsNone(read_shm_frame(str(shm_p), retries=2, retry_sleep_s=0.0005))
            jpg_zero, err_zero = rt.get_rua_frame_jpeg(str(shm_p))
            self.assertIsNone(jpg_zero)
            self.assertIn("seq==0", err_zero["error"])

            # 4. Tear guard: seq1 != seq2 mid-copy MUST be rejected
            _write_shm_file(shm_p, rgb, depth, seq=7, use_52b=False)
            real_unpack = struct.unpack_from
            calls = [0]

            def _torn_unpack(fmt: str, buf: bytes, offset: int = 0) -> Any:
                res = real_unpack(fmt, buf, offset)
                if fmt == "<IIQ":
                    calls[0] += 1
                    return (res[0], res[1], res[2] + 1)
                return res

            with mock.patch("as2_follow_host.vision_person_node.struct.unpack_from", side_effect=_torn_unpack):
                self.assertIsNone(read_shm_frame(str(shm_p), retries=2, retry_sleep_s=0.0005))

    def test_decode_yolov8_pose_and_process_rgbd_frame(self) -> None:
        raw = np.zeros((1, 56, 8400), dtype=np.float32)
        raw[0, 0, 10] = 320.0
        raw[0, 1, 10] = 240.0
        raw[0, 2, 10] = 120.0
        raw[0, 3, 10] = 300.0
        raw[0, 4, 10] = 0.92
        joints = _standing_person_joints(2.30, 0.0, yaw_deg=180.0, left_arm_dir=(0.0, 1.0, 0.0))
        kps_syn, depth = _build_synthetic_pose_frame(joints)
        for k_i in range(17):
            raw[0, 5 + 3 * k_i, 10] = kps_syn[k_i, 0]
            raw[0, 5 + 3 * k_i + 1, 10] = kps_syn[k_i, 1]
            raw[0, 5 + 3 * k_i + 2, 10] = kps_syn[k_i, 2]

        pose_dets = decode_yolov8_pose_persons(raw, scale=1.0, pad=(0, 0), img_w=640, img_h=480, conf_thresh=0.4)
        self.assertEqual(len(pose_dets), 1)
        self.assertIsNotNone(pose_dets[0][5])

        bgr = np.full((480, 640, 3), 80, dtype=np.uint8)
        pkt = process_rgbd_frame(
            seq=11,
            wall_t=100.0,
            bgr=bgr,
            depth_u16=depth,
            intr=(600.0, 600.0, 320.0, 240.0),
            depth_scale=0.001,
            pose_dets=pose_dets,
            cam_extrinsic=(0.30, 0.0, 0.30, 0.0),
            cam_tracker=_SimpleCamTracker(),
            pose_history=ppg.PoseHistoryTracker(),
            now_mono=1.0,
        )
        self.assertEqual(len(pkt["dets"]), 1)
        d0 = pkt["dets"][0]
        self.assertTrue(d0["pointing_active"])
        self.assertEqual(d0["posture_hint"], "pointing_left")
        self.assertIn("bbox_xyxy", d0)


class TestM2LeaseControllerAndRuaApis(unittest.TestCase):
    def _sample_packet(self, t: float, *, clusters: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        return {
            "t_lidar": t,
            "seq": int(round(t * 10)) + 1,
            "robot": {"mode": 3, "gait": 1, "x": 0.0, "y": 0.0, "yaw": 0.0, "vx": 0.0, "vy": 0.0, "wz": 0.0},
            "uwb": {"valid": True, "joy_mode": 2, "dist": 1.80, "raw_yaw": 0.5 * math.pi, "is_new": True, "buttons": 0},
            "clusters": clusters if clusters is not None else [{"x": 1.80, "y": 0.0, "w": 0.45, "h": 1.65, "n": 40}],
            "grid": {"min": -6.0, "res": 0.10, "n": 120, "occ_idx": []},
        }

    def test_nav_lease_yield_emits_zero_udp_9998_across_host_and_bridge(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            lease_path = str(pathlib.Path(tmpdir) / "lease.json")
            arbiter = MotionLeaseArbiter(lease_path, default_ttl_s=10.0)
            sink = _RecordingSink()
            rt = FollowHostRuntime(
                HostRuntimeConfig(
                    lease_file=lease_path,
                    dry_run=False,
                    control_mode="leash_lead",
                    use_scan_planner=True,
                ),
                MVConfig(max_vx=0.80),
                sink=sink,
                lease_arbiter=arbiter,
            )
            ok, _ = rt.start(dry_run=False)
            self.assertTrue(ok)
            rt.process_packet(self._sample_packet(0.1), wall_now=100.0)
            sink.calls.clear()

            # NAV preempts lease -> FollowHostRuntime yields silently with ZERO (0,0,0) on UDP 9998
            import time as _time
            ok_nav, _ = arbiter.acquire("NAV", ttl_s=10.0, now=_time.time(), force=True)
            self.assertTrue(ok_nav)
            st_preempt = rt.process_packet(self._sample_packet(0.2), wall_now=100.2)
            self.assertFalse(st_preempt["active"])
            self.assertTrue(st_preempt["yielded_to_nav"])
            self.assertEqual(sink.calls, [])

            # Watchdog & stop also emit ZERO (0,0,0) while NAV holds lease
            rt._active = True
            rt.check_watchdog(wall_now=101.0)
            rt.stop()
            self.assertEqual(sink.calls, [])

            rua_st = rt.get_rua_state(mark_rua_poll=False, wall_now=101.0)
            self.assertTrue(rua_st["yielded_to_nav"])

            # FollowScanBridge also emits ZERO UDP 9998 packets (even on host_stale!) when NAV holds lease
            mod = _load_mocked_bridge_module()
            socks: List[Any] = []

            def _fake_socket(*_args: Any, **_kwargs: Any) -> Any:
                sock = _FakeGoalSocket() if len(socks) % 2 == 0 else _FakeSportSocket()
                socks.append(sock)
                return sock

            with mock.patch.dict(os.environ, {"AS2_MOTION_LEASE_PATH": lease_path}):
                with mock.patch.object(mod.socket, "socket", side_effect=_fake_socket):
                    bridge = mod.FollowScanBridge()
                    bridge.control_owner = "scan_planner"
                    bridge.active = True
                    bridge.host_rx_t = 0.0  # triggers host_stale
                    bridge.on_tick()
                    self.assertEqual(socks[1].sent, [])

    def test_multi_instance_same_pid_lease_atomic_write_race_free(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            lease_path = str(pathlib.Path(tmpdir) / "lease.json")
            arbiters = [MotionLeaseArbiter(lease_path, default_ttl_s=10.0) for _ in range(4)]
            errors: List[BaseException] = []
            barrier = threading.Barrier(len(arbiters))

            def _worker(arb: MotionLeaseArbiter, idx: int) -> None:
                try:
                    barrier.wait(timeout=3.0)
                    for k in range(30):
                        arb.acquire(f"FOLLOW_{idx}", ttl_s=10.0, now=100.0 + k, force=True)
                except BaseException as exc:  # pragma: no cover
                    errors.append(exc)

            threads = [threading.Thread(target=_worker, args=(a, i)) for i, a in enumerate(arbiters)]
            for th in threads:
                th.start()
            for th in threads:
                th.join(timeout=5.0)
            self.assertEqual(errors, [])
            leftovers = [p.name for p in pathlib.Path(tmpdir).iterdir() if p.name.endswith(".tmp")]
            self.assertEqual(leftovers, [])

    def test_submit_intent_resets_last_junction_t_and_check_in_rua_anti_preempt(self) -> None:
        self.assertEqual(
            LeashLeadController.VALID_RUA_ACTIONS,
            ("lead_to", "lead_dir", "yield_pass", "check_in", "turn_back_find", "stop_wait"),
        )
        ctrl = LeashLeadController(LeashConfig(max_vx=0.80, check_in_rua_hold_s=4.0, rua_liveness_ttl_s=3.0))
        grid = HostObstacleGrid(x_min=-5.0, y_min=-5.0, resolution=0.1, occ=np.zeros((100, 100), dtype=bool))
        robot = RobotState(x=0.0, y=0.0, yaw=0.0)

        ctrl.submit_intent({"action": "lead_dir", "yaw_deg": 45.0, "dist_m": 2.5}, robot, grid, now=50.0)
        self.assertAlmostEqual(ctrl._last_junction_t, 50.0, places=6)

        ctrl.submit_intent({"action": "lead_to", "x": 2.5, "y": 0.0}, robot, grid, now=62.5)
        self.assertAlmostEqual(ctrl._last_junction_t, 62.5, places=6)

        # RUA-liveness-gated CHECK_IN anti-preemption hold:
        ctrl.reset()
        ctrl.mark_rua_alive(10.0)
        owner = TrackedPerson(track_id=1, x=1.5, y=0.0, vx=0.45, vy=0.0, heading=0.0, omega=0.0, in_lidar=True, in_camera=True, age_since_seen=0.0)
        # First step initializes CHECK_IN at t=10.0
        w0 = TrackedWorld(
            t=10.0, robot=robot, owner=owner, owner_locked=True, owner_in_lidar=True, owner_in_camera=True,
            time_since_owner_seen=0.0, time_since_visual_refresh=0.0, uwb_residual_m=0.05,
            uwb_watchdog_alert=False, uwb_coarse_bearing_rad=None, uwb_coarse_range_m=1.5,
        )
        res0 = ctrl.step(10.0, robot, w0, grid, uwb_dist_m=1.5, use_scan_planner=False)
        self.assertEqual(res0.reactive_state, "CHECK_IN")

        # Owner walks +0.50 m at t=10.8 (past 0.45s local trigger, still < check_in_rua_hold_s=4.0s & RUA alive)
        owner_walk = TrackedPerson(track_id=1, x=2.0, y=0.0, vx=0.45, vy=0.0, heading=0.0, omega=0.0, in_lidar=True, in_camera=True, age_since_seen=0.0)
        w1 = TrackedWorld(
            t=10.8, robot=robot, owner=owner_walk, owner_locked=True, owner_in_lidar=True, owner_in_camera=True,
            time_since_owner_seen=0.0, time_since_visual_refresh=0.0, uwb_residual_m=0.05,
            uwb_watchdog_alert=False, uwb_coarse_bearing_rad=None, uwb_coarse_range_m=2.0,
        )
        res1 = ctrl.step(10.8, robot, w1, grid, uwb_dist_m=2.0, use_scan_planner=False)
        self.assertEqual(res1.reactive_state, "CHECK_IN", "RUA liveness hold must prevent 0.45s preemption")

        # Once check_in_rua_hold_s (4.0s) expires at t=14.2 -> falls back cleanly to local LEAD_AHEAD!
        res2 = ctrl.step(14.2, robot, w1, grid, uwb_dist_m=2.0, use_scan_planner=False)
        self.assertEqual(res2.reactive_state, "LEAD_AHEAD")

    def test_tjunction_branch_no_doorway_hijack_and_cooldown_prevents_retrigger(self) -> None:
        """Regression for Scenario 3 (tjunction_no_retrigger) & Scenario 4 (doorway YIELD_PASS)."""
        cfg = LeashConfig(max_vx=0.80)
        self.assertGreaterEqual(cfg.junction_cooldown_s, 8.0)

        ctrl = LeashLeadController(cfg)
        # Grid covering x in [-2, 14], y in [-4, 8] at 0.10 m resolution
        res_m = 0.10
        x_min, y_min = -2.0, -4.0
        w_cells, h_cells = 160, 120
        xs = x_min + (np.arange(w_cells) + 0.5) * res_m
        ys = y_min + (np.arange(h_cells) + 0.5) * res_m
        xx, yy = np.meshgrid(xs, ys)

        # T-junction corner wall at (x <= 9.85, y >= 1.10) and opposite wall at x >= 10.95,
        # creating a < 1.35 m perpendicular pinch along +Y near y=1.10 while leaving +Y open beyond.
        occ_tj = (
            ((xx <= 9.85) & (yy >= 1.10) & (yy <= 1.40))
            | ((xx >= 10.95) & (yy >= -4.0) & (yy <= 8.0))
            | ((yy <= -1.10) & (xx <= 11.0))
        )
        grid_tj = HostObstacleGrid(x_min=x_min, y_min=y_min, resolution=res_m, occ=occ_tj)

        # 1. Robot in CHECK_IN facing -X (yaw = pi); RUA submits lead_dir into +90 deg branch
        robot_turn = RobotState(x=10.40, y=0.30, yaw=math.pi)
        owner = TrackedPerson(
            track_id=1, x=8.80, y=0.30, vx=0.0, vy=0.0, heading=0.0, omega=0.0,
            in_lidar=True, in_camera=True, age_since_seen=0.0,
        )
        ctrl.submit_intent(
            {"action": "lead_dir", "yaw_deg": 90.0, "dist_m": 3.5, "frame": "world", "ttl_s": 10.0},
            robot_turn,
            grid_tj,
            now=10.0,
        )
        w_turn = TrackedWorld(
            t=10.05, robot=robot_turn, owner=owner, owner_locked=True, owner_in_lidar=False, owner_in_camera=False,
            time_since_owner_seen=0.1, time_since_visual_refresh=0.1, uwb_residual_m=0.05,
            uwb_watchdog_alert=False, uwb_coarse_bearing_rad=None, uwb_coarse_range_m=1.6,
        )
        res_turn = ctrl.step(10.05, robot_turn, w_turn, grid_tj, uwb_dist_m=1.6, use_scan_planner=True)
        self.assertTrue(res_turn.doorway_ahead, "Corner wall pinch should report doorway_ahead=True")
        self.assertEqual(
            res_turn.reactive_state,
            "LEAD_AHEAD",
            "Turning > 45 deg into T-junction branch must NOT hijack LEAD_AHEAD into YIELD_PASS",
        )

        # 2. Even when heading is aligned, junction_ah == True must block YIELD_PASS AND
        #    junction_cooldown_s >= 8.0 must prevent mid-junction CHECK_IN retrigger for 6.5 s.
        grid_open = HostObstacleGrid(x_min=-5.0, y_min=-5.0, resolution=0.10, occ=np.zeros((100, 100), dtype=bool))
        robot_aligned = RobotState(x=0.0, y=0.0, yaw=0.5 * math.pi)
        ctrl.reset()
        ctrl.submit_intent(
            {"action": "lead_dir", "yaw_deg": 90.0, "dist_m": 4.0, "frame": "world", "ttl_s": 12.0},
            robot_aligned,
            grid_open,
            now=10.0,
        )
        with mock.patch("as2_follow_host.leash_lead_controller.detect_doorway_ahead", return_value=(True, 1.10, 0.85)), \
             mock.patch("as2_follow_host.leash_lead_controller.detect_junction_ahead", return_value=True):
            for dt_s in (0.5, 2.0, 4.5, 6.5):
                t_now = 10.0 + dt_s
                w_junc = TrackedWorld(
                    t=t_now, robot=robot_aligned, owner=owner, owner_locked=True,
                    owner_in_lidar=False, owner_in_camera=False,
                    time_since_owner_seen=0.1, time_since_visual_refresh=0.1, uwb_residual_m=0.05,
                    uwb_watchdog_alert=False, uwb_coarse_bearing_rad=None, uwb_coarse_range_m=1.5,
                )
                res_j = ctrl.step(t_now, robot_aligned, w_junc, grid_open, uwb_dist_m=1.5, use_scan_planner=True)
                self.assertEqual(
                    res_j.reactive_state,
                    "LEAD_AHEAD",
                    f"Must stay LEAD_AHEAD at t+{dt_s:.1f}s (no YIELD_PASS hijack and no cooldown retrigger)",
                )

            # Once cooldown (>= 8.0s) has elapsed, junction_ah == True triggers CHECK_IN cleanly
            w_after = TrackedWorld(
                t=18.2, robot=robot_aligned, owner=owner, owner_locked=True,
                owner_in_lidar=False, owner_in_camera=False,
                time_since_owner_seen=0.1, time_since_visual_refresh=0.1, uwb_residual_m=0.05,
                uwb_watchdog_alert=False, uwb_coarse_bearing_rad=None, uwb_coarse_range_m=1.5,
            )
            res_after = ctrl.step(18.2, robot_aligned, w_after, grid_open, uwb_dist_m=1.5, use_scan_planner=True)
            self.assertEqual(res_after.reactive_state, "CHECK_IN")
            self.assertEqual(res_after.decision_reason, "junction_ahead")

        # 3. Straight-ahead genuine narrow doorway (aligned <= 40 deg, junction_ah == False) still enters YIELD_PASS
        occ_door = ((xx >= 1.5) & (xx <= 2.3) & ((yy >= 0.55) | (yy <= -0.55)))
        grid_door = HostObstacleGrid(x_min=x_min, y_min=y_min, resolution=res_m, occ=occ_door)
        robot_door = RobotState(x=0.8, y=0.0, yaw=0.0)
        ctrl.reset()
        ctrl.submit_intent(
            {"action": "lead_dir", "yaw_deg": 0.0, "dist_m": 3.5, "frame": "world", "ttl_s": 8.0},
            robot_door,
            grid_door,
            now=20.0,
        )
        w_door = TrackedWorld(
            t=20.05, robot=robot_door, owner=owner, owner_locked=True,
            owner_in_lidar=False, owner_in_camera=False,
            time_since_owner_seen=0.1, time_since_visual_refresh=0.1, uwb_residual_m=0.05,
            uwb_watchdog_alert=False, uwb_coarse_bearing_rad=None, uwb_coarse_range_m=1.5,
        )
        res_door = ctrl.step(20.05, robot_door, w_door, grid_door, uwb_dist_m=1.5, use_scan_planner=True)
        self.assertTrue(res_door.doorway_ahead)
        self.assertFalse(res_door.junction_ahead)
        self.assertEqual(res_door.reactive_state, "YIELD_PASS")

    def test_rua_state_candidates_and_owner_feedback_http_endpoints(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            lease = MotionLeaseArbiter(str(pathlib.Path(tmpdir) / "lease.json"))
            rt = FollowHostRuntime(
                HostRuntimeConfig(lease_file=str(pathlib.Path(tmpdir) / "lease.json"), control_mode="leash_lead", camera_enabled=True, dry_run=True),
                MVConfig(max_vx=0.80),
                lease_arbiter=lease,
            )
            srv = create_http_server(rt, host="127.0.0.1", port=0)
            port = srv.server_address[1]
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                rt.start(dry_run=True)
                sig_owner = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] + [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
                sig_npc = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0] + [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
                for k in range(3):
                    rt.ingest_camera_packet(
                        {
                            "dets": [
                                {
                                    "x": 2.05, "y": 0.0, "conf": 0.91, "bbox_xyxy": [250, 80, 390, 440], "sig": sig_owner,
                                    "torso_yaw_base_deg": 176.0, "pointing_active": True, "pointing_yaw_base_deg": 88.0,
                                    "vel_xy": [0.0, 0.0], "posture_hint": "pointing_left",
                                },
                                {
                                    "x": 2.40, "y": -1.1, "conf": 0.85, "bbox_xyxy": [450, 90, 560, 430], "sig": sig_npc,
                                    "torso_yaw_base_deg": -10.0, "pointing_active": False, "pointing_yaw_base_deg": None,
                                    "vel_xy": [0.5, 0.0], "posture_hint": "walking",
                                },
                            ]
                        },
                        wall_now=100.0 + 0.1 * k,
                    )
                    rt.process_packet(
                        self._sample_packet(
                            0.1 * k,
                            clusters=[{"x": 2.05, "y": 0.0}, {"x": 2.40, "y": -1.1}],
                        ),
                        wall_now=100.0 + 0.1 * k,
                    )

                code, st = _http_req(f"http://127.0.0.1:{port}/follow/rua/state")
                self.assertEqual(code, 200)
                self.assertIn("candidates", st)
                self.assertIn("check_in", st)
                self.assertIn("yielded_to_nav", st)
                self.assertEqual(len(st["candidates"]), 2)
                owner_c = next(c for c in st["candidates"] if c["is_owner"])
                npc_c = next(c for c in st["candidates"] if not c["is_owner"])
                self.assertEqual(owner_c["posture_hint"], "pointing_left")
                self.assertTrue(owner_c["pointing_active"])
                self.assertEqual(npc_c["posture_hint"], "walking")

                # Confirm NPC as owner via POST /follow/rua/owner_feedback -> switches is_owner
                code_cf, res_cf = _http_req(
                    f"http://127.0.0.1:{port}/follow/rua/owner_feedback",
                    "POST",
                    {"track_id": npc_c["track_id"], "action": "confirm", "reason": "vlm_verified"},
                )
                self.assertEqual(code_cf, 200)
                self.assertTrue(res_cf["ok"])
                new_owner = next(c for c in res_cf["state"]["candidates"] if c["is_owner"])
                self.assertEqual(new_owner["track_id"], npc_c["track_id"])

                # Reject NPC -> demotes it
                code_rj, res_rj = _http_req(
                    f"http://127.0.0.1:{port}/follow/rua/owner_feedback",
                    "POST",
                    {"track_id": npc_c["track_id"], "action": "reject", "reason": "bystander"},
                )
                self.assertEqual(code_rj, 200)
                self.assertFalse(res_rj["state"]["owner"]["locked"])
            finally:
                srv.shutdown()
                srv.server_close()


class TestFollowScanNamespaceAndBodyPoseReuse(unittest.TestCase):
    def test_bridge_topics_t_map_odom_alignment_and_active_false_gating(self) -> None:
        mod = _load_mocked_bridge_module()
        socks: List[Any] = []

        def _fake_socket(*_args: Any, **_kwargs: Any) -> Any:
            sock = _FakeGoalSocket() if len(socks) % 2 == 0 else _FakeSportSocket()
            socks.append(sock)
            return sock

        fake_clock = [200.0]
        with mock.patch.object(mod.socket, "socket", side_effect=_fake_socket), mock.patch.object(
            mod.time, "monotonic", side_effect=lambda: fake_clock[0]
        ):
            bridge = mod.FollowScanBridge()
            goal_sock: _FakeGoalSocket = socks[0]

            # 1. Verify relative topic names (no leading '/' except /utlidar/cloud_livox_mid360 and /body_pose sub)
            self.assertEqual(set(bridge.publishers.keys()), {"body_pose", "cloud_world", "move_base_simple/goal"})
            sub_topics = {t for _, t, _ in bridge.subscriptions}
            self.assertEqual(sub_topics, {"/utlidar/cloud_livox_mid360", "/body_pose", "cmd_vel"})

            # 2. active=False -> 0 cloud_world & 0 goal publications
            goal_sock.push_json(
                {
                    "active": False,
                    "dry_run": False,
                    "estop": False,
                    "motion_blocked": False,
                    "robot": {"x": 0.0, "y": 0.0, "yaw": 0.0},
                    "goal": {"x": 2.0, "y": 0.0, "yaw": 0.0},
                }
            )
            bridge.on_tick()
            c_idle = mod.PointCloud2()
            c_idle.point_step = 12
            c_idle.data = np.array([[2.0, 0.0, 0.30]], dtype=np.float32).tobytes()
            bridge.on_cloud(c_idle)
            self.assertEqual(len(bridge.cloud_pub.published), 0)
            self.assertEqual(len(bridge.goal_pub.published), 0)

            # 3. Fresh global /body_pose (at map x=10, y=5, yaw=pi/2) aligns /follow_scan/body_pose and T_map_odom goal!
            odom_msg = mod.Odometry()
            odom_msg.pose.pose.position.x = 10.0
            odom_msg.pose.pose.position.y = 5.0
            odom_msg.pose.pose.position.z = 0.25
            odom_msg.pose.pose.orientation.z = math.sin(0.5 * 0.5 * math.pi)
            odom_msg.pose.pose.orientation.w = math.cos(0.5 * 0.5 * math.pi)
            bridge.on_global_body_pose(odom_msg)

            bridge.odom_pub.subscription_count = 1
            fake_clock[0] += 0.05
            goal_sock.push_json(
                {
                    "active": True,
                    "dry_run": False,
                    "estop": False,
                    "motion_blocked": False,
                    "robot": {"x": 0.0, "y": 0.0, "yaw": 0.0},
                    "goal": {"x": 2.0, "y": 0.0, "yaw": 0.0},
                }
            )
            bridge.on_tick()
            self.assertTrue(bridge.using_global_pose)
            pub_pose = bridge.odom_pub.published[-1]
            self.assertAlmostEqual(pub_pose.pose.pose.position.x, 10.0, places=3)
            self.assertAlmostEqual(pub_pose.pose.pose.position.y, 5.0, places=3)
            self.assertEqual(len(bridge.goal_pub.published), 1)
            pub_goal = bridge.goal_pub.published[-1]
            # Odom (2, 0) rotated +90 deg + (10, 5) -> map (10.0, 7.0)
            self.assertAlmostEqual(pub_goal.pose.position.x, 10.0, places=3)
            self.assertAlmostEqual(pub_goal.pose.position.y, 7.0, places=3)

            # 4. Stale global /body_pose (> 0.50 s) falls back automatically to sportmodestate odom!
            fake_clock[0] += 0.65
            goal_sock.push_json(
                {
                    "active": True,
                    "dry_run": False,
                    "estop": False,
                    "motion_blocked": False,
                    "robot": {"x": 1.0, "y": 2.0, "yaw": 0.0},
                    "goal": {"x": 3.0, "y": 2.0, "yaw": 0.0},
                }
            )
            bridge.on_tick()
            self.assertFalse(bridge.using_global_pose)
            pub_pose_fb = bridge.odom_pub.published[-1]
            self.assertAlmostEqual(pub_pose_fb.pose.pose.position.x, 1.0, places=3)
            self.assertAlmostEqual(pub_pose_fb.pose.pose.position.y, 2.0, places=3)

    def test_scan_adapter_shell_scripts_and_yaml_limits(self) -> None:
        sa = FOLLOW_ANT_ROOT / "as2_follow_host" / "scan_adapter"
        sc = FOLLOW_ANT_ROOT / "as2_follow_host" / "scripts"
        for p in (
            sa / "start_scan_adapter.sh",
            sa / "stop_scan_adapter.sh",
            sc / "start_follow.sh",
            sc / "stop_follow.sh",
        ):
            subprocess.run(["bash", "-n", str(p)], check=True)

        start_sa = (sa / "start_scan_adapter.sh").read_text(encoding="utf-8")
        stop_sa = (sa / "stop_scan_adapter.sh").read_text(encoding="utf-8")
        self.assertIn("__ns:=/follow_scan", start_sa)
        self.assertIn("__ns:=/follow_scan", stop_sa)
        self.assertNotIn('pkill -f "scan_planner[_]node"', stop_sa)
        self.assertNotIn('pkill -f "closed_loop[_]controller"', stop_sa)
        self.assertNotIn('pkill -TERM -f "scan_planner[_]node"', stop_sa)
        self.assertNotIn('pkill -TERM -f "closed_loop[_]controller"', stop_sa)

        ctrl_yaml = (sa / "follow_scan_controller.yaml").read_text(encoding="utf-8")
        plan_yaml = (sa / "follow_scan_planner.yaml").read_text(encoding="utf-8")
        self.assertIn("max_vx: 0.90", ctrl_yaml)
        self.assertIn("manager.max_vel: 0.90", plan_yaml)


if __name__ == "__main__":
    unittest.main()
