"""Unit and integration tests for as2_follow_host runtime, lease arbiter, and HTTP Skill server."""

from __future__ import annotations

import json
import math
import pathlib
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from typing import Any, Dict, Optional, Tuple

import sys

FOLLOW_ANT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(FOLLOW_ANT_ROOT) not in sys.path:
    sys.path.insert(0, str(FOLLOW_ANT_ROOT))

from as2_follow_host.follow_service import create_http_server
from as2_follow_host.host_runtime import (
    FollowHostRuntime,
    HostRuntimeConfig,
    MotionLeaseArbiter,
    NullVelocitySink,
)
from mv_follow.types import MVConfig


def _http_req(url: str, method: str = "GET", payload: Optional[Dict[str, Any]] = None) -> Tuple[int, Dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=3.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


class TestHostServiceAndRuntime(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.lease_path = str(pathlib.Path(self._tmp.name) / "lease.json")
        self.arbiter = MotionLeaseArbiter(self.lease_path, default_ttl_s=10.0)
        self.mv_cfg = MVConfig(
            max_vx=0.50,
            max_vy=0.25,
            max_vyaw=0.80,
            uwb_angle_weight=0.20,
            uwb_corr_weight=0.65,
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _sample_packet(self, t: float, mode: int = 3, buttons: int = 0) -> Dict[str, Any]:
        # Static obstacle box cell ahead-right around (+2.5, -1.5) -> local grid index
        ix = int(math.floor((2.5 - (-6.0)) / 0.10))
        iy = int(math.floor((-1.5 - (-6.0)) / 0.10))
        return {
            "t_lidar": t,
            "seq": int(round(t * 10)) + 1,
            "robot": {"mode": mode, "gait": 1, "x": 0.0, "y": 0.0, "yaw": 0.0, "vx": 0.0, "vy": 0.0, "wz": 0.0},
            "uwb": {
                "valid": True,
                "joy_mode": 2,
                "dist": 1.60,
                "raw_yaw": 0.5 * math.pi,  # front (0 rad in robot frame after -pi/2 offset)
                "is_new": True,
                "buttons": buttons,
            },
            "clusters": [{"x": 1.60, "y": 0.0, "w": 0.45, "h": 1.65, "n": 45}],
            "grid": {"min": -6.0, "res": 0.10, "n": 120, "occ_idx": [iy * 120 + ix]},
        }

    def test_motion_lease_mutual_exclusion(self) -> None:
        ok_nav, holder = self.arbiter.acquire("NAV", now=100.0)
        self.assertTrue(ok_nav)
        self.assertEqual(holder, "NAV")

        ok_fol, holder2 = self.arbiter.acquire("FOLLOW", now=101.0)
        self.assertFalse(ok_fol)
        self.assertEqual(holder2, "NAV")

        self.assertTrue(self.arbiter.release("NAV"))
        ok_fol2, holder3 = self.arbiter.acquire("FOLLOW", now=102.0)
        self.assertTrue(ok_fol2)
        self.assertEqual(holder3, "FOLLOW")

    def test_runtime_safety_interlocks_dry_run_mode_and_uwb_estop(self) -> None:
        sink = NullVelocitySink()
        rt_cfg = HostRuntimeConfig(lease_file=self.lease_path, dry_run=True, require_stand_mode=True)
        rt = FollowHostRuntime(rt_cfg, self.mv_cfg, sink=sink, lease_arbiter=self.arbiter)

        # 1. Start in dry_run=True: computes non-zero intent when needed, sends strictly 0.0
        ok, _ = rt.start(dry_run=True)
        self.assertTrue(ok)
        for k in range(5):
            st = rt.process_packet(self._sample_packet(0.1 * k, mode=3), wall_now=100.0 + 0.1 * k)
        self.assertEqual(st["sent_vel"], [0.0, 0.0, 0.0])
        self.assertEqual(st["blocked_reason"], "dry_run")
        self.assertTrue(st["owner_locked"])

        # 2. Mode != 3 (damp mode=1) blocks even when dry_run=False
        rt.update_config({"dry_run": False})
        st_damp = rt.process_packet(self._sample_packet(0.6, mode=1), wall_now=100.6)
        self.assertEqual(st_damp["sent_vel"], [0.0, 0.0, 0.0])
        self.assertEqual(st_damp["blocked_reason"], "robot_mode_1_not_stand")

        # 3. UWB L1 hardware button (bit0 == 1) triggers latched estop and releases lease
        st_btn = rt.process_packet(self._sample_packet(0.7, mode=3, buttons=1), wall_now=100.7)
        self.assertTrue(st_btn["estopped"])
        self.assertFalse(st_btn["active"])
        self.assertEqual(st_btn["sent_vel"], [0.0, 0.0, 0.0])
        self.assertIsNone(self.arbiter.current_owner(now=100.8))

        # Cannot restart while estop latched
        ok_restart, msg = rt.start()
        self.assertFalse(ok_restart)
        self.assertEqual(msg, "estop_latched")

    def test_http_skill_api_lifecycle(self) -> None:
        cfg_path = FOLLOW_ANT_ROOT / "as2_follow_host" / "config" / "follow_host.json"
        rt_cfg, mv_cfg = HostRuntimeConfig.from_json(cfg_path)
        rt_cfg.lease_file = self.lease_path
        sink = NullVelocitySink()
        rt = FollowHostRuntime(rt_cfg, mv_cfg, sink=sink, lease_arbiter=self.arbiter)
        server = create_http_server(rt, host="127.0.0.1", port=0)
        port = server.server_address[1]
        th = threading.Thread(target=server.serve_forever, daemon=True)
        th.start()
        try:
            base = f"http://127.0.0.1:{port}"
            code, st = _http_req(f"{base}/follow/status")
            self.assertEqual(code, 200)
            self.assertFalse(st["active"])
            self.assertTrue(st["dry_run"])

            # Lease blocked when NAV holds it
            self.arbiter.acquire("NAV")
            code, res = _http_req(f"{base}/follow/start", "POST", {"dry_run": True})
            self.assertEqual(code, 409)
            self.assertFalse(res["ok"])
            self.arbiter.release("NAV")

            # Acquire cleanly & configure
            code, res = _http_req(f"{base}/follow/start", "POST", {"dry_run": True, "max_vx": 0.65})
            self.assertEqual(code, 200)
            self.assertTrue(res["ok"])
            self.assertAlmostEqual(res["status"]["mv_config"]["max_vx"], 0.65, places=4)

            # Stop & estop endpoints
            code, res = _http_req(f"{base}/follow/estop", "POST", {})
            self.assertEqual(code, 200)
            self.assertTrue(res["status"]["estopped"])

            code, res = _http_req(f"{base}/follow/clear_estop", "POST", {})
            self.assertEqual(code, 200)
            self.assertFalse(res["status"]["estopped"])

            code, res = _http_req(f"{base}/follow/stop", "POST", {})
            self.assertEqual(code, 200)
            self.assertFalse(res["status"]["active"])
        finally:
            server.shutdown()
            server.server_close()
            th.join(timeout=1.0)

    def test_vision_person_geometry_hsv_and_camera_lidar_fusion(self) -> None:
        import numpy as np
        from as2_follow_host.vision_person_node import (
            backproject_person_3d,
            decode_yolov8_persons,
            extract_torso_hsv_hist,
            hsv_appearance_score,
        )

        # 1. Decode synthetic YOLOv8n (1, 84, 8400) output with one person
        raw = np.zeros((1, 84, 8400), dtype=np.float32)
        raw[0, 0, 5] = 320.0  # cx
        raw[0, 1, 5] = 240.0  # cy
        raw[0, 2, 5] = 120.0  # bw
        raw[0, 3, 5] = 280.0  # bh
        raw[0, 4, 5] = 0.88   # class 0 (person)
        persons = decode_yolov8_persons(raw, scale=1.0, pad=(0, 0), img_w=640, img_h=480, conf_thresh=0.4)
        self.assertEqual(len(persons), 1)
        x1, y1, x2, y2, conf = persons[0]
        self.assertGreater(conf, 0.85)

        # 2. Backproject torso-center depth (2.0 m straight ahead) -> base_link x ~= 2.30 m, y ~= 0.0 m
        depth = np.full((480, 640), 2000, dtype=np.uint16)
        p3d = backproject_person_3d((x1, y1, x2, y2), depth, (600.0, 600.0, 320.0, 240.0), depth_scale=0.001, cam_tx=0.30)
        self.assertIsNotNone(p3d)
        bx, by, rng, bearing = p3d
        self.assertAlmostEqual(bx, 2.30, places=2)
        self.assertAlmostEqual(by, 0.0, places=2)

        # 3. HSV appearance distinguishes same vs different shirt color
        img_red = np.zeros((480, 640, 3), dtype=np.uint8)
        img_red[:, :] = (20, 20, 220)   # red in BGR
        img_blue = np.zeros((480, 640, 3), dtype=np.uint8)
        img_blue[:, :] = (220, 30, 20)  # blue in BGR
        h_red = extract_torso_hsv_hist(img_red, (x1, y1, x2, y2))
        h_blue = extract_torso_hsv_hist(img_blue, (x1, y1, x2, y2))
        self.assertIsNotNone(h_red)
        self.assertIsNotNone(h_blue)
        self.assertGreater(hsv_appearance_score(h_red, h_red), 0.95)
        self.assertLess(hsv_appearance_score(h_red, h_blue), 0.30)

        # 4. FollowHostRuntime fuses camera person detection with Hesai cluster & locks owner visually
        rt_cfg = HostRuntimeConfig(dry_run=True, lease_file=self.lease_path, camera_enabled=True)
        rt = FollowHostRuntime(rt_cfg, MVConfig(), sink=NullVelocitySink(), lease_arbiter=self.arbiter)
        rt.start(dry_run=True)
        rt.ingest_camera_packet({"dets": [{"x": 2.1, "y": 0.2, "app": 0.91}]}, wall_now=100.0)
        st = rt.process_packet(
            {
                "t_lidar": 1.0,
                "robot": {"mode": 3, "x": 0.0, "y": 0.0, "yaw": 0.0, "vx": 0.0, "vy": 0.0, "wz": 0.0},
                "uwb": {"valid": False, "joy_mode": 0, "dist": 0.0, "raw_yaw": 0.0, "buttons": 0},
                "clusters": [{"x": 2.0, "y": 0.15}],
                "grid": {"min": -6.0, "res": 0.1, "n": 120, "occ_idx": []},
            },
            wall_now=100.1,
        )
        self.assertTrue(st["camera_active"])
        self.assertTrue(st["owner_locked"])
        self.assertTrue(st["owner_in_camera"])
        self.assertTrue(st["owner_in_lidar"])


if __name__ == "__main__":
    unittest.main()
