"""Concrete Hardware-Parity ECMs for Unitree As2 + PiPER X (Sim & Real Identical!).

Registers:
- Tier 0 Atomics (8): get_rgbd, pixel_to_3d, get_world_snapshot, move_arm_eef,
  move_arm_joints, set_gripper, move_base_relative, sport_action
- Tier 1 Verified Macros: navigate_to (BACKGROUND_ASYNC), stop_navigation, switch_floor,
  save_waypoint, follow_uwb (BACKGROUND_ASYNC), stop_follow, pick_at_3d, press_elevator,
  return_arm_obs, inspect_basket, place_in_basket, retrieve_from_basket
- VENOM Memory Tools: remember_visual_object, record_verbal_claim, query_memory,
  remember_fact, remember_person, record_playbook
"""

from __future__ import annotations

import asyncio
import json
import math
import time
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np
import websockets

from as2_mind.core.blackboard import WorldStateBlackboard
from as2_mind.ecm.base import ECMRegistry, ECMTool
from as2_mind.memory.memory_epm import MemoryEPM
from as2_mind.perception.pixel_to_3d import unproject_pixel
from as2_mind.perception.spatial_prompts import (
    annotate_head_with_reachability,
    annotate_wrist_closeup,
    compose_dual_view,
    load_calibration,
)


class RobotHardwareClient:
    """Async IPC adapter speaking exact real-dog/sim-daemon protocols on 127.0.0.1."""

    def __init__(
        self,
        hmi_ws_url: str = "ws://127.0.0.1:8080/ws",
        follow_base_url: str = "http://127.0.0.1:8090",
        arm_base_url: str = "http://127.0.0.1:8091",
    ) -> None:
        self.hmi_ws_url = hmi_ws_url
        self.follow_base_url = follow_base_url.rstrip("/")
        self.arm_base_url = arm_base_url.rstrip("/")
        self._http = httpx.AsyncClient(trust_env=False, timeout=30.0)

    async def close(self) -> None:
        await self._http.aclose()

    async def hmi_cmd(self, payload: dict[str, Any]) -> dict[str, Any]:
        async with websockets.connect(self.hmi_ws_url, proxy=None, open_timeout=4) as ws:
            await ws.send(json.dumps(payload, ensure_ascii=False))
            for _ in range(15):
                raw = await ws.recv()
                msg = json.loads(raw)
                if msg.get("type") == "cmd_ack":
                    return msg.get("result", {"status": "succeeded"})
        return {"status": "succeeded"}

    async def follow_post(self, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        r = await self._http.post(f"{self.follow_base_url}{path}", json=body or {})
        return r.json()

    async def arm_post(self, path: str, body: dict[str, Any] | None = None, timeout: float = 25.0) -> dict[str, Any]:
        r = await self._http.post(f"{self.arm_base_url}{path}", json=body or {}, timeout=timeout)
        return r.json()

    async def estop_all_hardware(self) -> None:
        # Fire all stop channels simultaneously for <100 ms stop
        async def _arm_estop() -> None:
            await self._http.post(f"{self.arm_base_url}/arm/estop", json={}, timeout=1.0)

        async def _follow_estop() -> None:
            await self._http.post(f"{self.follow_base_url}/follow/estop", json={}, timeout=1.0)

        async def _hmi_estop() -> None:
            await asyncio.wait_for(self.hmi_cmd({"cmd": "estop"}), timeout=1.0)

        await asyncio.gather(
            _arm_estop(),
            _follow_estop(),
            _hmi_estop(),
            return_exceptions=True,
        )

    async def clear_estop_all(self) -> None:
        try:
            await self.hmi_cmd({"cmd": "clear_estop"})
        except Exception:
            pass
        try:
            await self._http.post(f"{self.follow_base_url}/follow/clear_estop", json={}, timeout=2.0)
        except Exception:
            pass


def _invalid_params(detail: str) -> dict[str, Any]:
    return {"status": "failed", "failure_code": "invalid_params", "detail": detail}


def _as_finite_float(val: Any, field: str) -> float:
    if isinstance(val, bool) or val is None:
        raise ValueError(f"{field} must be a finite number")
    try:
        num = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be a finite number") from exc
    if not math.isfinite(num):
        raise ValueError(f"{field} must be finite (got {val!r})")
    return num


def _require_nonempty_str(val: Any, field: str) -> str:
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return val.strip()


def _arm_segment_info(
    arm_base_pose: dict[str, Any] | None,
    arm_tcp_world: list[float] | tuple[float, ...] | np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return (arm_base_xyz, tcp_xyz) when the arm is extended >0.35m horizontally from arm_base."""
    if not isinstance(arm_base_pose, dict) or "pos_world" not in arm_base_pose or arm_tcp_world is None:
        return None
    try:
        a = np.array(arm_base_pose["pos_world"], dtype=np.float64).reshape(3)
        b = np.array(arm_tcp_world, dtype=np.float64).reshape(3)
    except Exception:
        return None
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        return None
    if math.hypot(float(b[0] - a[0]), float(b[1] - a[1])) <= 0.35:
        return None
    return a, b


def _self_arm_mask(
    pts_3xn: np.ndarray,
    arm_base_xyz: np.ndarray,
    tcp_xyz: np.ndarray,
    horiz_thresh: float = 0.13,
    dist3d_thresh: float = 0.16,
) -> np.ndarray:
    """Boolean mask of (3, N) world points likely on the extended robot arm/gripper."""
    ab3 = tcp_xyz - arm_base_xyz
    ab3_len2 = float(np.dot(ab3, ab3))
    if ab3_len2 > 1e-9:
        t3 = np.clip(((pts_3xn - arm_base_xyz[:, None]) * ab3[:, None]).sum(axis=0) / ab3_len2, 0.0, 1.0)
        proj3 = arm_base_xyz[:, None] + ab3[:, None] * t3[None, :]
        d3 = np.linalg.norm(pts_3xn - proj3, axis=0)
    else:
        d3 = np.linalg.norm(pts_3xn - arm_base_xyz[:, None], axis=0)

    ab2 = tcp_xyz[:2] - arm_base_xyz[:2]
    ab2_len2 = float(np.dot(ab2, ab2))
    if ab2_len2 > 1e-9:
        t2 = np.clip(((pts_3xn[:2] - arm_base_xyz[:2, None]) * ab2[:, None]).sum(axis=0) / ab2_len2, 0.0, 1.0)
        proj2 = arm_base_xyz[:2, None] + ab2[:, None] * t2[None, :]
        dh = np.hypot(pts_3xn[0] - proj2[0], pts_3xn[1] - proj2[1])
    else:
        dh = np.hypot(pts_3xn[0] - arm_base_xyz[0], pts_3xn[1] - arm_base_xyz[1])

    d_tcp = np.linalg.norm(pts_3xn - tcp_xyz[:, None], axis=0)
    near_tcp_high = (d_tcp <= dist3d_thresh) & (pts_3xn[2] > 0.57)
    return (dh <= horiz_thresh) | (d3 <= dist3d_thresh) | near_tcp_high


def _find_nearest_elevated_candidate(
    frame: Any,
    u_px: int,
    v_px: int,
    cam_ext: dict[str, Any],
    arm_base_pose: dict[str, Any] | None = None,
    arm_tcp_world: list[float] | tuple[float, ...] | np.ndarray | None = None,
    camera_name: str = "head",
    radius_px: int = 160,
    stride_px: int = 4,
) -> dict[str, Any] | None:
    """Find nearest elevated tabletop object pixel in +/-160px neighborhood when clicking bare wood/floor."""
    if frame.fx <= 0 or frame.fy <= 0:
        return None
    h, w = frame.depth_mm.shape
    y0, y1 = max(0, v_px - radius_px), min(h, v_px + radius_px + 1)
    x0, x1 = max(0, u_px - radius_px), min(w, u_px + radius_px + 1)
    if y1 <= y0 or x1 <= x0:
        return None

    ys = np.arange(y0, y1, stride_px, dtype=np.int32)
    xs = np.arange(x0, x1, stride_px, dtype=np.int32)
    grid_y, grid_x = np.meshgrid(ys, xs, indexing="ij")
    sub_d = frame.depth_mm[grid_y, grid_x]
    valid_mask = (sub_d >= 100) & (sub_d <= 1600)
    if not np.any(valid_mask):
        return None

    vy = grid_y[valid_mask].astype(np.float64)
    vx = grid_x[valid_mask].astype(np.float64)
    vz = sub_d[valid_mask].astype(np.float64) / 1000.0

    px_cam = (vx - float(frame.cx)) * vz / float(frame.fx)
    py_cam = (vy - float(frame.cy)) * vz / float(frame.fy)
    p_cam = np.vstack([px_cam, py_cam, vz])  # (3, N)

    pos_w = np.array(cam_ext["pos_world"], dtype=np.float64).reshape(3, 1)
    rot_w_cv = np.array(cam_ext["rot_world_from_cv"], dtype=np.float64).reshape(3, 3)
    p_world = pos_w + rot_w_cv @ p_cam

    elev_mask = (p_world[2] >= 0.516) & (p_world[2] <= 0.85)
    arm_seg = _arm_segment_info(arm_base_pose, arm_tcp_world)
    if arm_seg is not None and np.any(elev_mask):
        if camera_name == "head":
            elev_mask = elev_mask & (~_self_arm_mask(p_world, arm_seg[0], arm_seg[1]))
        elif camera_name == "wrist":
            # Exclude upper wrist/gripper housing points well above the tabletop object plane
            tcp_z = float(arm_seg[1][2])
            elev_mask = elev_mask & (p_world[2] <= max(0.65, tcp_z + 0.035))
    if not np.any(elev_mask):
        return None

    ey = vy[elev_mask].astype(np.int32)
    ex = vx[elev_mask].astype(np.int32)
    ew = p_world[:, elev_mask]
    px_dists = np.hypot(ex - u_px, ey - v_px)
    min_px_dist = float(np.min(px_dists))

    arm_pos = None
    if isinstance(arm_base_pose, dict) and "pos_world" in arm_base_pose:
        arm_pos = np.array(arm_base_pose["pos_world"], dtype=np.float64)

    order = np.argsort(px_dists)
    # Collect confirmed candidates near minimum pixel distance (prefer reachable <= 0.78m within +28px)
    confirmed: list[tuple[int, float, float, Any]] = []
    for idx in order[:24]:
        cx_i, cy_i = int(ex[idx]), int(ey[idx])
        p_dist = float(px_dists[idx])
        if confirmed and p_dist > min_px_dist + 28.0:
            break
        pt = unproject_pixel(
            frame=frame,
            u=cx_i,
            v=cy_i,
            cam_extrinsics=cam_ext,
            target_frame="world",
            patch_px=3,
        )
        if pt is None or not (0.516 <= pt.z <= 0.85):
            continue
        arm_dist = float(np.linalg.norm(np.array([pt.x, pt.y, pt.z]) - arm_pos)) if arm_pos is not None else 0.0
        reach_tier = 0 if (arm_pos is None or arm_dist <= 0.78) else 1
        confirmed.append((reach_tier, p_dist, arm_dist, pt))

    if not confirmed:
        return None
    confirmed.sort(key=lambda item: (item[0], item[1], item[2]))
    anchor = confirmed[0][3]

    # Refine from rim/edge pixel toward the local cluster interior (within 24px of anchor)
    # so pick_at_3d/push aims at the object body rather than grazing an outer edge.
    cluster_mask = (np.hypot(ex - anchor.u, ey - anchor.v) <= 24.0)
    if np.sum(cluster_mask) >= 3:
        cx_arr = ex[cluster_mask]
        cy_arr = ey[cluster_mask]
        cw_arr = ew[:, cluster_mask]
        mean_u = float(np.mean(cx_arr))
        mean_v = float(np.mean(cy_arr))
        if arm_pos is not None:
            arm_dists = np.linalg.norm(cw_arr - arm_pos.reshape(3, 1), axis=0)
            reach_c = arm_dists <= 0.78
            if np.any(reach_c):
                cx_arr = cx_arr[reach_c]
                cy_arr = cy_arr[reach_c]
                mean_u = float(np.mean(cx_arr))
                mean_v = float(np.mean(cy_arr))
        c_dists = np.hypot(cx_arr - mean_u, cy_arr - mean_v)
        c_idx = int(np.argmin(c_dists))
        refined = unproject_pixel(
            frame=frame,
            u=int(cx_arr[c_idx]),
            v=int(cy_arr[c_idx]),
            cam_extrinsics=cam_ext,
            target_frame="world",
            patch_px=3,
        )
        if refined is not None and (0.516 <= refined.z <= 0.85):
            r_pt = np.array([[refined.x], [refined.y], [refined.z]], dtype=np.float64)
            is_arm = arm_seg is not None and bool(_self_arm_mask(r_pt, arm_seg[0], arm_seg[1])[0])
            if not is_arm and (arm_pos is None or float(np.linalg.norm(r_pt[:, 0] - arm_pos)) <= 0.78 or confirmed[0][0] == 1):
                anchor = refined

    best_pt = anchor
    return {
        "u_norm": int(round(best_pt.u * 1000.0 / max(1, w - 1))),
        "v_norm": int(round(best_pt.v * 1000.0 / max(1, h - 1))),
        "x": round(best_pt.x, 4),
        "y": round(best_pt.y, 4),
        "z": round(best_pt.z, 4),
    }


def register_all_ecms(
    registry: ECMRegistry,
    bb: WorldStateBlackboard,
    hw: RobotHardwareClient,
    mem: MemoryEPM,
    capture_dir: Path,
    calibration: dict[str, Any] | None = None,
) -> None:
    """Register all Tier 0, Tier 1, and VENOM Memory tools onto registry."""
    capture_dir.mkdir(parents=True, exist_ok=True)
    cal = calibration if calibration is not None else load_calibration()
    rmask = (cal.get("arm") or {}).get("reachability_mask") or {}
    reach_plane_z = float(rmask.get("default_plane_z_world", 0.52))
    reach_r_min = float(rmask.get("r_min_m", 0.24))
    reach_r_max = float(rmask.get("r_max_m", 0.68))

    async def stop_base() -> None:
        try:
            await hw.hmi_cmd({"cmd": "stop"})
        except Exception:
            pass
        try:
            await hw.follow_post("/follow/stop")
        except Exception:
            pass

    # ==================== TIER 0 · PHYSICAL ATOMICS ====================

    async def handle_get_rgbd(args: dict[str, Any], _ep: int) -> dict[str, Any]:
        cam_raw = args.get("camera", "both")
        if not isinstance(cam_raw, str):
            return _invalid_params("camera must be 'head', 'wrist', or 'both'")
        cam = cam_raw.strip().lower()
        if cam not in ("head", "wrist", "both"):
            return _invalid_params(f"invalid camera: {cam_raw!r}")
        overlay = bool(args.get("overlay_reach_mask", True))
        ts_tag = int(time.time() * 1000)
        out: dict[str, Any] = {"status": "succeeded", "cycle_id": bb.cycle_id, "camera": cam}
        arm_st = bb.arm_state or {}
        cams_ext = arm_st.get("cameras") or {}

        head_bgr = None
        wrist_bgr = None
        if cam in ("head", "both"):
            hf = bb.read_camera("head")
            if hf is None:
                return {"status": "failed", "failure_code": "sensor_stale", "detail": "head SHM unavailable"}
            head_bgr = (
                annotate_head_with_reachability(
                    hf.rgb,
                    cams_ext.get("head"),
                    arm_st.get("arm_base_pose"),
                    plane_z_world=reach_plane_z,
                    r_min_m=reach_r_min,
                    r_max_m=reach_r_max,
                )
                if overlay
                else cv2.cvtColor(hf.rgb, cv2.COLOR_RGB2BGR)
            )
            hp = capture_dir / f"head_{ts_tag}.jpg"
            cv2.imwrite(str(hp), head_bgr)
            out["head_image_path"] = str(hp)
            out["head_seq"] = hf.seq
            cy_h, cx_h = hf.depth_mm.shape[0] // 2, hf.depth_mm.shape[1] // 2
            out["head_center_depth_m"] = round(float(hf.depth_mm[cy_h, cx_h]) / 1000.0, 3)

        if cam in ("wrist", "both"):
            wf = bb.read_camera("wrist")
            if wf is None:
                return {"status": "failed", "failure_code": "sensor_stale", "detail": "wrist SHM unavailable"}
            wrist_bgr = annotate_wrist_closeup(wf.rgb) if overlay else cv2.cvtColor(wf.rgb, cv2.COLOR_RGB2BGR)
            wp = capture_dir / f"wrist_{ts_tag}.jpg"
            cv2.imwrite(str(wp), wrist_bgr)
            out["wrist_image_path"] = str(wp)
            out["wrist_seq"] = wf.seq
            cy_w, cx_w = wf.depth_mm.shape[0] // 2, wf.depth_mm.shape[1] // 2
            out["wrist_center_depth_m"] = round(float(wf.depth_mm[cy_w, cx_w]) / 1000.0, 3)

        if cam == "both" and head_bgr is not None and wrist_bgr is not None:
            dp = capture_dir / f"dual_{ts_tag}.jpg"
            cv2.imwrite(str(dp), compose_dual_view(head_bgr, wrist_bgr))
            out["image_path"] = str(dp)
        else:
            out["image_path"] = out.get("head_image_path") or out.get("wrist_image_path") or ""
        return out

    registry.register(ECMTool(
        name="get_rgbd",
        description="只读零延迟获取头部D455/腕部D435i实时图像与深度，头部默认叠画PiPER X绿圈可达区和0..1000坐标网格。",
        parameters={
            "type": "object",
            "properties": {
                "camera": {"type": "string", "enum": ["head", "wrist", "both"], "default": "both"},
                "overlay_reach_mask": {"type": "boolean", "default": True},
            },
        },
        tier="T0", access_mode="READ_ONLY", channels_required=[], blocking_mode="INSTANT",
        handler=handle_get_rgbd,
    ))

    async def handle_pixel_to_3d(args: dict[str, Any], _ep: int) -> dict[str, Any]:
        try:
            cam_raw = args.get("camera", "head")
            if not isinstance(cam_raw, str):
                raise ValueError("camera must be 'head' or 'wrist'")
            cam = cam_raw.strip().lower()
            if cam not in ("head", "wrist"):
                raise ValueError(f"camera must be 'head' or 'wrist', got {cam_raw!r}")
            if "u" not in args or "v" not in args:
                raise ValueError("u and v are required")
            u_in = _as_finite_float(args["u"], "u")
            v_in = _as_finite_float(args["v"], "v")
            target_frame = str(args.get("frame", "world"))
            if target_frame not in ("camera", "world", "map", "arm_base", "base_link"):
                raise ValueError(f"unsupported frame: {target_frame!r}")
            patch_raw = args.get("patch_px", 5)
            if isinstance(patch_raw, bool) or not isinstance(patch_raw, (int, float)) or not math.isfinite(float(patch_raw)):
                raise ValueError("patch_px must be a positive integer")
            patch_px = int(patch_raw)
            if patch_px < 1 or patch_px > 51:
                raise ValueError("patch_px must be between 1 and 51")
        except ValueError as exc:
            return _invalid_params(str(exc))

        frame = bb.read_camera(cam)  # type: ignore[arg-type]
        if frame is None:
            return {"status": "failed", "failure_code": "sensor_stale", "detail": f"{cam} SHM unavailable"}
        # Support normalized 0..1000 coordinates (default) OR raw pixel coords
        norm = bool(args.get("normalized", True))
        u_px = int(round((u_in / 1000.0) * (frame.width - 1))) if norm else int(round(u_in))
        v_px = int(round((v_in / 1000.0) * (frame.height - 1))) if norm else int(round(v_in))
        arm_st = bb.arm_state or {}
        cam_ext = (arm_st.get("cameras") or {}).get(cam)
        if not cam_ext:
            await bb.refresh_once()
            arm_st = bb.arm_state or {}
            cam_ext = (arm_st.get("cameras") or {}).get(cam)
        if not cam_ext:
            return {"status": "failed", "failure_code": "sensor_stale", "detail": "camera extrinsics unavailable"}
        try:
            res = unproject_pixel(
                frame=frame, u=u_px, v=v_px, cam_extrinsics=cam_ext,
                target_frame=target_frame,
                arm_base_pose=arm_st.get("arm_base_pose"),
                robot_base_pose=arm_st.get("robot_base_pose"),
                patch_px=patch_px,
            )
        except ValueError as exc:
            return _invalid_params(str(exc))
        if res is None:
            return {"status": "failed", "failure_code": "sensor_stale", "detail": "no valid depth at pixel"}
        d = res.to_dict()
        d["status"] = "succeeded"
        arm_seg = _arm_segment_info(arm_st.get("arm_base_pose"), arm_st.get("tcp_world")) if cam == "head" else None
        if target_frame == "world" and arm_seg is not None and res.z > 0.53:
            res_pt = np.array([[res.x], [res.y], [res.z]], dtype=np.float64)
            if bool(_self_arm_mask(res_pt, arm_seg[0], arm_seg[1], horiz_thresh=0.12, dist3d_thresh=0.12)[0]):
                d["hint"] = "命中机械臂自身！请先调用 return_arm_obs 收回机械臂到观察位后再定位桌面物体"
                return d
        if target_frame == "world" and res.z < 0.25 and res.depth_m > 1.8:
            d["hint"] = "命中地面而非桌面物体，请调整像素坐标瞄准桌面物体本体中心"
            cand = _find_nearest_elevated_candidate(
                frame=frame,
                u_px=res.u,
                v_px=res.v,
                cam_ext=cam_ext,
                arm_base_pose=arm_st.get("arm_base_pose"),
                arm_tcp_world=arm_st.get("tcp_world"),
                camera_name=cam,
            )
            if cand is not None:
                d["nearest_object_candidate"] = cand
                d["hint"] = (
                    f"命中地面！附近桌面凸起物体像素(u={cand['u_norm']}, v={cand['v_norm']})实测坐标为"
                    f"({cand['x']}, {cand['y']}, {cand['z']})，请直接用该物体坐标操作或对该像素重测！"
                )
        elif target_frame == "world" and 0.490 <= res.z <= 0.510 and res.depth_m < 1.6:
            d["hint"] = "命中空桌面平面(z≈0.50m)而非瓶子/杯子本体！若要定位桌面物体，请调整像素(u,v)瞄准物体彩色立面中上部(使z≥0.54m)"
            cand = _find_nearest_elevated_candidate(
                frame=frame,
                u_px=res.u,
                v_px=res.v,
                cam_ext=cam_ext,
                arm_base_pose=arm_st.get("arm_base_pose"),
                arm_tcp_world=arm_st.get("tcp_world"),
                camera_name=cam,
            )
            if cand is not None:
                d["nearest_object_candidate"] = cand
                d["hint"] = (
                    f"命中空桌面(z≈0.50m)！附近凸起物体像素(u={cand['u_norm']}, v={cand['v_norm']})实测坐标为"
                    f"({cand['x']}, {cand['y']}, {cand['z']})，请直接用该物体坐标操作或对该像素重测！"
                )
        return d

    registry.register(ECMTool(
        name="pixel_to_3d",
        description="只读将图像坐标(u,v)反投影为精确3D坐标。默认normalized=true采用图上0..1000网格坐标，支持输出world/arm_base/base_link坐标系。",
        parameters={
            "type": "object",
            "properties": {
                "camera": {"type": "string", "enum": ["head", "wrist"], "default": "head"},
                "u": {"type": "number", "description": "水平坐标 (normalized=true时为0..1000)"},
                "v": {"type": "number", "description": "垂直坐标 (normalized=true时为0..1000)"},
                "normalized": {"type": "boolean", "default": True},
                "frame": {"type": "string", "enum": ["world", "arm_base", "base_link"], "default": "world"},
            },
            "required": ["u", "v"],
        },
        tier="T0", access_mode="READ_ONLY", channels_required=[], blocking_mode="INSTANT",
        handler=handle_pixel_to_3d,
    ))

    async def handle_world_snapshot(_args: dict[str, Any], _ep: int) -> dict[str, Any]:
        snap = bb.snapshot()
        snap["basket"] = mem.get_basket()
        snap["status"] = "succeeded"
        return snap

    registry.register(ECMTool(
        name="get_world_snapshot",
        description="只读获取机器狗当前楼层、位姿、导航/伴随状态、机械臂TCP、夹爪开度及背篮账本快照。",
        parameters={"type": "object", "properties": {}},
        tier="T0", access_mode="READ_ONLY", channels_required=[], blocking_mode="INSTANT",
        handler=handle_world_snapshot,
    ))

    async def handle_move_arm_eef(args: dict[str, Any], _ep: int) -> dict[str, Any]:
        try:
            if "x" not in args or "y" not in args or "z" not in args:
                raise ValueError("x, y, and z are required")
            x = _as_finite_float(args["x"], "x")
            y = _as_finite_float(args["y"], "y")
            z = _as_finite_float(args["z"], "z")
            frame = str(args.get("frame", "world"))
            if frame not in ("world", "map", "arm_base", "base_link"):
                raise ValueError(f"unsupported frame: {frame!r}")
            speed_scale = _as_finite_float(args.get("speed_scale", 0.30), "speed_scale")
            if speed_scale <= 0.0:
                raise ValueError("speed_scale must be > 0")
            relative = bool(args.get("relative", False))
        except ValueError as exc:
            return _invalid_params(str(exc))
        bb.mark_new_step()
        return await hw.arm_post(
            "/arm/move_eef",
            {"x": x, "y": y, "z": z, "frame": frame, "relative": relative, "speed_scale": speed_scale},
        )

    registry.register(ECMTool(
        name="move_arm_eef",
        description="移动PiPER X机械臂末端TCP到目标3D坐标(x,y,z)，支持frame='world'|'arm_base'|'base_link'与relative相对微调，可用于推、拨、放置、接近抓取等通用操作。",
        parameters={
            "type": "object",
            "properties": {
                "x": {"type": "number"},
                "y": {"type": "number"},
                "z": {"type": "number"},
                "frame": {"type": "string", "enum": ["world", "arm_base", "base_link"], "default": "world"},
                "relative": {"type": "boolean", "default": False},
                "speed_scale": {"type": "number", "default": 0.30},
            },
            "required": ["x", "y", "z"],
        },
        tier="T0", access_mode="WRITE", channels_required=["arm_can0"], blocking_mode="BOUNDED_SYNC",
        handler=handle_move_arm_eef,
    ))

    async def handle_move_arm_joints(args: dict[str, Any], _ep: int) -> dict[str, Any]:
        try:
            key = "joints_rad" if "joints_rad" in args else "joints_deg"
            raw_j = args.get(key)
            if not isinstance(raw_j, (list, tuple)) or len(raw_j) != 6:
                raise ValueError(f"{key} must be a 6-element list of finite numbers")
            joints = [_as_finite_float(v, f"{key}[{i}]") for i, v in enumerate(raw_j)]
            speed_scale = _as_finite_float(args.get("speed_scale", 0.35), "speed_scale")
            if speed_scale <= 0.0:
                raise ValueError("speed_scale must be > 0")
        except ValueError as exc:
            return _invalid_params(str(exc))
        bb.mark_new_step()
        return await hw.arm_post("/arm/move_joints", {key: joints, "speed_scale": speed_scale})

    registry.register(ECMTool(
        name="move_arm_joints",
        description="按6轴关节角度(度)直接驱动PiPER X机械臂，可用于探头观察死角或复位。",
        parameters={
            "type": "object",
            "properties": {
                "joints_deg": {"type": "array", "items": {"type": "number"}, "minItems": 6, "maxItems": 6},
                "speed_scale": {"type": "number", "default": 0.35},
            },
            "required": ["joints_deg"],
        },
        tier="T0", access_mode="WRITE", channels_required=["arm_can0"], blocking_mode="BOUNDED_SYNC",
        handler=handle_move_arm_joints,
    ))

    async def handle_set_gripper(args: dict[str, Any], _ep: int) -> dict[str, Any]:
        try:
            if "width_mm" not in args:
                raise ValueError("width_mm is required")
            width_mm = _as_finite_float(args["width_mm"], "width_mm")
            if width_mm < 0.0 or width_mm > 100.0:
                raise ValueError("width_mm must be between 0 and 100")
        except ValueError as exc:
            return _invalid_params(str(exc))
        return await hw.arm_post("/arm/set_gripper", {"width_mm": width_mm})

    registry.register(ECMTool(
        name="set_gripper",
        description="控制平行夹爪开合宽度(0=完全闭合夹紧, 85=大张开)，返回实测开度mm及object_detected判断是否夹住物体。",
        parameters={
            "type": "object",
            "properties": {
                "width_mm": {"type": "number", "minimum": 0, "maximum": 100},
            },
            "required": ["width_mm"],
        },
        tier="T0", access_mode="WRITE", channels_required=["arm_can0"], blocking_mode="BOUNDED_SYNC",
        handler=handle_set_gripper,
    ))

    async def handle_move_base_relative(args: dict[str, Any], _ep: int) -> dict[str, Any]:
        # Enforce minimum displacement guard (改进对照.md anti-degenerate docking!)
        try:
            dx = _as_finite_float(args.get("dx_m", 0.0), "dx_m")
            dy = _as_finite_float(args.get("dy_m", 0.0), "dy_m")
            dyaw = _as_finite_float(args.get("dyaw_deg", 0.0), "dyaw_deg")
            clean: dict[str, Any] = {"dx_m": dx, "dy_m": dy, "dyaw_deg": dyaw}
            if "timeout_s" in args and args["timeout_s"] is not None:
                ts = _as_finite_float(args["timeout_s"], "timeout_s")
                if ts <= 0.0:
                    raise ValueError("timeout_s must be > 0")
                clean["timeout_s"] = ts
        except ValueError as exc:
            return _invalid_params(str(exc))
        if abs(dx) < 0.05 and abs(dy) < 0.05 and abs(dyaw) < 4.0:
            return {"status": "failed", "failure_code": "invalid_params", "detail": "relative move too tiny (<5cm and <4deg); propose meaningful docking >=0.12m or >=10deg"}
        bb.mark_new_step()
        return await hw.arm_post("/arm/move_base_relative", clean)

    registry.register(ECMTool(
        name="move_base_relative",
        description="底盘相对当前朝向做精细贴靠微调(dx_m前正后负, dy_m左正右负, dyaw_deg左转正右转负)，用于把桌物挪入头部绿圈可达区或转向扫视。",
        parameters={
            "type": "object",
            "properties": {
                "dx_m": {"type": "number", "default": 0.0},
                "dy_m": {"type": "number", "default": 0.0, "description": "左(+)/右(-)平移米数（机器人自身坐标系：dy_m > 0 永远向机器人左侧/画面左侧平移，dy_m < 0 向右侧平移）"},
                "dyaw_deg": {"type": "number", "default": 0.0},
            },
        },
        tier="T0", access_mode="WRITE", channels_required=["base"], blocking_mode="BOUNDED_SYNC",
        handler=handle_move_base_relative, stop_handler=stop_base,
    ))

    async def handle_sport_action(args: dict[str, Any], _ep: int) -> dict[str, Any]:
        try:
            act = _require_nonempty_str(args.get("action"), "action")
        except ValueError as exc:
            return _invalid_params(str(exc))
        if act not in ("stand_up", "stand_down", "balance_stand", "stop"):
            return _invalid_params(f"unsupported sport_action: {act!r}")
        return await hw.arm_post("/arm/sport_action", {"action": act})

    registry.register(ECMTool(
        name="sport_action",
        description="本体基础姿态/急停动作: stand_up / stand_down / balance_stand / stop。",
        parameters={
            "type": "object",
            "properties": {"action": {"type": "string", "enum": ["stand_up", "stand_down", "balance_stand", "stop"]}},
            "required": ["action"],
        },
        tier="T0", access_mode="WRITE", channels_required=["base"], blocking_mode="INSTANT",
        handler=handle_sport_action, stop_handler=stop_base,
    ))

    # ==================== TIER 1 · HARDWARE MACROS ====================

    async def handle_navigate_to(args: dict[str, Any], _ep: int) -> dict[str, Any]:
        payload: dict[str, Any] = {"cmd": "goal"}
        try:
            has_wp = isinstance(args.get("waypoint"), str) and args["waypoint"].strip() != ""
            has_xy = "x" in args and "y" in args and args["x"] is not None and args["y"] is not None
            if not has_wp and not has_xy:
                raise ValueError("navigate_to requires either non-empty waypoint or finite (x, y)")
            if has_wp:
                payload["name"] = args["waypoint"].strip()
            if has_xy:
                payload["x"] = _as_finite_float(args["x"], "x")
                payload["y"] = _as_finite_float(args["y"], "y")
                payload["yaw"] = _as_finite_float(args.get("yaw_deg", 0.0), "yaw_deg")
            payload["precision_mode"] = bool(args.get("precision_mode", False))
        except ValueError as exc:
            return _invalid_params(str(exc))
        bb.mark_new_step()
        res = await hw.hmi_cmd(payload)
        res.setdefault("background", True)
        return res

    registry.register(ECMTool(
        name="navigate_to",
        description="后台非阻塞自主避障导航至指定语义航点名(waypoint)或坐标(x,y,yaw_deg)。立即返回，到达时通过BodyEvent唤醒大脑，期间可随时对话或打断！",
        parameters={
            "type": "object",
            "properties": {
                "waypoint": {"type": "string", "description": "当前楼层语义航点名，如'客厅茶几'、'一楼电梯口'、'南厅边桌'"},
                "x": {"type": "number"},
                "y": {"type": "number"},
                "yaw_deg": {"type": "number", "default": 0.0},
                "precision_mode": {"type": "boolean", "default": False},
            },
        },
        tier="T1", access_mode="WRITE", channels_required=["base"], blocking_mode="BACKGROUND_ASYNC",
        handler=handle_navigate_to, stop_handler=stop_base,
    ))

    async def handle_stop_nav(_args: dict[str, Any], _ep: int) -> dict[str, Any]:
        await stop_base()
        return {"status": "succeeded", "stopped": True}

    registry.register(ECMTool(
        name="stop_navigation",
        description="立即停止当前底盘导航或跟随移动。",
        parameters={"type": "object", "properties": {}},
        tier="T1", access_mode="WRITE", channels_required=["base"], blocking_mode="INSTANT",
        handler=handle_stop_nav,
    ))

    async def handle_switch_floor(args: dict[str, Any], _ep: int) -> dict[str, Any]:
        try:
            fid = _require_nonempty_str(args.get("floor_id"), "floor_id")
            if fid not in ("floor1", "floor5"):
                raise ValueError(f"unsupported floor_id: {fid!r}")
        except ValueError as exc:
            return _invalid_params(str(exc))
        bb.mark_new_step()
        res = await hw.hmi_cmd({"cmd": "set_floor", "floor": fid})
        await bb.refresh_once()
        return res

    registry.register(ECMTool(
        name="switch_floor",
        description="手动切换楼层地图与电梯楼层(floor1 / floor5)。",
        parameters={
            "type": "object",
            "properties": {"floor_id": {"type": "string", "enum": ["floor1", "floor5"]}},
            "required": ["floor_id"],
        },
        tier="T1", access_mode="WRITE", channels_required=["base"], blocking_mode="BOUNDED_SYNC",
        handler=handle_switch_floor, stop_handler=stop_base,
    ))

    async def handle_save_waypoint(args: dict[str, Any], _ep: int) -> dict[str, Any]:
        try:
            name = _require_nonempty_str(args.get("name"), "name")
        except ValueError as exc:
            return _invalid_params(str(exc))
        res = await hw.hmi_cmd({"cmd": "save_point", "name": name})
        await bb.refresh_once()
        return res

    registry.register(ECMTool(
        name="save_waypoint",
        description="将机器狗当前实时位姿保存为本楼层语义航点标记。",
        parameters={
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
        },
        tier="T1", access_mode="READ_ONLY", channels_required=[], blocking_mode="INSTANT",
        handler=handle_save_waypoint,
    ))

    async def handle_follow_uwb(args: dict[str, Any], _ep: int) -> dict[str, Any]:
        try:
            clean: dict[str, Any] = {}
            if "desired_dist_m" in args and args["desired_dist_m"] is not None:
                d = _as_finite_float(args["desired_dist_m"], "desired_dist_m")
                if d <= 0.0:
                    raise ValueError("desired_dist_m must be > 0")
                clean["desired_dist_m"] = d
            if "preferred_side" in args and args["preferred_side"] is not None:
                side = _require_nonempty_str(args["preferred_side"], "preferred_side")
                if side not in ("left", "right"):
                    raise ValueError("preferred_side must be 'left' or 'right'")
                clean["preferred_side"] = side
        except ValueError as exc:
            return _invalid_params(str(exc))
        bb.mark_new_step()
        return await hw.follow_post("/follow/start", clean)

    registry.register(ECMTool(
        name="follow_uwb",
        description="后台非阻塞启动UWB+视觉主动避障陪伴跟随主人，期间可随时对话或喊停。",
        parameters={
            "type": "object",
            "properties": {
                "desired_dist_m": {"type": "number", "default": 1.35},
                "preferred_side": {"type": "string", "enum": ["left", "right"], "default": "right"},
            },
        },
        tier="T1", access_mode="WRITE", channels_required=["base"], blocking_mode="BACKGROUND_ASYNC",
        handler=handle_follow_uwb, stop_handler=stop_base,
    ))

    async def handle_stop_follow(_args: dict[str, Any], _ep: int) -> dict[str, Any]:
        return await hw.follow_post("/follow/stop")

    registry.register(ECMTool(
        name="stop_follow",
        description="停止陪伴跟随。",
        parameters={"type": "object", "properties": {}},
        tier="T1", access_mode="WRITE", channels_required=["base"], blocking_mode="INSTANT",
        handler=handle_stop_follow,
    ))

    async def handle_pick_at_3d(args: dict[str, Any], _ep: int) -> dict[str, Any]:
        try:
            if "x" not in args or "y" not in args or "z" not in args:
                raise ValueError("x, y, and z are required")
            x = _as_finite_float(args["x"], "x")
            y = _as_finite_float(args["y"], "y")
            z = _as_finite_float(args["z"], "z")
            frame = str(args.get("frame", "world"))
            if frame not in ("world", "map", "arm_base", "base_link"):
                raise ValueError(f"unsupported frame: {frame!r}")
            close_w = _as_finite_float(args.get("close_width_mm", 4.0), "close_width_mm")
            if close_w < 0.0 or close_w > 100.0:
                raise ValueError("close_width_mm must be between 0 and 100")
        except ValueError as exc:
            return _invalid_params(str(exc))
        bb.mark_new_step()
        res = await hw.arm_post(
            "/arm/pick_at_3d",
            {"x": x, "y": y, "z": z, "frame": frame, "close_width_mm": close_w},
            timeout=30.0,
        )
        # If the picked object was in the rear cargo basket, keep the basket ledger consistent
        # (e.g. the agent retrieves a stuck item with vision-guided pick_at_3d instead of the
        # basket retrieve macro).
        if res.get("status") == "succeeded" and res.get("grasped_body"):
            grabbed = str(res.get("grasped_body", "")).strip().lower()
            basket = mem.get_basket()
            matched = next(
                (b for b in basket if str(b["item_name"]).strip().lower() == grabbed),
                None,
            )
            if matched is not None:
                new_qty = max(0, int(matched["quantity"]) - 1)
                mem.set_basket_item(str(matched["item_name"]), new_qty, note="picked_by_executor")
                res["basket_ledger_updated"] = {"item_name": str(matched["item_name"]), "quantity": new_qty}
        return res

    registry.register(ECMTool(
        name="pick_at_3d",
        description="高可靠宏观抓取技能：给定目标物体3D坐标(x,y,z)，自动执行上方预备->下降->夹紧->抬起并返回实测夹持状态。",
        parameters={
            "type": "object",
            "properties": {
                "x": {"type": "number"},
                "y": {"type": "number"},
                "z": {"type": "number"},
                "frame": {"type": "string", "enum": ["world", "arm_base", "base_link"], "default": "world"},
                "close_width_mm": {"type": "number", "default": 4.0, "description": "目标闭合宽度(mm)，默认4.0以确保夹紧细薄物体"},
            },
            "required": ["x", "y", "z"],
        },
        tier="T1", access_mode="WRITE", channels_required=["arm_can0"], blocking_mode="BOUNDED_SYNC",
        handler=handle_pick_at_3d,
    ))

    async def handle_press_elevator(args: dict[str, Any], _ep: int) -> dict[str, Any]:
        target_raw = args.get("target", "up")
        if not isinstance(target_raw, str):
            return _invalid_params("target must be 'up' or 'down'")
        t_clean = target_raw.strip().lower()
        if t_clean not in ("up", "down", "上", "下"):
            return _invalid_params(f"invalid elevator target: {target_raw!r}")
        bb.mark_new_step()
        return await hw.arm_post("/arm/press_elevator", {"target": t_clean}, timeout=25.0)

    registry.register(ECMTool(
        name="press_elevator",
        description="按压当前楼层电梯外呼按钮(up/down)。若距离超臂展会自动返回unreachable提示靠拢。",
        parameters={
            "type": "object",
            "properties": {"target": {"type": "string", "enum": ["up", "down"], "default": "up"}},
        },
        tier="T1", access_mode="WRITE", channels_required=["arm_can0"], blocking_mode="BOUNDED_SYNC",
        handler=handle_press_elevator,
    ))

    async def handle_return_arm_obs(_args: dict[str, Any], _ep: int) -> dict[str, Any]:
        return await hw.arm_post("/arm/return_obs")

    registry.register(ECMTool(
        name="return_arm_obs",
        description="将机械臂收回安全观察位。",
        parameters={"type": "object", "properties": {}},
        tier="T1", access_mode="WRITE", channels_required=["arm_can0"], blocking_mode="BOUNDED_SYNC",
        handler=handle_return_arm_obs,
    ))

    async def handle_inspect_basket(_args: dict[str, Any], _ep: int) -> dict[str, Any]:
        res = await hw.arm_post("/arm/inspect_basket")
        if res.get("status") == "succeeded":
            await asyncio.sleep(0.12)
            img_res = await handle_get_rgbd({"camera": "wrist", "overlay_reach_mask": True}, _ep)
            res["wrist_image_path"] = img_res.get("wrist_image_path", "")
            res["basket_ledger"] = mem.get_basket()
        return res

    registry.register(ECMTool(
        name="inspect_basket",
        description="主动转动机械臂用腕部D435i俯拍机背绿色载物篮内部，并返回实拍图与当前背篮账本。",
        parameters={"type": "object", "properties": {}},
        tier="T1", access_mode="WRITE", channels_required=["arm_can0"], blocking_mode="BOUNDED_SYNC",
        handler=handle_inspect_basket,
    ))

    async def handle_place_in_basket(args: dict[str, Any], _ep: int) -> dict[str, Any]:
        try:
            item_name = _require_nonempty_str(args.get("item_name"), "item_name")
        except ValueError as exc:
            return _invalid_params(str(exc))
        res = await hw.arm_post("/arm/place_in_basket")
        placed_ok = (
            res.get("status") == "succeeded"
            and bool(res.get("placed", True))
            and bool(res.get("released", True))
            and not bool(res.get("object_detected", False))
        )
        if placed_ok:
            cur_qty = next(
                (int(b["quantity"]) for b in mem.get_basket() if str(b["item_name"]).strip().lower() == item_name.lower()),
                0,
            )
            mem.set_basket_item(item_name, cur_qty + 1, note="placed_by_executor", wrist_verified=False)
        return res

    registry.register(ECMTool(
        name="place_in_basket",
        description="将夹爪中夹持的物品稳妥放入机背绿色载物篮，并由执行器单写者更新背篮账本。",
        parameters={
            "type": "object",
            "properties": {"item_name": {"type": "string", "description": "放入背篮的物品名"}},
            "required": ["item_name"],
        },
        tier="T1", access_mode="WRITE", channels_required=["arm_can0"], blocking_mode="BOUNDED_SYNC",
        handler=handle_place_in_basket,
    ))

    async def handle_retrieve_from_basket(args: dict[str, Any], _ep: int) -> dict[str, Any]:
        try:
            item_name = _require_nonempty_str(args.get("item_name"), "item_name")
        except ValueError as exc:
            return _invalid_params(str(exc))
        res = await hw.arm_post("/arm/retrieve_from_basket")
        retrieved_ok = (
            res.get("status") == "succeeded"
            and bool(res.get("retrieved", True))
            and bool(res.get("object_detected", True))
        )
        if retrieved_ok:
            basket = mem.get_basket()
            matched = next(
                (b for b in basket if str(b["item_name"]).strip().lower() == item_name.lower()),
                None,
            )
            if matched is None and len(basket) == 1:
                matched = basket[0]
            if matched is not None:
                new_qty = max(0, int(matched["quantity"]) - 1)
                mem.set_basket_item(str(matched["item_name"]), new_qty)
            else:
                mem.set_basket_item(item_name, 0)
        return res

    registry.register(ECMTool(
        name="retrieve_from_basket",
        description="从机背载物篮取出物品并更新背篮账本。",
        parameters={
            "type": "object",
            "properties": {"item_name": {"type": "string"}},
            "required": ["item_name"],
        },
        tier="T1", access_mode="WRITE", channels_required=["arm_can0"], blocking_mode="BOUNDED_SYNC",
        handler=handle_retrieve_from_basket,
    ))

    # ==================== VENOM MEMORY TOOLS ====================

    async def handle_remember_visual_object(args: dict[str, Any], _ep: int) -> dict[str, Any]:
        try:
            name = _require_nonempty_str(args.get("name"), "name")
            if "x" not in args or "y" not in args:
                raise ValueError("x and y are required")
            x = _as_finite_float(args["x"], "x")
            y = _as_finite_float(args["y"], "y")
            z = _as_finite_float(args.get("z", 0.52), "z")
            conf = _as_finite_float(args.get("confidence", 0.90), "confidence")
            if conf < 0.0 or conf > 1.0:
                raise ValueError("confidence must be between 0.0 and 1.0")
        except ValueError as exc:
            return _invalid_params(str(exc))

        if conf < 0.45:
            return {"status": "rejected_low_confidence", "name": name, "confidence": conf}

        return mem.record_visual_object(
            name=name,
            floor_id=str(args.get("floor_id") or bb.floor_id),
            x=x,
            y=y,
            z=z,
            room=str(args.get("room", "")),
            confidence=conf,
            image_path=str(args.get("image_path", "")),
            category=str(args.get("category", "")),
            owner_person_id=str(args.get("owner_person_id", "")),
            force=bool(args.get("force", False)),
        )

    registry.register(ECMTool(
        name="remember_visual_object",
        description="仅在相机亲眼看见并定位后调用：向VENOM空间记忆提交物品的视觉真值坐标(visual_*)。",
        parameters={
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "x": {"type": "number"},
                "y": {"type": "number"},
                "z": {"type": "number", "default": 0.52},
                "room": {"type": "string", "default": ""},
                "floor_id": {"type": "string"},
                "confidence": {"type": "number", "default": 0.9},
                "image_path": {"type": "string", "default": ""},
                "owner_person_id": {"type": "string", "default": ""},
            },
            "required": ["name", "x", "y"],
        },
        tier="MEM", access_mode="READ_ONLY", channels_required=[], blocking_mode="INSTANT",
        handler=handle_remember_visual_object,
    ))

    async def handle_record_verbal_claim(args: dict[str, Any], _ep: int) -> dict[str, Any]:
        try:
            name = _require_nonempty_str(args.get("name"), "name")
            note = _require_nonempty_str(args.get("note"), "note")
        except ValueError as exc:
            return _invalid_params(str(exc))
        return mem.record_verbal_object_claim(
            name=name,
            note=note,
            speaker=str(args.get("speaker", "user") or "user"),
            floor_hint=str(args.get("floor_hint", "") or ""),
            room_hint=str(args.get("room_hint", "") or ""),
        )

    registry.register(ECMTool(
        name="record_verbal_claim",
        description="当人口头提及某物品位置时调用：严格写入verbal_*口头断言字段，绝不覆盖历史visual_*亲眼视觉真值！",
        parameters={
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "note": {"type": "string"},
                "speaker": {"type": "string", "default": "user"},
                "floor_hint": {"type": "string", "default": ""},
                "room_hint": {"type": "string", "default": ""},
            },
            "required": ["name", "note"],
        },
        tier="MEM", access_mode="READ_ONLY", channels_required=[], blocking_mode="INSTANT",
        handler=handle_record_verbal_claim,
    ))

    async def handle_query_memory(args: dict[str, Any], _ep: int) -> dict[str, Any]:
        q = str(args.get("query", ""))
        rxy = (float(bb.pose.get("x", 0.0)), float(bb.pose.get("y", 0.0)))
        return {
            "status": "succeeded",
            "objects": mem.query_objects(name_query=q, robot_xy=rxy),
            "persons": mem.query_persons(q),
            "basket": mem.get_basket(),
            "facts": mem.list_facts(limit=10),
            "playbooks": mem.recall_playbooks(limit=5),
        }

    registry.register(ECMTool(
        name="query_memory",
        description="查询VENOM四类保真记忆（物品视觉真值vs口头断言、人物位置、背篮库存、偏好禁忌与避坑Playbook）。",
        parameters={
            "type": "object",
            "properties": {"query": {"type": "string", "default": ""}},
        },
        tier="MEM", access_mode="READ_ONLY", channels_required=[], blocking_mode="INSTANT",
        handler=handle_query_memory,
    ))

    async def handle_remember_fact(args: dict[str, Any], _ep: int) -> dict[str, Any]:
        try:
            scope = _require_nonempty_str(args.get("scope", "user_pref"), "scope")
            if scope not in ("user_pref", "taboo", "room_prior", "safety_rule"):
                raise ValueError(f"unsupported scope: {scope!r}")
            subject = _require_nonempty_str(args.get("subject"), "subject")
            content = _require_nonempty_str(args.get("content"), "content")
        except ValueError as exc:
            return _invalid_params(str(exc))
        fid = mem.upsert_fact(
            scope=scope,
            subject=subject,
            content=content,
            source="user_explicit",
        )
        return {"status": "succeeded", "fact_id": fid}

    registry.register(ECMTool(
        name="remember_fact",
        description="记录长期用户偏好、安全禁忌或房间先验(scope: user_pref|taboo|room_prior|safety_rule)。",
        parameters={
            "type": "object",
            "properties": {
                "scope": {"type": "string", "enum": ["user_pref", "taboo", "room_prior", "safety_rule"]},
                "subject": {"type": "string"},
                "content": {"type": "string"},
            },
            "required": ["scope", "subject", "content"],
        },
        tier="MEM", access_mode="READ_ONLY", channels_required=[], blocking_mode="INSTANT",
        handler=handle_remember_fact,
    ))

    async def handle_remember_person(args: dict[str, Any], _ep: int) -> dict[str, Any]:
        try:
            name = _require_nonempty_str(args.get("name"), "name")
            pid = str(args.get("person_id") or name).strip()
            conf = _as_finite_float(args.get("confidence", 0.6), "confidence")
            if conf < 0.0 or conf > 1.0:
                raise ValueError("confidence must be between 0.0 and 1.0")
            px = _as_finite_float(args["x"], "x") if args.get("x") is not None else None
            py = _as_finite_float(args["y"], "y") if args.get("y") is not None else None
        except ValueError as exc:
            return _invalid_params(str(exc))
        return mem.upsert_person(
            person_id=pid,
            name=name,
            appearance=str(args.get("appearance", "") or ""),
            confidence=conf,
            verified=bool(args.get("verified", False)),
            floor_id=str(args.get("floor_id") or bb.floor_id),
            x=px,
            y=py,
            notes=str(args.get("notes", "") or ""),
        )

    registry.register(ECMTool(
        name="remember_person",
        description="记录或更新人物身份、外貌特征与最后出现位置（遵循置信度优先规则，未验证猜测不覆盖已验证身份）。",
        parameters={
            "type": "object",
            "properties": {
                "person_id": {"type": "string"},
                "name": {"type": "string"},
                "appearance": {"type": "string", "default": ""},
                "confidence": {"type": "number", "default": 0.6},
                "verified": {"type": "boolean", "default": False},
                "floor_id": {"type": "string"},
                "x": {"type": "number"},
                "y": {"type": "number"},
                "notes": {"type": "string", "default": ""},
            },
            "required": ["name"],
        },
        tier="MEM", access_mode="READ_ONLY", channels_required=[], blocking_mode="INSTANT",
        handler=handle_remember_person,
    ))

    async def handle_record_playbook(args: dict[str, Any], _ep: int) -> dict[str, Any]:
        try:
            lesson = _require_nonempty_str(args.get("lesson"), "lesson")
            vp = args.get("verified_params") or {}
            if not isinstance(vp, dict):
                raise ValueError("verified_params must be a dict")
        except ValueError as exc:
            return _invalid_params(str(exc))
        pid = mem.upsert_playbook(
            lesson=lesson,
            scope_room=str(args.get("scope_room", "*") or "*"),
            scope_object=str(args.get("scope_object", "*") or "*"),
            scope_skill=str(args.get("scope_skill", "*") or "*"),
            verified_params=vp,
        )
        return {"status": "succeeded", "playbook_id": pid}

    registry.register(ECMTool(
        name="record_playbook",
        description="沉淀一条实测有效的家庭操作避坑经验或好用的站位/操作参数至Playbook。",
        parameters={
            "type": "object",
            "properties": {
                "lesson": {"type": "string"},
                "scope_room": {"type": "string", "default": "*"},
                "scope_object": {"type": "string", "default": "*"},
                "scope_skill": {"type": "string", "default": "*"},
                "verified_params": {"type": "object", "default": {}},
            },
            "required": ["lesson"],
        },
        tier="MEM", access_mode="READ_ONLY", channels_required=[], blocking_mode="INSTANT",
        handler=handle_record_playbook,
    ))
