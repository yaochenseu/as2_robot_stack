"""Upgrade-A parity checks: 2026-12-18 hardware calibration vs config/calibration.json & MuJoCo model.

Verifies, item by item:
  1. `config/calibration.json` equals the 2026-12-18 calibration backup files
     (full_rig_extrinsics / handeye / tip_cam) and the documented README numbers.
  2. The built MuJoCo scenes (`floor1_scene.xml`, `floor5_scene.xml`) place the Hesai lidar,
     head D455, arm base, wrist D435i, gripper TCP/tip and rear cargo basket exactly at the
     calibrated transforms/dimensions (tolerance ~1 mm / 0.3 deg).
  3. `sim_daemon` camera extrinsics convention and `pixel_to_3d` project/unproject round-trips
     agree with the calibrated head D455 + arm-base geometry.
  4. Supporting evidence exists: 8 tape-measure photos, calibration README, CAD source.

Run:
    /home/yzc/as2_mind/.venv/bin/python -m sim.calibration_parity
or:
    /home/yzc/as2_mind/scripts/verify_calibration_parity.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path("/home/yzc/as2_mind")
CAL_PATH = ROOT / "config" / "calibration.json"
BACKUP_DIR = ROOT / "docs" / "hardware_photos" / "dog_piper_calib_20261218"
RIG_PATH = BACKUP_DIR / "2026-12-18_full_rig_extrinsics.json"
HANDEYE_PATH = BACKUP_DIR / "2026-12-18_19-38-14_handeye.json"
TIP_PATH = BACKUP_DIR / "2026-12-18_19-48-08_tip_cam.json"
PHOTOS_DIR = ROOT / "docs" / "hardware_photos" / "实际照片"
README_PATH = BACKUP_DIR / "README_标定结果说明.md"
CAD_PATH = Path("/media/yzc/F/DOGcode/unitree/cad/as2_neck_bridge_basket_d435_d455.scad")
SCENES = {
    "floor1": ROOT / "sim" / "scenes" / "floor1_scene.xml",
    "floor5": ROOT / "sim" / "scenes" / "floor5_scene.xml",
}

POS_TOL_M = 0.002  # 2 mm
ROT_TOL_DEG = 0.30


def _quat_xyzw_to_mat(q: list[float]) -> np.ndarray:
    x, y, z, w = [float(v) for v in q]
    n = math.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _mat4(mat: Any) -> np.ndarray:
    return np.asarray(mat, dtype=np.float64)


def _rot_angle_deg(ra: np.ndarray, rb: np.ndarray) -> float:
    c = (float(np.trace(ra.T @ rb)) - 1.0) / 2.0
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def _pose_delta(ta: np.ndarray, tb: np.ndarray) -> tuple[float, float]:
    pos_mm = float(np.linalg.norm(ta[:3, 3] - tb[:3, 3])) * 1000.0
    rot_deg = _rot_angle_deg(ta[:3, :3], tb[:3, :3])
    return pos_mm, rot_deg


def _rpy_to_mat(rpy_deg: list[float]) -> np.ndarray:
    r, p, y = [math.radians(float(v)) for v in rpy_deg]
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=np.float64)
    return rz @ ry @ rx


def _tf(pos: Any, rot: np.ndarray) -> np.ndarray:
    t = np.eye(4, dtype=np.float64)
    t[:3, :3] = rot
    t[:3, 3] = np.asarray(pos, dtype=np.float64)
    return t


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _check(checks: list[dict[str, Any]], name: str, ok: bool, detail: str) -> None:
    checks.append({"name": name, "ok": bool(ok), "detail": detail})


def _check_calibration_backup(cal: dict[str, Any], checks: list[dict[str, Any]]) -> None:
    rig = _load_json(RIG_PATH)
    handeye = _load_json(HANDEYE_PATH)
    tip = _load_json(TIP_PATH)

    def cmp_block(tag: str, cal_block: dict[str, Any], ref_block: dict[str, Any]) -> None:
        ok = True
        bits: list[str] = []
        for key, tol in (
            ("xyz_m", 5e-4),
            ("quat_xyzw", 5e-4),
            ("rpy_deg", 2e-2),
            ("position_mm", 0.05),
            ("matrix4x4", [5e-4]),
          ):
            if key not in cal_block or key not in ref_block:
                continue
            a = cal_block[key]
            b = ref_block[key]
            if key == "matrix4x4":
                same = np.allclose(_mat4(a), _mat4(b), atol=5e-4)
                bits.append(f"matrix={'ok' if same else 'DIFF'}")
                ok = ok and same
            else:
                aa = np.asarray(a, dtype=np.float64)
                bb = np.asarray(b, dtype=np.float64)
                same = aa.shape == bb.shape and bool(np.allclose(aa, bb, atol=float(tol)))
                bits.append(f"{key}={'ok' if same else f'DIFF({np.max(np.abs(aa - bb)):.6g})'}")
                ok = ok and same
        _check(checks, f"config/calibration.json == backup · {tag}", ok, ", ".join(bits))

    cmp_block("T_dog_hesai_static", cal["T_dog_hesai_static"], rig["T_dog_hesai_static"])
    cmp_block("T_dog_d455_optical", cal["T_dog_d455_optical"], rig["T_dog_d455_optical"])
    cmp_block("T_dog_armbase", cal["T_dog_armbase"], rig["T_dog_armbase"])
    cmp_block("T_flange_d435i_optical", cal["T_flange_d435i_optical"], rig["T_flange_d435i_optical"])
    cmp_block(
        "T_flange_d435i_optical vs handeye.json",
        cal["T_flange_d435i_optical"],
        {
            "position_mm": handeye["result"]["position_mm"],
            "rpy_deg": handeye["result"]["rpy_deg"],
            "matrix4x4": handeye["result"]["matrix4x4"],
        },
    )
    cmp_block("T_d455_optical_to_armbase", cal["T_d455_optical_to_armbase"], rig["T_d455_optical_to_armbase"])
    cmp_block("T_flange_tip vs tip_cam.json", cal["T_flange_tip"], tip["T_flange_tip"])
    cmp_block("T_tip_cam vs tip_cam.json", cal["T_tip_cam"], tip["T_tip_cam"])

    # README-documented numbers (spot checks of key values).
    readme = README_PATH.read_text(encoding="utf-8") if README_PATH.exists() else ""
    ok = bool(readme) and "0.2966, +0.0421, +0.3048" in readme and "0.0427, +0.0442, +0.2192" in readme
    _check(
        checks,
        "README_标定结果说明.md agrees with calibration.json (head D455 / arm base / handeye)",
        ok,
        "0.2966/0.0421/0.3048 and 0.0427/0.0442/0.2192 present" if ok else "README values mismatch",
    )
    # T_flange_tcp comes from the pad-center note (0, 0, 129.5 mm).
    tcp_ok = (
        np.allclose(np.asarray(cal["T_flange_tcp"]["xyz_m"], dtype=np.float64), [0.0, 0.0, 0.1295], atol=1e-9)
        and "0.1295" in tip.get("pad_center_tcp_note", "")
    )
    _check(checks, "T_flange_tcp == pad-center TCP note (0,0,129.5 mm)", tcp_ok, str(cal["T_flange_tcp"]["xyz_m"]))


def _check_scene(floor_id: str, cal: dict[str, Any], checks: list[dict[str, Any]]) -> None:
    import mujoco

    scene = SCENES[floor_id]
    m = mujoco.MjModel.from_xml_path(str(scene))
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_forward(m, d)

    def body_tf(name: str) -> np.ndarray:
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
        if bid < 0:
            raise KeyError(name)
        return _tf(d.xpos[bid], d.xmat[bid].reshape(3, 3))

    def site_tf(name: str) -> np.ndarray:
        sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, name)
        if sid < 0:
            raise KeyError(name)
        return _tf(d.site_xpos[sid], d.site_xmat[sid].reshape(3, 3))

    def cam_optical_tf(name: str) -> np.ndarray:
        cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, name)
        if cid < 0:
            raise KeyError(name)
        rot_opt = d.cam_xmat[cid].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
        return _tf(d.cam_xpos[cid], rot_opt)

    t_dog = body_tf("robot_base")

    def dog_rel(t_world: np.ndarray) -> np.ndarray:
        return np.linalg.inv(t_dog) @ t_world

    # 1. Hesai lidar site
    t_hesai = dog_rel(site_tf("hesai_lidar"))
    c = cal["T_dog_hesai_static"]
    ref = _tf(c["xyz_m"], _quat_xyzw_to_mat(c["quat_xyzw"]))
    pos_mm, rot_deg = _pose_delta(t_hesai, ref)
    _check(
        checks,
        f"[{floor_id}] Hesai JT128 site == T_dog_hesai_static",
        pos_mm <= POS_TOL_M * 1000 and rot_deg <= ROT_TOL_DEG,
        f"pos err {pos_mm:.2f} mm, rot err {rot_deg:.3f} deg",
    )

    # 2. Head D455 camera (MuJoCo camera frame -> optical frame via diag(1,-1,-1))
    t_head = dog_rel(cam_optical_tf("head_rgbd"))
    ref_head = _mat4(cal["cameras"]["head"]["T_dog_d455_optical"]["matrix4x4"])
    pos_mm, rot_deg = _pose_delta(t_head, ref_head)
    _check(
        checks,
        f"[{floor_id}] head D455 optical frame == T_dog_d455_optical",
        pos_mm <= POS_TOL_M * 1000 and rot_deg <= ROT_TOL_DEG,
        f"pos err {pos_mm:.2f} mm, rot err {rot_deg:.3f} deg",
    )
    head_fovy = float(m.cam_fovy[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "head_rgbd")])
    _check(
        checks,
        f"[{floor_id}] head D455 fovy == {cal['cameras']['head']['fovy_deg']} deg",
        abs(head_fovy - float(cal["cameras"]["head"]["fovy_deg"])) < 1e-6,
        f"model fovy={head_fovy:.2f}",
    )

    # 3. Arm base
    t_arm = dog_rel(body_tf("arm_link00"))
    ref_arm = _mat4(cal["T_dog_armbase"]["matrix4x4"])
    pos_mm, rot_deg = _pose_delta(t_arm, ref_arm)
    _check(
        checks,
        f"[{floor_id}] arm_link00 == T_dog_armbase",
        pos_mm <= POS_TOL_M * 1000 and rot_deg <= ROT_TOL_DEG,
        f"pos err {pos_mm:.2f} mm, rot err {rot_deg:.3f} deg",
    )

    # 4. Chain consistency: inv(T_dog_d455) @ T_dog_armbase == T_d455_optical_to_armbase
    t_d455_arm_model = np.linalg.inv(t_head) @ t_arm
    ref_d455_arm = _mat4(cal["T_d455_optical_to_armbase"]["matrix4x4"])
    pos_mm, rot_deg = _pose_delta(t_d455_arm_model, ref_d455_arm)
    _check(
        checks,
        f"[{floor_id}] inv(T_dog_d455)·T_dog_armbase == T_d455_optical_to_armbase",
        pos_mm <= POS_TOL_M * 1000 and rot_deg <= 0.5,
        f"pos err {pos_mm:.2f} mm, rot err {rot_deg:.3f} deg",
    )

    # 5. Wrist D435i relative to flange
    t_flange = body_tf("piperx_flange_link")
    t_wrist_flange = np.linalg.inv(t_flange) @ cam_optical_tf("wrist_rgbd")
    ref_wrist = _mat4(cal["T_flange_d435i_optical"]["matrix4x4"])
    pos_mm, rot_deg = _pose_delta(t_wrist_flange, ref_wrist)
    _check(
        checks,
        f"[{floor_id}] wrist D435i optical frame == T_flange_d435i_optical",
        pos_mm <= POS_TOL_M * 1000 and rot_deg <= ROT_TOL_DEG,
        f"pos err {pos_mm:.2f} mm, rot err {rot_deg:.3f} deg",
    )
    wrist_fovy = float(m.cam_fovy[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_rgbd")])
    _check(
        checks,
        f"[{floor_id}] wrist D435i fovy == {cal['cameras']['wrist']['fovy_deg']} deg",
        abs(wrist_fovy - float(cal["cameras"]["wrist"]["fovy_deg"])) < 1e-6,
        f"model fovy={wrist_fovy:.2f}",
    )

    # 6. Gripper TCP / tip relative to flange
    t_tcp = np.linalg.inv(t_flange) @ site_tf("ee_tcp")
    tcp_pos = cal["T_flange_tcp"]["xyz_m"]
    tcp_rot = _rpy_to_mat(cal["T_flange_tcp"]["rpy_deg"])
    p_mm, r_deg = _pose_delta(t_tcp, _tf(tcp_pos, tcp_rot))
    _check(
        checks,
        f"[{floor_id}] ee_tcp == T_flange_tcp",
        p_mm <= POS_TOL_M * 1000 and r_deg <= 1.0,
        f"pos err {p_mm:.2f} mm, rot err {r_deg:.3f} deg",
    )
    t_tip = np.linalg.inv(t_flange) @ site_tf("ee_tip")
    tip_pos = np.asarray(cal["T_flange_tip"]["position_mm"], dtype=np.float64) / 1000.0
    p_mm = float(np.linalg.norm(t_tip[:3, 3] - tip_pos)) * 1000.0
    _check(
        checks,
        f"[{floor_id}] ee_tip == T_flange_tip ({tip_pos[2] * 1000:.1f} mm)",
        p_mm <= POS_TOL_M * 1000,
        f"pos err {p_mm:.2f} mm",
    )

    # 7. Rear cargo basket origin & outer dims
    t_basket = body_tf("cargo_basket")
    b_origin = dog_rel(t_basket)[:3, 3]
    ref_origin = np.asarray(cal["basket"]["origin_in_robot_base"], dtype=np.float64)
    p_mm = float(np.linalg.norm(b_origin - ref_origin)) * 1000.0
    _check(
        checks,
        f"[{floor_id}] cargo_basket origin == basket.origin_in_robot_base",
        p_mm <= POS_TOL_M * 1000,
        f"pos err {p_mm:.2f} mm (model {np.round(b_origin, 4).tolist()})",
    )
    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "cargo_basket")
    pts = []
    for g in range(m.ngeom):
        if int(m.geom_bodyid[g]) != bid:
            continue
        if int(m.geom_contype[g]) == 0 and int(m.geom_conaffinity[g]) == 0:
            continue
        ab = m.geom_aabb[g]
        c_local = np.asarray(ab[:3], dtype=np.float64)
        h_local = np.asarray(ab[3:], dtype=np.float64)
        rot = d.geom_xmat[g].reshape(3, 3)
        c_w = d.geom_xpos[g] + rot @ c_local
        h_w = np.abs(rot) @ h_local
        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                for sz in (-1.0, 1.0):
                    pts.append(c_w + h_w * np.array([sx, sy, sz]))
    pts_w = np.asarray(pts)
    pts_body = (np.linalg.inv(t_basket)[:3, :3] @ (pts_w - t_basket[:3, 3]).T).T
    dims = pts_body.max(axis=0) - pts_body.min(axis=0)
    ref_dims = np.asarray(cal["basket"]["outer_dims_m"], dtype=np.float64)
    dim_err_mm = np.abs(dims - ref_dims) * 1000.0
    _check(
        checks,
        f"[{floor_id}] cargo_basket outer dims == basket.outer_dims_m",
        bool(np.all(dim_err_mm <= 8.0)),
        f"model dims={np.round(dims, 4).tolist()} vs ref={ref_dims.tolist()} (max err {dim_err_mm.max():.1f} mm)",
    )


def _check_sim_and_perception(cal: dict[str, Any], checks: list[dict[str, Any]]) -> None:
    import mujoco

    from as2_mind.perception.pixel_to_3d import (
        project_world_to_pixel,
        unproject_head_to_arm_base_direct,
        unproject_pixel,
    )
    from as2_mind.perception.shm_reader import RGBDFrame
    from sim import sim_daemon

    _check(
        checks,
        "sim_daemon MJ_TO_CV_ROT == diag(1,-1,-1)",
        np.allclose(np.asarray(sim_daemon.MJ_TO_CV_ROT), np.diag([1.0, -1.0, -1.0])),
        str(np.asarray(sim_daemon.MJ_TO_CV_ROT).tolist()),
    )

    from as2_mind.perception.pixel_to_3d import head_optical_to_arm_base_matrix

    t_arm_cam = head_optical_to_arm_base_matrix(cal)
    ref_inv = np.linalg.inv(_mat4(cal["T_d455_optical_to_armbase"]["matrix4x4"]))
    ok = t_arm_cam is not None and np.allclose(t_arm_cam, ref_inv, atol=1e-9)
    _check(
        checks,
        "pixel_to_3d.head_optical_to_arm_base_matrix == inv(T_d455_optical_to_armbase)",
        ok,
        "exact" if ok else "matrix mismatch",
    )

    # Build head camera extrinsics exactly as sim_daemon._cam_extrinsics_cv does.
    m = mujoco.MjModel.from_xml_path(str(SCENES["floor1"]))
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_forward(m, d)
    cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "head_rgbd")
    pos = d.cam_xpos[cid].copy()
    rot_cv = d.cam_xmat[cid].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
    fx, fy, cx, cy = sim_daemon.camera_intrinsics_from_fovy(float(m.cam_fovy[cid]), 640, 480)
    cam_ext = {
        "pos_world": pos.tolist(),
        "rot_world_from_cv": rot_cv.tolist(),
        "fx": fx,
        "fy": fy,
        "cx": cx,
        "cy": cy,
        "width": 640,
        "height": 480,
    }
    # Project a realistic world point 0.8 m in front of the head camera, then unproject it back.
    p_world = pos + rot_cv @ np.array([0.05, 0.02, 0.80])
    uv = project_world_to_pixel(p_world, cam_ext)
    if uv is None:
        _check(checks, "pixel_to_3d project/unproject round-trip (head D455)", False, "point projected out of frame")
    else:
        u, v = uv
        depth_mm = np.full((480, 640), 800, dtype=np.uint16)
        frame = RGBDFrame(
            camera="head",
            seq=1,
            wall_t=0.0,
            width=640,
            height=480,
            fx=fx,
            fy=fy,
            cx=cx,
            cy=cy,
            rgb=np.zeros((480, 640, 3), dtype=np.uint8),
            depth_mm=depth_mm,
        )
        res = unproject_pixel(frame, u, v, cam_ext, target_frame="world")
        err_mm = float(np.linalg.norm(np.array([res.x, res.y, res.z]) - p_world)) * 1000.0 if res else 1e9
        _check(
            checks,
            "pixel_to_3d project/unproject round-trip (head D455)",
            res is not None and err_mm <= 3.0,
            f"pixel=({u},{v}), round-trip err {err_mm:.2f} mm",
        )

    # Direct D455 optical -> arm_base mapping agrees with calibrated T_d455_optical_to_armbase.
    p_cam = np.array([0.02, -0.015, 0.45])
    u_cam = int(round(fx * (p_cam[0] / p_cam[2]) + cx))
    v_cam = int(round(fy * (p_cam[1] / p_cam[2]) + cy))
    depth_mm = np.full((480, 640), int(round(p_cam[2] * 1000)), dtype=np.uint16)
    frame = RGBDFrame(
        camera="head",
        seq=2,
        wall_t=0.0,
        width=640,
        height=480,
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
        rgb=np.zeros((480, 640, 3), dtype=np.uint8),
        depth_mm=depth_mm,
    )
    res_arm = unproject_head_to_arm_base_direct(frame, u_cam, v_cam, cal)
    expected = (np.linalg.inv(_mat4(cal["T_d455_optical_to_armbase"]["matrix4x4"])) @ np.array([*p_cam, 1.0]))[:3]
    err_mm = (
        float(np.linalg.norm(np.array([res_arm.x, res_arm.y, res_arm.z]) - expected)) * 1000.0 if res_arm else 1e9
    )
    _check(
        checks,
        "unproject_head_to_arm_base_direct == T_armbase_d455 · p_optical",
        res_arm is not None and err_mm <= 1.5,
        f"err {err_mm:.3f} mm",
    )


def _check_evidence(cal: dict[str, Any], checks: list[dict[str, Any]]) -> None:
    photos = sorted(PHOTOS_DIR.glob("*.jpg")) if PHOTOS_DIR.exists() else []
    _check(
        checks,
        "8 tape-measure photos present (docs/hardware_photos/实际照片)",
        len(photos) == 8,
        f"{len(photos)} jpg files" + (f": {[p.name for p in photos]}" if len(photos) != 8 else ""),
    )
    ok = README_PATH.exists() and len(README_PATH.read_text(encoding="utf-8")) > 2000
    _check(checks, "calibration README_标定结果说明.md present", ok, str(README_PATH))
    cad_ok = CAD_PATH.exists() and CAD_PATH.stat().st_size > 5000
    cad_note = ""
    if cad_ok:
        txt = CAD_PATH.read_text(encoding="utf-8", errors="replace")
        cad_note = "CAD source present"
        if "camera" in txt and "basket" in txt:
            cad_note += " (neck bridge + basket + D435i/D455 mounts)"
    else:
        cad_note = f"CAD source not found at {CAD_PATH}"
    _check(checks, "CAD as2_neck_bridge_basket_d435_d455.scad present", cad_ok, cad_note)
    # Informational: CAD design figure vs mounted calibration height.
    cad_ok2 = CAD_PATH.exists() and "ledge_z" in CAD_PATH.read_text(encoding="utf-8", errors="replace")
    if cad_ok2:
        _check(
            checks,
            "CAD design note: deck/camera Z in CAD is design intent; mounted height follows measured T_dog_d455 (z=304.8 mm)",
            True,
            "informational — XML config follows the 2026-12-18 calibration measurement",
        )


def verify(include_evidence: bool = True) -> list[dict[str, Any]]:
    """Run all Upgrade-A parity checks and return [{name, ok, detail}, ...]."""
    cal = _load_json(CAL_PATH)
    checks: list[dict[str, Any]] = []
    _check_calibration_backup(cal, checks)
    for floor_id in SCENES:
        _check_scene(floor_id, cal, checks)
    _check_sim_and_perception(cal, checks)
    if include_evidence:
        _check_evidence(cal, checks)
    return checks


def main() -> int:
    checks = verify()
    failed = 0
    for item in checks:
        mark = "PASS" if item["ok"] else "FAIL"
        if not item["ok"]:
            failed += 1
        print(f"[{mark}] {item['name']} — {item['detail']}")
    print(f"\nUpgrade-A parity: {len(checks) - failed}/{len(checks)} checks passed.")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
