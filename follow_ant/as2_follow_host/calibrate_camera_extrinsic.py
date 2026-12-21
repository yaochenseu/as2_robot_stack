#!/usr/bin/env python3
"""Offline and online coarse D455 <-> Hesai 2D extrinsic calibration helper.

Estimates a 2D rigid offset (tx, ty, yaw_deg) aligning D455 person detections
with Hesai LiDAR clusters in base_link:
    p_lidar = R(yaw_deg) @ p_cam + [tx, ty]^T

Supports:
  - Live HTTP polling against follow_service (/follow/status) without UDP port conflicts (--url)
  - Standalone UDP listening on ports 9996 & 9997 (--direct-udp)
  - Pure offline estimation via `estimate_extrinsic_offsets(cam_pts, lidar_pts)`
  - Optional live application via POST /follow/config (--apply) and config persistence (--write-config)

Compatible with Jetson Orin NX Ubuntu 20.04 Python 3.8.10 + numpy 1.17.4.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import socket
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


def _wrap_deg(deg: float) -> float:
    return float((float(deg) + 180.0) % 360.0 - 180.0)


def estimate_extrinsic_offsets(
    cam_pts: Sequence[Sequence[float]],
    lidar_pts: Sequence[Sequence[float]],
    min_rigid_spread_m: float = 0.40,
) -> Dict[str, Any]:
    """Fit 2D extrinsic transform aligning `cam_pts` to `lidar_pts` in base_link.

    Uses 2D Kabsch/SVD rigid alignment with explicit proper-rotation check
    (det(R) == +1) when spatial spread >= `min_rigid_spread_m` and N >= 3;
    otherwise falls back to robust median translation (yaw_deg = 0.0).
    """
    cam = np.asarray(cam_pts, dtype=np.float64)
    lid = np.asarray(lidar_pts, dtype=np.float64)
    if cam.ndim != 2 or lid.ndim != 2 or cam.shape[1] < 2 or lid.shape[1] < 2:
        raise ValueError("cam_pts and lidar_pts must be (N, 2) sequences")
    if cam.shape[0] == 0 or cam.shape[0] != lid.shape[0]:
        raise ValueError("cam_pts and lidar_pts must have equal non-zero length")

    cam = cam[:, :2]
    lid = lid[:, :2]
    n = int(cam.shape[0])

    if n >= 2:
        spread_m = float(math.hypot(float(np.ptp(lid[:, 0])), float(np.ptp(lid[:, 1]))))
    else:
        spread_m = 0.0

    if n >= 3 and spread_m >= float(min_rigid_spread_m):
        c_mean = np.mean(cam, axis=0)
        l_mean = np.mean(lid, axis=0)
        c0 = cam - c_mean
        l0 = lid - l_mean
        h_mat = c0.T @ l0
        u_mat, _, vt_mat = np.linalg.svd(h_mat)
        rot = vt_mat.T @ u_mat.T
        if float(np.linalg.det(rot)) < 0.0:
            vt_adj = vt_mat.copy()
            vt_adj[-1, :] *= -1.0
            rot = vt_adj.T @ u_mat.T
        trans = l_mean - rot @ c_mean
        tx = float(trans[0])
        ty = float(trans[1])
        yaw_deg = _wrap_deg(math.degrees(math.atan2(float(rot[1, 0]), float(rot[0, 0]))))
        mode = "rigid_2d"
    else:
        diff = lid - cam
        tx = float(np.median(diff[:, 0]))
        ty = float(np.median(diff[:, 1]))
        yaw_deg = 0.0
        rot = np.eye(2, dtype=np.float64)
        mode = "median_translation"

    aligned = (cam @ rot.T) + np.array([tx, ty], dtype=np.float64)
    err = np.linalg.norm(lid - aligned, axis=1)
    residual_rms_m = float(math.sqrt(float(np.mean(err ** 2))))

    return {
        "tx": tx,
        "ty": ty,
        "yaw_deg": yaw_deg,
        "n_samples": n,
        "spread_m": spread_m,
        "residual_rms_m": residual_rms_m,
        "mode": mode,
    }


def compose_extrinsic_transforms(
    cur: Dict[str, Any],
    delta: Dict[str, Any],
) -> Dict[str, float]:
    """Compose incremental transform T_delta on top of active T_cur: T_total = T_delta @ T_cur."""
    cur_tx = float(cur.get("tx", 0.0))
    cur_ty = float(cur.get("ty", 0.0))
    cur_yaw = float(cur.get("yaw_deg", 0.0))

    d_tx = float(delta.get("tx", 0.0))
    d_ty = float(delta.get("ty", 0.0))
    d_yaw = float(delta.get("yaw_deg", 0.0))

    rad = math.radians(d_yaw)
    c_d, s_d = math.cos(rad), math.sin(rad)
    tx_total = d_tx + c_d * cur_tx - s_d * cur_ty
    ty_total = d_ty + s_d * cur_tx + c_d * cur_ty
    yaw_total = _wrap_deg(cur_yaw + d_yaw)
    return {
        "tx": float(tx_total),
        "ty": float(ty_total),
        "yaw_deg": float(yaw_total),
    }


def _http_get_json(url: str, timeout: float = 2.0) -> Dict[str, Any]:
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_post_json(url: str, payload: Dict[str, Any], timeout: float = 2.0) -> Dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _derive_config_url(status_url: str) -> str:
    parsed = urllib.parse.urlparse(status_url)
    path = parsed.path or "/follow/status"
    if path.endswith("/follow/status"):
        cfg_path = path[: -len("/follow/status")] + "/follow/config"
    elif path.endswith("/status"):
        cfg_path = path[: -len("/status")] + "/config"
    else:
        cfg_path = "/follow/config"
    return urllib.parse.urlunparse(
        (parsed.scheme, parsed.netloc, cfg_path, "", "", "")
    )


def collect_samples_http(
    status_url: str,
    n_samples: int,
    timeout_s: float = 45.0,
    poll_hz: float = 10.0,
) -> Tuple[List[Tuple[float, float]], List[Tuple[float, float]], Dict[str, float]]:
    """Poll GET /follow/status until `n_samples` matched (cam_xy, lidar_xy) pairs are gathered."""
    cam_pts: List[Tuple[float, float]] = []
    lidar_pts: List[Tuple[float, float]] = []
    cur_ext: Optional[Dict[str, float]] = None
    deadline = time.monotonic() + float(timeout_s)
    period = 1.0 / max(1.0, float(poll_hz))
    last_pkt_count = -1

    while len(cam_pts) < n_samples and time.monotonic() < deadline:
        t0 = time.monotonic()
        try:
            st = _http_get_json(status_url, timeout=1.5)
        except (urllib.error.URLError, OSError, json.JSONDecodeError):
            time.sleep(period)
            continue

        pkt_cnt = int(st.get("packet_count", -1))
        if pkt_cnt >= 0 and pkt_cnt == last_pkt_count:
            time.sleep(min(period, 0.05))
            continue
        last_pkt_count = pkt_cnt

        raw_ext = st.get("camera_extrinsic") or {}
        ext_snap = {
            "tx": float(raw_ext.get("tx", 0.0)),
            "ty": float(raw_ext.get("ty", 0.0)),
            "yaw_deg": float(raw_ext.get("yaw_deg", 0.0)),
        }
        if cur_ext is None:
            cur_ext = ext_snap

        align = st.get("camera_lidar_alignment")
        if isinstance(align, dict) and align.get("matched") is True:
            cxy = align.get("cam_xy")
            lxy = align.get("lidar_xy")
            if isinstance(cxy, list) and len(cxy) >= 2 and isinstance(lxy, list) and len(lxy) >= 2:
                # If extrinsic changed mid-run, keep raw relative to first snapshot
                cx, cy = float(cxy[0]), float(cxy[1])
                if ext_snap != cur_ext:
                    # Un-apply ext_snap back to raw, then re-apply cur_ext
                    dy = math.radians(ext_snap["yaw_deg"])
                    cd, sd = math.cos(dy), math.sin(dy)
                    dx_s = cx - ext_snap["tx"]
                    dy_s = cy - ext_snap["ty"]
                    rx = cd * dx_s + sd * dy_s
                    ry = -sd * dx_s + cd * dy_s
                    cyaw = math.radians(cur_ext["yaw_deg"])
                    cc, sc = math.cos(cyaw), math.sin(cyaw)
                    cx = cur_ext["tx"] + cc * rx - sc * ry
                    cy = cur_ext["ty"] + sc * rx + cc * ry
                cam_pts.append((cx, cy))
                lidar_pts.append((float(lxy[0]), float(lxy[1])))

        dt = time.monotonic() - t0
        if dt < period:
            time.sleep(period - dt)

    if cur_ext is None:
        cur_ext = {"tx": 0.0, "ty": 0.0, "yaw_deg": 0.0}
    return cam_pts, lidar_pts, cur_ext


def collect_samples_direct_udp(
    host: str,
    sensor_port: int,
    camera_port: int,
    n_samples: int,
    timeout_s: float = 45.0,
) -> Tuple[List[Tuple[float, float]], List[Tuple[float, float]]]:
    """Listen directly on sensor_bridge (9996) and vision_person_node (9997) UDP ports."""
    s_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s_sock.bind((host, int(sensor_port)))
    s_sock.settimeout(0.1)

    c_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    c_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    c_sock.bind((host, int(camera_port)))
    c_sock.setblocking(False)

    cam_pts: List[Tuple[float, float]] = []
    lidar_pts: List[Tuple[float, float]] = []
    latest_cam_t = 0.0
    latest_cam_dets: List[Dict[str, Any]] = []
    deadline = time.monotonic() + float(timeout_s)

    try:
        while len(cam_pts) < n_samples and time.monotonic() < deadline:
            while True:
                try:
                    raw_c, _ = c_sock.recvfrom(65535)
                except (BlockingIOError, OSError):
                    break
                try:
                    c_pkt = json.loads(raw_c.decode("utf-8"))
                    latest_cam_dets = list(c_pkt.get("dets", []))
                    latest_cam_t = time.monotonic()
                except Exception:
                    continue

            try:
                raw_s, _ = s_sock.recvfrom(65535)
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                s_pkt = json.loads(raw_s.decode("utf-8"))
            except Exception:
                continue

            if not latest_cam_dets or (time.monotonic() - latest_cam_t) > 0.45:
                continue
            clusters = s_pkt.get("clusters", [])
            if not clusters:
                continue

            primary = max(latest_cam_dets, key=lambda d: float(d.get("app", d.get("conf", 0.0))))
            cx, cy = float(primary["x"]), float(primary["y"])
            best_d = 1.5
            best_l: Optional[Tuple[float, float]] = None
            for cl in clusters:
                lx, ly = float(cl["x"]), float(cl["y"])
                d = math.hypot(lx - cx, ly - cy)
                if d <= best_d:
                    best_d = d
                    best_l = (lx, ly)
            if best_l is not None:
                cam_pts.append((cx, cy))
                lidar_pts.append(best_l)
    finally:
        s_sock.close()
        c_sock.close()

    return cam_pts, lidar_pts


def main(argv: Optional[Sequence[str]] = None) -> int:
    default_cfg_path = pathlib.Path(__file__).resolve().parent / "config" / "follow_host.json"
    ap = argparse.ArgumentParser(description="Calibrate D455 <-> Hesai 2D coarse extrinsic offset")
    ap.add_argument("--url", default="http://127.0.0.1:8090/follow/status", help="follow_service /follow/status URL")
    ap.add_argument("--direct-udp", action="store_true", help="Listen directly on UDP 9996/9997 instead of HTTP polling")
    ap.add_argument("--udp-host", default="127.0.0.1")
    ap.add_argument("--sensor-port", type=int, default=9996)
    ap.add_argument("--camera-port", type=int, default=9997)
    ap.add_argument("--samples", type=int, default=30, help="Number of matched cam/lidar pairs to collect")
    ap.add_argument("--timeout-s", type=float, default=45.0, help="Collection timeout in seconds")
    ap.add_argument("--apply", action="store_true", help="POST fitted camera_extrinsic to /follow/config")
    ap.add_argument(
        "--write-config",
        nargs="?",
        const=str(default_cfg_path),
        default=None,
        help="Write fitted camera_extrinsic to follow_host.json (or specified path)",
    )
    args = ap.parse_args(argv)

    if args.direct_udp:
        cam_pts, lidar_pts = collect_samples_direct_udp(
            host=args.udp_host,
            sensor_port=args.sensor_port,
            camera_port=args.camera_port,
            n_samples=args.samples,
            timeout_s=args.timeout_s,
        )
        cur_ext = {"tx": 0.0, "ty": 0.0, "yaw_deg": 0.0}
    else:
        cam_pts, lidar_pts, cur_ext = collect_samples_http(
            status_url=args.url,
            n_samples=args.samples,
            timeout_s=args.timeout_s,
        )

    if not cam_pts:
        print(
            json.dumps({"error": "no matched camera/LiDAR samples collected"}, indent=2),
            file=sys.stderr,
        )
        return 1

    delta = estimate_extrinsic_offsets(cam_pts, lidar_pts)
    total = compose_extrinsic_transforms(cur_ext, delta)
    rounded_total = {
        "tx": round(total["tx"], 4),
        "ty": round(total["ty"], 4),
        "yaw_deg": round(total["yaw_deg"], 2),
    }

    report: Dict[str, Any] = {
        "camera_extrinsic": rounded_total,
        "delta": {
            "tx": round(float(delta["tx"]), 4),
            "ty": round(float(delta["ty"]), 4),
            "yaw_deg": round(float(delta["yaw_deg"]), 2),
        },
        "previous_extrinsic": cur_ext,
        "n_samples": int(delta["n_samples"]),
        "spread_m": round(float(delta["spread_m"]), 3),
        "residual_rms_m": round(float(delta["residual_rms_m"]), 4),
        "fit_mode": delta["mode"],
    }

    if args.apply:
        cfg_url = _derive_config_url(args.url)
        resp = _http_post_json(cfg_url, {"camera_extrinsic": rounded_total})
        report["applied_to"] = cfg_url
        report["apply_ok"] = bool(resp.get("ok", True))

    if args.write_config is not None:
        cfg_path = pathlib.Path(args.write_config)
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        data["camera_extrinsic"] = rounded_total
        cfg_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        report["wrote_config"] = str(cfg_path)

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
