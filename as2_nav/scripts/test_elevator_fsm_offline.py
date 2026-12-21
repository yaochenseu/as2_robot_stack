#!/usr/bin/env python3
"""离线回放验证脚本：直接读取 ROS 2 sqlite3 bag 测试电梯状态机核心检测与 ZUPT 测高。

用法：
  python3 test_elevator_fsm_offline.py <bag_dir_or_db3> [--init-floor floor1] [--config floors_registry.yaml]
"""
import argparse
import glob
import os
import re
import sqlite3
import struct
import sys
from typing import List

import numpy as np
import yaml

# 允许无需安装直接导入同仓 as2_nav_tools
REPO_SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "src", "as2_nav_tools"))
if os.path.isdir(REPO_SRC) and REPO_SRC not in sys.path:
    sys.path.insert(0, REPO_SRC)

from as2_nav_tools.elevator_detectors import (
    CabinDoorDetector,
    ElevatorZuptEstimator,
    rank_candidate_floors,
)


def _read_str(buf: bytes, off: int):
    off = (off + 3) & ~3
    slen = struct.unpack_from("<I", buf, off)[0]
    off += 4
    s = buf[off:off + slen - 1].decode("utf-8", errors="replace") if slen > 0 else ""
    return s, off + slen


def _parse_header(buf: bytes):
    off = 4
    sec, nsec = struct.unpack_from("<iI", buf, off)
    off += 8
    _, off = _read_str(buf, off)
    return sec + nsec * 1e-9, off


def parse_imu_cdr(buf: bytes):
    t, off = _parse_header(buf)
    rel = ((off - 4) + 7) & ~7
    off = 4 + rel
    ang = struct.unpack_from("<3d", buf, off + 32 + 72)
    acc = struct.unpack_from("<3d", buf, off + 32 + 72 + 24 + 72)
    return t, np.array(acc, dtype=np.float64), np.array(ang, dtype=np.float64)


def parse_pc2_cdr(buf: bytes):
    t, off = _parse_header(buf)
    off = (off + 3) & ~3
    h, w = struct.unpack_from("<II", buf, off)
    off += 8
    nf = struct.unpack_from("<I", buf, off)[0]
    off += 4
    offsets = {}
    for _ in range(nf):
        fname, off = _read_str(buf, off)
        off = (off + 3) & ~3
        foff = struct.unpack_from("<I", buf, off)[0]
        off += 5  # offset + datatype
        off = (off + 3) & ~3
        off += 4  # count
        offsets[fname] = foff
    off += 1  # is_bigendian
    off = (off + 3) & ~3
    pstep, _ = struct.unpack_from("<II", buf, off)
    off += 8
    dlen = struct.unpack_from("<I", buf, off)[0]
    off += 4
    n = h * w
    if n == 0 or dlen < n * pstep or not all(k in offsets for k in ("x", "y", "z")):
        return t, np.empty((0, 3), dtype=np.float32)
    dt = np.dtype({
        "names": ["x", "y", "z"],
        "formats": ["<f4", "<f4", "<f4"],
        "offsets": [offsets["x"], offsets["y"], offsets["z"]],
        "itemsize": pstep,
    })
    arr = np.frombuffer(buf, dtype=dt, count=n, offset=off)
    xyz = np.column_stack((arr["x"], arr["y"], arr["z"]))
    return t, xyz


def _natural_db3_key(path: str):
    parts = re.split(r"(\d+)", os.path.basename(path))
    return [int(p) if p.isdigit() else p.lower() for p in parts], path


def resolve_db3_files(path: str) -> List[str]:
    if os.path.isfile(path) and path.endswith(".db3"):
        return [path]
    cands = sorted(glob.glob(os.path.join(path, "*.db3")), key=_natural_db3_key)
    if not cands:
        raise FileNotFoundError("no .db3 found in %s" % path)
    return cands


def resolve_db3(path: str) -> str:
    return resolve_db3_files(path)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bag", help="ROS 2 bag 目录或 .db3 文件")
    ap.add_argument("--init-floor", default="floor1")
    ap.add_argument(
        "--config",
        default=os.path.join(os.path.dirname(__file__), "..", "data", "maps", "floors_registry.yaml"),
    )
    ap.add_argument(
        "--stride",
        type=int,
        default=1,
        help="仅对 PointCloud2 按步长抽样（>=1）；200 Hz IMU 永不丢帧",
    )
    ap.add_argument(
        "--progress-every",
        type=int,
        default=1000,
        help="每处理 N 帧点云输出一次进度（0 表示关闭）",
    )
    ap.add_argument(
        "--post-exit-cooldown",
        type=float,
        default=None,
        help="出梯/开门后回到 S0 的冷却期（秒），默认读取配置 reloc_params.post_exit_cooldown_sec 或 5.0",
    )
    args = ap.parse_args()
    if args.stride < 1:
        ap.error("--stride must be >= 1")
    if args.progress_every < 0:
        ap.error("--progress-every must be >= 0")

    db3_files = resolve_db3_files(args.bag)
    cfg = {}
    if os.path.isfile(args.config):
        with open(args.config, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}

    rel_cfg = cfg.get("reloc_params", {})
    post_exit_cooldown_sec = (
        float(args.post_exit_cooldown)
        if args.post_exit_cooldown is not None
        else float(rel_cfg.get("post_exit_cooldown_sec", 5.0))
    )

    floors = cfg.get("floors") or {
        "floor1": {"elevation_m": 0.0},
        "floor2": {"elevation_m": 3.906},
        "floor3": {"elevation_m": 7.812},
        "floor4": {"elevation_m": 11.718},
        "floor5": {"elevation_m": 15.625},
    }
    det_cfg = cfg.get("detector_params", {})
    detector = CabinDoorDetector(
        blind_min_m=det_cfg.get("blind_min_m", 0.45),
        z_base_min=det_cfg.get("z_base_min", -0.10),
        z_base_max=det_cfg.get("z_base_max", 1.80),
        far_range_m=det_cfg.get("far_range_m", 3.50),
        cabin_p95_max_m=det_cfg.get("cabin_p95_max_m", 2.30),
        cabin_rmax_max_m=det_cfg.get("cabin_rmax_max_m", 3.50),
        cabin_far_ratio_max=det_cfg.get("cabin_far_ratio_max", 0.01),
        cabin_confirm_sec=det_cfg.get("cabin_confirm_sec", 1.50),
        door_open_p95_min_m=det_cfg.get("door_open_p95_min_m", 3.80),
        door_open_far_ratio_min=det_cfg.get("door_open_far_ratio_min", 0.08),
        door_open_confirm_sec=det_cfg.get("door_open_confirm_sec", 0.50),
    )
    zupt = ElevatorZuptEstimator(
        pre_buffer_sec=det_cfg.get("zupt_pre_buffer_sec", 4.0),
        static_acc_thresh_mps2=det_cfg.get("elevator_static_acc_thresh_mps2", 0.18),
        motion_acc_thresh_mps2=det_cfg.get("motion_acc_thresh_mps2", 0.30),
    )

    state = "S0_NORMAL_NAV"
    current_floor = args.init_floor
    cooldown_until_t = None
    t0 = None
    t_last = None
    raw_cloud_idx = 0
    n_cloud = 0
    n_cloud_skipped = 0
    n_imu = 0
    events = []

    for db3 in db3_files:
        db3_abs = os.path.abspath(db3)
        conn = sqlite3.connect(f"file:{db3_abs}?mode=ro", uri=True)
        try:
            cur = conn.cursor()
            topics = {name: tid for tid, name in cur.execute("SELECT id, name FROM topics").fetchall()}
            cloud_id = topics.get("/utlidar/cloud_livox_mid360")
            if cloud_id is None:
                cloud_id = next((tid for name, tid in topics.items() if "cloud" in name), None)
            imu_id = topics.get("/utlidar/imu_livox_mid360")
            if imu_id is None:
                imu_id = next((tid for name, tid in topics.items() if "imu" in name), None)
            if cloud_id is None or imu_id is None:
                raise RuntimeError("missing cloud/imu topics in %s: %s" % (db3_abs, topics))

            print("Bag: %s" % db3_abs)
            print(
                "Topics: %s (cloud_id=%s, imu_id=%s, stride=%d, cooldown=%.1fs)"
                % (topics, cloud_id, imu_id, args.stride, post_exit_cooldown_sec)
            )

            for tid, blob in cur.execute(
                "SELECT topic_id, data FROM messages WHERE topic_id IN (?, ?) ORDER BY timestamp",
                (cloud_id, imu_id),
            ):
                if tid == imu_id:
                    t, acc, gyro = parse_imu_cdr(blob)
                    if t0 is None:
                        t0 = t
                    t_last = t
                    zupt.add_imu(t, acc, gyro)
                    n_imu += 1
                else:
                    idx = raw_cloud_idx
                    raw_cloud_idx += 1
                    if (idx % args.stride) != 0:
                        n_cloud_skipped += 1
                        continue
                    t, xyz = parse_pc2_cdr(blob)
                    if t0 is None:
                        t0 = t
                    t_last = t
                    n_cloud += 1
                    obs = detector.update(t, xyz)
                    tr = t - t0

                    if args.progress_every > 0 and (n_cloud % args.progress_every) == 0:
                        print(
                            f"[progress] clouds={n_cloud} (skipped={n_cloud_skipped}), imus={n_imu}, "
                            f"t={tr:6.1f}s, state={state}, p95={obs.r_p95:.2f}m"
                        )

                    if state == "S0_NORMAL_NAV":
                        if cooldown_until_t is not None and t < cooldown_until_t:
                            detector.reset_cabin_timer()
                        elif obs.cabin_closed_sec >= max(2.0, detector.cabin_confirm_sec + 0.5):
                            state = "S3_IN_ELEVATOR_TRANSIT"
                            detector.reset_open_timer()
                            zupt.start_transit(include_pre_sec=2.0)
                            ev = f"[{tr:6.2f}s] S0 -> S3_IN_ELEVATOR_TRANSIT (floor={current_floor}, p95={obs.r_p95:.2f}m, max={obs.r_max:.2f}m)"
                            print(ev)
                            events.append(ev)

                    elif state == "S3_IN_ELEVATOR_TRANSIT":
                        if obs.door_open_confirmed and zupt.is_elevator_stopped():
                            res = zupt.finalize_transit()
                            cands = rank_candidate_floors(
                                current_floor, res.dz_m, res.saw_motion, floors,
                                max_err_m=float(cfg.get("building", {}).get("zupt_max_floor_err_m", 2.5)),
                            )
                            next_floor = cands[0][0] if cands else current_floor
                            ev = (
                                f"[{tr:6.2f}s] S3 -> S4_DOOR_OPEN -> {next_floor} "
                                f"(p95={obs.r_p95:.2f}m, dur={res.duration_s:.1f}s, "
                                f"dz={res.dz_m:+.2f}m, dyaw={res.dyaw_deg:+.1f}deg, "
                                f"peak_v={res.peak_v_mps:+.2f}m/s, tilt={res.tilt_drift_deg:.2f}deg, "
                                f"saw_motion={res.saw_motion}, cands={[(f, round(e,2)) for f, e in cands]})"
                            )
                            print(ev)
                            events.append(ev)
                            current_floor = next_floor
                            state = "S0_NORMAL_NAV"
                            detector.reset()
                            cooldown_until_t = t + post_exit_cooldown_sec
        finally:
            conn.close()

    dur_s = (t_last - t0) if (t0 is not None and t_last is not None) else 0.0
    label = (
        os.path.basename(os.path.abspath(db3_files[0]))
        if len(db3_files) == 1
        else f"{os.path.basename(os.path.abspath(args.bag))} ({len(db3_files)} files)"
    )
    print(
        f"\nSummary [{label}]: duration={dur_s:.1f}s, "
        f"clouds={n_cloud} (skipped={n_cloud_skipped}), imus={n_imu}, "
        f"init_floor={args.init_floor}, final_floor={current_floor}, transitions={len(events)}"
    )


if __name__ == "__main__":
    main()
