#!/usr/bin/env python3
"""纯离线电梯感知模块（无 ROS 依赖）：
1. CabinDoorDetector：纯 LiDAR 封闭轿厢检测 + 停稳开门检测
2. ElevatorZuptEstimator：纯 200 Hz IMU SO(3) 姿态递推 + ZUPT 零速修正垂向位移估算
"""
from collections import deque
from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


# 实测外参 base_link -> hesai_lidar（来源：lidar_position.md & start_nav_lidar.sh）
DEFAULT_T_BL = np.array([0.283, 0.0, 0.078], dtype=np.float64)
DEFAULT_Q_BL = (0.508508, 0.555133, 0.444604, 0.485360)  # (x, y, z, w)


def quat_to_matrix(x: float, y: float, z: float, w: float) -> np.ndarray:
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n > 1e-12:
        x, y, z, w = x / n, y / n, z / n, w / n
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array([
        [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
        [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
        [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
    ], dtype=np.float64)


DEFAULT_R_BL = quat_to_matrix(*DEFAULT_Q_BL)


def rodrigues(rotvec: np.ndarray) -> np.ndarray:
    theta = float(np.linalg.norm(rotvec))
    if theta < 1e-12:
        return np.eye(3, dtype=np.float64)
    k = rotvec / theta
    K = np.array([
        [0.0, -k[2], k[1]],
        [k[2], 0.0, -k[0]],
        [-k[1], k[0], 0.0],
    ], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + math.sin(theta) * K + (1.0 - math.cos(theta)) * (K @ K)


@dataclass
class CabinObservation:
    stamp: float
    valid_points: int
    r_p50: float
    r_p95: float
    r_max: float
    far_ratio: float
    far_ratio_fwd: float
    is_cabin_frame: bool
    is_open_frame: bool
    cabin_closed_sec: float
    door_open_sec: float
    in_cabin_confirmed: bool
    door_open_confirmed: bool


class CabinDoorDetector:
    """纯 LiDAR 封闭轿厢与电梯开门检测器（针对 Hesai JT128 + AS2 实测标定）。"""

    def __init__(
        self,
        blind_min_m: float = 0.45,
        z_base_min: float = -0.10,
        z_base_max: float = 1.80,
        far_range_m: float = 3.50,
        cabin_p95_max_m: float = 2.30,
        cabin_rmax_max_m: float = 3.50,
        cabin_far_ratio_max: float = 0.01,
        cabin_confirm_sec: float = 1.50,
        door_open_p95_min_m: float = 3.80,
        door_open_far_ratio_min: float = 0.08,
        door_open_confirm_sec: float = 0.50,
    ):
        self.blind_min_m = float(blind_min_m)
        self.z_base_min = float(z_base_min)
        self.z_base_max = float(z_base_max)
        self.far_range_m = float(far_range_m)
        self.cabin_p95_max_m = float(cabin_p95_max_m)
        self.cabin_rmax_max_m = float(cabin_rmax_max_m)
        self.cabin_far_ratio_max = float(cabin_far_ratio_max)
        self.cabin_confirm_sec = float(cabin_confirm_sec)
        self.door_open_p95_min_m = float(door_open_p95_min_m)
        self.door_open_far_ratio_min = float(door_open_far_ratio_min)
        self.door_open_confirm_sec = float(door_open_confirm_sec)

        self._last_t: Optional[float] = None
        self._cabin_sec: float = 0.0
        self._open_sec: float = 0.0
        self._miss_cabin: int = 0
        self._miss_open: int = 0

    def reset(self) -> None:
        self._last_t = None
        self._cabin_sec = 0.0
        self._open_sec = 0.0
        self._miss_cabin = 0
        self._miss_open = 0

    def reset_open_timer(self) -> None:
        self._open_sec = 0.0
        self._miss_open = 0

    def reset_cabin_timer(self) -> None:
        self._cabin_sec = 0.0
        self._miss_cabin = 0

    def update(
        self,
        t_sec: float,
        xyz_lidar: np.ndarray,
        R_bl: Optional[np.ndarray] = None,
        t_bl: Optional[np.ndarray] = None,
    ) -> CabinObservation:
        dt = 0.1
        if self._last_t is not None:
            raw_dt = t_sec - self._last_t
            if raw_dt <= 0.0:
                dt = 0.0
            elif raw_dt < 1.0:
                dt = raw_dt
        if self._last_t is None or t_sec > self._last_t:
            self._last_t = t_sec

        if xyz_lidar.size == 0:
            return CabinObservation(
                stamp=t_sec, valid_points=0, r_p50=0.0, r_p95=0.0, r_max=0.0,
                far_ratio=0.0, far_ratio_fwd=0.0,
                is_cabin_frame=False, is_open_frame=False,
                cabin_closed_sec=self._cabin_sec, door_open_sec=self._open_sec,
                in_cabin_confirmed=self._cabin_sec >= self.cabin_confirm_sec,
                door_open_confirmed=self._open_sec >= self.door_open_confirm_sec,
            )

        pts_in = np.asarray(xyz_lidar, dtype=np.float32)
        finite = np.isfinite(pts_in[:, 0]) & np.isfinite(pts_in[:, 1]) & np.isfinite(pts_in[:, 2])
        pts = pts_in[finite]
        r_sq = pts[:, 0] * pts[:, 0] + pts[:, 1] * pts[:, 1] + pts[:, 2] * pts[:, 2]
        near_ok = r_sq >= (self.blind_min_m * self.blind_min_m)
        pts = pts[near_ok]
        r_all = np.sqrt(r_sq[near_ok])

        if len(pts) < 50:
            return CabinObservation(
                stamp=t_sec, valid_points=len(pts), r_p50=0.0, r_p95=0.0, r_max=0.0,
                far_ratio=0.0, far_ratio_fwd=0.0,
                is_cabin_frame=False, is_open_frame=False,
                cabin_closed_sec=self._cabin_sec, door_open_sec=self._open_sec,
                in_cabin_confirmed=self._cabin_sec >= self.cabin_confirm_sec,
                door_open_confirmed=self._open_sec >= self.door_open_confirm_sec,
            )

        R = np.asarray(DEFAULT_R_BL if R_bl is None else R_bl, dtype=np.float32)
        t = np.asarray(DEFAULT_T_BL if t_bl is None else t_bl, dtype=np.float32)
        pb_z = pts @ R[2] + t[2]
        z_mask = (pb_z >= self.z_base_min) & (pb_z <= self.z_base_max)
        if np.count_nonzero(z_mask) >= 50:
            r = r_all[z_mask]
            pts_band = pts[z_mask]
        else:
            r = r_all
            pts_band = pts

        # 单次百分位计算 + p99.8 抑制金属多径单点毛刺
        r_p50, r_p95, r_max_robust = (float(v) for v in np.percentile(r, [50.0, 95.0, 99.8]))
        far_mask = r > self.far_range_m
        far_ratio = float(np.mean(far_mask))

        pb_x = pts_band @ R[0] + t[0]
        fwd_mask = pb_x > 0.0
        if np.count_nonzero(fwd_mask) >= 50:
            far_ratio_fwd = float(np.mean(far_mask[fwd_mask]))
        else:
            far_ratio_fwd = far_ratio

        far_metric = max(far_ratio, far_ratio_fwd)

        is_cabin = (
            r_p95 < self.cabin_p95_max_m
            and r_max_robust < self.cabin_rmax_max_m
            and far_ratio < self.cabin_far_ratio_max
        )
        is_open = (
            r_p95 > self.door_open_p95_min_m
            or far_metric > self.door_open_far_ratio_min
        )

        # 仅在已连续累计 >1 帧后允许最多 1 帧毛刺容错；单帧来回抖动立即清零，杜绝双确认
        if is_cabin:
            self._cabin_sec += dt
            self._miss_cabin = 0
        else:
            self._miss_cabin += 1
            if self._miss_cabin >= 2 or self._cabin_sec <= dt + 1e-6:
                self._cabin_sec = 0.0

        if is_open:
            self._open_sec += dt
            self._miss_open = 0
        else:
            self._miss_open += 1
            if self._miss_open >= 2 or self._open_sec <= dt + 1e-6:
                self._open_sec = 0.0

        return CabinObservation(
            stamp=t_sec,
            valid_points=len(r),
            r_p50=r_p50,
            r_p95=r_p95,
            r_max=r_max_robust,
            far_ratio=far_ratio,
            far_ratio_fwd=far_ratio_fwd,
            is_cabin_frame=is_cabin,
            is_open_frame=is_open,
            cabin_closed_sec=self._cabin_sec,
            door_open_sec=self._open_sec,
            in_cabin_confirmed=self._cabin_sec >= self.cabin_confirm_sec,
            door_open_confirmed=self._open_sec >= self.door_open_confirm_sec,
        )


@dataclass
class ZuptResult:
    valid: bool
    duration_s: float
    sample_count: int
    dz_m: float
    dyaw_deg: float
    peak_v_mps: float
    v_end_raw_mps: float
    g_start_mps2: float
    g_end_mps2: float
    tilt_drift_deg: float
    saw_motion: bool
    note: str = ""


class ElevatorZuptEstimator:
    """纯 200 Hz IMU 乘梯 ZUPT 垂向位移与偏航估计器（无气压计/无联网）。"""

    def __init__(
        self,
        pre_buffer_sec: float = 4.0,
        static_acc_thresh_mps2: float = 0.18,
        static_gyro_std_thresh: float = 0.06,
        motion_acc_thresh_mps2: float = 0.30,
    ):
        self.pre_buffer_sec = float(pre_buffer_sec)
        self.static_acc_thresh_mps2 = float(static_acc_thresh_mps2)
        self.static_gyro_std_thresh = float(static_gyro_std_thresh)
        self.motion_acc_thresh_mps2 = float(motion_acc_thresh_mps2)

        self._pre_buf: deque = deque()  # (t, acc(3,), gyro(3,))
        self._active: bool = False
        self._samples: List[Tuple[float, np.ndarray, np.ndarray]] = []
        self._last_g_dir: Optional[np.ndarray] = None
        self._last_g_mag: float = 9.72
        self._last_bg: np.ndarray = np.zeros(3, dtype=np.float64)

        # 实时追踪状态（用于在线判断是否停梯）
        self._live_R: np.ndarray = np.eye(3, dtype=np.float64)
        self._live_last_t: Optional[float] = None
        self._live_last_gyro: Optional[np.ndarray] = None
        self._live_a_up_recent: deque = deque(maxlen=120)  # ~0.6s @ 200Hz
        self._live_v_est: float = 0.0
        self._live_dz_est: float = 0.0
        self._live_max_abs_a_smooth: float = 0.0

    @property
    def is_active(self) -> bool:
        return self._active

    def add_imu(self, t_sec: float, acc: np.ndarray, gyro: np.ndarray) -> None:
        acc_v = np.asarray(acc, dtype=np.float64)
        gyro_v = np.asarray(gyro, dtype=np.float64)
        if not (np.isfinite(acc_v).all() and np.isfinite(gyro_v).all()):
            return

        self._pre_buf.append((t_sec, acc_v, gyro_v))
        cutoff = t_sec - self.pre_buffer_sec
        while self._pre_buf and self._pre_buf[0][0] < cutoff:
            self._pre_buf.popleft()

        if not self._active:
            return

        self._samples.append((t_sec, acc_v, gyro_v))
        if self._live_last_t is not None and self._last_g_dir is not None:
            dt = t_sec - self._live_last_t
            if 0.0 < dt < 0.2:
                w_mid = 0.5 * (self._live_last_gyro + gyro_v) - self._last_bg
                self._live_R = self._live_R @ rodrigues(w_mid * dt)
                a_world = self._live_R @ acc_v
                a_up = float(np.dot(a_world, self._last_g_dir) - self._last_g_mag)
                self._live_a_up_recent.append(a_up)
                self._live_v_est += a_up * dt
                self._live_dz_est += self._live_v_est * dt
                if len(self._live_a_up_recent) >= 40:
                    smooth_a = abs(float(np.mean(list(self._live_a_up_recent)[-40:])))
                    if smooth_a > self._live_max_abs_a_smooth:
                        self._live_max_abs_a_smooth = smooth_a
        self._live_last_t = t_sec
        self._live_last_gyro = gyro_v

    def start_transit(self, include_pre_sec: float = 2.0) -> None:
        """进入 S3 乘梯时调用：吸收最近 include_pre_sec 秒静止前窗并初始化在线递推。"""
        self._active = True
        self._samples = []
        if self._pre_buf:
            t_now = self._pre_buf[-1][0]
            t_cut = t_now - include_pre_sec
            self._samples = [s for s in self._pre_buf if s[0] >= t_cut]

        g_dir, g_mag, bg = self._estimate_initial_baseline(self._samples)
        self._last_g_dir = g_dir
        self._last_g_mag = g_mag
        self._last_bg = bg

        self._live_R = np.eye(3, dtype=np.float64)
        self._live_last_t = self._samples[-1][0] if self._samples else None
        self._live_last_gyro = self._samples[-1][2] if self._samples else None
        self._live_a_up_recent.clear()
        self._live_v_est = 0.0
        self._live_dz_est = 0.0
        self._live_max_abs_a_smooth = 0.0

    def is_elevator_stopped(self) -> bool:
        """判断电梯当前是否已结束加减速制动（用于门开防误触）。"""
        if not self._active or len(self._live_a_up_recent) < 20:
            return True
        arr = np.asarray(self._live_a_up_recent, dtype=np.float64)
        mean_abs = abs(float(np.mean(arr[-60:]))) if len(arr) >= 60 else abs(float(np.mean(arr)))
        return mean_abs < self.static_acc_thresh_mps2

    def live_summary(self) -> Dict[str, Any]:
        return {
            "active": self._active,
            "samples": len(self._samples),
            "live_dz_m": round(self._live_dz_est, 2),
            "max_smooth_a_mps2": round(self._live_max_abs_a_smooth, 3),
            "elevator_stopped": self.is_elevator_stopped(),
        }

    def abort_transit(self) -> None:
        self._active = False
        self._samples = []
        self._live_a_up_recent.clear()

    def _estimate_initial_baseline(
        self, samples: List[Tuple[float, np.ndarray, np.ndarray]]
    ) -> Tuple[np.ndarray, float, np.ndarray]:
        if len(samples) < 20:
            # 默认雷达系 +Y 朝上
            return np.array([-0.086, 0.990, -0.110], dtype=np.float64), 9.72, np.zeros(3)

        accs = np.array([s[1] for s in samples], dtype=np.float64)
        gyros = np.array([s[2] for s in samples], dtype=np.float64)
        n = len(samples)

        # 在前 4 秒内滑窗寻找最安静的 0.5 秒（~100 帧）估计重力与陀螺零偏
        win = min(100, max(20, n // 3))
        search_end = min(n, max(win + 1, 800))
        best_score = 1e9
        best_slice = slice(0, win)
        for s in range(0, search_end - win + 1, 10):
            sl = slice(s, s + win)
            a_std = float(np.linalg.norm(accs[sl].std(axis=0)))
            w_std = float(np.linalg.norm(gyros[sl].std(axis=0)))
            score = a_std + 10.0 * w_std
            if score < best_score - 1e-6:
                best_score = score
                best_slice = sl

        g_vec = accs[best_slice].mean(axis=0)
        g_mag = float(np.linalg.norm(g_vec))
        if g_mag < 5.0:
            g_vec = np.array([-0.83, 9.63, -1.07], dtype=np.float64)
            g_mag = float(np.linalg.norm(g_vec))
        g_dir = g_vec / g_mag
        bg = gyros[best_slice].mean(axis=0) if best_score < 0.8 else np.zeros(3, dtype=np.float64)
        return g_dir, g_mag, bg

    def finalize_transit(self) -> ZuptResult:
        """电梯停稳开门时调用：执行全段 SO(3) 姿态递推 + 双向 ZUPT 零速修正二次积分。"""
        samples = list(self._samples)
        self._active = False
        self._samples = []
        self._live_a_up_recent.clear()

        if len(samples) < 60:
            return ZuptResult(
                valid=False, duration_s=0.0, sample_count=len(samples),
                dz_m=0.0, dyaw_deg=0.0, peak_v_mps=0.0, v_end_raw_mps=0.0,
                g_start_mps2=0.0, g_end_mps2=0.0, tilt_drift_deg=0.0,
                saw_motion=False, note="insufficient_imu_samples",
            )

        t = np.array([s[0] for s in samples], dtype=np.float64)
        accs = np.array([s[1] for s in samples], dtype=np.float64)
        gyros = np.array([s[2] for s in samples], dtype=np.float64)
        n = len(t)
        duration = float(t[-1] - t[0])
        if duration < 0.5:
            return ZuptResult(
                valid=False, duration_s=duration, sample_count=n,
                dz_m=0.0, dyaw_deg=0.0, peak_v_mps=0.0, v_end_raw_mps=0.0,
                g_start_mps2=0.0, g_end_mps2=0.0, tilt_drift_deg=0.0,
                saw_motion=False, note="duration_too_short",
            )

        # 1. 先定位起止加减速脉冲边界，确保静止窗绝不切入巡航段（防止长巡航+短停稳场景丢掉减速段），
        #    同时跳过首尾边缘脚步脉冲（仅当脉冲外侧确实存在静止窗时才以该脉冲为界）
        win = min(100, max(20, n // 8))
        g_ref = float(np.median(np.linalg.norm(accs, axis=1)))
        a_dev = np.linalg.norm(accs, axis=1) - g_ref
        k_pre = min(80, max(10, n // 20))
        a_dev_smooth = np.convolve(a_dev, np.ones(k_pre, dtype=np.float64) / k_pre, mode="same")
        pulse_thresh = max(0.20, 0.6 * self.motion_acc_thresh_mps2)
        pulse_idx = np.where(np.abs(a_dev_smooth) >= pulse_thresh)[0]

        bursts: List[Tuple[int, int]] = []
        if len(pulse_idx) > 0:
            gap_merge = max(20, win // 2)
            b_start = int(pulse_idx[0])
            b_prev = b_start
            for idx_val in pulse_idx[1:]:
                idx_i = int(idx_val)
                if idx_i - b_prev > gap_merge:
                    bursts.append((b_start, b_prev))
                    b_start = idx_i
                b_prev = idx_i
            bursts.append((b_start, b_prev))

        quiet_score_thresh = 0.8
        step = max(1, min(10, max(1, (n - win) // 4)))
        smear_tol = min(k_pre // 2, win // 3)

        def _win_score(i: int) -> float:
            sl = slice(i, i + win)
            return float(
                np.linalg.norm(accs[sl].std(axis=0))
                + 10.0 * np.linalg.norm(gyros[sl].std(axis=0))
            )

        def _is_quiet_win(i: int, sc: float) -> bool:
            if sc >= quiet_score_thresh:
                return False
            return float(np.mean(np.abs(a_dev_smooth[i:i + win]))) < pulse_thresh

        head_search_max = min(n - win, max(win + 1, min(int(n * 0.25), 800)))
        head_cands = list(range(0, head_search_max, step))
        if not head_cands:
            head_cands = [0]
        head_scores = {i: _win_score(i) for i in head_cands}

        head_limit = head_search_max
        for b_start, _b_end in bursts:
            if b_start >= head_search_max + win:
                break
            pre_cands = [i for i in head_cands if i + win <= b_start + smear_tol]
            if any(_is_quiet_win(i, head_scores[i]) for i in pre_cands):
                head_limit = min(head_search_max, max(1, b_start + smear_tol - win + 1))
                break

        best_s_idx, best_s_score = head_cands[0], 1e9
        for i in head_cands:
            if i >= head_limit:
                break
            sc = head_scores[i]
            if sc < best_s_score - 1e-6:
                best_s_score = sc
                best_s_idx = i

        tail_search_min = min(n - win, max(best_s_idx + win, max(int(n * 0.75), n - 800)))
        tail_cands = list(range(n - win, tail_search_min - 1, -step))
        if not tail_cands:
            tail_cands = [max(0, n - win)]
        tail_scores = {i: _win_score(i) for i in tail_cands}

        tail_start = tail_search_min
        for _b_start, b_end in reversed(bursts):
            if b_end < tail_search_min:
                break
            post_cands = [i for i in tail_cands if i >= b_end + 1 - smear_tol]
            if any(_is_quiet_win(i, tail_scores[i]) for i in post_cands):
                tail_start = min(n - win, max(tail_search_min, b_end + 1 - smear_tol))
                break

        best_e_idx, best_e_score = tail_cands[0], 1e9
        for i in tail_cands:
            if i < tail_start:
                break
            sc = tail_scores[i]
            if sc < best_e_score - 1e-6:
                best_e_score = sc
                best_e_idx = i

        g_start_vec = accs[best_s_idx:best_s_idx + win].mean(axis=0)
        g_start_mag = float(np.linalg.norm(g_start_vec))
        u0 = g_start_vec / max(g_start_mag, 1e-6)
        bg = (gyros[best_s_idx:best_s_idx + win].mean(axis=0)
              if best_s_score < 0.8 else np.zeros(3, dtype=np.float64))

        # 2. 从起点静止窗中心到终点静止窗中心进行 SO(3) 中值积分
        i0 = best_s_idx + win // 2
        i1 = min(n - 1, best_e_idx + win // 2)
        if i1 <= i0 + 20:
            i0, i1 = 0, n - 1

        ts = t[i0:i1 + 1]
        ac = accs[i0:i1 + 1]
        gy = gyros[i0:i1 + 1]
        m = len(ts)

        R = np.eye(3, dtype=np.float64)
        a_up = np.zeros(m, dtype=np.float64)
        dyaw_rad = 0.0
        a_up[0] = float(np.dot(ac[0], u0) - g_start_mag)

        for k in range(1, m):
            dt = float(ts[k] - ts[k - 1])
            if dt <= 0.0 or dt > 0.2:
                a_up[k] = a_up[k - 1]
                continue
            w_mid = 0.5 * (gy[k - 1] + gy[k]) - bg
            R = R @ rodrigues(w_mid * dt)
            # 绕世界重力轴（u0）的偏航角增量
            dyaw_rad += float(np.dot(R @ w_mid, u0)) * dt
            a_world = R @ ac[k]
            a_up[k] = float(np.dot(a_world, u0) - g_start_mag)

        # 检查终点重力与倾斜漂移
        g_end_body = accs[best_e_idx:best_e_idx + win].mean(axis=0)
        g_end_world = R @ g_end_body
        g_end_mag = float(np.linalg.norm(g_end_world))
        cos_tilt = float(np.clip(np.dot(g_end_world / max(g_end_mag, 1e-6), u0), -1.0, 1.0))
        tilt_drift_deg = math.degrees(math.acos(cos_tilt))

        # 3. 用 0.4s 滑动平均检测是否真实发生垂直加减速（排除步态高频抖动）
        k_smooth = min(80, max(10, m // 10))
        kernel = np.ones(k_smooth, dtype=np.float64) / k_smooth
        a_smooth = np.convolve(a_up, kernel, mode="same")
        saw_motion = bool(np.max(np.abs(a_smooth)) >= self.motion_acc_thresh_mps2)

        # 4. ZUPT 零速线性去偏（强制 v(t_start)=0 且 v(t_end)=0）+ 二次梯形积分
        dts = np.diff(ts)
        dts = np.clip(dts, 0.0, 0.2)
        total_t = float(np.sum(dts))
        if total_t <= 0.1:
            return ZuptResult(
                valid=False, duration_s=total_t, sample_count=m,
                dz_m=0.0, dyaw_deg=math.degrees(dyaw_rad), peak_v_mps=0.0,
                v_end_raw_mps=0.0, g_start_mps2=g_start_mag, g_end_mps2=g_end_mag,
                tilt_drift_deg=tilt_drift_deg, saw_motion=saw_motion, note="zero_dt",
            )

        v_raw = np.concatenate([[0.0], np.cumsum(0.5 * (a_up[:-1] + a_up[1:]) * dts)])
        v_end_raw = float(v_raw[-1])
        a_bias = v_end_raw / total_t
        a_corr = a_up - a_bias
        v_corr = np.concatenate([[0.0], np.cumsum(0.5 * (a_corr[:-1] + a_corr[1:]) * dts)])
        dz_m = float(np.sum(0.5 * (v_corr[:-1] + v_corr[1:]) * dts))
        peak_v = float(v_corr[int(np.argmax(np.abs(v_corr)))])

        return ZuptResult(
            valid=True,
            duration_s=total_t,
            sample_count=m,
            dz_m=dz_m,
            dyaw_deg=math.degrees(dyaw_rad),
            peak_v_mps=peak_v,
            v_end_raw_mps=v_end_raw,
            g_start_mps2=g_start_mag,
            g_end_mps2=g_end_mag,
            tilt_drift_deg=tilt_drift_deg,
            saw_motion=saw_motion,
            note="ok",
        )


def rank_candidate_floors(
    current_floor_id: str,
    dz_m: float,
    saw_motion: bool,
    floors: Dict[str, Dict[str, Any]],
    max_err_m: float = 2.5,
) -> List[Tuple[str, float]]:
    """根据当前楼层高程 + ZUPT ΔZ 输出有序候选楼层列表 [(floor_id, elev_err_m), ...]。"""
    if current_floor_id not in floors:
        return [(fid, 0.0) for fid in floors.keys()]

    z_curr = float(floors[current_floor_id].get("elevation_m", 0.0))
    z_pred = z_curr + dz_m

    scored: List[Tuple[str, float]] = []
    for fid, cfg in floors.items():
        zf = float(cfg.get("elevation_m", 0.0))
        err = abs(zf - z_pred)
        scored.append((fid, err))
    scored.sort(key=lambda item: item[1])

    # 未检测到明显垂向加减速且位移极小：优先原楼层（防中途误关门重开）
    if (not saw_motion) and abs(dz_m) < 1.2:
        others = [it for it in scored if it[0] != current_floor_id and it[1] <= max_err_m]
        return [(current_floor_id, abs(dz_m))] + others

    filtered = [it for it in scored if it[1] <= max_err_m]
    if not filtered:
        # 兜底返回最近的 2 层
        filtered = scored[:2]
    # 确保原楼层在备选末尾防误判
    if all(it[0] != current_floor_id for it in filtered):
        filtered.append((current_floor_id, abs(dz_m)))
    return filtered


@dataclass
class ExitControlOutput:
    status: str  # MOVING | WAIT_OBSTACLE | EXIT_DONE | DOOR_RECLOSED | TIMEOUT
    vx: float
    vy: float
    wz: float
    traveled_m: float
    front_clear_m: float
    left_clear_m: float
    right_clear_m: float
    gap_yaw_rad: float
    reason: str = ""


class ElevatorExitNavigator:
    """纯局部 3D-LiDAR 反应式避障出梯控制器（无需全局定位即可安全驶出轿厢至电梯厅）。

    特性：
    - 在 base_link 高度带 [z_obs_min, z_obs_max] 内滤除机身点云；
    - 实时扫描前方 ±60° 扇区寻找最宽可通行门缝，对准门缝中心避免刮门框；
    - 两侧距离居中（vy）+ 前方线性减速与紧急刹停（行人/障碍暂停等待，障碍离开后自动继续）；
    - 双重完成条件：走出 target_exit_dist_m（默认 2.0 m），或已脱离轿厢（>= min_exit_dist_m）
      且前方遇电梯厅对面墙体（<= front_wall_done_dist_m）立即停稳；
    - 未脱离门框前若门重新关闭则立即急停并上报 DOOR_RECLOSED。
    """

    def __init__(
        self,
        target_exit_dist_m: float = 2.00,
        min_exit_dist_m: float = 1.50,
        cruise_vx_mps: float = 0.28,
        min_vx_mps: float = 0.10,
        max_vy_mps: float = 0.12,
        max_wz_radps: float = 0.35,
        emergency_stop_dist_m: float = 0.72,
        front_slow_dist_m: float = 1.35,
        front_wall_done_dist_m: float = 0.95,
        side_safe_dist_m: float = 0.55,
        exit_timeout_sec: float = 22.0,
        door_reclose_abort_dist_m: float = 0.80,
        z_obs_min: float = 0.08,
        z_obs_max: float = 1.45,
        blind_min_m: float = 0.45,
        robot_radius_m: float = 0.52,
        body_half_x: float = 0.40,
        body_half_y: float = 0.25,
        corridor_half_y: float = 0.34,
        min_obstacle_pts: int = 5,
        gap_pass_range_m: float = 1.50,
        min_door_gap_width_m: float = 0.65,
    ):
        self.target_exit_dist_m = float(target_exit_dist_m)
        self.min_exit_dist_m = float(min_exit_dist_m)
        self.cruise_vx_mps = float(cruise_vx_mps)
        self.min_vx_mps = float(min_vx_mps)
        self.max_vy_mps = float(max_vy_mps)
        self.max_wz_radps = float(max_wz_radps)
        self.emergency_stop_dist_m = float(emergency_stop_dist_m)
        self.front_slow_dist_m = float(front_slow_dist_m)
        self.front_wall_done_dist_m = float(front_wall_done_dist_m)
        self.side_safe_dist_m = float(side_safe_dist_m)
        self.exit_timeout_sec = float(exit_timeout_sec)
        self.door_reclose_abort_dist_m = float(door_reclose_abort_dist_m)
        self.z_obs_min = float(z_obs_min)
        self.z_obs_max = float(z_obs_max)
        self.blind_min_m = float(blind_min_m)
        self.robot_radius_m = float(robot_radius_m)
        self.body_half_x = float(body_half_x)
        self.body_half_y = float(body_half_y)
        self.corridor_half_y = float(corridor_half_y)
        self.min_obstacle_pts = int(min_obstacle_pts)
        self.gap_pass_range_m = float(gap_pass_range_m)
        self.min_door_gap_width_m = float(min_door_gap_width_m)

        self._start_t: Optional[float] = None
        self._last_t: Optional[float] = None
        self._last_vx: float = 0.0
        self.traveled_m: float = 0.0

    def reset(self) -> None:
        self._start_t = None
        self._last_t = None
        self._last_vx = 0.0
        self.traveled_m = 0.0

    def _compute_front_gap(self, pb: np.ndarray) -> Tuple[float, float]:
        """在前方 ±60°（每 3° 一格）寻找最宽可通行门缝，返回 (gap_yaw_rad, gap_width_m)。"""
        n_bins = 40
        half_fov = math.radians(60.0)
        bin_w = (2.0 * half_fov) / n_bins
        bin_ranges = np.full(n_bins, 10.0, dtype=np.float32)

        fwd = pb[pb[:, 0] > 0.20]
        if len(fwd) > 0:
            ang = np.arctan2(fwd[:, 1], fwd[:, 0])
            in_fov = (ang >= -half_fov) & (ang < half_fov)
            if np.any(in_fov):
                ang_f = ang[in_fov]
                rng_f = np.hypot(fwd[in_fov, 0], fwd[in_fov, 1])
                bidx = np.clip(((ang_f + half_fov) / bin_w).astype(np.int32), 0, n_bins - 1)
                for b in range(n_bins):
                    sel = rng_f[bidx == b]
                    if len(sel) >= 2:
                        bin_ranges[b] = float(np.percentile(sel, 10.0))

        passable = bin_ranges > self.gap_pass_range_m
        best_start = -1
        best_len = 0
        best_center_dist = 1e9
        i = 0
        while i < n_bins:
            if not passable[i]:
                i += 1
                continue
            j = i
            while j < n_bins and passable[j]:
                j += 1
            run_len = j - i
            center_ang = -half_fov + (i + j) * 0.5 * bin_w
            cdist = abs(center_ang)
            if run_len > best_len or (run_len == best_len and cdist < best_center_dist):
                best_start = i
                best_len = run_len
                best_center_dist = cdist
            i = j

        if best_len <= 0:
            return 0.0, 0.0
        center_ang = -half_fov + (best_start + 0.5 * best_len) * bin_w
        gap_yaw = max(-0.60, min(0.60, float(center_ang)))
        gap_width_m = float(best_len * bin_w * 1.2)
        return gap_yaw, gap_width_m

    def step(
        self,
        t_sec: float,
        xyz_lidar: np.ndarray,
        is_cabin_frame: bool = False,
        R_bl: Optional[np.ndarray] = None,
        t_bl: Optional[np.ndarray] = None,
    ) -> ExitControlOutput:
        if self._start_t is None:
            self._start_t = float(t_sec)
        dt = 0.0
        if self._last_t is not None:
            raw_dt = float(t_sec) - self._last_t
            if raw_dt > 0.0:
                dt = min(0.25, raw_dt)
        if self._last_t is None or t_sec > self._last_t:
            self._last_t = float(t_sec)

        self.traveled_m += max(0.0, self._last_vx) * dt
        elapsed_s = max(0.0, float(t_sec) - self._start_t)

        def _finish(status: str, vx: float, vy: float, wz: float, fc: float, lc: float, rc: float, gy: float, reason: str):
            self._last_vx = float(vx)
            return ExitControlOutput(
                status=status,
                vx=float(vx),
                vy=float(vy),
                wz=float(wz),
                traveled_m=float(self.traveled_m),
                front_clear_m=float(fc),
                left_clear_m=float(lc),
                right_clear_m=float(rc),
                gap_yaw_rad=float(gy),
                reason=reason,
            )

        if elapsed_s >= self.exit_timeout_sec:
            return _finish("TIMEOUT", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, "出梯超时")

        if is_cabin_frame and self.traveled_m < self.door_reclose_abort_dist_m and elapsed_s >= 0.3:
            return _finish("DOOR_RECLOSED", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, "轿厢重新封闭")

        if xyz_lidar.size == 0:
            return _finish("WAIT_OBSTACLE", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, "空点云安全等待")

        pts_in = np.asarray(xyz_lidar, dtype=np.float32)
        finite = np.isfinite(pts_in[:, 0]) & np.isfinite(pts_in[:, 1]) & np.isfinite(pts_in[:, 2])
        pts = pts_in[finite]
        if len(pts) == 0:
            return _finish("WAIT_OBSTACLE", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, "无效点云安全等待")

        # 剔除雷达盲区回波（Hesai JT128 护罩近距点 r_lidar < 0.45m）
        r_lidar_sq = pts[:, 0] * pts[:, 0] + pts[:, 1] * pts[:, 1] + pts[:, 2] * pts[:, 2]
        pts = pts[r_lidar_sq >= (self.blind_min_m * self.blind_min_m)]
        if len(pts) == 0:
            return _finish("WAIT_OBSTACLE", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, "盲区过滤后无点云")

        R = np.asarray(DEFAULT_R_BL if R_bl is None else R_bl, dtype=np.float32)
        t = np.asarray(DEFAULT_T_BL if t_bl is None else t_bl, dtype=np.float32)
        pb = pts @ R.T + t

        in_z = (pb[:, 2] >= self.z_obs_min) & (pb[:, 2] <= self.z_obs_max)
        r_xy_sq = pb[:, 0] * pb[:, 0] + pb[:, 1] * pb[:, 1]
        not_body = (
            (r_xy_sq > (self.robot_radius_m * self.robot_radius_m))
            & (~((np.abs(pb[:, 0]) <= self.body_half_x) & (np.abs(pb[:, 1]) <= self.body_half_y)))
        )
        obs = pb[in_z & not_body]

        # 前方走廊安全距
        front_mask = (obs[:, 0] > 0.35) & (np.abs(obs[:, 1]) <= self.corridor_half_y)
        if np.count_nonzero(front_mask) >= self.min_obstacle_pts:
            front_clear = float(np.percentile(obs[front_mask, 0], 5.0))
        else:
            front_clear = 10.0

        # 左右侧向安全距
        side_x = (obs[:, 0] >= 0.0) & (obs[:, 0] <= 1.40)
        left_mask = side_x & (obs[:, 1] >= 0.26) & (obs[:, 1] <= 1.10)
        right_mask = side_x & (obs[:, 1] <= -0.26) & (obs[:, 1] >= -1.10)
        left_clear = float(np.percentile(obs[left_mask, 1], 10.0)) if np.count_nonzero(left_mask) >= self.min_obstacle_pts else 1.50
        right_clear = float(np.percentile(-obs[right_mask, 1], 10.0)) if np.count_nonzero(right_mask) >= self.min_obstacle_pts else 1.50

        gap_yaw, gap_width = self._compute_front_gap(obs)

        # 完成判据 1：走满目标出梯距离
        if self.traveled_m >= self.target_exit_dist_m:
            return _finish("EXIT_DONE", 0.0, 0.0, 0.0, front_clear, left_clear, right_clear, gap_yaw, "已达目标出梯距离")

        # 完成判据 2：已完全脱离轿厢且遇电梯厅对面墙体
        if self.traveled_m >= self.min_exit_dist_m and front_clear <= self.front_wall_done_dist_m:
            return _finish("EXIT_DONE", 0.0, 0.0, 0.0, front_clear, left_clear, right_clear, gap_yaw, "已出梯并遇前方厅墙停稳")

        # 正前方紧急障碍物刹停等待（行人/推车等动态障碍，清障后自动继续）
        if front_clear <= self.emergency_stop_dist_m:
            return _finish("WAIT_OBSTACLE", 0.0, 0.0, 0.0, front_clear, left_clear, right_clear, gap_yaw, "前方障碍刹停等待")

        # 门缝宽度不足（如门口有行人半遮挡/门尚未完全打开）：安全暂停等待，而非误判关门
        if self.traveled_m < self.door_reclose_abort_dist_m and elapsed_s >= 0.3 and gap_width < self.min_door_gap_width_m:
            return _finish("WAIT_OBSTACLE", 0.0, 0.0, 0.0, front_clear, left_clear, right_clear, gap_yaw, "门缝偏窄暂停等待")

        # 反应式前向速度（减速区线性降速 + 转向限速）
        if front_clear >= self.front_slow_dist_m:
            vx = self.cruise_vx_mps
        else:
            span = max(0.05, self.front_slow_dist_m - self.emergency_stop_dist_m)
            alpha = max(0.0, min(1.0, (front_clear - self.emergency_stop_dist_m) / span))
            vx = self.min_vx_mps + alpha * (self.cruise_vx_mps - self.min_vx_mps)
        vx *= max(0.4, math.cos(gap_yaw))

        # 侧向门框居中与近侧障碍推离
        vy = 0.0
        if left_clear < self.side_safe_dist_m or right_clear < self.side_safe_dist_m:
            vy = 0.45 * (left_clear - right_clear)
            vy = max(-self.max_vy_mps, min(self.max_vy_mps, vy))

        # 航向对准最宽门缝中心 + 轻度远离近侧墙
        wz = 0.90 * gap_yaw + 0.30 * vy
        wz = max(-self.max_wz_radps, min(self.max_wz_radps, wz))

        return _finish("MOVING", vx, vy, wz, front_clear, left_clear, right_clear, gap_yaw, "避障出梯中")
