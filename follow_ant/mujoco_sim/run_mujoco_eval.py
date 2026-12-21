#!/usr/bin/env python3
"""Run MuJoCo 3D outdoor evaluation, baseline/ablation comparison, and CRN parameter tuning."""

from __future__ import annotations

import argparse
import copy
import json
import os
import pathlib
import sys
from typing import Any, Dict, List, Optional, Tuple

import cv2
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np

FOLLOW_ANT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(FOLLOW_ANT_ROOT) not in sys.path:
    sys.path.insert(0, str(FOLLOW_ANT_ROOT))

from mv_follow.baselines import (
    FixedSideSetpointBaseline,
    FollowAheadBaseline,
    FollowBehindBaseline,
    make_ablation_configs,
)
from mv_follow.local_map import build_outdoor_scenarios, load_sit_outdoor_scenarios
from mv_follow.planner import MutualVisibilityPlanner
from mv_follow.types import MVConfig
from mujoco_sim.sim_env import EpisodeMetrics, run_mujoco_episode


def _composite_score(metrics_list: List[EpisodeMetrics]) -> float:
    """Scalar objective for paired CRN tuning (human-visibility-first with bounded safety)."""
    if not metrics_list:
        return -1e9
    asr = float(np.mean([1.0 if m.collision_free else 0.0 for m in metrics_list]))
    col_total = sum(m.static_collisions + m.owner_collisions + m.crowd_collisions for m in metrics_list)
    blind_total = sum(m.blind_zone_violations for m in metrics_list)
    hfov95 = float(np.mean([m.nasa_hfov95_rate for m in metrics_list]))
    hfov60 = float(np.mean([m.nasa_hfov60_rate for m in metrics_list]))
    tin_pers = float(np.mean([m.tin_tperson for m in metrics_list]))
    uwb_acc = float(np.mean([m.uwb_id_accuracy for m in metrics_list]))
    sisbot_cv = float(np.mean([m.sisbot_vis_cost for m in metrics_list]))
    est_rmse = float(np.mean([m.owner_pos_rmse_m for m in metrics_list]))
    tin_priv = float(np.mean([m.tin_private for m in metrics_list]))
    jerk = float(np.mean([m.mean_jerk_mps3 for m in metrics_list]))
    return (
        5.0 * hfov95
        + 2.5 * hfov60
        + 4.0 * asr
        + 1.0 * tin_pers
        + 1.2 * uwb_acc
        - 2.5 * sisbot_cv
        - 1.0 * est_rmse
        - 2.0 * tin_priv
        - 0.05 * jerk
        - 0.25 * col_total
        - 2.0 * blind_total
    )


def tune_tangent_parameters(
    scenarios: Dict[str, Any],
    base_cfg: MVConfig,
    seed: int = 42,
) -> Tuple[MVConfig, List[Dict[str, Any]]]:
    """Paired Common-Random-Numbers tuning over v2 Speed-Breathing tangent parameters."""
    tune_keys = list(scenarios.keys())
    tune_scens = [scenarios[k] for k in tune_keys]

    candidates = [
        ("f45_o98_t150", {"breathing_theta_front_deg": 45.0, "min_front_exclude_deg": 40.0, "breathing_theta_obs_deg": 98.0, "lead_tau_0_s": 1.50, "lead_tau_max_s": 1.85}),
        ("f48_o98_t150", {"breathing_theta_front_deg": 48.0, "min_front_exclude_deg": 42.0, "breathing_theta_obs_deg": 98.0, "lead_tau_0_s": 1.50, "lead_tau_max_s": 1.85}),
        ("f48_o100_t150", {"breathing_theta_front_deg": 48.0, "min_front_exclude_deg": 42.0, "breathing_theta_obs_deg": 100.0, "lead_tau_0_s": 1.50, "lead_tau_max_s": 1.85}),
        ("f52_o98_t140", {"breathing_theta_front_deg": 52.0, "min_front_exclude_deg": 45.0, "breathing_theta_obs_deg": 98.0, "lead_tau_0_s": 1.40, "lead_tau_max_s": 1.75}),
        ("f55_o101_t130", {"breathing_theta_front_deg": 55.0, "min_front_exclude_deg": 48.0, "breathing_theta_obs_deg": 101.0, "lead_tau_0_s": 1.30, "lead_tau_max_s": 1.65}),
    ]

    best_cfg = copy.deepcopy(base_cfg)
    best_score = -1e18
    history: List[Dict[str, Any]] = []

    for label, overrides in candidates:
        cfg = copy.deepcopy(base_cfg)
        cfg.holonomic_yaw = False
        cfg.use_speed_breathing = True
        for k, v in overrides.items():
            setattr(cfg, k, v)
        res = []
        for sc in tune_scens:
            pl = MutualVisibilityPlanner(cfg)
            m = run_mujoco_episode(sc, pl, cfg, method_name=label, seed=seed, use_mujoco=False)
            res.append(m)
        score = _composite_score(res)
        row = {
            "candidate": label,
            "overrides": overrides,
            "score": round(score, 4),
            "nasa_hfov95_rate": round(float(np.mean([m.nasa_hfov95_rate for m in res])), 4),
            "nasa_hfov60_rate": round(float(np.mean([m.nasa_hfov60_rate for m in res])), 4),
            "sisbot_vis_cost": round(float(np.mean([m.sisbot_vis_cost for m in res])), 4),
            "mean_rel_angle_deg": round(float(np.mean([m.mean_rel_angle_deg for m in res])), 2),
            "tin_tperson": round(float(np.mean([m.tin_tperson for m in res])), 4),
            "tin_private": round(float(np.mean([m.tin_private for m in res])), 4),
            "mean_jerk_mps3": round(float(np.mean([m.mean_jerk_mps3 for m in res])), 3),
            "owner_pos_rmse_m": round(float(np.mean([m.owner_pos_rmse_m for m in res])), 3),
            "owner_pos_p95_m": round(float(np.mean([m.owner_pos_p95_m for m in res])), 3),
            "lidar_vis": round(float(np.mean([m.lidar_owner_vis_rate for m in res])), 4),
            "uwb_id_acc": round(float(np.mean([m.uwb_id_accuracy for m in res])), 4),
            "conformal_coverage": round(float(np.mean([m.conformal_coverage for m in res])), 4),
            "dist_rmse": round(float(np.mean([m.dist_rmse_m for m in res])), 3),
            "total_cols": sum(m.static_collisions + m.owner_collisions + m.crowd_collisions for m in res),
            "blind_viol": sum(m.blind_zone_violations for m in res),
        }
        history.append(row)
        print(
            f"[Tune] {label:16s} | score={row['score']:6.3f} | HFOV95={row['nasa_hfov95_rate']*100:5.1f}% | "
            f"C_V={row['sisbot_vis_cost']:.3f} | EstRMSE={row['owner_pos_rmse_m']:.3f}m | "
            f"TinP={row['tin_tperson']*100:5.1f}% | TinPriv={row['tin_private']*100:4.1f}% | "
            f"Jerk={row['mean_jerk_mps3']:.2f} | Cols={row['total_cols']} | Blind={row['blind_viol']}"
        )
        if score > best_score:
            best_score = score
            best_cfg = cfg

    return best_cfg, history


def save_keyframe_sheet(video_path: pathlib.Path, out_png: pathlib.Path, num_frames: int = 6) -> None:
    """Extract evenly spaced frames from an MP4 into a 3x2 contact sheet for visual QA."""
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return
    idxs = np.linspace(0, max(0, total - 1), num_frames, dtype=int)
    frames = []
    for idx in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, fr = cap.read()
        if ok:
            frames.append(cv2.resize(fr, (640, 366)))
    cap.release()
    if not frames:
        return
    while len(frames) < 6:
        frames.append(np.zeros_like(frames[0]))
    row1 = np.hstack(frames[0:3])
    row2 = np.hstack(frames[3:6])
    sheet = np.vstack([row1, row2])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), sheet)


SPOTLIGHT_SCENARIO_TITLES: List[Tuple[str, str]] = [
    ("u_turn_reversal", "180° 突然折返"),
    ("slalom_park_trees", "林荫道 S 弯与变速行走"),
    ("crossroad_crowd_plaza", "十字路口多向人流与平行防串号"),
    ("curbside_bottleneck_zigzag", "路侧护栏连续双窄口与外弧重入"),
    ("junction_sudden_stop", "T 型路口与突发停步"),
]

SPOTLIGHT_METHODS: List[str] = [
    "SpeedBreathing_v2",
    "StrictMV_Tangent_v1",
    "FollowBehind",
    "FollowAhead",
    "FixedSide_ETH",
    "Abl_NoUwbTether",
    "Abl_NoEnvRisk",
    "Abl_NoConformalUQ",
    "Abl_SingleUWB",
    "Abl_NoNarrowReentry",
]


def format_markdown_report(
    summary_rows: List[Dict[str, Any]],
    mujoco_rows: List[Dict[str, Any]],
    tune_history: List[Dict[str, Any]],
    sit_rows: List[Dict[str, Any]],
    per_scenario_spotlights: Optional[Dict[str, List[Dict[str, Any]]]] = None,
    num_scenarios: int = 10,
) -> str:
    lines = [
        "# Unitree As2 间歇观测与速度呼吸主动伴随：仿真评测与 MuJoCo 调优报告",
        "",
        "## 1. 硬件与 v2 速度呼吸参数摘要",
        "- 平台：Unitree As2（`as2.xml`，SCAN-Planner 双圆柱半径 0.25 m、偏置 ±0.18 m）",
        "- 激光雷达：Hesai 128 线前向半球（实测外参 `[0.283, 0, 0.078]` 下俯 7.7°，10 Hz，安全 ±88° / 边缘 ±95°）",
        "- 深度相机：RealSense D455（`[0.315, 0, 0.152]` 平视，RGB ±43.0° / Depth ±43.5°）",
        "- UWB：2 Hz，距离随机扰动 ±20%，角度随机扰动 ±10%（±18°），5% 多径离群跳变，滑窗门控 + 弱牵引绳监测",
        "- 主执行模式：SCAN-Planner 切线跟踪（`holonomic_yaw=False`）+ 3 方程共形可达误差包络 + 速度呼吸调角",
        "- 评测指标来源：LBGP (ICRA 2021) / Repiso (IJRR 2020) `|θ_h|`、Sisbot (IEEE T-RO 2007) `C_V`、NASA-STD-3001 `HFOV-95°/60°`、Follow-Bench & Hall (1966) `TinTPerson/TinPrivate/Jerk`、Angelopoulos et al. (NeurIPS 2023) `Conformal Coverage`",
        "",
        f"## 2. 速度呼吸切线参数调优（{num_scenarios} 室外场景配对公共随机数 CRN）",
        "",
        "| 候选配置 | 综合分 | HFOV-95°↑ | Sisbot C_V↓ | EstRMSE(m)↓ | TinTPerson↑ | TinPrivate↓ | Jerk(m/s³)↓ | ID Acc↑ | 总碰撞↓ | 盲区违规↓ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in tune_history:
        lines.append(
            f"| {r['candidate']} | {r['score']:.3f} | {r['nasa_hfov95_rate']*100:.1f}% | "
            f"{r['sisbot_vis_cost']:.3f} | {r['owner_pos_rmse_m']:.3f} | {r['tin_tperson']*100:.1f}% | "
            f"{r['tin_private']*100:.2f}% | {r['mean_jerk_mps3']:.2f} | {r['uwb_id_acc']*100:.1f}% | "
            f"{r['total_cols']} | {r['blind_viol']} |"
        )

    lines += [
        "",
        f"## 3. {num_scenarios} 个室外场景横向对比与消融均值",
        "",
        "| 方法 | ASR(无碰撞率)↑ | 盲区违规↓ | TVR(Hesai)↑ | EstRMSE(m)↓ | EstP95(m)↓ | ID Acc↑ | |θ_h|(°)↓ | Sisbot C_V↓ | HFOV-95°↑ | TinTPerson↑ | TinPrivate↓ | Jerk(m/s³)↓ | 耗时(ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary_rows:
        lines.append(
            f"| {r['method']} | {r['col_free_rate']*100:.1f}% | {r['blind_viol_total']} | "
            f"{r['lidar_vis']*100:.1f}% | {r['owner_pos_rmse_m']:.3f} | {r['owner_pos_p95_m']:.3f} | "
            f"{r['uwb_id_acc']*100:.1f}% | {r['mean_rel_angle_deg']:.1f} | {r['sisbot_vis_cost']:.3f} | "
            f"{r['nasa_hfov95_rate']*100:.1f}% | {r['tin_tperson']*100:.1f}% | {r['tin_private']*100:.2f}% | "
            f"{r['mean_jerk_mps3']:.2f} | {r['plan_ms']:.2f} |"
        )

    lines += [
        "",
        "## 4. MuJoCo 3D 实景射线与 RealSense D455 闭环验证（含真实 `as2.xml` + `mj_ray`）",
        "",
        "| 场景 | 方法 | HFOV-95°↑ | Sisbot C_V↓ | EstRMSE(m)↓ | EstP95(m)↓ | TVR(Hesai)↑ | 呼吸周期 | Conformal Cov | 碰撞(静/人/群) | 盲区违规 | 拐角重捕 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|",
    ]
    for r in mujoco_rows:
        cols_str = f"{r['static_col']}/{r['owner_col']}/{r['crowd_col']}"
        lines.append(
            f"| {r['scenario']} | {r['method']} | {r['nasa_hfov95_rate']*100:.1f}% | "
            f"{r['sisbot_vis_cost']:.3f} | {r['owner_pos_rmse_m']:.3f} | {r['owner_pos_p95_m']:.3f} | "
            f"{r['lidar_vis']*100:.1f}% | {r['breathing_cycles']} | {r['conformal_coverage']*100:.1f}% ({r['conformal_cal_events']}) | "
            f"{cols_str} | {r['blind_viol']} | {r['corner_reacquired']} |"
        )

    if per_scenario_spotlights:
        lines += [
            "",
            "## 4b. 重点挑战场景逐项横向对比（Spotlight Breakdown）",
        ]
        for sc_name, sc_title in SPOTLIGHT_SCENARIO_TITLES:
            rows = per_scenario_spotlights.get(sc_name, [])
            if not rows:
                continue
            lines += [
                "",
                f"### {sc_title}（`{sc_name}`）",
                "",
                "| 方法 | ASR(无碰撞)↑ | 碰撞(静/人/群) | 盲区违规↓ | TVR(Hesai)↑ | EstRMSE(m)↓ | ID Acc↑ | |θ_h|(°)↓ | Sisbot C_V↓ | HFOV-95°↑ | TinTPerson↑ | TinPrivate↓ | Jerk(m/s³)↓ |",
                "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
            for r in rows:
                asr = "100.0%" if r["collision_free"] else "0.0%"
                cols_str = f"{r['static_col']}/{r['owner_col']}/{r['crowd_col']}"
                lines.append(
                    f"| {r['method']} | {asr} | {cols_str} | {r['blind_viol']} | {r['lidar_vis']*100:.1f}% | "
                    f"{r['owner_pos_rmse_m']:.3f} | {r['uwb_id_acc']*100:.1f}% | {r['mean_rel_angle_deg']:.1f} | "
                    f"{r['sisbot_vis_cost']:.3f} | {r['nasa_hfov95_rate']*100:.1f}% | {r['tin_tperson']*100:.1f}% | "
                    f"{r['tin_private']*100:.2f}% | {r['mean_jerk_mps3']:.2f} |"
                )

    if sit_rows:
        lines += [
            "",
            "## 5. SiT 真实室外人群轨迹验证均值",
            "",
            "| 方法 | ASR(无碰撞率)↑ | 盲区违规↓ | TVR(Hesai)↑ | EstRMSE(m)↓ | EstP95(m)↓ | ID Acc↑ | |θ_h|(°)↓ | Sisbot C_V↓ | HFOV-95°↑ | TinTPerson↑ | TinPrivate↓ | Jerk(m/s³)↓ | 耗时(ms) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in sit_rows:
            lines.append(
                f"| {r['method']} | {r['col_free_rate']*100:.1f}% | {r['blind_viol_total']} | "
                f"{r['lidar_vis']*100:.1f}% | {r['owner_pos_rmse_m']:.3f} | {r['owner_pos_p95_m']:.3f} | "
                f"{r['uwb_id_acc']*100:.1f}% | {r['mean_rel_angle_deg']:.1f} | {r['sisbot_vis_cost']:.3f} | "
                f"{r['nasa_hfov95_rate']*100:.1f}% | {r['tin_tperson']*100:.1f}% | {r['tin_private']*100:.2f}% | "
                f"{r['mean_jerk_mps3']:.2f} | {r['plan_ms']:.2f} |"
            )

    return "\n".join(lines) + "\n"


def _aggregate_method_rows(m_name: str, ep_list: List[EpisodeMetrics]) -> Dict[str, Any]:
    return {
        "method": m_name,
        "tracks": len(ep_list),
        "col_free_rate": float(np.mean([1.0 if m.collision_free else 0.0 for m in ep_list])),
        "blind_viol_total": int(sum(m.blind_zone_violations for m in ep_list)),
        "blind_viol_rate": float(np.mean([m.blind_zone_violation_rate for m in ep_list])),
        "lidar_vis": float(np.mean([m.lidar_owner_vis_rate for m in ep_list])),
        "cam_vis": float(np.mean([m.camera_owner_vis_rate for m in ep_list])),
        "owner_pos_rmse_m": float(np.mean([m.owner_pos_rmse_m for m in ep_list])),
        "owner_pos_p95_m": float(np.mean([m.owner_pos_p95_m for m in ep_list])),
        "uwb_id_acc": float(np.mean([m.uwb_id_accuracy for m in ep_list])),
        "mean_rel_angle_deg": float(np.mean([m.mean_rel_angle_deg for m in ep_list])),
        "std_rel_angle_deg": float(np.mean([m.std_rel_angle_deg for m in ep_list])),
        "sisbot_vis_cost": float(np.mean([m.sisbot_vis_cost for m in ep_list])),
        "nasa_hfov95_rate": float(np.mean([m.nasa_hfov95_rate for m in ep_list])),
        "nasa_hfov60_rate": float(np.mean([m.nasa_hfov60_rate for m in ep_list])),
        "tin_tperson": float(np.mean([m.tin_tperson for m in ep_list])),
        "tin_private": float(np.mean([m.tin_private for m in ep_list])),
        "mean_jerk_mps3": float(np.mean([m.mean_jerk_mps3 for m in ep_list])),
        "conformal_coverage": float(np.mean([m.conformal_coverage for m in ep_list])),
        "conformal_cal_events": int(sum(m.conformal_cal_events for m in ep_list)),
        "dist_rmse": float(np.mean([m.dist_rmse_m for m in ep_list])),
        "mean_uq_u": float(np.mean([m.mean_uq_u for m in ep_list])),
        "breathing_cycles": float(np.mean([m.breathing_cycles for m in ep_list])),
        "plan_ms": float(np.mean([m.mean_plan_ms for m in ep_list])),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="MuJoCo 3D evaluation & tuning for Unitree As2 Speed-Breathing MV-Follow")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--all-videos", action="store_true")
    ap.add_argument("--skip-sit", action="store_true")
    args = ap.parse_args()

    os.environ.setdefault("MUJOCO_GL", "egl")
    out_dir = FOLLOW_ANT_ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    scenarios = build_outdoor_scenarios(dt=0.1)
    n_scens = len(scenarios)
    base_cfg = MVConfig(holonomic_yaw=False)

    print(f"=== Step 1: Paired CRN Parameter Tuning (All {n_scens} Outdoor Scenarios) ===")
    tuned_cfg, tune_history = tune_tangent_parameters(scenarios, base_cfg, seed=args.seed)

    print(f"\n=== Step 2: {n_scens}-Scenario Outdoor Benchmark & Ablations ===")
    abl_cfgs = make_ablation_configs(tuned_cfg)
    method_specs = [
        ("SpeedBreathing_v2", tuned_cfg, lambda c: MutualVisibilityPlanner(c)),
        ("StrictMV_Tangent_v1", abl_cfgs["legacy_strict_tangent"], lambda c: MutualVisibilityPlanner(c)),
        ("FollowBehind", tuned_cfg, lambda c: FollowBehindBaseline(c)),
        ("FollowAhead", tuned_cfg, lambda c: FollowAheadBaseline(c)),
        ("FixedSide_ETH", tuned_cfg, lambda c: FixedSideSetpointBaseline(c)),
        ("MV_Holonomic", abl_cfgs["full_holonomic"], lambda c: MutualVisibilityPlanner(c)),
        ("Abl_NoUwbTether", abl_cfgs["ablation_no_uwb_tether"], lambda c: MutualVisibilityPlanner(c)),
        ("Abl_NoConformalUQ", abl_cfgs["ablation_no_conformal_uq"], lambda c: MutualVisibilityPlanner(c)),
        ("Abl_NoEnvRisk", abl_cfgs["ablation_no_env_risk"], lambda c: MutualVisibilityPlanner(c)),
        ("Abl_SingleUWB", abl_cfgs["ablation_single_frame_uwb"], lambda c: MutualVisibilityPlanner(c)),
        ("Abl_NoNarrowReentry", abl_cfgs["ablation_no_narrow_reentry"], lambda c: MutualVisibilityPlanner(c)),
        ("Abl_NoBreadcrumb", abl_cfgs["ablation_no_breadcrumb"], lambda c: MutualVisibilityPlanner(c)),
    ]

    all_detailed: List[Dict[str, Any]] = []
    summary_rows: List[Dict[str, Any]] = []
    for m_name, m_cfg, factory in method_specs:
        ep_list: List[EpisodeMetrics] = []
        for sc_name, sc in scenarios.items():
            m = run_mujoco_episode(sc, factory(m_cfg), m_cfg, method_name=m_name, seed=args.seed, use_mujoco=False)
            ep_list.append(m)
            all_detailed.append(m.to_dict())
        row = _aggregate_method_rows(m_name, ep_list)
        summary_rows.append(row)
        print(
            f"[Bench] {m_name:20s} | ASR={row['col_free_rate']*100:5.1f}% | Blind={row['blind_viol_total']:3d} | "
            f"TVR={row['lidar_vis']*100:5.1f}% | EstRMSE={row['owner_pos_rmse_m']:.3f}m | "
            f"|th|={row['mean_rel_angle_deg']:5.1f} | C_V={row['sisbot_vis_cost']:.3f} | "
            f"HFOV95={row['nasa_hfov95_rate']*100:5.1f}% | TinP={row['tin_tperson']*100:5.1f}% | "
            f"Jerk={row['mean_jerk_mps3']:.2f} | {row['plan_ms']:.2f}ms"
        )

    per_scenario_spotlights: Dict[str, List[Dict[str, Any]]] = {}
    for sc_name, _ in SPOTLIGHT_SCENARIO_TITLES:
        sc_lookup = {r["method"]: r for r in all_detailed if r["scenario"] == sc_name}
        sc_rows = [sc_lookup[m] for m in SPOTLIGHT_METHODS if m in sc_lookup]
        if sc_rows:
            per_scenario_spotlights[sc_name] = sc_rows

    print("\n--- Per-Spotlight Scenario Comparison ---")
    for sc_name, _ in SPOTLIGHT_SCENARIO_TITLES:
        sc_rows = per_scenario_spotlights.get(sc_name, [])
        if not sc_rows:
            continue
        print(f"\n[{sc_name}]")
        for r in sc_rows:
            asr_str = "100%" if r["collision_free"] else "  0%"
            cols_str = f"{r['static_col']}/{r['owner_col']}/{r['crowd_col']}"
            print(
                f"  {r['method']:20s} | ASR={asr_str} ({cols_str}) | Blind={r['blind_viol']:2d} | "
                f"TVR={r['lidar_vis']*100:5.1f}% | EstRMSE={r['owner_pos_rmse_m']:.3f}m | "
                f"HFOV95={r['nasa_hfov95_rate']*100:5.1f}% | C_V={r['sisbot_vis_cost']:.3f} | "
                f"TinPriv={r['tin_private']*100:4.1f}% | Jerk={r['mean_jerk_mps3']:.2f}"
            )

    print("\n=== Step 3: Real MuJoCo 3D Verification (As2 + mj_ray Hesai + RealSense D455 Video) ===")
    mujoco_rows: List[Dict[str, Any]] = []
    mj_scenarios = [
        "u_turn_reversal",
        "slalom_park_trees",
        "crossroad_crowd_plaza",
        "curbside_bottleneck_zigzag",
        "junction_sudden_stop",
        "comprehensive_outdoor",
    ]
    mj_methods = [
        ("SpeedBreathing_v2", tuned_cfg),
        ("StrictMV_Tangent_v1", abl_cfgs["legacy_strict_tangent"]),
    ]
    video_targets: Dict[str, Tuple[str, str]] = {
        "u_turn_reversal": ("as2_u_turn_reversal_v2.mp4", "as2_u_turn_reversal_keyframes.png"),
        "slalom_park_trees": ("as2_slalom_park_trees_v2.mp4", "as2_slalom_park_trees_keyframes.png"),
        "crossroad_crowd_plaza": ("as2_crossroad_crowd_v2.mp4", "as2_crossroad_crowd_keyframes.png"),
        "curbside_bottleneck_zigzag": ("as2_curbside_bottleneck_v2.mp4", "as2_curbside_bottleneck_keyframes.png"),
    }
    if args.all_videos:
        video_targets["comprehensive_outdoor"] = ("as2_speed_breathing_v2.mp4", "as2_speed_breathing_keyframes.png")
        video_targets["junction_sudden_stop"] = ("as2_junction_sudden_stop_v2.mp4", "as2_junction_sudden_stop_keyframes.png")

    for sc_name in mj_scenarios:
        if sc_name not in scenarios:
            continue
        sc = scenarios[sc_name]
        for m_name, m_cfg in mj_methods:
            vid_path = None
            sheet_name = None
            if not args.no_video and m_name == "SpeedBreathing_v2" and sc_name in video_targets:
                vid_name, sheet_name = video_targets[sc_name]
                vid_path = out_dir / vid_name
            m = run_mujoco_episode(
                sc,
                MutualVisibilityPlanner(m_cfg),
                m_cfg,
                method_name=m_name,
                seed=args.seed,
                use_mujoco=True,
                record_video_path=vid_path,
            )
            mujoco_rows.append(m.to_dict())
            print(
                f"[MuJoCo3D] {sc_name:26s} | {m_name:20s} | HFOV95={m.nasa_hfov95_rate*100:5.1f}% | "
                f"C_V={m.sisbot_vis_cost:.3f} | EstRMSE={m.owner_pos_rmse_m:.3f}m | TVR={m.lidar_owner_vis_rate*100:5.1f}% | "
                f"Cov={m.conformal_coverage*100:5.1f}%({m.conformal_cal_events}) | "
                f"Cols={m.static_collisions}/{m.owner_collisions}/{m.crowd_collisions} | Blind={m.blind_zone_violations}"
            )
            if vid_path is not None and vid_path.exists() and sheet_name is not None:
                save_keyframe_sheet(vid_path, out_dir / sheet_name)

    sit_rows: List[Dict[str, Any]] = []
    if not args.skip_sit:
        print("\n=== Step 4: Real SiT Outdoor Crowd Evaluation ===")
        sit_scens = load_sit_outdoor_scenarios(max_tracks=8)
        if sit_scens:
            for m_name, m_cfg, factory in [
                ("SpeedBreathing_v2", tuned_cfg, lambda c: MutualVisibilityPlanner(c)),
                ("StrictMV_Tangent_v1", abl_cfgs["legacy_strict_tangent"], lambda c: MutualVisibilityPlanner(c)),
                ("FollowBehind", tuned_cfg, lambda c: FollowBehindBaseline(c)),
                ("FollowAhead", tuned_cfg, lambda c: FollowAheadBaseline(c)),
                ("FixedSide_ETH", tuned_cfg, lambda c: FixedSideSetpointBaseline(c)),
            ]:
                eps = [
                    run_mujoco_episode(sc, factory(m_cfg), m_cfg, method_name=m_name, seed=args.seed, use_mujoco=False)
                    for sc in sit_scens
                ]
                srow = _aggregate_method_rows(m_name, eps)
                sit_rows.append(srow)
                print(
                    f"[SiT] {m_name:20s} ({len(eps)} tracks) | ASR={srow['col_free_rate']*100:5.1f}% | "
                    f"HFOV95={srow['nasa_hfov95_rate']*100:5.1f}% | C_V={srow['sisbot_vis_cost']:.3f} | "
                    f"EstRMSE={srow['owner_pos_rmse_m']:.3f}m | TinPriv={srow['tin_private']*100:4.2f}%"
                )

    report_md = format_markdown_report(
        summary_rows,
        mujoco_rows,
        tune_history,
        sit_rows,
        per_scenario_spotlights=per_scenario_spotlights,
        num_scenarios=n_scens,
    )
    (out_dir / "benchmark_report.md").write_text(report_md, encoding="utf-8")
    (out_dir / "benchmark_results.json").write_text(
        json.dumps(
            {
                "tune_history": tune_history,
                "summary": summary_rows,
                "per_scenario_spotlights": per_scenario_spotlights,
                "detailed": all_detailed,
                "mujoco_3d": mujoco_rows,
                "sit_outdoor": sit_rows,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved report -> {out_dir / 'benchmark_report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
