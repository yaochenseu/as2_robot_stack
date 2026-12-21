#!/usr/bin/env python3
"""Gate 2 adversarial & regression tests for as2_hmi and start_nav_lidar.sh YAML resolver."""
import asyncio
import json
import os
import subprocess
import sys
import time

import pytest
import yaml

PKG_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TEST_DIR = os.path.dirname(__file__)
WS_ROOT = os.path.abspath(os.path.join(PKG_ROOT, "..", ".."))
for p in (PKG_ROOT, TEST_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import test_hmi_elevator as base_hmi  # noqa: E402
from test_hmi_elevator import make_hmi_node  # noqa: F401, E402
import as2_hmi.hmi_server as hmi_server  # noqa: E402


def test_serve_no_store_file_returns_404_and_no_store(tmp_path):
    ok_file = tmp_path / "map.png"
    ok_file.write_bytes(b"PNG")
    res_ok = hmi_server._serve_no_store_file(str(ok_file))
    assert getattr(res_ok, "status", 200) == 200
    assert res_ok.headers.get("Cache-Control") == "no-store"

    res_404 = hmi_server._serve_no_store_file(str(tmp_path / "missing.png"))
    assert res_404.status == 404


def test_stuck_recovery_loop_should_not_republish_goal_in_s_recovery(make_hmi_node, monkeypatch):
    """Regression probe: S3 timeout -> S_RECOVERY sets in_transit=False while keeping old goal; stuck loop must not republish."""
    node, state = make_hmi_node()
    node.in_transit = False
    node.last_motion_t = 0.0
    node.last_recover_t = 0.0
    with state["lock"]:
        state["fsm_enabled"] = True
        state["fsm_state"] = "S_RECOVERY"
        state["in_transit"] = False
        state["goal"] = {"x": 10.0, "y": 0.0, "yaw": 0.0}
        state["started"] = True
        state["pose"] = {"x": 0.0, "y": 0.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0, "t": time.time()}
        state["aligning"] = False

    republished = {"count": 0}
    monkeypatch.setattr(node, "republish_goal", lambda: republished.__setitem__("count", republished["count"] + 1))
    base_hmi._run_one_loop_iteration(hmi_server.stuck_recovery_loop, {"node": node, "state": state}, monkeypatch)
    assert republished["count"] == 0, "stuck_recovery_loop republished pre-elevator goal while in S_RECOVERY"


def test_start_nav_lidar_yaml_resolver_disabled_and_partial_enabled(tmp_path):
    sh_path = os.path.join(WS_ROOT, "as2_nav", "scripts", "start_nav_lidar.sh")
    with open(sh_path, "r", encoding="utf-8") as f:
        sh_txt = f.read()
    start_marker = "mapfile -t _FL_RES < <(D exec -u 1000 as2_slam python3 -c '"
    end_marker = "' \"$FLOORS_CONFIG\""
    i0 = sh_txt.index(start_marker) + len(start_marker)
    i1 = sh_txt.index(end_marker, i0)
    py_snippet = sh_txt[i0:i1]

    defaults = ["/d/map.pcd", "/d/tomo.pickle", "/d/occ.yaml", "/d/map.png", "/d/meta.json", "/d/pts.json"]

    # 1. Explicit enabled: false (even with valid files) must preserve defaults
    dis_dir = tmp_path / "dis_f1"
    dis_dir.mkdir()
    (dis_dir / "f1.pcd").write_text("pcd")
    dis_cfg = tmp_path / "dis.yaml"
    dis_cfg.write_text(
        yaml.safe_dump({
            "enabled": False,
            "default_floor": "floor1",
            "floors": {"floor1": {"dir": str(dis_dir), "map_pcd": "f1.pcd"}},
        }),
        encoding="utf-8",
    )
    out_dis = subprocess.check_output([sys.executable, "-c", py_snippet, str(dis_cfg), "", *defaults], text=True).splitlines()
    assert out_dis == ["floor1", *defaults]

    # 1b. Real floors_registry.yaml resolves existing assets when enabled=True or falls back otherwise
    real_cfg = os.path.join(WS_ROOT, "as2_nav", "data", "maps", "floors_registry.yaml")
    real_data = yaml.safe_load(open(real_cfg, "r", encoding="utf-8")) or {}
    out_real = subprocess.check_output([sys.executable, "-c", py_snippet, real_cfg, "", *defaults], text=True).splitlines()
    assert out_real[0] == real_data.get("default_floor", "floor1")
    if real_data.get("enabled") is True:
        fcfg = (real_data.get("floors") or {}).get(out_real[0], {})
        fdir = str(fcfg.get("dir", "") or "")
        for idx, (k, d) in enumerate(zip(
            ["map_pcd", "tomogram", "occupancy_yaml", "map_image", "map_meta", "points_file"],
            defaults,
        ), start=1):
            p = os.path.join(fdir, str(fcfg.get(k, "")))
            assert out_real[idx] == (p if os.path.isfile(p) else d)
    else:
        assert out_real == [out_real[0], *defaults]

    # 2. Synthetic enabled: true with partial files on floor5
    f5 = tmp_path / "floor5"
    f5.mkdir()
    (f5 / "floor5_sor.pcd").write_text("pcd")
    (f5 / "map.png").write_text("png")
    syn_cfg = tmp_path / "syn.yaml"
    syn_cfg.write_text(
        yaml.safe_dump({
            "enabled": True,
            "default_floor": "floor1",
            "floors": {
                "floor1": {"dir": str(tmp_path / "floor1"), "map_pcd": "f1.pcd"},
                "floor5": {
                    "dir": str(f5),
                    "map_pcd": "floor5_sor.pcd",
                    "tomogram": "missing.pickle",
                    "occupancy_yaml": "missing.yaml",
                    "map_image": "map.png",
                    "map_meta": "missing.json",
                    "points_file": "missing_pts.json",
                },
            },
        }),
        encoding="utf-8",
    )
    out_syn = subprocess.check_output([sys.executable, "-c", py_snippet, str(syn_cfg), "floor5", *defaults], text=True).splitlines()
    assert out_syn == [
        "floor5",
        str(f5 / "floor5_sor.pcd"),
        defaults[1],
        defaults[2],
        str(f5 / "map.png"),
        defaults[4],
        defaults[5],
    ]
