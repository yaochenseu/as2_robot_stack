#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/yzc/as2_mind"
VENV_PY="${ROOT}/.venv/bin/python"
REQUIRE_SIM=0

for arg in "$@"; do
  case "$arg" in
    --require-sim)
      REQUIRE_SIM=1
      ;;
    *)
      echo "Unknown argument: $arg" >&2
      exit 2
      ;;
  esac
done

if [[ ! -x "${VENV_PY}" ]]; then
  echo "[FAIL] Missing or non-executable Python venv at ${VENV_PY}" >&2
  exit 1
fi

SECRETS_FILE="${ROOT}/config/secrets.env"
if [[ ! -f "${SECRETS_FILE}" ]]; then
  echo "[FAIL] Missing ${SECRETS_FILE}" >&2
  exit 1
fi

PERMS="$(stat -c '%a' "${SECRETS_FILE}")"
if [[ "${PERMS}" != "600" ]]; then
  echo "[FAIL] ${SECRETS_FILE} permissions are ${PERMS}, expected 600" >&2
  exit 1
fi
echo "[OK] secrets.env permissions = 600"

# Run all Python checks from /tmp so editable install is genuinely tested outside repo root
(
  cd /tmp
  AS2_REQUIRE_SIM="${REQUIRE_SIM}" AS2_ROOT="${ROOT}" "${VENV_PY}" - <<'PY'
import json
import os
import sqlite3
import sys
import tempfile
from pathlib import Path

import yaml
from dotenv import dotenv_values

root = Path(os.environ["AS2_ROOT"])
require_sim = os.environ["AS2_REQUIRE_SIM"] == "1"

# 1. Core imports & editable install verification
import as2_mind
import cv2
import httpx
import mujoco
import sim
import websockets

if getattr(as2_mind, "__file__", None) is None:
    print("[FAIL] as2_mind.__file__ is None (editable install missing)", file=sys.stderr)
    sys.exit(1)
if getattr(sim, "__file__", None) is None:
    print("[FAIL] sim.__file__ is None (editable install missing)", file=sys.stderr)
    sys.exit(1)
print(f"[OK] imports & editable install verified (as2_mind={as2_mind.__file__})")

# 2. Validate secrets.env key names without printing secret values
secrets_path = root / "config" / "secrets.env"
vals = dotenv_values(secrets_path)
required_keys = [
    "DEEPSEEK_API_KEY",
    "DEEPSEEK_API_BASE",
    "QWEN_MAAS_API_KEY",
    "QWEN_REALTIME_WS_URL",
]
missing = [k for k in required_keys if not (vals.get(k) or "").strip()]
if missing:
    print(f"[FAIL] secrets.env missing/empty keys: {missing}", file=sys.stderr)
    sys.exit(1)
print(f"[OK] secrets.env defines required keys: {', '.join(required_keys)}")

# 3. Validate YAML & JSON configs
cfg_path = root / "config" / "mind_config.yaml"
cal_path = root / "config" / "calibration.json"
manifest_path = root / "sim" / "scenes" / "scene_manifest.json"

with cfg_path.open("r", encoding="utf-8") as f:
    mind_cfg = yaml.safe_load(f)
assert isinstance(mind_cfg, dict) and "models" in mind_cfg and "endpoints" in mind_cfg, "Invalid mind_config.yaml"

with cal_path.open("r", encoding="utf-8") as f:
    cal = json.load(f)
assert isinstance(cal, dict) and "cameras" in cal and "arm" in cal and "basket" in cal, "Invalid calibration.json"

with manifest_path.open("r", encoding="utf-8") as f:
    manifest = json.load(f)
assert isinstance(manifest, dict) and "floors" in manifest, "Invalid scene_manifest.json"

print("[OK] mind_config.yaml, calibration.json, and scene_manifest.json parsed cleanly")

# 4. SQLite WAL check
db_path = Path(mind_cfg.get("paths", {}).get("db_path", root / "data" / "memory.sqlite"))
if db_path.exists():
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        quick = conn.execute("PRAGMA quick_check;").fetchone()[0]
        print(f"[OK] SQLite check on {db_path}: journal_mode={mode}, quick_check={quick}")
    finally:
        conn.close()
else:
    with tempfile.TemporaryDirectory() as td:
        tmp_db = Path(td) / "wal_check.sqlite"
        conn = sqlite3.connect(str(tmp_db))
        try:
            mode = conn.execute("PRAGMA journal_mode=WAL;").fetchone()[0]
            assert str(mode).lower() == "wal", f"Expected WAL mode, got {mode}"
            print(f"[OK] SQLite WAL check (temp, {db_path} not yet created): journal_mode={mode}")
        finally:
            conn.close()

# 5. Live service probes (SHM + 127.0.0.1 HTTP with trust_env=False)
from as2_mind.perception.shm_reader import ShmRGBDReader

shm_cfg = mind_cfg.get("shm", {})
shm_targets = [
    ("head", shm_cfg.get("head_path", "/dev/shm/as2_head_rgbd.bin")),
    ("wrist", shm_cfg.get("wrist_path", "/dev/shm/as2_wrist_rgbd.bin")),
]
sim_failures = []
for cam_name, shm_path in shm_targets:
    reader = ShmRGBDReader(shm_path, camera_name=cam_name)
    try:
        frame = reader.read(retries=1)
        if frame is None:
            msg = f"SHM {cam_name} ({shm_path}) unavailable"
            if require_sim:
                sim_failures.append(msg)
            else:
                print(f"[WARN] {msg} (sim not running)")
        else:
            print(f"[OK] SHM {cam_name}: seq={frame.seq} {frame.width}x{frame.height}")
    finally:
        reader.close()

http_targets = [
    ("hmi_state", "http://127.0.0.1:8080/state"),
    ("follow_status", "http://127.0.0.1:8090/follow/status"),
    ("arm_state", "http://127.0.0.1:8091/arm/state"),
    ("web_status", "http://127.0.0.1:8088/status"),
]
with httpx.Client(trust_env=False, timeout=1.5) as client:
    for name, url in http_targets:
        try:
            resp = client.get(url)
            if resp.status_code == 200:
                print(f"[OK] HTTP {name} ({url}): 200")
            else:
                msg = f"HTTP {name} ({url}) returned status {resp.status_code}"
                if require_sim:
                    sim_failures.append(msg)
                else:
                    print(f"[WARN] {msg}")
        except Exception as exc:
            msg = f"HTTP {name} ({url}) unreachable: {type(exc).__name__}"
            if require_sim:
                sim_failures.append(msg)
            else:
                print(f"[WARN] {msg} (sim not running)")

if sim_failures:
    for err in sim_failures:
        print(f"[FAIL] {err}", file=sys.stderr)
    sys.exit(1)
PY
)
