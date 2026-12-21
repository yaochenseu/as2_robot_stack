#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/yzc/as2_mind"
VENV_PY="${ROOT}/.venv/bin/python"
export MUJOCO_GL=egl
export PYTHONPATH="${ROOT}:${PYTHONPATH:-}"

BG=0
ARGS=()
for arg in "$@"; do
  if [[ "$arg" == "--bg" ]]; then
    BG=1
  else
    ARGS+=("$arg")
  fi
done

if [[ "$BG" -eq 1 ]]; then
  mkdir -p "${ROOT}/data"
  LOG_FILE="${ROOT}/data/sim_daemon.log"
  PID_FILE="${ROOT}/data/sim_daemon.pid"
  nohup "${VENV_PY}" "${ROOT}/sim/sim_daemon.py" ${ARGS[@]+"${ARGS[@]}"} > "${LOG_FILE}" 2>&1 < /dev/null &
  PID=$!
  echo "${PID}" > "${PID_FILE}"
  echo "sim_daemon started in background (PID=${PID}, log=${LOG_FILE})"
else
  exec "${VENV_PY}" "${ROOT}/sim/sim_daemon.py" ${ARGS[@]+"${ARGS[@]}"}
fi
