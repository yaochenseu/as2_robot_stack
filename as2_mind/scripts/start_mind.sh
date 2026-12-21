#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/yzc/as2_mind"
VENV_PY="${ROOT}/.venv/bin/python"
SECRETS_FILE="${ROOT}/config/secrets.env"

export MUJOCO_GL=egl
export PYTHONPATH="${ROOT}:${PYTHONPATH:-}"

if [[ -f "${SECRETS_FILE}" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "${SECRETS_FILE}"
  set +a
fi

_all_proxy_upper="${ALL_PROXY:-}"
if [[ "${_all_proxy_upper,,}" == socks* ]]; then
  unset ALL_PROXY
fi
_all_proxy_lower="${all_proxy:-}"
if [[ "${_all_proxy_lower,,}" == socks* ]]; then
  unset all_proxy
fi
unset _all_proxy_upper _all_proxy_lower

exec "${VENV_PY}" -m as2_mind.main "$@"
