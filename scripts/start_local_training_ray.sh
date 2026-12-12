#!/usr/bin/env bash
set -euo pipefail

repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
SP_ENV_PREFIX=${SP_ENV_PREFIX:-${HOME}/.cache/harness-rl/training-env}
SP_RAY_MODE=${SP_RAY_MODE:-auto}
SP_RAY_ADDRESS=${SP_RAY_ADDRESS:-${RAY_ADDRESS:-}}
SP_RAY_NODE_IP=${SP_RAY_NODE_IP:-}
SP_RAY_NUM_GPUS=${SP_RAY_NUM_GPUS:-}
SP_RAY_PORT=${SP_RAY_PORT:-6379}
SP_RAY_STATE_ROOT=${SP_RAY_STATE_ROOT:-${HOME}/.cache/harness-rl/ray}

source "${repo_root}/scripts/training_env.sh"
case ${SP_RAY_MODE} in
  auto|reuse|head|worker) ;;
  *) echo "SP_RAY_MODE must be auto, reuse, head, or worker" >&2; exit 2 ;;
esac
if [[ ${SP_RAY_MODE} != worker ]]; then
  if [[ -n ${SP_RAY_ADDRESS} ]]; then
    ray status --address "${SP_RAY_ADDRESS}"
    printf 'reused_ray=%s\n' "${SP_RAY_ADDRESS}"
    exit 0
  fi
  if ray status >/dev/null 2>&1; then
    ray status
    echo "reused local Ray runtime"
    exit 0
  fi
  if [[ ${SP_RAY_MODE} == reuse ]]; then
    echo "no existing Ray runtime found; set SP_RAY_ADDRESS to its address" >&2
    exit 2
  fi
elif [[ -z ${SP_RAY_ADDRESS} || ${SP_RAY_ADDRESS} == auto ]]; then
  echo "worker mode requires SP_RAY_ADDRESS=HEAD_IP:PORT" >&2
  exit 2
fi
if [[ -z ${SP_RAY_NODE_IP} ]]; then
  SP_RAY_NODE_IP=$(python - <<'PY'
import socket

print(socket.gethostbyname(socket.gethostname()))
PY
)
fi
if [[ -z ${SP_RAY_NUM_GPUS} ]]; then
  SP_RAY_NUM_GPUS=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
fi
if [[ ! ${SP_RAY_NODE_IP} =~ ^[0-9]+(\.[0-9]+){3}$ || ${SP_RAY_NODE_IP} == 127.* || ${SP_RAY_NODE_IP} == 0.0.0.0 ]]; then
  echo "invalid or unroutable SP_RAY_NODE_IP: ${SP_RAY_NODE_IP}" >&2
  exit 2
fi
if [[ ! ${SP_RAY_NUM_GPUS} =~ ^[1-9][0-9]*$ || ! ${SP_RAY_PORT} =~ ^[1-9][0-9]*$ || ${SP_RAY_PORT} -gt 65535 ]]; then
  echo "invalid SP_RAY_NUM_GPUS or SP_RAY_PORT" >&2
  exit 2
fi

mkdir -p "${SP_RAY_STATE_ROOT}"
start_args=(--node-ip-address "${SP_RAY_NODE_IP}" --num-gpus "${SP_RAY_NUM_GPUS}" --disable-usage-stats)
if [[ ${SP_RAY_MODE} == worker ]]; then
  ray status --address "${SP_RAY_ADDRESS}"
  start_args+=(--address "${SP_RAY_ADDRESS}")
else
  start_args+=(--head --port "${SP_RAY_PORT}" --dashboard-host 127.0.0.1)
  SP_RAY_ADDRESS="${SP_RAY_NODE_IP}:${SP_RAY_PORT}"
fi
ray start "${start_args[@]}" >"${SP_RAY_STATE_ROOT}/start.log"
ray status --address "${SP_RAY_ADDRESS}"
{
  printf 'started_at_utc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  printf 'node=%s\n' "$(hostname)"
  printf 'node_ip=%s\n' "${SP_RAY_NODE_IP}"
  printf 'address=%s\n' "${SP_RAY_ADDRESS}"
  printf 'num_gpus=%s\n' "${SP_RAY_NUM_GPUS}"
  printf 'mode=%s\n' "${SP_RAY_MODE}"
} >"${SP_RAY_STATE_ROOT}/status.env"
printf 'joined_ray=%s\n' "${SP_RAY_ADDRESS}"
