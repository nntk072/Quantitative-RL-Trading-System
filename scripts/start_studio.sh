#!/usr/bin/env bash
set -euo pipefail

HOST="${1:-${QRL_STUDIO_HOST:-127.0.0.1}}"
PORT="${2:-${QRL_STUDIO_PORT:-8080}}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"
case "$(uname -m)" in
  aarch64 | arm64)
    ARCH=arm64
    ENV_NAME=.venv-arm
    ;;
  x86_64 | amd64)
    ARCH=x86_64
    ENV_NAME=.venv-x86
    ;;
  *)
    echo "Unsupported host architecture: $(uname -m)" >&2
    exit 1
    ;;
esac
for PYTHON in "${REPO_ROOT}/${ENV_NAME}/bin/python" "${REPO_ROOT}/.venv/bin/python" "$(command -v python3 || true)"; do
  if [[ -x "${PYTHON}" ]] && "${PYTHON}" -c 'import platform,sys; m=platform.machine().lower(); sys.exit(0 if (m in ("aarch64","arm64") and sys.argv[1]=="arm64") or (m in ("x86_64","amd64") and sys.argv[1]=="x86_64") else 1)' "${ARCH}" 2>/dev/null && "${PYTHON}" -c 'import qrl.studio.server' 2>/dev/null; then
    cd "${REPO_ROOT}"
    echo "Starting QRL Studio on http://${HOST}:${PORT}/"
    echo "For remote access: ssh -N -L ${PORT}:127.0.0.1:${PORT} <user>@<host>"
    echo "Set QRL_STUDIO_API_TOKEN for authentication."
    exec "${PYTHON}" -m qrl.studio --host "${HOST}" --port "${PORT}"
  fi
done
echo "No compatible Python with Studio dependencies found. Install the project environment for ${ARCH}." >&2
exit 1
