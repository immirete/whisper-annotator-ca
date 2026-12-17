#!/usr/bin/env bash
# Crea (si no existeix) el venv individual de l'anotador i instal·la requirements.txt.
# Ús:  ./setup_venv.sh          -> crea/repara el venv
#      ./setup_venv.sh --shell  -> crea/repara i obre una shell amb el venv activat
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
VENV="$DIR/.venv"
PY="$VENV/bin/python"
REQ="$DIR/requirements.txt"

check_env() {
  [ -x "$PY" ] || return 1
  "$PY" - <<'EOF' >/dev/null 2>&1
import torch, torchaudio, sphn, whisper_timestamped, submitit, auditok, transformers, safetensors
assert torch.cuda.is_available()
EOF
}

if check_env; then
  echo "venv OK: $VENV ($("$PY" -c 'import torch; print("torch", torch.__version__)'))"
else
  if ! command -v uv >/dev/null 2>&1; then
    echo "ERROR: no trobo 'uv'. Instal·la'l (curl -LsSf https://astral.sh/uv/install.sh | sh) o crea el venv amb python3.10 manualment." >&2
    exit 1
  fi
  if [ ! -d "$VENV" ]; then
    echo "Creant venv a $VENV (python 3.10)..."
    uv venv --python 3.10 "$VENV"
  fi
  echo "Instal·lant requirements..."
  uv pip install --python "$PY" -r "$REQ" --extra-index-url https://download.pytorch.org/whl/cu121
  check_env || { echo "ERROR: el venv s'ha creat però falten imports o CUDA no està disponible." >&2; exit 1; }
  echo "venv a punt: $VENV"
fi

if [ "${1:-}" = "--shell" ]; then
  echo "Shell amb el venv activat. 'exit' per sortir."
  exec bash --rcfile <(echo "source '$VENV/bin/activate'; PS1='(annotator) '\$PS1")
fi
