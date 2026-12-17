#!/usr/bin/env bash
# Activa el venv de l'anotador a la shell actual:
#   source ./activate.sh
# (No el llancis com a ./activate.sh: en un subshell l'activació es perd.)
if [ "${BASH_SOURCE[0]}" = "$0" ]; then
  echo "Has de fer servir: source ./activate.sh" >&2
  exit 1
fi

_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
"$_DIR/setup_venv.sh"
# shellcheck disable=SC1091
source "$_DIR/.venv/bin/activate"
echo "Venv activat ($VIRTUAL_ENV)"
