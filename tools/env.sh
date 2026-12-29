#!/usr/bin/env bash
# Idempotent virtualenv management for this workspace (plain `python -m venv` + pip). Driven by
# `make env*` and the VS Code folder-open task; safe to run repeatedly (an up-to-date sync ~1 s).
#
#   tools/env.sh sync            create ./.venv if missing, install requirements.lock (exact
#                                versions) when it changed, editable-install kadane_core, run doctor
#   tools/env.sh sync --upgrade  move to the newest versions pyproject.toml allows, then rewrite
#                                requirements.lock (review its diff before regenerating numbers)
#   tools/env.sh check [--strict] run tools/env_doctor.py under ./.venv
#   tools/env.sh lock            rewrite requirements.lock from ./.venv (pip freeze)
#   tools/env.sh remove [--yes]  delete ./.venv
#
# Base interpreter for a new venv: $KADANE_PYTHON, else the first of python3.14, python3.13, ...,
# python3 on PATH that is >= 3.10 (pyproject's requires-python). requirements.lock records the
# Python the numbers were produced with; the doctor warns when the venv differs.
set -euo pipefail
export PIP_DISABLE_PIP_VERSION_CHECK=1

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
VENV="$ROOT/.venv"
PY="$VENV/bin/python"
LOCK="$ROOT/requirements.lock"
EXTRAS="analysis,notebook,dev"

log()  { printf '\033[1;34m[env]\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[env]\033[0m %s\n' "$*" >&2; }
die()  { printf '\033[1;31m[env]\033[0m %s\n' "$1" >&2; exit "${2:-1}"; }

digest() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1
}

find_base_python() {
  local c p
  if [[ -n "${KADANE_PYTHON:-}" ]]; then
    [[ -x "$KADANE_PYTHON" ]] || die "KADANE_PYTHON=$KADANE_PYTHON is not executable"
    echo "$KADANE_PYTHON"; return 0
  fi
  for c in python3.14 python3.13 python3.12 python3.11 python3.10 python3; do
    p="$(command -v "$c" 2>/dev/null)" || continue
    "$p" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null || continue
    echo "$p"; return 0
  done
  return 1
}

kadane_core_root() {
  "$PY" -c 'import kadane_core, pathlib; print(pathlib.Path(kadane_core.__file__).resolve().parent.parent)' 2>/dev/null || true
}

cmd_sync() {
  local upgrade=0
  [[ "${1:-}" == "--upgrade" ]] && upgrade=1

  if [[ -x "$PY" ]] && ! "$PY" -c 'import sys' >/dev/null 2>&1; then
    warn "./.venv is broken (its base interpreter is gone) — recreating it"
    rm -rf "$VENV"
  fi
  if [[ ! -x "$PY" ]]; then
    local base
    base="$(find_base_python)" || die "no python3 >= 3.10 on PATH. Install Python 3.14 (python.org, Homebrew or uv) or set KADANE_PYTHON=/path/to/python, then re-run 'make env'." 2
    log "creating ./.venv from $base ($("$base" --version 2>&1))"
    "$base" -m venv "$VENV"
  fi

  # Stamp: which requirements.lock / pyproject.toml the venv was last synced against.
  local stamp="$VENV/.kadane-workspace.stamp" want have
  want="lock:$( [[ -f "$LOCK" ]] && digest "$LOCK" || echo none ) proj:$(digest "$ROOT/pyproject.toml")"
  have="$(cat "$stamp" 2>/dev/null || true)"

  if (( upgrade )); then
    log "installing the newest versions pyproject.toml allows [$EXTRAS]"
    "$PY" -m pip install --quiet --upgrade -e "$ROOT[$EXTRAS]"
    cmd_lock
  elif [[ ! -f "$LOCK" ]]; then
    log "no requirements.lock: installing from pyproject.toml [$EXTRAS] and recording the result"
    "$PY" -m pip install --quiet -e "$ROOT[$EXTRAS]"
    cmd_lock
  elif [[ "$have" != "$want" || "$(kadane_core_root)" != "$ROOT" ]]; then
    log "installing requirements.lock (exact versions) + editable kadane_core"
    "$PY" -m pip install --quiet -r "$LOCK"
    "$PY" -m pip install --quiet --no-deps -e "$ROOT"
  fi
  printf 'lock:%s proj:%s\n' "$(digest "$LOCK")" "$(digest "$ROOT/pyproject.toml")" > "$stamp"
  cmd_check
}

cmd_check() {
  [[ -x "$PY" ]] || die "no ./.venv yet: run 'make env'" 2
  "$PY" "$ROOT/tools/env_doctor.py" "$@"
}

cmd_lock() {
  [[ -x "$PY" ]] || die "no ./.venv yet: run 'make env'" 2
  local tmp; tmp="$(mktemp)"
  {
    printf '# Exact snapshot of ./.venv — the versions the statistics and timings were produced with.\n'
    printf '# `make env` installs this; `make env-upgrade` refreshes it; the loose spec is pyproject.toml.\n'
    printf '# %s | Python %s | %s\n' "$(date +%Y-%m-%d)" \
      "$("$PY" -c 'import platform; print(platform.python_version())')" \
      "$("$PY" -c 'import platform; print(platform.platform())')"
    "$PY" -m pip list --format=freeze --exclude kadane-core --exclude pip
  } > "$tmp"
  mv "$tmp" "$LOCK"
  log "wrote requirements.lock ($(grep -c '==' "$LOCK") pins)"
}

cmd_remove() {
  [[ -d "$VENV" ]] || { warn "no ./.venv to remove"; return 0; }
  if [[ "${1:-}" != "--yes" && "${1:-}" != "-y" ]]; then
    read -r -p "Delete $VENV? [y/N] " ans
    [[ "$ans" =~ ^[Yy] ]] || die "aborted" 1
  fi
  rm -rf "$VENV"
  log "removed ./.venv"
}

usage() { sed -n '2,15p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; }

case "${1:-sync}" in
  sync)   shift; cmd_sync "$@" ;;
  check)  shift; cmd_check "$@" ;;
  lock)   shift; cmd_lock "$@" ;;
  remove) shift; cmd_remove "$@" ;;
  -h|--help|help) usage ;;
  *) usage >&2; die "unknown command: $1" 2 ;;
esac
