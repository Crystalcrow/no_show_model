#!/usr/bin/env bash
set -euo pipefail

LAB_DIR="/home/project/lab-c1m2l2al5"
if [[ "$(pwd -P)" != "$LAB_DIR" ]]; then
    printf 'Run setup.sh from %s; no files were changed.\n' "$LAB_DIR" >&2
    exit 1
fi

# Provided: retain only this lab's downloads and environment; reset generated files.
shopt -s dotglob nullglob
for item in *; do
    case "$item" in
        setup.sh|make-data.py|train.py|run-reproducibility.py|test-reproducibility.py|verify-reproducibility.py|requirements.txt|.venv)
            ;;
        *)
            printf 'Reset: removing stale or foreign lab-local path %s\n' "$item"
            rm -rf -- "./$item"
            ;;
    esac
done
shopt -u dotglob nullglob

# --- venv (Cloud IDE, operator-confirmed 2026-09-27: /usr/bin/python3 is 3.10 without ensurepip; `pip` belongs to
# Python 3.11 and installs the virtualenv BINARY into ~/.local/bin, which is on PATH — so `python3 -m venv` and
# `python3 -m virtualenv` both fail; the virtualenv binary creates a CPython 3.11 venv, as in the legacy labs) ---
if [ -d .venv ] && ! .venv/bin/python -m pip --version >/dev/null 2>&1; then
  echo "Removing a broken .venv (a failed attempt leaves a half-built venv)"
  rm -rf .venv
fi
if [ ! -x .venv/bin/python ]; then
  # the venv tool goes into the global environment, where pip's resolver may report packages this lab never uses
  # (Cloud IDE: langchain-core against packaging) — its output goes to a log, shown only if the install fails
  venv_tool_log="$(mktemp)"
  if ! pip install --quiet virtualenv >"$venv_tool_log" 2>&1; then
    cat "$venv_tool_log" >&2
    rm -f "$venv_tool_log"
    exit 1
  fi
  rm -f "$venv_tool_log"
  virtualenv .venv || ~/.local/bin/virtualenv .venv
fi
.venv/bin/pip install -r requirements.txt

# Provided: preserve the reading's exact test entry point without another learner-edited file.
mkdir -p tests artifacts
cp test-reproducibility.py tests/test_reproducibility.py
cp requirements.txt requirements.lock

# Provided: give the starter an identifiable revision before any training execution.
git init --quiet
git config user.name "AI platform associate"
git config user.email "associate@example.invalid"
git config core.autocrlf false
git add -- setup.sh make-data.py train.py run-reproducibility.py \
    test-reproducibility.py verify-reproducibility.py requirements.txt \
    requirements.lock tests/test_reproducibility.py
GIT_AUTHOR_DATE="2026-10-05T09:10:00+00:00" \
GIT_COMMITTER_DATE="2026-10-05T09:10:00+00:00" \
git commit --quiet -m "Initialize independent training starter"

# --- data --- (written by the tool: rebuilt on EVERY run)
# a stale workspace comes out identical to a fresh one: only the downloaded files and .venv are kept, so
# your edits to the task scripts stay; data/ and its reference data/expected.json are rebuilt
cd -- "$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")"
shopt -s dotglob nullglob
for entry in *; do
  case "$entry" in
    make-data.py|requirements.txt|run-reproducibility.py|setup.sh|test-reproducibility.py|train.py|verify-reproducibility.py|.venv) ;;
    *) rm -rf -- "$entry" ;;
  esac
done
shopt -u dotglob nullglob
mkdir -p data tests artifacts
.venv/bin/python make-data.py
if [ ! -f data/expected.json ]; then
  echo "setup.sh: data/expected.json was not written — re-run: bash setup.sh" >&2
  exit 1
fi
echo "Setup complete: data/ and its reference rebuilt; your edits to the task scripts are kept."
