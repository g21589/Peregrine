#!/usr/bin/env bash
# Creates `baseline` with Polars and `candidate` with Peregrine, both with the packages that the
# tests of Polars need. Uses `uv`.
#
#     acceptance/environments.sh PYTHON_VERSION WHEEL [REQUIREMENTS]
set -euo pipefail

python=$1
wheel=$2
requirements=${3:-$(dirname "$0")/../py-polars/requirements-dev.txt}

install() { # environment, packages...
  local environment=$1
  shift
  uv pip install --quiet --python "$environment" "$@"
}

uv venv --quiet --python "$python" candidate
# `polars-nanook` is the client of Polars Cloud. DuckDB checks the results of SQL.
list=$(
  sed 's/ *#.*//' "$requirements" | grep -vE '^(polars-nanook|duckdb)?$'
  printf '%s\n' duckdb polars-database polars-iceberg
)
if ! install candidate --only-binary :all: -r <(echo "$list") 2> /dev/null; then
  # Not all of them have wheels for the newest and the oldest Python.
  while read -r requirement; do
    install candidate --only-binary :all: "$requirement" 2> /dev/null ||
      echo "Without $requirement"
  done <<< "$list"
fi

# Polars needs Python 3.11. Other versions of the packages could give other results.
uv venv --quiet --python "${python/#3.10/3.11}" baseline
uv pip freeze --quiet --python candidate | grep -vE '^polars(-runtime-32|-runtime-64)?==' |
  uv pip install --quiet --python baseline --only-binary :all: --no-deps -r -
install baseline polars==2.2.0
uv pip uninstall --quiet --python baseline polars-runtime-64

# Without them, a test fails if Peregrine imports Polars.
uv pip uninstall --quiet --python candidate polars polars-runtime-32 polars-runtime-64
install candidate --no-deps "$wheel"
