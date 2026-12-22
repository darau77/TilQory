#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
if [ -d work/venv/lib/python3.9/site-packages/pyarrow ]; then
  export PYTHONPATH="$PWD/work/venv/lib/python3.9/site-packages"
fi
exec speech/.venv/bin/python speech/dataset/collect.py "$@"
