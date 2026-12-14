#!/usr/bin/env bash
# One command from a fresh clone: build the simulator, set up Python, run the MNIST demo.
#   ./demo.sh                 # int16, all 10,000 test images, then a 256-image cycle run
#   ./demo.sh --dtype int8    # any scripts/mnist_demo.py flags pass through
set -euo pipefail
cd "$(dirname "$0")"

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release >/dev/null
cmake --build build --parallel >/dev/null
echo "built build/accelsim and build/libaccelrt"

if [ ! -x .venv/bin/python ]; then
  python3 -m venv .venv
  .venv/bin/python -m pip install --quiet --upgrade pip
  .venv/bin/python -m pip install --quiet numpy pytest
  if [ "$(uname)" = "Linux" ]; then
    # The CPU wheel avoids a multi-gigabyte CUDA download.
    .venv/bin/python -m pip install --quiet torch --index-url https://download.pytorch.org/whl/cpu
  else
    .venv/bin/python -m pip install --quiet torch
  fi
fi

exec .venv/bin/python scripts/mnist_demo.py "$@"
