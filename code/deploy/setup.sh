#!/bin/bash
# SALSA: An Inter-Model Teaching Mechanism and Protocol
# Published version, December 2026
# Licensed under the SALSA Research License
# Copyright © 2026 Abdullah Mohammed
# Prepares the GPU node: folders and the Python environment. SALSA_ROOT is the project's own work area.
# Put the image sets under $SALSA_ROOT/raw first (see code/README.md).
set -euo pipefail
export SALSA_ROOT="${SALSA_ROOT:-/opt/dlami/nvme/salsa}"
mkdir -p "$SALSA_ROOT"/{raw,cache,runs,logs}
python3 -m venv "$SALSA_ROOT/venv"
"$SALSA_ROOT/venv/bin/pip" install -q -r "$(dirname "$0")/requirements.txt"
"$SALSA_ROOT/venv/bin/python" -c "import torch; assert torch.cuda.is_available(), 'no GPU found'"
echo "ready"
