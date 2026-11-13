#!/usr/bin/env bash
set -euo pipefail

python -m src.train --config configs/e0_centernet.yaml
python -m src.train --config configs/e1_early_fusion.yaml
python -m src.train --config configs/e2_giou.yaml
python -m src.train --config configs/e3_full.yaml

