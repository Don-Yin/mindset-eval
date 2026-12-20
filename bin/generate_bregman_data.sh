#!/bin/bash

# Generate clean-only training layouts (seed 0; stride 100_000, attempts < 25_000)
uv run mindset generate bregman_bs \
  --clean-only \
  --random-layout \
  --num-samples 200 \
  --seed 0 \
  --output-folder "data/datasets/shape_recognition/bregman-bs/train"

# Generate test layouts with clean, occluded, and parts conditions (disjoint seed 50000)
uv run mindset generate bregman_bs \
  --no-clean-only \
  --num-samples 50 \
  --seed 50000 \
  --output-folder "data/datasets/shape_recognition/bregman-bs/test"
