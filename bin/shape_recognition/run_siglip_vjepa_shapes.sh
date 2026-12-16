#!/bin/bash
# Train a single classifier head per model (SigLIP + V-JEPA with attentive token pooling)
# and evaluate across all 7 shape recognition datasets.
#
# Usage (ImageNet ImageFolder training -> 1000-class head mapped via imagenet_to_silhouettes.json):
#   ./bin/shape_recognition/run_siglip_vjepa_shapes.sh /path/to/imagenet/train
#
# Or pass --train_annotations_file to train_and_eval_head.py directly for CSV-based training.

set -euo pipefail

TRAIN_IMAGE_FOLDER="${1:-data/datasets/imagenet/train}"

MODELS=(
  "vit_so400m_patch14_siglip_378.v2_webli"
  "vjepa2_1_vit_large_384"
)

TEST_ANNOTATIONS=(
  "data/datasets/shape_recognition/dotted-line-drawings/annotation.csv"
  "data/datasets/shape_recognition/segmented/annotation.csv"
  "data/datasets/shape_recognition/navon-outlines/annotation.csv"
  "data/datasets/shape_recognition/textured/annotation.csv"
  "data/datasets/shape_recognition/navon-shapes/annotation.csv"
  "data/datasets/shape_recognition/composite-lines/annotation.csv"
  "data/datasets/shape_recognition/composite-letters/annotation.csv"
)

uv run python -m scripts.shape_recognition.train_and_eval_head \
  --models "${MODELS[@]}" \
  --train_image_folder "${TRAIN_IMAGE_FOLDER}" \
  --model_classes_file "data/imagenet/imagenet_synset.json" \
  --annotation_mapping_file "data/imagenet/imagenet_to_silhouettes.json" \
  --unmapped_mode discard \
  --test_annotations_files "${TEST_ANNOTATIONS[@]}" \
  --results_root "data/results/shape_recognition" \
  --head_cache_dir "data/results/shape_recognition/_trained_heads/imagenet" \
  --token_pool attentive \
  --batch_size 64 \
  --max_steps 5000 \
  --val_check_interval 500 \
  --overwrite_recordings
