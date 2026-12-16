import argparse
import sys
from pathlib import Path

# Add project root to sys.path if not present
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.shape_recognition.train_and_eval_head import run_train_and_eval


def main(
    model_names: list[str],
    train_annotations_file: str | None = None,
    test_annotations_file: str | None = None,
    annotations_file: str | None = None,
    record_from: list[str] | None = None,
    token_pool: str = "attentive",
    pool_num_heads: int = 8,
    results_folder: str = "data/results/shape_recognition/bregman-bs",
    batch_size: int = 64,
    max_steps: int = 1000,
    val_check_interval: int = 100,
    lr: float = 1e-4,
    weight_decay: float = 0.1,
    num_workers: int = 0,
    seed: int = 42,
    overwrite_head: bool = False,
    overwrite_recordings: bool = False,
):
    if train_annotations_file and test_annotations_file:
        train_path = train_annotations_file
        test_path = test_annotations_file
        train_filter = "pl.col('Condition') == 'clean'"
        test_filter = None  # evaluate clean, occluded, and parts on unseen layouts
    elif annotations_file:
        train_path = annotations_file
        test_path = annotations_file
        train_filter = "pl.col('Condition') == 'clean'"
        test_filter = "pl.col('Condition') != 'clean'"
    else:
        raise ValueError(
            "Provide either (--train_annotations_file and --test_annotations_file) "
            "or a single --annotations_file."
        )

    run_train_and_eval(
        model_names=model_names,
        test_annotations_files=[test_path],
        results_folders=[results_folder],
        train_annotations_file=train_path,
        train_target_column="Character",
        test_target_column="Character",
        train_filter_expr=train_filter,
        test_filter_expr=test_filter,
        condition_column="Condition",
        record_from=record_from,
        token_pool=token_pool,  # type: ignore[arg-type]
        pool_num_heads=pool_num_heads,
        head_cache_dir=results_folder,
        overwrite_head=overwrite_head or overwrite_recordings,
        overwrite_recordings=overwrite_recordings,
        batch_size=batch_size,
        max_steps=max_steps,
        val_check_interval=val_check_interval,
        lr=lr,
        weight_decay=weight_decay,
        num_workers=num_workers,
        seed=seed,
        title_prefix="Bregman's Letters",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Train penultimate classifier heads on clean Bregman's Letters "
            "(supports timm, SigLIP, and V-JEPA with attentive token pooling) "
            "and evaluate on clean/occluded/parts test sets."
        )
    )
    parser.add_argument(
        "--models",
        type=str,
        nargs="+",
        dest="model_names",
        required=True,
        help="List of model names (timm, SigLIP, V-JEPA).",
    )
    parser.add_argument(
        "--train_annotations_file",
        type=str,
        default=None,
        help="Path to clean-only training annotation.csv (recommended, separate seed from test).",
    )
    parser.add_argument(
        "--test_annotations_file",
        type=str,
        default=None,
        help="Path to test annotation.csv containing clean, occluded, and parts conditions.",
    )
    parser.add_argument(
        "--annotations_file",
        type=str,
        default=None,
        help="Fallback single annotation.csv (trains on clean, tests on occluded/parts).",
    )
    parser.add_argument(
        "--record_from",
        type=str,
        nargs="*",
        default=None,
        help="Optional layer pattern(s) to decode from. Defaults to penultimate features.",
    )
    parser.add_argument(
        "--token_pool",
        type=str,
        choices=["attentive", "mean", "flatten"],
        default="attentive",
        help="Pooling for >2D feature tensors such as V-JEPA patch tokens (default: attentive).",
    )
    parser.add_argument("--pool_num_heads", type=int, default=8)
    parser.add_argument(
        "--results_folder",
        type=str,
        default="data/results/shape_recognition/bregman-bs",
        help="Directory to store evaluation results.",
    )
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--max_steps", type=int, default=1000)
    parser.add_argument("--val_check_interval", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=0.1)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--overwrite_head",
        action="store_true",
        help="Retrain the classifier head even if decoder_head.pt already exists.",
    )
    parser.add_argument(
        "--overwrite_recordings",
        action="store_true",
        help="Overwrite existing predictions if already present.",
    )
    args = parser.parse_args()
    main(**vars(args))
