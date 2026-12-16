import argparse
import json
import sys
from pathlib import Path
from typing import Callable, Literal

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import plotly.express as px
import polars as pl
import torch
from lightning.pytorch import Trainer, seed_everything
from torch.utils.data import DataLoader, Dataset, IterableDataset, random_split
from tqdm import tqdm

from src.class_mapper import ClassMapper
from src.dataset import AnnotatedDataset, IndexedCSVDataset, build_hf_parquet_datasets
from src.feature_decoder import (
    FeatureDecoder,
    HeadOnlyCheckpoint,
    resolve_penultimate_layer,
)
from src.utils import get_device, init_model, model_transform, setup_logging

torch.set_float32_matmul_precision("high")
_logger = setup_logging(__name__)

PATH_COLUMN = "Path"
CONDITION_ORDER = ["clean", "occluded", "parts"]


def _is_rank_zero() -> bool:
    return not (
        torch.distributed.is_available()
        and torch.distributed.is_initialized()
        and torch.distributed.get_rank() != 0
    )


def _resolve_head_checkpoint(
    model_dir: Path,
    head_checkpoint: str | Path | None = None,
    head_which: Literal["best", "last"] = "best",
) -> Path | None:
    if head_checkpoint is not None:
        p = Path(head_checkpoint)
        return p if p.exists() else None
    order = (
        ("decoder_head_best.pt", "decoder_head_last.pt", "decoder_head.pt")
        if head_which == "best"
        else ("decoder_head_last.pt", "decoder_head_best.pt", "decoder_head.pt")
    )
    return next(
        (model_dir / name for name in order if (model_dir / name).exists()), None
    )


def _make_decoder(
    model: torch.nn.Module,
    num_classes: int,
    decode_from: list[str],
    lr: float,
    weight_decay: float,
    token_pool: Literal["flatten", "mean", "attentive"],
    pool_num_heads: int,
) -> FeatureDecoder:
    decoder = FeatureDecoder(
        net=model,
        target_dim=num_classes,
        target_key="TargetIdx",
        loss="cross_entropy",
        decode_from=decode_from,
        finetune_model=False,
        lr=lr,
        weight_decay=weight_decay,
        token_pool=token_pool,
        pool_num_heads=pool_num_heads,
    )
    if not decoder._hooks:
        raise RuntimeError(f"No layers matched decode_from={decode_from}.")
    return decoder


def train_classifier_head(
    feature_decoder: FeatureDecoder,
    train_dataset: Dataset,
    val_dataset: Dataset | None = None,
    batch_size: int = 64,
    max_steps: int = 1000,
    val_check_interval: int = 100,
    val_fraction: float = 0.2,
    limit_val_batches: int | float | None = None,
    num_workers: int = 0,
    seed: int = 42,
    callbacks: list | None = None,
) -> FeatureDecoder:
    if isinstance(train_dataset, IterableDataset):
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            drop_last=True,
        )
        val_loader = (
            DataLoader(
                val_dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
            )
            if val_dataset is not None
            else None
        )
        val_kwargs: dict = (
            {
                "val_check_interval": val_check_interval,
                "check_val_every_n_epoch": None,
                "limit_val_batches": (
                    limit_val_batches if limit_val_batches is not None else 50
                ),
            }
            if val_loader is not None
            else {"limit_val_batches": 0}
        )
    else:
        if val_dataset is not None:
            train_data, val_data = train_dataset, val_dataset
        else:
            n_total = len(train_dataset)  # type: ignore[arg-type]
            if n_total < 4:
                raise ValueError(f"Training dataset too small ({n_total} samples).")
            n_val = max(1, int(round(n_total * val_fraction)))
            train_data, val_data = random_split(
                train_dataset,
                [n_total - n_val, n_val],
                generator=torch.Generator().manual_seed(seed),
            )
        n_train, n_val = len(train_data), len(val_data)  # type: ignore[arg-type]
        train_loader = DataLoader(
            train_data,
            batch_size=min(batch_size, n_train),
            shuffle=True,
            num_workers=num_workers,
            drop_last=(n_train > batch_size and n_train % batch_size == 1),
        )
        val_loader = DataLoader(
            val_data,
            batch_size=min(batch_size, n_val),
            shuffle=False,
            num_workers=num_workers,
        )
        n_batches = max(1, len(train_loader))
        val_kwargs = (
            {"val_check_interval": val_check_interval, "check_val_every_n_epoch": None}
            if n_batches >= val_check_interval
            else {"check_val_every_n_epoch": max(1, val_check_interval // n_batches)}
        )
        if limit_val_batches is not None:
            val_kwargs["limit_val_batches"] = limit_val_batches

    strategy = (
        "ddp_find_unused_parameters_true" if torch.cuda.device_count() > 1 else "auto"
    )
    trainer = Trainer(
        max_epochs=-1,
        max_steps=max_steps,
        enable_checkpointing=False,
        logger=False,
        strategy=strategy,
        callbacks=callbacks,
        **val_kwargs,
    )
    trainer.fit(
        feature_decoder, train_dataloaders=train_loader, val_dataloaders=val_loader
    )
    return feature_decoder


def build_train_dataset(
    transform: Callable,
    train_annotations_file: Path | None = None,
    train_hf_parquet: str | Path | None = None,
    hf_image_column: str = "image",
    hf_label_column: str = "label",
    hf_streaming: bool = False,
    hf_shuffle_buffer: int = 10_000,
    seed: int = 42,
    train_target_column: str = "Class",
    train_filter_expr: str | None = None,
    train_class_map_file: Path | None = None,
    train_on_mapped_classes_only: bool = False,
    model_classes_file: Path | None = None,
) -> tuple[Dataset, Dataset | None, list[str]]:
    class_map = (
        json.loads(Path(train_class_map_file).read_text())
        if train_class_map_file
        else None
    )
    model_classes = (
        json.loads(Path(model_classes_file).read_text()) if model_classes_file else None
    )

    if train_hf_parquet is not None:
        return build_hf_parquet_datasets(
            source=train_hf_parquet,
            transform=transform,
            image_column=hf_image_column,
            label_column=hf_label_column,
            streaming=hf_streaming,
            shuffle_buffer_size=hf_shuffle_buffer,
            seed=seed,
            class_map=class_map,
            mapped_only=train_on_mapped_classes_only,
            model_classes=model_classes,
        )

    if train_annotations_file is None:
        raise ValueError(
            "Provide either --train_annotations_file or --train_hf_parquet."
        )

    ann = pl.read_csv(train_annotations_file)
    if train_filter_expr is not None:
        ann = ann.filter(eval(train_filter_expr))
    if (
        len(ann) == 0
        or train_target_column not in ann.columns
        or PATH_COLUMN not in ann.columns
    ):
        raise ValueError(f"Invalid/empty training split in <{train_annotations_file}>.")

    label_remap: dict[str, str | None] | None = None
    effective_filter = train_filter_expr
    if class_map is not None:
        raw_classes = ann[train_target_column].unique().to_list()
        if train_on_mapped_classes_only:
            valid = [c for c in raw_classes if class_map.get(c) is not None]
            label_remap = {c: class_map[c] for c in valid}
            in_expr = f"pl.col('{train_target_column}').is_in({valid!r})"
            effective_filter = (
                f"({train_filter_expr}) & ({in_expr})" if train_filter_expr else in_expr
            )
            class_names = sorted({v for v in label_remap.values() if v is not None})
        else:
            label_remap = {c: (class_map.get(c) or c) for c in raw_classes}
            class_names = sorted(set(label_remap.values()))
    else:
        class_names = sorted(ann[train_target_column].unique().to_list())

    base = AnnotatedDataset(
        annotations_file=train_annotations_file,
        test_columns=[PATH_COLUMN, train_target_column],
        transform=transform,
        filter_expr=effective_filter,
    )
    class_to_idx = {c: i for i, c in enumerate(class_names)}
    return (
        IndexedCSVDataset(base, train_target_column, class_to_idx, label_remap),
        None,
        class_names,
    )


def evaluate_head_on_dataset(
    model_name: str,
    feature_decoder: FeatureDecoder,
    class_names: list[str],
    transform: Callable,
    test_annotations_file: Path,
    results_folder: Path,
    test_target_column: str = "Class",
    test_filter_expr: str | None = None,
    condition_column: str | None = None,
    annotation_mapping_file: Path | None = None,
    unmapped_mode: str = "discard",
    output_suffix: str | None = None,
    batch_size: int = 64,
    num_workers: int = 0,
    title_prefix: str = "Shape Recognition",
) -> Path:
    model_dir = results_folder / model_name
    model_dir.mkdir(parents=True, exist_ok=True)

    test_ann = pl.read_csv(test_annotations_file)
    if test_filter_expr is not None:
        test_ann = test_ann.filter(eval(test_filter_expr))
    if (
        len(test_ann) == 0
        or test_target_column not in test_ann.columns
        or PATH_COLUMN not in test_ann.columns
    ):
        raise ValueError(f"Invalid/empty test split in <{test_annotations_file}>.")

    target_classes = sorted(test_ann[test_target_column].unique().to_list())
    class_mapper = None
    if annotation_mapping_file is not None:
        class_mapper = ClassMapper(
            class_names,
            target_classes,
            json.loads(annotation_mapping_file.read_text()),
            unmapped_mode=unmapped_mode,
        )
        suffix = (
            f"_{unmapped_mode}"
            if output_suffix is None
            else (f"_{output_suffix}" if output_suffix else "")
        )
    else:
        missing = set(target_classes) - set(class_names)
        if missing:
            raise ValueError(
                f"Test classes {sorted(missing)} absent from head classes. Pass --annotation_mapping_file?"
            )
        suffix = f"_{output_suffix}" if output_suffix else ""

    test_ds = AnnotatedDataset(
        annotations_file=test_annotations_file,
        test_columns=[PATH_COLUMN, test_target_column],
        transform=transform,
        filter_expr=test_filter_expr,
    )
    loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )

    device = get_device()
    feature_decoder = feature_decoder.eval().to(device=device)
    layer_records: dict[str, list[dict]] = {}
    n = 0
    with torch.inference_mode():
        for batch in tqdm(
            loader, desc=f"{model_name} [{test_annotations_file.parent.name}]"
        ):
            images = batch["Image"].to(device)
            targets, paths = batch[test_target_column], batch[PATH_COLUMN]
            preds_by_layer = feature_decoder(images)

            for layer_name, logits in preds_by_layer.items():
                if class_mapper is not None:
                    pred_idx, pred_names, probs = class_mapper.map_output(logits)
                    confs = [float(probs[i, pred_idx[i]]) for i in range(len(images))]
                else:
                    probs = torch.softmax(logits, dim=1).cpu()
                    pred_idx = probs.argmax(dim=1).tolist()
                    pred_names = [class_names[j] for j in pred_idx]
                    confs = [float(probs[i, pred_idx[i]]) for i in range(len(images))]

                recs = layer_records.setdefault(layer_name, [])
                for i in range(len(images)):
                    recs.append(
                        {
                            "SampleID": n + i,
                            "Path": paths[i],
                            "Layer": layer_name,
                            "Target": targets[i],
                            "Prediction": pred_names[i],
                            "Correct": int(pred_names[i] == targets[i]),
                            "Confidence": confs[i],
                        }
                    )
            n += len(images)

    base_cols = {
        "SampleID",
        "Path",
        "Layer",
        "Target",
        "Prediction",
        "Correct",
        "Confidence",
        test_target_column,
    }
    meta_cols = [c for c in test_ann.columns if c not in base_cols]
    meta_df = test_ann.select(meta_cols) if meta_cols else None

    df = pl.concat(
        [
            (
                pl.concat([pl.DataFrame(recs), meta_df], how="horizontal")
                if meta_df is not None
                else pl.DataFrame(recs)
            )
            for recs in layer_records.values()
        ],
        how="vertical",
    )
    preds_path = model_dir / f"predictions{suffix}.csv"
    df.write_csv(preds_path)

    primary_layer = list(layer_records.keys())[-1]
    primary_df = df.filter(pl.col("Layer") == primary_layer)
    overall_acc = float(primary_df["Correct"].mean())

    group_cols = (
        [condition_column, "Target"]
        if (condition_column and condition_column in primary_df.columns)
        else ["Target"]
    )
    per_class = (
        primary_df.group_by(group_cols)
        .agg(
            pl.col("Correct").mean().alias("Accuracy"),
            pl.col("Correct").count().alias("SampleCount"),
        )
        .sort(group_cols)
    )
    per_class.write_csv(model_dir / f"per_class_accuracy{suffix}.csv")

    if condition_column and condition_column in primary_df.columns:
        conds = primary_df[condition_column].unique().to_list()
        ordered = [c for c in CONDITION_ORDER if c in conds] + sorted(
            c for c in conds if c not in CONDITION_ORDER
        )
        order_map = {c: i for i, c in enumerate(ordered)}
        cond_df = (
            primary_df.group_by(condition_column)
            .agg(
                pl.col("Correct").mean().alias("Accuracy"),
                pl.col("Correct").count().alias("SampleCount"),
            )
            .with_columns(
                pl.col(condition_column)
                .replace_strict(order_map, default=999)
                .alias("_ord")
            )
            .sort("_ord")
            .drop("_ord")
        )
        cond_df.write_csv(model_dir / f"accuracy_by_condition{suffix}.csv")
        fig = px.bar(
            cond_df.to_dict(as_series=False),
            x=condition_column,
            y="Accuracy",
            text_auto=".1%",
            range_y=[0, 1.08],
            template="plotly_white",
            title=f"{title_prefix} — {model_name}",
        )
        fig.add_hline(y=1.0 / len(target_classes), line_dash="dash", line_color="gray")
        fig.write_image(model_dir / f"accuracy_by_condition{suffix}.png")
        summary = ", ".join(
            f"{r[condition_column]}={r['Accuracy']*100:.1f}%"
            for r in cond_df.iter_rows(named=True)
        )
        _logger.info(f"[{model_name}] Accuracy ({primary_layer}): {summary}")
    else:
        fig = px.bar(
            per_class.to_dict(as_series=False),
            x="Target",
            y="Accuracy",
            template="plotly_white",
            title=f"Accuracy per Class — {model_name} (Overall: {overall_acc*100:.1f}%)",
        )
        fig.write_image(model_dir / f"accuracy_vs_class{suffix}.png")
        _logger.info(
            f"[{model_name}] Overall Accuracy on <{test_annotations_file.parent.name}>: {overall_acc*100:.2f}%"
        )

    return preds_path


def _write_cross_model_condition_summary(
    results_folder: Path,
    condition_col: str,
    num_classes: int,
    suffix: str,
    title_prefix: str,
) -> None:
    frames = [
        pl.read_csv(d / f"accuracy_by_condition{suffix}.csv").with_columns(
            pl.lit(d.name).alias("Model")
        )
        for d in sorted(p for p in results_folder.iterdir() if p.is_dir())
        if (d / f"accuracy_by_condition{suffix}.csv").exists()
    ]
    if not frames:
        return
    combined = pl.concat(frames, how="vertical")
    combined = combined.select(
        ["Model"] + [c for c in combined.columns if c != "Model"]
    )
    combined.write_csv(results_folder / f"summary_by_condition{suffix}.csv")
    fig = px.bar(
        combined.to_dict(as_series=False),
        x="Model",
        y="Accuracy",
        color=condition_col,
        barmode="group",
        range_y=[0, 1.08],
        template="plotly_white",
        title=f"{title_prefix}: Accuracy by {condition_col} across Models",
    )
    fig.add_hline(y=1.0 / max(1, num_classes), line_dash="dash", line_color="gray")
    fig.update_xaxes(tickangle=-40)
    fig.write_image(
        results_folder / f"summary_by_condition{suffix}.png",
        width=max(900, 60 * combined["Model"].n_unique() + 200),
        height=560,
    )


def run_train_and_eval(
    model_names: list[str],
    test_annotations_files: list[str | Path],
    results_folders: list[str | Path],
    train_annotations_file: str | Path | None = None,
    train_hf_parquet: str | Path | None = None,
    hf_image_column: str = "image",
    hf_label_column: str = "label",
    hf_streaming: bool = False,
    hf_shuffle_buffer: int = 10_000,
    train_target_column: str = "Class",
    test_target_column: str | None = None,
    train_filter_expr: str | None = None,
    test_filter_expr: str | None = None,
    train_class_map_file: str | Path | None = None,
    train_on_mapped_classes_only: bool = False,
    model_classes_file: str | Path | None = None,
    annotation_mapping_file: str | Path | None = None,
    unmapped_mode: str = "discard",
    condition_column: str | None = None,
    output_suffix: str | None = None,
    record_from: list[str] | None = None,
    token_pool: Literal["flatten", "mean", "attentive"] = "attentive",
    pool_num_heads: int = 8,
    head_cache_dir: str | Path | None = None,
    head_checkpoint: str | Path | None = None,
    head_which: Literal["best", "last"] = "best",
    eval_only: bool = False,
    resume_head: bool = False,
    save_every_n_steps: int | None = None,
    overwrite_head: bool = False,
    overwrite_recordings: bool = False,
    batch_size: int = 64,
    max_steps: int = 1000,
    val_check_interval: int = 100,
    limit_val_batches: int | float | None = None,
    lr: float = 1e-4,
    weight_decay: float = 0.1,
    num_workers: int = 0,
    seed: int = 42,
    title_prefix: str = "Shape Recognition",
) -> None:
    if len(test_annotations_files) != len(results_folders):
        raise ValueError(
            "test_annotations_files and results_folders must have equal length."
        )
    if head_checkpoint is not None and len(model_names) > 1:
        raise ValueError("--head_checkpoint can only be used with a single model.")

    test_paths = [Path(p) for p in test_annotations_files]
    out_folders = [Path(p) for p in results_folders]
    for folder in out_folders:
        folder.mkdir(parents=True, exist_ok=True)

    test_target_col = test_target_column or train_target_column
    eval_map_path = Path(annotation_mapping_file) if annotation_mapping_file else None
    cache_root = Path(head_cache_dir) if head_cache_dir else out_folders[0]
    pred_suffix = (
        f"_{unmapped_mode}"
        if (eval_map_path is not None and output_suffix is None)
        else (f"_{output_suffix}" if output_suffix else "")
    )

    for model_name in model_names:
        pending = [
            (tp, rf)
            for tp, rf in zip(test_paths, out_folders)
            if overwrite_recordings
            or not (rf / model_name / f"predictions{pred_suffix}.csv").exists()
        ]
        if not pending and not overwrite_head and not resume_head:
            _logger.info(f"Results for <{model_name}> already exist; skipping.")
            continue

        model = init_model(model_name)
        transform = model_transform(model)
        model_cache_dir = cache_root / model_name
        model_cache_dir.mkdir(parents=True, exist_ok=True)

        existing = _resolve_head_checkpoint(
            model_cache_dir, head_checkpoint, head_which
        )
        if eval_only or (
            existing is not None and not overwrite_head and not resume_head
        ):
            if existing is None:
                raise FileNotFoundError(
                    f"No head checkpoint found for <{model_name}> in <{model_cache_dir}>."
                )
            ckpt = torch.load(existing, map_location="cpu", weights_only=True)
            class_names = ckpt["class_names"]
            feature_decoder = _make_decoder(
                model,
                len(class_names),
                ckpt["decode_from"],
                lr,
                weight_decay,
                ckpt.get("token_pool", token_pool),
                ckpt.get("pool_num_heads", pool_num_heads),
            )
            feature_decoder.load_head_checkpoint(ckpt)
            _logger.info(
                f"[{model_name}] Loaded head <{existing}> (step={ckpt.get('global_step')}, val_loss={ckpt.get('val_loss')})"
            )
        else:
            train_ds, val_ds, class_names = build_train_dataset(
                transform=transform,
                train_annotations_file=(
                    Path(train_annotations_file) if train_annotations_file else None
                ),
                train_hf_parquet=train_hf_parquet,
                hf_image_column=hf_image_column,
                hf_label_column=hf_label_column,
                hf_streaming=hf_streaming,
                hf_shuffle_buffer=hf_shuffle_buffer,
                seed=seed,
                train_target_column=train_target_column or "Class",
                train_filter_expr=train_filter_expr,
                train_class_map_file=(
                    Path(train_class_map_file) if train_class_map_file else None
                ),
                train_on_mapped_classes_only=train_on_mapped_classes_only,
                model_classes_file=(
                    Path(model_classes_file) if model_classes_file else None
                ),
            )
            decode_from = (
                record_from if record_from else [resolve_penultimate_layer(model)]
            )
            step_offset, best_val_loss, resume_ckpt = 0, float("inf"), None

            if resume_head and not overwrite_head:
                resume_path = _resolve_head_checkpoint(
                    model_cache_dir, head_checkpoint, "last"
                )
                if resume_path is not None:
                    resume_ckpt = torch.load(
                        resume_path, map_location="cpu", weights_only=True
                    )
                    decode_from = resume_ckpt["decode_from"]
                    class_names = resume_ckpt["class_names"]
                    token_pool = resume_ckpt.get("token_pool", token_pool)
                    pool_num_heads = resume_ckpt.get("pool_num_heads", pool_num_heads)
                    step_offset = int(resume_ckpt.get("global_step") or 0)
                    best_p = model_cache_dir / "decoder_head_best.pt"
                    if best_p.exists():
                        b_loss = torch.load(
                            best_p, map_location="cpu", weights_only=True
                        ).get("val_loss")
                        if b_loss is not None:
                            best_val_loss = float(b_loss)
                    _logger.info(
                        f"[{model_name}] Resuming from <{resume_path}> (step {step_offset}/{max_steps})"
                    )

            feature_decoder = _make_decoder(
                model,
                len(class_names),
                decode_from,
                lr,
                weight_decay,
                token_pool,
                pool_num_heads,
            )
            if resume_ckpt is not None:
                feature_decoder.load_head_checkpoint(resume_ckpt, load_optimizer=True)

            remaining = max(0, max_steps - step_offset)
            if remaining > 0:
                ckpt_cb = HeadOnlyCheckpoint(
                    save_dir=model_cache_dir,
                    model_name=model_name,
                    class_names=class_names,
                    step_offset=step_offset,
                    best_val_loss=best_val_loss,
                    save_every_n_steps=save_every_n_steps
                    or (
                        val_check_interval
                        if (val_ds is None and isinstance(train_ds, IterableDataset))
                        else None
                    ),
                )
                seed_everything(seed + step_offset, workers=True)
                feature_decoder = train_classifier_head(
                    feature_decoder=feature_decoder,
                    train_dataset=train_ds,
                    val_dataset=val_ds,
                    batch_size=batch_size,
                    max_steps=remaining,
                    val_check_interval=val_check_interval,
                    limit_val_batches=limit_val_batches,
                    num_workers=num_workers,
                    seed=seed,
                    callbacks=[ckpt_cb],
                )

            eval_ckpt_path = _resolve_head_checkpoint(model_cache_dir, None, head_which)
            if eval_ckpt_path is not None:
                eval_ckpt = torch.load(
                    eval_ckpt_path, map_location="cpu", weights_only=True
                )
                feature_decoder.load_head_checkpoint(eval_ckpt)
                _logger.info(
                    f"[{model_name}] Evaluating <{eval_ckpt_path.name}> (step={eval_ckpt.get('global_step')})"
                )

        if _is_rank_zero():
            for tp, rf in pending:
                evaluate_head_on_dataset(
                    model_name=model_name,
                    feature_decoder=feature_decoder,
                    class_names=class_names,
                    transform=transform,
                    test_annotations_file=tp,
                    results_folder=rf,
                    test_target_column=test_target_col,
                    test_filter_expr=test_filter_expr,
                    condition_column=condition_column,
                    annotation_mapping_file=eval_map_path,
                    unmapped_mode=unmapped_mode,
                    output_suffix=output_suffix,
                    batch_size=batch_size,
                    num_workers=num_workers,
                    title_prefix=title_prefix,
                )

        feature_decoder.remove_hooks()
        del feature_decoder, model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if condition_column and _is_rank_zero():
        for tp, rf in zip(test_paths, out_folders):
            _write_cross_model_condition_summary(
                rf,
                condition_column,
                pl.read_csv(tp)[test_target_col].n_unique(),
                pred_suffix,
                title_prefix,
            )


def main():
    p = argparse.ArgumentParser(
        description="Train/evaluate head-only probes on CSV or Hugging Face Parquet datasets."
    )
    p.add_argument("--models", type=str, nargs="+", dest="model_names", required=True)
    p.add_argument("--train_annotations_file", type=str, default=None)
    p.add_argument("--train_hf_parquet", type=str, default=None)
    p.add_argument("--hf_image_column", type=str, default="image")
    p.add_argument("--hf_label_column", type=str, default="label")
    p.add_argument("--hf_streaming", action="store_true")
    p.add_argument("--hf_shuffle_buffer", type=int, default=10_000)
    p.add_argument("--test_annotations_files", type=str, nargs="+", required=True)
    p.add_argument("--results_root", type=str, default="data/results/shape_recognition")
    p.add_argument("--results_folders", type=str, nargs="+", default=None)
    p.add_argument("--head_cache_dir", type=str, default=None)
    p.add_argument("--head_checkpoint", type=str, default=None)
    p.add_argument("--head_which", type=str, choices=["best", "last"], default="best")
    p.add_argument("--eval_only", action="store_true")
    p.add_argument("--resume_head", action="store_true")
    p.add_argument("--save_every_n_steps", type=int, default=None)
    p.add_argument("--train_target_column", type=str, default="Class")
    p.add_argument("--test_target_column", type=str, default=None)
    p.add_argument("--train_filter_expr", type=str, default=None)
    p.add_argument("--test_filter_expr", type=str, default=None)
    p.add_argument("--train_class_map_file", type=str, default=None)
    p.add_argument("--train_on_mapped_classes_only", action="store_true")
    p.add_argument("--model_classes_file", type=str, default=None)
    p.add_argument("--annotation_mapping_file", type=str, default=None)
    p.add_argument(
        "--unmapped_mode", type=str, choices=["discard", "not_known"], default="discard"
    )
    p.add_argument("--output_suffix", type=str, default=None)
    p.add_argument("--condition_column", type=str, default=None)
    p.add_argument("--record_from", type=str, nargs="*", default=None)
    p.add_argument(
        "--token_pool",
        type=str,
        choices=["attentive", "mean", "flatten"],
        default="attentive",
    )
    p.add_argument("--pool_num_heads", type=int, default=8)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--max_steps", type=int, default=1000)
    p.add_argument("--val_check_interval", type=int, default=100)
    p.add_argument("--limit_val_batches", type=int, default=None)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--overwrite_head", action="store_true")
    p.add_argument("--overwrite_recordings", action="store_true")

    kwargs = vars(p.parse_args())
    results_root = Path(kwargs.pop("results_root"))
    if kwargs["results_folders"] is None:
        kwargs["results_folders"] = [
            str(results_root / Path(tp).parent.name)
            for tp in kwargs["test_annotations_files"]
        ]
    run_train_and_eval(**kwargs)


if __name__ == "__main__":
    main()
