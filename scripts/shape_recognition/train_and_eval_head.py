import argparse
import json
import sys
from pathlib import Path
from typing import Callable, Literal

# Add project root to sys.path if not present
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import plotly.express as px
import plotly.graph_objects as go
import polars as pl
import torch
from lightning.pytorch import Trainer, seed_everything
from PIL import Image
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision.datasets import ImageFolder
from tqdm import tqdm

from src.class_mapper import ClassMapper
from src.dataset import AnnotatedDataset
from src.feature_decoder import FeatureDecoder
from src.utils import get_device, init_model, model_transform, setup_logging

torch.set_float32_matmul_precision("high")

_logger = setup_logging(__name__)

PATH_COLUMN = "Path"
CONDITION_ORDER = ["clean", "occluded", "parts"]


class IndexedCSVDataset(Dataset):
    """Wraps AnnotatedDataset to attach integer class indices for CrossEntropyLoss."""

    def __init__(
        self,
        base_dataset: AnnotatedDataset,
        target_column: str,
        class_to_idx: dict[str, int],
        label_remap: dict[str, str | None] | None = None,
    ):
        self.base = base_dataset
        self.target_column = target_column
        self.class_to_idx = class_to_idx
        self.label_remap = label_remap

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int) -> dict:
        item = self.base[idx]
        raw_label = item[self.target_column]
        mapped = self.label_remap[raw_label] if self.label_remap is not None else raw_label
        item["TargetLabel"] = mapped
        item["TargetIdx"] = self.class_to_idx[mapped]
        return item


class MappedImageFolderDataset(Dataset):
    """ImageFolder returning dicts compatible with FeatureDecoder ({Image, Path, TargetIdx})."""

    def __init__(
        self,
        root: Path | str,
        transform: Callable | None = None,
        class_map: dict[str, str | None] | None = None,
        mapped_only: bool = False,
        model_classes: list[str] | None = None,
    ):
        folder = ImageFolder(str(root))
        if model_classes is not None:
            if len(model_classes) != len(folder.classes):
                raise ValueError(
                    f"model_classes length ({len(model_classes)}) does not match "
                    f"ImageFolder class count ({len(folder.classes)}) in <{root}>."
                )
            idx_to_folder = {i: c for i, c in enumerate(model_classes)}
        else:
            idx_to_folder = {i: c for i, c in enumerate(folder.classes)}

        samples: list[tuple[str, str]] = []
        for path, folder_idx in folder.samples:
            folder_name = idx_to_folder[folder_idx]
            if class_map is not None:
                if folder_name not in class_map:
                    continue
                target_label = class_map[folder_name]
                if target_label is None:
                    if mapped_only:
                        continue
                    target_label = folder_name
            else:
                target_label = folder_name
            samples.append((path, target_label))

        if not samples:
            raise ValueError(f"No valid training images found in <{root}> after class filtering.")

        self.class_names = sorted({lbl for _, lbl in samples})
        self.class_to_idx = {c: i for i, c in enumerate(self.class_names)}
        self.samples = [(p, self.class_to_idx[lbl], lbl) for p, lbl in samples]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        path, target_idx, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return {
            "Image": img,
            "Path": path,
            "TargetLabel": label,
            "TargetIdx": target_idx,
        }


def resolve_penultimate_layer(model: torch.nn.Module) -> str:
    """Resolve the penultimate representation hook for timm, SigLIP, and V-JEPA models.

    - Standard timm classifiers (ResNet, ConvNeXt, ViT, DeiT3, FocalNet, Swin): '<clf>:in'
    - Headless timm encoders like SigLIP (get_classifier() is Identity): 'head:out'
    - V-JEPA encoders (no get_classifier(), norms_block.3 is last leaf): 'norms_block.3:out'
    """
    if hasattr(model, "get_classifier"):
        clf = model.get_classifier()
        if clf is not None and not isinstance(clf, torch.nn.Identity):
            for name, mod in model.named_modules():
                if mod is clf and name:
                    return f"{name}:in"

    named_leaves = [
        name for name, mod in model.named_modules() if name and not list(mod.children())
    ]
    if not named_leaves:
        raise RuntimeError("Could not determine penultimate layer for model.")
    return f"{named_leaves[-1]}:out"


def train_classifier_head(
    feature_decoder: FeatureDecoder,
    train_dataset: Dataset,
    batch_size: int = 64,
    max_steps: int = 1000,
    val_check_interval: int = 100,
    val_fraction: float = 0.2,
    num_workers: int = 0,
    seed: int = 42,
) -> FeatureDecoder:
    n_total = len(train_dataset)
    if n_total < 4:
        raise ValueError(f"Training dataset is too small ({n_total} samples).")

    n_val = max(1, int(round(n_total * val_fraction)))
    n_train = n_total - n_val
    generator = torch.Generator().manual_seed(seed)
    train_data, val_data = random_split(train_dataset, [n_train, n_val], generator=generator)

    # Avoid a trailing batch of size 1 (breaks BatchNorm1d in the decoder head)
    drop_last = (n_train > batch_size) and (n_train % batch_size == 1)
    train_loader = DataLoader(
        train_data,
        batch_size=min(batch_size, n_train),
        shuffle=True,
        num_workers=num_workers,
        drop_last=drop_last,
    )
    val_loader = DataLoader(
        val_data,
        batch_size=min(batch_size, n_val),
        shuffle=False,
        num_workers=num_workers,
    )

    num_train_batches = max(1, len(train_loader))
    if num_train_batches >= val_check_interval:
        trainer_val_kwargs = {
            "val_check_interval": val_check_interval,
            "check_val_every_n_epoch": None,
        }
    else:
        trainer_val_kwargs = {
            "check_val_every_n_epoch": max(1, val_check_interval // num_train_batches),
        }

    trainer = Trainer(
        max_epochs=-1,
        max_steps=max_steps,
        enable_checkpointing=False,
        logger=False,
        strategy='ddp_find_unused_parameters_true',
        **trainer_val_kwargs,
    )
    trainer.fit(feature_decoder, train_dataloaders=train_loader, val_dataloaders=val_loader)
    return feature_decoder


def _order_conditions(conditions: list[str]) -> list[str]:
    ordered = [c for c in CONDITION_ORDER if c in conditions]
    ordered += sorted(c for c in conditions if c not in ordered)
    return ordered


def plot_per_model_conditions(
    cond_df: pl.DataFrame,
    condition_col: str,
    model_name: str,
    num_classes: int,
    out_path: Path,
    title_prefix: str = "Shape Recognition",
) -> None:
    conditions = cond_df[condition_col].to_list()
    accs = cond_df["Accuracy"].to_list()
    colors = {"clean": "#2ca02c", "occluded": "#1f77b4", "parts": "#d62728"}
    bar_colors = [colors.get(c, "#1f77b4") for c in conditions]

    fig = go.Figure(
        data=go.Bar(
            x=conditions,
            y=accs,
            marker_color=bar_colors,
            text=[f"{a * 100:.1f}%" for a in accs],
            textposition="outside",
        )
    )
    chance = 1.0 / max(1, num_classes)
    fig.add_hline(
        y=chance,
        line_dash="dash",
        line_color="gray",
        annotation_text=f"Chance ({chance * 100:.1f}%)",
        annotation_position="top right",
    )
    fig.update_layout(
        title=dict(text=f"{title_prefix} — {model_name}", x=0.5, xanchor="center"),
        xaxis_title=condition_col,
        yaxis_title="Accuracy",
        template="plotly_white",
        width=680,
        height=460,
        margin=dict(l=65, r=35, t=65, b=60),
    )
    fig.update_xaxes(showline=True, linewidth=1, linecolor="black", mirror=True)
    fig.update_yaxes(
        showline=True,
        linewidth=1,
        linecolor="black",
        mirror=True,
        range=[0.0, 1.08],
        gridcolor="rgba(0,0,0,0.08)",
    )
    fig.write_image(out_path)


def plot_cross_model_condition_summary(
    results_folder: Path,
    condition_col: str,
    num_classes: int,
    suffix: str = "",
    title_prefix: str = "Shape Recognition",
) -> None:
    """Aggregate accuracy_by_condition*.csv across all evaluated models in results_folder."""
    frames = []
    cond_filename = f"accuracy_by_condition{suffix}.csv"
    for model_dir in sorted(p for p in results_folder.iterdir() if p.is_dir()):
        cond_csv = model_dir / cond_filename
        if cond_csv.exists():
            df = pl.read_csv(cond_csv).with_columns(pl.lit(model_dir.name).alias("Model"))
            frames.append(df)

    if not frames:
        return

    combined = pl.concat(frames, how="vertical")
    cols = ["Model"] + [c for c in combined.columns if c != "Model"]
    combined = combined.select(cols)
    combined.write_csv(results_folder / f"summary_by_condition{suffix}.csv")

    conditions = _order_conditions(combined[condition_col].unique().to_list())
    models = sorted(combined["Model"].unique().to_list())
    colors = {"clean": "#2ca02c", "occluded": "#1f77b4", "parts": "#d62728"}

    fig = go.Figure()
    for cond in conditions:
        sub = combined.filter(pl.col(condition_col) == cond)
        lookup = dict(zip(sub["Model"].to_list(), sub["Accuracy"].to_list()))
        fig.add_trace(
            go.Bar(
                name=str(cond),
                x=models,
                y=[lookup.get(m, float("nan")) for m in models],
                marker_color=colors.get(cond, "#1f77b4"),
            )
        )

    chance = 1.0 / max(1, num_classes)
    fig.add_hline(
        y=chance,
        line_dash="dash",
        line_color="gray",
        annotation_text=f"Chance ({chance * 100:.1f}%)",
        annotation_position="top right",
    )
    fig.update_layout(
        barmode="group",
        title=dict(
            text=f"{title_prefix}: Accuracy by {condition_col} across Models",
            x=0.5,
            xanchor="center",
        ),
        xaxis_title="Model",
        yaxis_title="Accuracy",
        legend_title_text=condition_col,
        template="plotly_white",
        width=max(900, 60 * len(models) + 220),
        height=600,
        margin=dict(l=65, r=40, t=70, b=210),
    )
    fig.update_xaxes(
        showline=True,
        linewidth=1,
        linecolor="black",
        mirror=True,
        tickangle=-40,
        tickfont=dict(size=10),
    )
    fig.update_yaxes(
        showline=True,
        linewidth=1,
        linecolor="black",
        mirror=True,
        range=[0.0, 1.08],
        gridcolor="rgba(0,0,0,0.08)",
    )
    fig.write_image(results_folder / f"summary_by_condition{suffix}.png")


def build_train_dataset(
    transform: Callable,
    train_annotations_file: Path | None = None,
    train_image_folder: Path | None = None,
    train_target_column: str = "Class",
    train_filter_expr: str | None = None,
    train_class_map_file: Path | None = None,
    train_on_mapped_classes_only: bool = False,
    model_classes_file: Path | None = None,
) -> tuple[Dataset, list[str]]:
    """Build a training dataset from either a CSV annotation file or an ImageFolder."""
    class_map: dict[str, str | None] | None = None
    if train_class_map_file is not None:
        with open(train_class_map_file, "r", encoding="utf-8") as f:
            class_map = json.load(f)

    model_classes: list[str] | None = None
    if model_classes_file is not None:
        with open(model_classes_file, "r", encoding="utf-8") as f:
            model_classes = json.load(f)

    if train_image_folder is not None:
        ds = MappedImageFolderDataset(
            root=train_image_folder,
            transform=transform,
            class_map=class_map,
            mapped_only=train_on_mapped_classes_only,
            model_classes=model_classes,
        )
        return ds, ds.class_names

    if train_annotations_file is None:
        raise ValueError("Provide either train_annotations_file or train_image_folder.")

    ann = pl.read_csv(train_annotations_file)
    if train_filter_expr is not None:
        ann = ann.filter(eval(train_filter_expr))
    if train_target_column not in ann.columns or PATH_COLUMN not in ann.columns:
        raise ValueError(
            f"Expected <{PATH_COLUMN}> and <{train_target_column}> in <{train_annotations_file}>."
        )
    if len(ann) == 0:
        raise ValueError(f"Empty training split after filtering <{train_annotations_file}>.")

    label_remap: dict[str, str | None] | None = None
    effective_filter = train_filter_expr
    if class_map is not None:
        raw_classes = ann[train_target_column].unique().to_list()
        if train_on_mapped_classes_only:
            valid_raw = [c for c in raw_classes if class_map.get(c) is not None]
            label_remap = {c: class_map[c] for c in valid_raw}
            in_expr = f"pl.col('{train_target_column}').is_in({valid_raw!r})"
            effective_filter = (
                f"({train_filter_expr}) & ({in_expr})" if train_filter_expr else in_expr
            )
            class_names = sorted({v for v in label_remap.values() if v is not None})
        else:
            label_remap = {c: (class_map.get(c) or c) for c in raw_classes}
            class_names = sorted(set(label_remap.values()))
    else:
        class_names = sorted(ann[train_target_column].unique().to_list())

    class_to_idx = {c: i for i, c in enumerate(class_names)}
    base = AnnotatedDataset(
        annotations_file=train_annotations_file,
        test_columns=[PATH_COLUMN, train_target_column],
        transform=transform,
        filter_expr=effective_filter,
    )
    return IndexedCSVDataset(base, train_target_column, class_to_idx, label_remap=label_remap), class_names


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
    model_results_dir = results_folder / model_name
    model_results_dir.mkdir(parents=True, exist_ok=True)

    test_ann = pl.read_csv(test_annotations_file)
    if test_filter_expr is not None:
        test_ann = test_ann.filter(eval(test_filter_expr))
    if test_target_column not in test_ann.columns or PATH_COLUMN not in test_ann.columns:
        raise ValueError(
            f"Expected <{PATH_COLUMN}> and <{test_target_column}> in <{test_annotations_file}>."
        )
    if len(test_ann) == 0:
        raise ValueError(f"Empty test split after filtering <{test_annotations_file}>.")

    dataset_target_classes = sorted(test_ann[test_target_column].unique().to_list())

    class_mapper: ClassMapper | None = None
    if annotation_mapping_file is not None:
        with open(annotation_mapping_file, "r", encoding="utf-8") as f:
            class_map_dict = json.load(f)
        class_mapper = ClassMapper(
            class_names,
            dataset_target_classes,
            class_map_dict,
            unmapped_mode=unmapped_mode,
        )
        suffix = f"_{unmapped_mode}" if output_suffix is None else (f"_{output_suffix}" if output_suffix else "")
    else:
        unknown = set(dataset_target_classes) - set(class_names)
        if unknown:
            raise ValueError(
                f"Test classes {sorted(unknown)} are absent from trained head classes "
                f"(count={len(class_names)}). Pass --annotation_mapping_file if remapping is needed."
            )
        suffix = f"_{output_suffix}" if output_suffix else ""

    test_base = AnnotatedDataset(
        annotations_file=test_annotations_file,
        test_columns=[PATH_COLUMN, test_target_column],
        transform=transform,
        filter_expr=test_filter_expr,
    )
    test_loader = DataLoader(
        test_base, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )

    device = get_device()
    feature_decoder = feature_decoder.eval().to(device=device)

    layer_records: dict[str, list[dict]] = {}
    n = 0
    with torch.inference_mode():
        for batch in tqdm(test_loader, desc=f"{model_name} [{test_annotations_file.parent.name}]"):
            images = batch["Image"].to(device)
            targets = batch[test_target_column]
            paths = batch[PATH_COLUMN]

            preds_by_layer = feature_decoder(images)
            bsz = len(images)

            for layer_name, logits in preds_by_layer.items():
                records = layer_records.setdefault(layer_name, [])
                if class_mapper is not None:
                    pred_indices, pred_names, probs = class_mapper.map_output(logits)
                    for i in range(bsz):
                        target_cls = targets[i]
                        pred_cls = pred_names[i]
                        records.append(
                            {
                                "SampleID": n + i,
                                "Path": paths[i],
                                "Layer": layer_name,
                                "Target": target_cls,
                                "Prediction": pred_cls,
                                "Correct": int(pred_cls == target_cls),
                                "Confidence": float(probs[i, pred_indices[i]].item()),
                            }
                        )
                else:
                    probs = torch.softmax(logits, dim=1).cpu()
                    pred_indices = probs.argmax(dim=1).tolist()
                    for i in range(bsz):
                        pred_idx = pred_indices[i]
                        pred_cls = class_names[pred_idx]
                        target_cls = targets[i]
                        records.append(
                            {
                                "SampleID": n + i,
                                "Path": paths[i],
                                "Layer": layer_name,
                                "Target": target_cls,
                                "Prediction": pred_cls,
                                "Correct": int(pred_cls == target_cls),
                                "Confidence": float(probs[i, pred_idx].item()),
                            }
                        )
            n += bsz

    base_cols = {"SampleID", "Path", "Layer", "Target", "Prediction", "Correct", "Confidence"}
    metadata_columns = [
        c for c in test_ann.columns if c not in base_cols | {test_target_column}
    ]
    meta_df = test_ann.select(metadata_columns) if metadata_columns else None

    per_layer_frames = []
    for records in layer_records.values():
        layer_df = pl.DataFrame(records)
        if meta_df is not None:
            layer_df = pl.concat([layer_df, meta_df], how="horizontal")
        per_layer_frames.append(layer_df)

    df = pl.concat(per_layer_frames, how="vertical")
    predictions_path = model_results_dir / f"predictions{suffix}.csv"
    df.write_csv(predictions_path)

    primary_layer = list(layer_records.keys())[-1]
    primary_df = df.filter(pl.col("Layer") == primary_layer)
    overall_acc = float(primary_df["Correct"].mean())

    if condition_column and condition_column in primary_df.columns:
        cond_order = _order_conditions(primary_df[condition_column].unique().to_list())
        order_map = {c: i for i, c in enumerate(cond_order)}
        cond_df = (
            primary_df.group_by(condition_column)
            .agg(
                pl.col("Correct").mean().alias("Accuracy"),
                pl.col("Correct").count().alias("SampleCount"),
            )
            .with_columns(
                pl.col(condition_column).replace_strict(order_map, default=999).alias("_ord")
            )
            .sort("_ord")
            .drop("_ord")
        )
        cond_df.write_csv(model_results_dir / f"accuracy_by_condition{suffix}.csv")
        plot_per_model_conditions(
            cond_df,
            condition_col=condition_column,
            model_name=model_name,
            num_classes=len(dataset_target_classes),
            out_path=model_results_dir / f"accuracy_by_condition{suffix}.png",
            title_prefix=title_prefix,
        )

        per_class_df = (
            primary_df.group_by([condition_column, "Target"])
            .agg(
                pl.col("Correct").mean().alias("Accuracy"),
                pl.col("Correct").count().alias("SampleCount"),
            )
            .sort([condition_column, "Target"])
        )
        per_class_df.write_csv(model_results_dir / f"per_class_accuracy{suffix}.csv")

        summary_str = ", ".join(
            f"{row[condition_column]}={row['Accuracy'] * 100:.1f}%"
            for row in cond_df.iter_rows(named=True)
        )
        _logger.info(f"[{model_name}] Accuracy ({primary_layer}): {summary_str}")
    else:
        per_class_df = (
            primary_df.group_by("Target")
            .agg(
                pl.col("Correct").mean().alias("Accuracy"),
                pl.col("Correct").count().alias("SampleCount"),
            )
            .sort("Target")
        )
        per_class_df.write_csv(model_results_dir / f"per_class_accuracy{suffix}.csv")
        fig = px.bar(
            per_class_df.to_dict(as_series=False),
            x="Target",
            y="Accuracy",
            title=f"Accuracy per Class for {model_name} (Overall: {overall_acc * 100:.1f}%)",
            labels={"Target": "Dataset Class", "Accuracy": "Accuracy"},
        )
        fig.write_image(model_results_dir / f"accuracy_vs_class{suffix}.png")
        _logger.info(
            f"[{model_name}] Overall Accuracy on <{test_annotations_file.parent.name}> "
            f"({primary_layer}): {overall_acc * 100:.2f}%"
        )

    return predictions_path


def run_train_and_eval(
    model_names: list[str],
    test_annotations_files: list[str | Path],
    results_folders: list[str | Path],
    train_annotations_file: str | Path | None = None,
    train_image_folder: str | Path | None = None,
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
    overwrite_head: bool = False,
    overwrite_recordings: bool = False,
    batch_size: int = 64,
    max_steps: int = 1000,
    val_check_interval: int = 100,
    lr: float = 1e-4,
    weight_decay: float = 0.1,
    num_workers: int = 0,
    seed: int = 42,
    title_prefix: str = "Shape Recognition",
) -> None:
    if len(test_annotations_files) != len(results_folders):
        raise ValueError("test_annotations_files and results_folders must have equal length.")

    test_paths = [Path(p) for p in test_annotations_files]
    out_folders = [Path(p) for p in results_folders]
    for folder in out_folders:
        folder.mkdir(parents=True, exist_ok=True)

    test_target_col = test_target_column or train_target_column
    train_ann_path = Path(train_annotations_file) if train_annotations_file else None
    train_img_dir = Path(train_image_folder) if train_image_folder else None
    train_map_path = Path(train_class_map_file) if train_class_map_file else None
    model_cls_path = Path(model_classes_file) if model_classes_file else None
    eval_map_path = Path(annotation_mapping_file) if annotation_mapping_file else None
    cache_root = Path(head_cache_dir) if head_cache_dir else out_folders[0]

    # Determine expected prediction filename suffix for skip checks
    if eval_map_path is not None:
        pred_suffix = f"_{unmapped_mode}" if output_suffix is None else (f"_{output_suffix}" if output_suffix else "")
    else:
        pred_suffix = f"_{output_suffix}" if output_suffix else ""

    for model_name in model_names:
        pending_evals = [
            (tp, rf)
            for tp, rf in zip(test_paths, out_folders)
            if overwrite_recordings or not (rf / model_name / f"predictions{pred_suffix}.csv").exists()
        ]
        if not pending_evals and not overwrite_head:
            _logger.info(
                f"All requested evaluations for <{model_name}> already exist. "
                "Use --overwrite_recordings to re-run."
            )
            continue

        model = init_model(model_name)
        transform = model_transform(model)
        head_path = cache_root / model_name / "decoder_head.pt"
        head_path.parent.mkdir(parents=True, exist_ok=True)

        if head_path.exists() and not overwrite_head:
            ckpt = torch.load(head_path, map_location="cpu", weights_only=True)
            decode_from = ckpt["decode_from"]
            class_names = ckpt["class_names"]
            ckpt_pool = ckpt.get("token_pool", token_pool)
            ckpt_heads = ckpt.get("pool_num_heads", pool_num_heads)
            _logger.info(
                f"[{model_name}] Loading cached decoder head from <{head_path}> "
                f"(classes={len(class_names)}, decode_from={decode_from}, token_pool={ckpt_pool})"
            )
            feature_decoder = FeatureDecoder(
                net=model,
                target_dim=len(class_names),
                target_key="TargetIdx",
                loss="cross_entropy",
                decode_from=decode_from,
                finetune_model=False,
                lr=lr,
                weight_decay=weight_decay,
                token_pool=ckpt_pool,
                pool_num_heads=ckpt_heads,
            )
            feature_decoder._decoders.load_state_dict(ckpt["decoders_state_dict"])
        else:
            train_dataset, class_names = build_train_dataset(
                transform=transform,
                train_annotations_file=train_ann_path,
                train_image_folder=train_img_dir,
                train_target_column=train_target_col_or_default(train_target_column),
                train_filter_expr=train_filter_expr,
                train_class_map_file=train_map_path,
                train_on_mapped_classes_only=train_on_mapped_classes_only,
                model_classes_file=model_cls_path,
            )
            decode_from = record_from if record_from else [resolve_penultimate_layer(model)]
            _logger.info(
                f"[{model_name}] Training head: classes={len(class_names)}, "
                f"train_samples={len(train_dataset)}, decode_from={decode_from}, token_pool={token_pool}"
            )
            feature_decoder = FeatureDecoder(
                net=model,
                target_dim=len(class_names),
                target_key="TargetIdx",
                loss="cross_entropy",
                decode_from=decode_from,
                finetune_model=False,
                lr=lr,
                weight_decay=weight_decay,
                token_pool=token_pool,
                pool_num_heads=pool_num_heads,
            )
            if not feature_decoder._hooks:
                raise RuntimeError(
                    f"No layers matched decode_from={decode_from} for model <{model_name}>."
                )

            seed_everything(seed, workers=True)
            feature_decoder = train_classifier_head(
                feature_decoder=feature_decoder,
                train_dataset=train_dataset,
                batch_size=batch_size,
                max_steps=max_steps,
                val_check_interval=val_check_interval,
                num_workers=num_workers,
                seed=seed,
            )

            torch.save(
                {
                    "model_name": model_name,
                    "decode_from": decode_from,
                    "token_pool": token_pool,
                    "pool_num_heads": pool_num_heads,
                    "class_names": class_names,
                    "decoders_state_dict": feature_decoder._decoders.state_dict(),
                },
                head_path,
            )
            _logger.info(f"[{model_name}] Saved trained head to <{head_path}>")

        for tp, rf in pending_evals:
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

    if condition_column:
        for tp, rf in zip(test_paths, out_folders):
            num_cls = pl.read_csv(tp)[test_target_col].n_unique()
            plot_cross_model_condition_summary(
                rf,
                condition_col=condition_column,
                num_classes=num_cls,
                suffix=pred_suffix,
                title_prefix=title_prefix,
            )


def train_target_col_or_default(col: str | None) -> str:
    return col if col else "Class"


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Train a penultimate classifier head (with attentive pooling for token encoders "
            "like V-JEPA) on any CSV or ImageFolder dataset and evaluate across one or more "
            "shape-recognition test sets."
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
        help="Path to training annotation CSV (mutually exclusive with --train_image_folder).",
    )
    parser.add_argument(
        "--train_image_folder",
        type=str,
        default=None,
        help="Path to ImageFolder training directory (e.g. ImageNet train/).",
    )
    parser.add_argument(
        "--test_annotations_files",
        type=str,
        nargs="+",
        required=True,
        help="One or more test annotation.csv paths to evaluate the trained head on.",
    )
    parser.add_argument(
        "--results_root",
        type=str,
        default="data/results/shape_recognition",
        help="Root directory when evaluating multiple test sets (subfolder inferred from each test file's parent dir).",
    )
    parser.add_argument(
        "--results_folders",
        type=str,
        nargs="+",
        default=None,
        help="Optional explicit results folders matching --test_annotations_files 1-to-1.",
    )
    parser.add_argument(
        "--head_cache_dir",
        type=str,
        default=None,
        help="Directory to save/load trained decoder_head.pt per model (avoids retraining across test sets).",
    )
    parser.add_argument("--train_target_column", type=str, default="Class")
    parser.add_argument("--test_target_column", type=str, default=None)
    parser.add_argument("--train_filter_expr", type=str, default=None)
    parser.add_argument("--test_filter_expr", type=str, default=None)
    parser.add_argument(
        "--train_class_map_file",
        type=str,
        default=None,
        help="Optional JSON mapping training class/folder names to target class names (or null).",
    )
    parser.add_argument(
        "--train_on_mapped_classes_only",
        action="store_true",
        help="When --train_class_map_file is set, drop null-mapped classes and train directly on target classes.",
    )
    parser.add_argument(
        "--model_classes_file",
        type=str,
        default=None,
        help="Optional ordered JSON list of class names matching sorted ImageFolder folders (e.g. data/imagenet/imagenet_synset.json).",
    )
    parser.add_argument(
        "--annotation_mapping_file",
        type=str,
        default=None,
        help="Optional JSON mapping trained head classes to test dataset classes via ClassMapper.",
    )
    parser.add_argument(
        "--unmapped_mode",
        type=str,
        choices=["discard", "not_known"],
        default="discard",
    )
    parser.add_argument(
        "--output_suffix",
        type=str,
        default=None,
        help="Optional suffix for output CSVs (e.g. 'discard' to match silhouettes.py / plot_by_difficulty.py).",
    )
    parser.add_argument(
        "--condition_column",
        type=str,
        default=None,
        help="Optional condition column (e.g. 'Condition') for condition-grouped summary plots.",
    )
    parser.add_argument(
        "--record_from",
        type=str,
        nargs="*",
        default=None,
        help="Optional layer pattern(s) to decode from. Defaults to penultimate layer.",
    )
    parser.add_argument(
        "--token_pool",
        type=str,
        choices=["attentive", "mean", "flatten"],
        default="attentive",
        help="Pooling for >2D feature tensors such as V-JEPA patch tokens (default: attentive).",
    )
    parser.add_argument("--pool_num_heads", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--max_steps", type=int, default=1000)
    parser.add_argument("--val_check_interval", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=0.1)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite_head", action="store_true")
    parser.add_argument("--overwrite_recordings", action="store_true")
    args = parser.parse_args()

    if args.results_folders is not None:
        results_folders = args.results_folders
    else:
        root = Path(args.results_root)
        results_folders = [str(root / Path(tp).parent.name) for tp in args.test_annotations_files]

    run_train_and_eval(
        model_names=args.model_names,
        test_annotations_files=args.test_annotations_files,
        results_folders=results_folders,
        train_annotations_file=args.train_annotations_file,
        train_image_folder=args.train_image_folder,
        train_target_column=args.train_target_column,
        test_target_column=args.test_target_column,
        train_filter_expr=args.train_filter_expr,
        test_filter_expr=args.test_filter_expr,
        train_class_map_file=args.train_class_map_file,
        train_on_mapped_classes_only=args.train_on_mapped_classes_only,
        model_classes_file=args.model_classes_file,
        annotation_mapping_file=args.annotation_mapping_file,
        unmapped_mode=args.unmapped_mode,
        condition_column=args.condition_column,
        output_suffix=args.output_suffix,
        record_from=args.record_from,
        token_pool=args.token_pool,
        pool_num_heads=args.pool_num_heads,
        head_cache_dir=args.head_cache_dir,
        overwrite_head=args.overwrite_head,
        overwrite_recordings=args.overwrite_recordings,
        batch_size=args.batch_size,
        max_steps=args.max_steps,
        val_check_interval=args.val_check_interval,
        lr=args.lr,
        weight_decay=args.weight_decay,
        num_workers=args.num_workers,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
