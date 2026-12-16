import glob
import io
import itertools
from pathlib import Path
from typing import Callable

import numpy as np
import polars as pl
import torch
from PIL import Image
from torch.utils.data import Dataset, IterableDataset, get_worker_info

from src.utils import setup_logging

_logger = setup_logging(__name__)


class AnnotatedDataset(Dataset):
    def __init__(
        self,
        annotations_file: str | Path,
        test_columns: str | list[str],
        transform: Callable | None = None,
        filter_expr: str | None = None,
    ) -> None:
        annotations_file = Path(annotations_file)
        if isinstance(test_columns, str):
            test_columns = [test_columns]

        annotations = pl.read_csv(annotations_file)
        if filter_expr is not None:
            annotations =  annotations.filter(eval(filter_expr))

        float64_cols = [c for c, dtype in annotations.schema.items() if dtype == pl.Float64]
        if float64_cols:
            annotations = annotations.with_columns([pl.col(c).cast(pl.Float32) for c in float64_cols])

        self._root = annotations_file.parent
        self.annotations = annotations
        self.test_columns = test_columns
        self.transform = transform

    def __len__(self) -> int:
        return len(self.annotations)

    def __getitem__(self, idx: int) -> dict:
        row = self.annotations.row(idx, named=True)
        result = {}
        for k in self.test_columns:
            try:
                v = row[k]
                if k.endswith('Path'):
                    img = Image.open(self._root / v).convert("RGB")
                    if self.transform is not None:
                        img = self.transform(img)
                    result[k.replace('Path', 'Image')] = img
                    result[k] = str(self._root / v)
                else:
                    if isinstance(v, float):
                        v = np.float32(v)
                    result[k] = v
            except KeyError:
                _logger.warning(f"Key {k} not found in annotations file. Make sure this is correct.")
        return result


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


def _decode_hf_image(raw) -> Image.Image:
    """Convert any Hugging Face datasets image representation into an RGB PIL Image."""
    if isinstance(raw, Image.Image):
        return raw.convert("RGB")
    if isinstance(raw, dict):
        if raw.get("bytes") is not None:
            return Image.open(io.BytesIO(raw["bytes"])).convert("RGB")
        if raw.get("path"):
            return Image.open(raw["path"]).convert("RGB")
    if isinstance(raw, (bytes, bytearray)):
        return Image.open(io.BytesIO(raw)).convert("RGB")
    if isinstance(raw, (str, Path)):
        return Image.open(raw).convert("RGB")
    raise TypeError(f"Unsupported image representation in Hugging Face dataset: {type(raw)}")


class HFMapDataset(Dataset):
    """Map-style PyTorch Dataset wrapper around a Hugging Face datasets.Dataset."""

    def __init__(
        self,
        hf_ds,
        image_column: str,
        label_column: str,
        transform: Callable | None = None,
        label_remap: dict[int | str, int] | None = None,
    ):
        self.hf_ds = hf_ds
        self.image_column = image_column
        self.label_column = label_column
        self.transform = transform
        self.label_remap = label_remap

    def __len__(self) -> int:
        return len(self.hf_ds)

    def __getitem__(self, idx: int) -> dict:
        row = self.hf_ds[idx]
        img = _decode_hf_image(row[self.image_column])
        if self.transform is not None:
            img = self.transform(img)
        raw_lbl = row[self.label_column]
        target_idx = self.label_remap[raw_lbl] if self.label_remap is not None else int(raw_lbl)
        return {"Image": img, "TargetIdx": target_idx}


class HFIterableDataset(IterableDataset):
    """Streaming PyTorch IterableDataset wrapper around a Hugging Face IterableDataset."""

    def __init__(
        self,
        hf_ds,
        image_column: str,
        label_column: str,
        transform: Callable | None = None,
        label_remap: dict[int | str, int] | None = None,
        shuffle: bool = False,
        buffer_size: int = 10_000,
        seed: int = 42,
    ):
        super().__init__()
        self.hf_ds = hf_ds
        self.image_column = image_column
        self.label_column = label_column
        self.transform = transform
        self.label_remap = label_remap
        self.shuffle = shuffle
        self.buffer_size = buffer_size
        self.seed = seed
        self._epoch = 0

    def __iter__(self):
        ds = self.hf_ds
        if self.shuffle:
            ds = ds.shuffle(seed=self.seed + self._epoch, buffer_size=self.buffer_size)
        self._epoch += 1

        rank, world_size = 0, 1
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            rank = torch.distributed.get_rank()
            world_size = torch.distributed.get_world_size()

        worker = get_worker_info()
        worker_id = worker.id if worker is not None else 0
        num_workers = worker.num_workers if worker is not None else 1

        total_shards = world_size * num_workers
        shard_id = rank * num_workers + worker_id

        iterator = iter(ds)
        if total_shards > 1:
            iterator = itertools.islice(iterator, shard_id, None, total_shards)

        for row in iterator:
            raw_lbl = row[self.label_column]
            if self.label_remap is not None:
                if raw_lbl not in self.label_remap:
                    continue
                target_idx = self.label_remap[raw_lbl]
            else:
                target_idx = int(raw_lbl)
            img = _decode_hf_image(row[self.image_column])
            if self.transform is not None:
                img = self.transform(img)
            yield {"Image": img, "TargetIdx": target_idx}


def _load_hf_parquet_splits(source: str | Path, streaming: bool = False):
    """Load train (and optional validation) splits from local Hugging Face Parquet files or disk."""
    try:
        from datasets import DatasetDict, load_dataset, load_from_disk
    except ImportError as exc:
        raise ImportError(
            "Loading Hugging Face Parquet datasets requires the 'datasets' library. "
            "Install it with `uv add datasets` or `pip install datasets`."
        ) from exc

    source_str = str(source)
    p = Path(source_str)

    # 1. Hugging Face save_to_disk directory
    if p.is_dir() and any(
        (p / marker).exists()
        for marker in ("dataset_dict.json", "dataset_info.json", "state.json")
    ):
        loaded = load_from_disk(source_str)
        if isinstance(loaded, DatasetDict):
            train_ds = loaded["train"] if "train" in loaded else next(iter(loaded.values()))
            val_ds = loaded.get("validation") or loaded.get("val")
        else:
            train_ds, val_ds = loaded, None
        if streaming:
            train_ds = train_ds.to_iterable_dataset()
            val_ds = val_ds.to_iterable_dataset() if val_ds is not None else None
        return train_ds, val_ds

    # 2. Directory containing .parquet shards (directly, in <dir>/data/, or nested)
    if p.is_dir():
        parquet_files = sorted(p.glob("*.parquet"))
        if not parquet_files and (p / "data").is_dir():
            parquet_files = sorted((p / "data").glob("*.parquet"))
        if not parquet_files:
            parquet_files = sorted(p.rglob("*.parquet"))
        if not parquet_files:
            raise FileNotFoundError(f"No .parquet files found under <{p}>.")

        train_files = [str(f) for f in parquet_files if f.stem.lower().startswith("train")]
        val_files = [str(f) for f in parquet_files if f.stem.lower().startswith("val")]
        if not train_files:
            train_files = [str(f) for f in parquet_files]

        data_files: dict[str, list[str]] = {"train": train_files}
        if val_files:
            data_files["validation"] = val_files

        _logger.info(
            f"Loading Hugging Face Parquet dataset from <{p}> "
            f"(train_shards={len(train_files)}, val_shards={len(val_files)}, streaming={streaming})"
        )
        ds_dict = load_dataset("parquet", data_files=data_files, streaming=streaming)
        return ds_dict["train"], ds_dict.get("validation")

    # 3. Single .parquet file or glob pattern
    matched = sorted(glob.glob(source_str)) if any(ch in source_str for ch in "*?[]") else [source_str]
    if not matched or not Path(matched[0]).exists():
        raise FileNotFoundError(f"No parquet files matched <{source_str}>.")
    _logger.info(
        f"Loading Hugging Face Parquet dataset from <{source_str}> "
        f"(shards={len(matched)}, streaming={streaming})"
    )
    ds_dict = load_dataset("parquet", data_files={"train": matched}, streaming=streaming)
    return ds_dict["train"], None


def build_hf_parquet_datasets(
    source: str | Path,
    transform: Callable,
    image_column: str = "image",
    label_column: str = "label",
    streaming: bool = False,
    shuffle_buffer_size: int = 10_000,
    seed: int = 42,
    class_map: dict[str, str | None] | None = None,
    mapped_only: bool = False,
    model_classes: list[str] | None = None,
) -> tuple[Dataset, Dataset | None, list[str]]:
    """Build (train_dataset, optional_val_dataset, class_names) from Hugging Face Parquet shards."""
    train_hf, val_hf = _load_hf_parquet_splits(source, streaming=streaming)

    feat = train_hf.features.get(label_column) if getattr(train_hf, "features", None) else None
    if model_classes is not None:
        raw_class_names = list(model_classes)
    elif feat is not None and hasattr(feat, "names") and feat.names:
        raw_class_names = list(feat.names)
    elif not streaming:
        unique_labels = sorted(set(train_hf[label_column]))
        raw_class_names = [str(x) for x in unique_labels]
    else:
        raise ValueError(
            "Cannot infer class names in streaming mode without ClassLabel metadata or "
            "--model_classes_file (e.g. data/imagenet/imagenet_synset.json)."
        )

    label_remap: dict[int | str, int] | None = None
    if class_map is not None and mapped_only:
        mapped_targets = sorted(
            {class_map[c] for c in raw_class_names if class_map.get(c) is not None}
        )
        target_to_idx = {t: i for i, t in enumerate(mapped_targets)}
        label_remap = {}
        for idx, cname in enumerate(raw_class_names):
            tgt = class_map.get(cname)
            if tgt is not None:
                label_remap[idx] = target_to_idx[tgt]
                label_remap[cname] = target_to_idx[tgt]
        class_names = mapped_targets

        if not streaming:
            train_labels = train_hf[label_column]
            keep_train = [i for i, lbl in enumerate(train_labels) if lbl in label_remap]
            train_hf = train_hf.select(keep_train)
            if val_hf is not None:
                val_labels = val_hf[label_column]
                keep_val = [i for i, lbl in enumerate(val_labels) if lbl in label_remap]
                val_hf = val_hf.select(keep_val)
    else:
        class_names = raw_class_names
        if feat is None and not streaming:
            sample_lbl = train_hf[0][label_column]
            if isinstance(sample_lbl, str):
                label_remap = {c: i for i, c in enumerate(class_names)}

    if streaming:
        train_ds: Dataset = HFIterableDataset(
            train_hf,
            image_column=image_column,
            label_column=label_column,
            transform=transform,
            label_remap=label_remap,
            shuffle=True,
            buffer_size=shuffle_buffer_size,
            seed=seed,
        )
        val_ds: Dataset | None = (
            HFIterableDataset(
                val_hf,
                image_column=image_column,
                label_column=label_column,
                transform=transform,
                label_remap=label_remap,
                shuffle=False,
            )
            if val_hf is not None
            else None
        )
    else:
        train_ds = HFMapDataset(
            train_hf,
            image_column=image_column,
            label_column=label_column,
            transform=transform,
            label_remap=label_remap,
        )
        val_ds = (
            HFMapDataset(
                val_hf,
                image_column=image_column,
                label_column=label_column,
                transform=transform,
                label_remap=label_remap,
            )
            if val_hf is not None
            else None
        )

    return train_ds, val_ds, class_names
