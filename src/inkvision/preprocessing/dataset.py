"""Memory-efficient EMNIST cache, stratified split, classical iterator, and PyTorch loaders."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from inkvision.data.acquisition import BYCLASS_FILENAMES
from inkvision.data.idx import iter_idx_image_chunks, read_idx_labels
from inkvision.data.orientation import orient_emnist_image
from inkvision.exceptions import ConfigurationError, DatasetNotReadyError
from inkvision.preprocessing.pipeline import ImagePreprocessor
from inkvision.utils.logging import get_logger

if TYPE_CHECKING:
    from torch.utils.data import DataLoader

logger = get_logger("preprocessing.dataset")

CACHE_FILENAMES: dict[str, str] = {
    "train_images": "train_images_oriented_uint8.npy",
    "train_labels": "train_labels_uint8.npy",
    "test_images": "test_images_oriented_uint8.npy",
    "test_labels": "test_labels_uint8.npy",
}


def prepare_memmap_cache(
    raw_dir: Path,
    cache_dir: Path,
    *,
    chunk_size: int = 8192,
    overwrite: bool = False,
) -> dict[str, Path]:
    """Write a single oriented ``uint8`` ``.npy`` memmap cache per split for fast random access.

    Raw EMNIST files are gzip-compressed and cannot be seeked randomly during shuffled
    PyTorch training. Caching oriented ``uint8`` once avoids repeated decompression
    and avoids storing bloated ``float32`` or duplicated flattened ``(N, 784)`` copies.
    """
    src_dir = Path(raw_dir)
    dst_dir = Path(cache_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    targets = {key: dst_dir / name for key, name in CACHE_FILENAMES.items()}

    if not overwrite and all(p.is_file() and p.stat().st_size > 0 for p in targets.values()):
        logger.info("Reusing existing oriented memmap cache in %s.", dst_dir)
        return targets

    for split in ("train", "test"):
        img_gz = src_dir / BYCLASS_FILENAMES[f"{split}_images"]
        lbl_gz = src_dir / BYCLASS_FILENAMES[f"{split}_labels"]
        if not img_gz.is_file() or not lbl_gz.is_file():
            raise DatasetNotReadyError(f"Missing raw EMNIST {split} files in {src_dir}.")

        label_header, labels = read_idx_labels(lbl_gz)
        out_img_path = targets[f"{split}_images"]
        out_lbl_path = targets[f"{split}_labels"]

        mmap: np.ndarray | None = None
        cursor = 0
        for header, chunk in iter_idx_image_chunks(img_gz, chunk_size=chunk_size):
            if mmap is None:
                if header.count != label_header.count:
                    raise ConfigurationError(
                        f"{split} image count ({header.count}) != "
                        f"label count ({label_header.count})."
                    )
                mmap = np.lib.format.open_memmap(
                    out_img_path,
                    mode="w+",
                    dtype=np.uint8,
                    shape=(header.count, header.rows, header.cols),
                )
            batch_len = int(chunk.shape[0])
            mmap[cursor : cursor + batch_len] = orient_emnist_image(chunk)
            cursor += batch_len

        if mmap is None:
            raise DatasetNotReadyError(f"No images read from {img_gz}.")
        mmap.flush()
        del mmap
        np.save(out_lbl_path, labels)
        logger.info(
            "Cached oriented %s split: images=%s labels=%s",
            split,
            out_img_path.name,
            out_lbl_path.name,
        )

    return targets


def load_memmap_split(
    cache_dir: Path,
    split: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Load an oriented ``uint8`` EMNIST partition as read-only memory-mapped arrays."""
    if split not in ("train", "test"):
        raise ConfigurationError(f"split must be 'train' or 'test', got {split!r}.")
    img_path = Path(cache_dir) / CACHE_FILENAMES[f"{split}_images"]
    lbl_path = Path(cache_dir) / CACHE_FILENAMES[f"{split}_labels"]
    if not img_path.is_file() or not lbl_path.is_file():
        raise DatasetNotReadyError(
            f"Memmap cache missing for {split!r} in {cache_dir}. Run prepare_memmap_cache first."
        )
    images = np.load(img_path, mmap_mode="r")
    labels = np.load(lbl_path, mmap_mode="r")
    return images, labels


def create_train_val_indices(
    labels: np.ndarray,
    *,
    val_fraction: float = 0.1,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Create deterministic stratified train/validation indices from official train labels only."""
    if isinstance(val_fraction, bool) or not (0.0 < val_fraction < 0.5):
        raise ConfigurationError("val_fraction must be strictly between 0.0 and 0.5.")

    rng = np.random.default_rng(seed)
    labels_arr = np.asarray(labels)
    train_parts: list[np.ndarray] = []
    val_parts: list[np.ndarray] = []

    for cls in np.unique(labels_arr):
        cls_indices = np.flatnonzero(labels_arr == cls)
        if cls_indices.size < 2:
            raise ConfigurationError(
                f"Class {int(cls)} has fewer than 2 samples ({cls_indices.size}); cannot stratify."
            )
        rng.shuffle(cls_indices)
        n_val = max(1, round(cls_indices.size * val_fraction))
        n_val = min(n_val, cls_indices.size - 1)
        val_parts.append(cls_indices[:n_val])
        train_parts.append(cls_indices[n_val:])

    train_idx = np.sort(np.concatenate(train_parts)).astype(np.int64)
    val_idx = np.sort(np.concatenate(val_parts)).astype(np.int64)
    return train_idx, val_idx


def iter_flattened_batches(
    images: np.ndarray,
    labels: np.ndarray,
    *,
    indices: np.ndarray | None = None,
    preprocessor: ImagePreprocessor | None = None,
    batch_size: int = 4096,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield normalized ``(B, 784)`` ``float32`` batches for memory-safe classical ML."""
    if batch_size <= 0:
        raise ConfigurationError("batch_size must be a positive integer.")
    if images.shape[0] != labels.shape[0]:
        raise ConfigurationError("images and labels must have the same leading dimension.")

    prep = preprocessor or ImagePreprocessor()
    order = np.arange(images.shape[0], dtype=np.int64) if indices is None else np.asarray(indices)

    for start in range(0, order.shape[0], batch_size):
        batch_idx = order[start : start + batch_size]
        raw_batch = np.asarray(images[batch_idx])
        flat_x = prep.preprocess_batch(raw_batch, apply_orientation=False, flatten=True)
        batch_y = np.asarray(labels[batch_idx], dtype=np.int64)
        yield flat_x, batch_y


def create_emnist_dataset(
    images: np.ndarray,
    labels: np.ndarray,
    *,
    split: str,
    indices: np.ndarray | None = None,
    preprocessor: ImagePreprocessor | None = None,
    apply_orientation: bool = False,
    transform: Callable | None = None,
):
    """Instantiate a PyTorch ``Dataset`` wrapping EMNIST images with strict split guards.

    Passing ``transform`` for ``val`` or ``test`` splits raises ``ConfigurationError``
    so augmentation cannot leak into evaluation.
    """
    if split not in ("train", "val", "test"):
        raise ConfigurationError(f"split must be 'train', 'val', or 'test', got {split!r}.")
    if split != "train" and transform is not None:
        raise ConfigurationError(f"Augmentation/transform is forbidden for split={split!r}.")
    if images.shape[0] != labels.shape[0]:
        raise ConfigurationError("images and labels must have the same length.")

    import torch
    from torch.utils.data import Dataset

    prep = preprocessor or ImagePreprocessor()
    idx_array = None if indices is None else np.asarray(indices, dtype=np.int64)

    class _EMNISTDataset(Dataset):  # type: ignore[type-arg]
        def __init__(self) -> None:
            self.images = images
            self.labels = labels
            self.indices = idx_array
            self.split = split
            self.preprocessor = prep
            self.apply_orientation = apply_orientation
            self.transform = transform

        def __len__(self) -> int:
            return int(self.images.shape[0] if self.indices is None else self.indices.shape[0])

        def __getitem__(self, item: int) -> tuple[torch.Tensor, int]:
            row = int(item if self.indices is None else self.indices[item])
            chw = self.preprocessor.preprocess_dataset_image(
                np.asarray(self.images[row]),
                apply_orientation=self.apply_orientation,
            )
            tensor = torch.from_numpy(chw)
            if self.transform is not None:
                tensor = self.transform(tensor)
            return tensor, int(self.labels[row])

    return _EMNISTDataset()


@dataclass(frozen=True)
class DataLoaderBundle:
    """Container holding train, validation, and test PyTorch DataLoaders."""

    train: DataLoader
    val: DataLoader
    test: DataLoader


def create_dataloaders(
    train_images: np.ndarray,
    train_labels: np.ndarray,
    test_images: np.ndarray,
    test_labels: np.ndarray,
    *,
    val_fraction: float = 0.1,
    batch_size: int = 128,
    eval_batch_size: int | None = None,
    seed: int = 42,
    num_workers: int = 0,
    preprocessor: ImagePreprocessor | None = None,
    train_transform: Callable | None = None,
    apply_orientation: bool = False,
) -> DataLoaderBundle:
    """Create reproducible train/val/test PyTorch DataLoaders.

    Shuffling and optional augmentation apply strictly to ``train``. Validation and
    test loaders are deterministic and never augmented or shuffled.
    """
    if batch_size <= 0:
        raise ConfigurationError("batch_size must be a positive integer.")

    import torch
    from torch.utils.data import DataLoader

    prep = preprocessor or ImagePreprocessor()
    train_idx, val_idx = create_train_val_indices(
        train_labels,
        val_fraction=val_fraction,
        seed=seed,
    )

    train_ds = create_emnist_dataset(
        train_images,
        train_labels,
        split="train",
        indices=train_idx,
        preprocessor=prep,
        apply_orientation=apply_orientation,
        transform=train_transform,
    )
    val_ds = create_emnist_dataset(
        train_images,
        train_labels,
        split="val",
        indices=val_idx,
        preprocessor=prep,
        apply_orientation=apply_orientation,
        transform=None,
    )
    test_ds = create_emnist_dataset(
        test_images,
        test_labels,
        split="test",
        indices=None,
        preprocessor=prep,
        apply_orientation=apply_orientation,
        transform=None,
    )

    generator = torch.Generator()
    generator.manual_seed(seed)
    pin_memory = bool(torch.cuda.is_available())
    ev_batch = eval_batch_size or batch_size

    return DataLoaderBundle(
        train=DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
            generator=generator,
        ),
        val=DataLoader(
            val_ds,
            batch_size=ev_batch,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        ),
        test=DataLoader(
            test_ds,
            batch_size=ev_batch,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        ),
    )
