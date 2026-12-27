"""Unit tests for memmap cache, stratified splits, classical batches, and PyTorch loaders."""

from __future__ import annotations

import gzip
import struct
from pathlib import Path

import numpy as np
import pytest

from inkvision.data.idx import IDX_IMAGE_MAGIC, IDX_LABEL_MAGIC
from inkvision.exceptions import ConfigurationError
from inkvision.preprocessing import (
    AugmentationConfig,
    ImagePreprocessor,
    build_train_augmentation,
    create_dataloaders,
    create_emnist_dataset,
    create_train_val_indices,
    iter_flattened_batches,
    load_memmap_split,
    prepare_memmap_cache,
)


def _write_gz_split(raw_dir: Path, split: str, images: np.ndarray, labels: np.ndarray) -> None:
    img_path = raw_dir / f"emnist-byclass-{split}-images-idx3-ubyte.gz"
    lbl_path = raw_dir / f"emnist-byclass-{split}-labels-idx1-ubyte.gz"
    with gzip.open(img_path, "wb") as gz:
        gz.write(struct.pack(">IIII", IDX_IMAGE_MAGIC, images.shape[0], 28, 28))
        gz.write(images.astype(np.uint8).tobytes())
    with gzip.open(lbl_path, "wb") as gz:
        gz.write(struct.pack(">II", IDX_LABEL_MAGIC, labels.shape[0]))
        gz.write(labels.astype(np.uint8).tobytes())


def test_prepare_and_load_memmap_cache_orients_once(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    cache_dir = tmp_path / "cache"
    raw_dir.mkdir()

    # Asymmetric marker in raw IDX coordinates.
    train_raw = np.zeros((10, 28, 28), dtype=np.uint8)
    train_raw[:, 2, 10] = 200
    train_lbl = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1], dtype=np.uint8)
    test_raw = train_raw[:4].copy()
    test_lbl = np.array([0, 1, 0, 1], dtype=np.uint8)

    _write_gz_split(raw_dir, "train", train_raw, train_lbl)
    _write_gz_split(raw_dir, "test", test_raw, test_lbl)

    paths = prepare_memmap_cache(raw_dir, cache_dir, chunk_size=4)
    assert all(p.is_file() for p in paths.values())

    tr_imgs, tr_lbls = load_memmap_split(cache_dir, "train")
    assert tr_imgs.shape == (10, 28, 28)
    assert tr_imgs.dtype == np.uint8
    assert tr_imgs[0, 10, 2] == 200  # transposed upright
    assert np.array_equal(tr_lbls, train_lbl)

    # Reusing cache should preserve existing mtime without rewriting.
    mtime_before = paths["train_images"].stat().st_mtime_ns
    prepare_memmap_cache(raw_dir, cache_dir, overwrite=False)
    assert paths["train_images"].stat().st_mtime_ns == mtime_before


def test_stratified_train_val_indices_deterministic_and_disjoint() -> None:
    labels = np.array([0] * 10 + [1] * 20 + [2] * 10, dtype=np.uint8)
    tr_a, va_a = create_train_val_indices(labels, val_fraction=0.2, seed=42)
    tr_b, va_b = create_train_val_indices(labels, val_fraction=0.2, seed=42)

    assert np.array_equal(tr_a, tr_b)
    assert np.array_equal(va_a, va_b)
    assert np.intersect1d(tr_a, va_a).size == 0
    assert tr_a.size + va_a.size == labels.size
    # Class counts in val: 20% of 10/20/10 = 2/4/2
    assert np.bincount(labels[va_a]).tolist() == [2, 4, 2]


def test_iter_flattened_batches_preserves_labels_and_range() -> None:
    imgs = np.full((7, 28, 28), 128, dtype=np.uint8)
    lbls = np.arange(7, dtype=np.uint8)
    batches = list(iter_flattened_batches(imgs, lbls, batch_size=3))
    assert [x.shape for x, _ in batches] == [(3, 784), (3, 784), (1, 784)]
    all_y = np.concatenate([y for _, y in batches])
    assert np.array_equal(all_y, lbls.astype(np.int64))
    assert float(batches[0][0][0, 0]) == pytest.approx(128.0 / 255.0)


def test_augmentation_config_guards() -> None:
    assert build_train_augmentation(AugmentationConfig()) is None
    with pytest.raises(ConfigurationError, match="max_rotation_deg"):
        AugmentationConfig(enabled=True, max_rotation_deg=45.0)
    with pytest.raises(ConfigurationError, match="scale_range"):
        AugmentationConfig(enabled=True, scale_range=(0.5, 1.5))


def test_pytorch_dataset_loaders_and_training_only_augmentation() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")

    train_imgs = np.zeros((20, 28, 28), dtype=np.uint8)
    for i in range(20):
        train_imgs[i, 8:20, 10:18] = 50 + i * 10
    train_lbls = np.array([0] * 10 + [1] * 10, dtype=np.uint8)
    test_imgs = train_imgs[:6].copy()
    test_lbls = np.array([0, 1, 0, 1, 0, 1], dtype=np.uint8)

    # Validation and test datasets must reject transforms.
    with pytest.raises(ConfigurationError, match="forbidden"):
        create_emnist_dataset(test_imgs, test_lbls, split="val", transform=lambda x: x)
    with pytest.raises(ConfigurationError, match="forbidden"):
        create_emnist_dataset(test_imgs, test_lbls, split="test", transform=lambda x: x)

    aug = build_train_augmentation(AugmentationConfig(enabled=True, gaussian_noise_std=0.01))
    assert aug is not None

    bundle = create_dataloaders(
        train_imgs,
        train_lbls,
        test_imgs,
        test_lbls,
        val_fraction=0.2,
        batch_size=4,
        seed=7,
        preprocessor=ImagePreprocessor(),
        train_transform=aug,
    )

    x_tr, y_tr = next(iter(bundle.train))
    assert x_tr.shape == (4, 1, 28, 28)
    assert x_tr.dtype == torch.float32
    assert y_tr.shape == (4,)

    # Validation and test iteration must be deterministic across repeated passes.
    val_pass_1 = [(x, y) for x, y in bundle.val]
    val_pass_2 = [(x, y) for x, y in bundle.val]
    assert all(
        torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
        for a, b in zip(val_pass_1, val_pass_2, strict=True)
    )

    test_x = torch.cat([x for x, _ in bundle.test], dim=0)
    test_y = torch.cat([y for _, y in bundle.test], dim=0)
    assert test_x.shape == (6, 1, 28, 28)
    assert torch.equal(test_y, torch.tensor(test_lbls, dtype=torch.long))
