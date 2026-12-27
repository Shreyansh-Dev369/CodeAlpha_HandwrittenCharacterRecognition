"""Synthetic unit tests for InkVisionCNN architecture, training, checkpointing, and plots."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from inkvision.exceptions import ArtifactError, ConfigurationError
from inkvision.models.cnn.config import CNNArchitectureConfig, CNNTrainingConfig
from inkvision.preprocessing.config import AugmentationConfig


def _synthetic_records(num_classes: int = 6) -> list[dict[str, object]]:
    return [
        {"class_index": 0, "ascii_code": 48, "character": "0", "group": "digit"},
        {"class_index": 1, "ascii_code": 49, "character": "1", "group": "digit"},
        {"class_index": 2, "ascii_code": 79, "character": "O", "group": "uppercase"},
        {"class_index": 3, "ascii_code": 67, "character": "C", "group": "uppercase"},
        {"class_index": 4, "ascii_code": 111, "character": "o", "group": "lowercase"},
        {"class_index": 5, "ascii_code": 99, "character": "c", "group": "lowercase"},
    ][:num_classes]


def _synthetic_images(
    num_classes: int = 6,
    samples_per_class: int = 8,
    seed: int = 7,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    images = np.zeros((num_classes * samples_per_class, 28, 28), dtype=np.uint8)
    labels = np.empty(num_classes * samples_per_class, dtype=np.int64)
    cursor = 0
    for cls in range(num_classes):
        for _ in range(samples_per_class):
            arr = rng.integers(0, 12, size=(28, 28), dtype=np.uint8)
            r0 = 2 + (cls * 3) % 18
            c0 = 2 + (cls * 4) % 18
            arr[r0 : r0 + 6, c0 : c0 + 6] = rng.integers(180, 255, size=(6, 6), dtype=np.uint8)
            images[cursor] = arr
            labels[cursor] = cls
            cursor += 1
    return images, labels


def test_cnn_forward_output_shape_62_logits_and_input_validation() -> None:
    torch = pytest.importorskip("torch")
    from inkvision.models.cnn import build_cnn_model, count_parameters

    arch = CNNArchitectureConfig(num_classes=62, channels=(16, 32, 64), head_dim=128)
    model = build_cnn_model(arch)
    model.eval()
    total, trainable = count_parameters(model)
    assert total > 0 and total == trainable

    x = torch.rand(4, 1, 28, 28, dtype=torch.float32)
    with torch.no_grad():
        logits = model(x)
    assert logits.shape == (4, 62)
    assert logits.dtype == torch.float32
    assert torch.isfinite(logits).all()

    with pytest.raises(ConfigurationError, match="4D"):
        model(torch.rand(4, 28, 28))
    with pytest.raises(ConfigurationError, match="channel"):
        model(torch.rand(4, 3, 28, 28))
    with pytest.raises(ConfigurationError, match="spatial size"):
        model(torch.rand(4, 1, 32, 32))
    with pytest.raises(ConfigurationError, match="NaN"):
        bad = x.clone()
        bad[0, 0, 0, 0] = float("nan")
        model(bad)
    with pytest.raises(ConfigurationError, match="at least one"):
        model(torch.rand(0, 1, 28, 28))


def test_cnn_loss_and_single_synthetic_training_batch() -> None:
    torch = pytest.importorskip("torch")
    from inkvision.models.cnn import (
        apply_training_affine_batch,
        build_cnn_model,
        build_optimizer,
        train_one_epoch,
    )

    torch.manual_seed(42)
    arch = CNNArchitectureConfig(num_classes=6, channels=(8, 16, 32), head_dim=32)
    cfg = CNNTrainingConfig(
        run_id="one_batch",
        epochs=1,
        batch_size=8,
        augmentation=AugmentationConfig(enabled=True, max_rotation_deg=6.0),
    )
    model = build_cnn_model(arch)
    optimizer = build_optimizer(model, cfg)
    criterion = torch.nn.CrossEntropyLoss()

    x = torch.rand(8, 1, 28, 28)
    y = torch.tensor([0, 1, 2, 3, 4, 5, 0, 1], dtype=torch.long)
    aug_x = apply_training_affine_batch(x, cfg.augmentation)
    assert aug_x.shape == x.shape
    assert torch.isfinite(aug_x).all()

    ds = torch.utils.data.TensorDataset(x, y)
    loader = torch.utils.data.DataLoader(ds, batch_size=8)
    loss, acc = train_one_epoch(
        model,
        criterion,
        optimizer,
        device=torch.device("cpu"),
        loader=loader,
        aug_config=cfg.augmentation,
    )
    assert np.isfinite(loss) and loss > 0.0
    assert 0.0 <= acc <= 1.0


def test_cnn_end_to_end_synthetic_train_checkpoint_reload_and_repro(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("sklearn")
    from inkvision.models.cnn import (
        EarlyStopping,
        benchmark_cnn_latency,
        load_cnn_checkpoint,
        load_cnn_for_inference,
        predict_cnn_single_image,
        resolve_device,
        train_cnn_model,
    )
    from inkvision.models.cnn.visualization import (
        render_cnn_vs_classical_chart,
        render_training_curves_chart,
    )

    assert resolve_device("cpu").type == "cpu"
    es = EarlyStopping(metric="macro_f1", patience=2, min_delta=1e-4)
    assert es.step(0.5, 1) == (True, False)
    assert es.step(0.5, 2) == (False, False)
    assert es.step(0.49, 3) == (False, True)

    images, labels = _synthetic_images(num_classes=6, samples_per_class=8, seed=13)
    records = _synthetic_records(6)
    arch = CNNArchitectureConfig(num_classes=6, channels=(8, 16, 32), head_dim=32)
    train_cfg = CNNTrainingConfig(
        run_id="synth_cnn",
        seed=42,
        val_fraction=0.25,
        batch_size=12,
        eval_batch_size=12,
        epochs=2,
        device="cpu",
        early_stopping_patience=2,
    )

    res_a = train_cnn_model(
        images,
        labels,
        records,
        arch_config=arch,
        train_config=train_cfg,
        model_dir=tmp_path / "m_a",
        exp_dir=tmp_path / "e_a",
    )
    res_b = train_cnn_model(
        images,
        labels,
        records,
        arch_config=arch,
        train_config=train_cfg,
        model_dir=tmp_path / "m_b",
        exp_dir=tmp_path / "e_b",
    )
    assert len(res_a.history) == 2
    assert res_a.split_metadata["val_indices_sha256"] == res_b.split_metadata["val_indices_sha256"]
    assert res_a.history[0]["train_loss"] == pytest.approx(res_b.history[0]["train_loss"], abs=1e-5)

    # Refuse overwrite without explicit flag.
    with pytest.raises(ArtifactError, match="already exists"):
        train_cnn_model(
            images,
            labels,
            records,
            arch_config=arch,
            train_config=train_cfg,
            model_dir=tmp_path / "m_a",
            exp_dir=tmp_path / "e_a",
        )

    # Reload and verify exact logit consistency + CPU inference + single-image Top-K.
    reloaded, payload = load_cnn_for_inference(
        tmp_path / "m_a", device="cpu", expected_num_classes=6, verify_checksum=True
    )
    assert int(payload["arch_config"]["num_classes"]) == 6
    sample = torch.rand(4, 1, 28, 28)
    with torch.no_grad():
        assert torch.allclose(res_a.model.cpu()(sample), reloaded(sample), atol=1e-6)

    single = predict_cnn_single_image(
        reloaded,
        Image.fromarray(images[0], mode="L"),
        device="cpu",
        already_canonical=True,
        class_records=records,
        top_k=3,
    )
    assert 0 <= int(single["predicted_class"]) < 6
    assert single["score_type"] == "probability"
    assert len(single["top_k"]) == 3

    lat = benchmark_cnn_latency(reloaded, sample, device="cpu", warmup=1, repeats=2)
    assert lat["single_image_ms"] >= 0.0

    # Invalid checkpoint checks.
    with pytest.raises(ArtifactError, match="does not exist"):
        load_cnn_checkpoint(tmp_path / "missing.pt")
    with pytest.raises(ArtifactError, match="num_classes"):
        load_cnn_checkpoint(res_a.best_checkpoint_path, expected_num_classes=62)

    # Charts write valid PNGs.
    p1 = render_training_curves_chart(res_a.history, "Synth Curves", tmp_path / "curves.png")
    p2 = render_cnn_vs_classical_chart(
        [
            {
                "label": "synth_cnn",
                "subtitle": "CNN",
                "val_accuracy": res_a.best_val_metrics["accuracy"],
                "val_macro_f1": res_a.best_val_metrics["macro_f1"],
                "val_weighted_f1": res_a.best_val_metrics["weighted_f1"],
                "selected_best": True,
            }
        ],
        tmp_path / "cmp.png",
    )
    for path in (p1, p2):
        assert path.is_file() and path.stat().st_size > 1000
        with Image.open(path) as img:
            assert img.width > 500 and img.height > 200
