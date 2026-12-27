"""Synthetic unit tests for temperature calibration, single-shot guards, and final plots."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from inkvision.evaluation import (
    analyze_lookalike_clusters,
    benchmark_callable_latency,
    compute_calibration_metrics,
    compute_nll,
    ensure_single_shot_guard,
    fit_temperature_scaler,
    select_representative_misclassifications,
    sha256_file,
    stable_softmax,
)
from inkvision.evaluation.visualization import (
    render_calibration_chart,
    render_misclassified_gallery,
    render_per_class_f1_chart,
    render_raw_confusion_matrix_heatmap,
)
from inkvision.exceptions import ArtifactError, ConfigurationError


def _records() -> list[dict[str, object]]:
    return [
        {"class_index": 0, "ascii_code": 48, "character": "0", "group": "digit"},
        {"class_index": 1, "ascii_code": 49, "character": "1", "group": "digit"},
        {"class_index": 2, "ascii_code": 79, "character": "O", "group": "uppercase"},
        {"class_index": 3, "ascii_code": 111, "character": "o", "group": "lowercase"},
    ]


def test_temperature_scaling_reduces_nll_on_overconfident_logits() -> None:
    pytest.importorskip("scipy")
    rng = np.random.default_rng(7)
    n = 400
    y = rng.integers(0, 4, size=n, dtype=np.int64)
    logits = rng.normal(0.0, 1.0, size=(n, 4))
    logits[np.arange(n), y] += 1.5
    # Artificially overconfident scaling (sharpness 5x)
    sharp_logits = logits * 5.0

    raw_probs = stable_softmax(sharp_logits, temperature=1.0)
    assert np.allclose(raw_probs.sum(axis=1), 1.0, atol=1e-6)
    temp = fit_temperature_scaler(sharp_logits, y)
    assert temp > 1.5

    cal_probs = stable_softmax(sharp_logits, temperature=temp)
    assert compute_nll(cal_probs, y) < compute_nll(raw_probs, y)
    assert np.array_equal(np.argmax(raw_probs, axis=1), np.argmax(cal_probs, axis=1))

    cal_raw = compute_calibration_metrics(raw_probs, y, n_bins=10)
    cal_after = compute_calibration_metrics(cal_probs, y, n_bins=10)
    assert 0.0 <= cal_after["ece"] <= 1.0
    assert cal_after["ece"] < cal_raw["ece"]
    assert len(cal_after["bins"]) == 10

    with pytest.raises(ConfigurationError, match="temperature"):
        stable_softmax(sharp_logits, temperature=0.0)


def test_single_shot_guard_and_sha256(tmp_path: Path) -> None:
    report = tmp_path / "final_test_report.json"
    ensure_single_shot_guard(report)  # allowed when absent

    report.write_text('{"ok": true}\n', encoding="utf-8")
    digest = sha256_file(report)
    assert len(digest) == 64

    with pytest.raises(ArtifactError, match="already exists"):
        ensure_single_shot_guard(report)
    ensure_single_shot_guard(report, force_rerun_reason="Fix indexing bug in report serializer")


def test_lookalike_analysis_latency_and_visualizations(tmp_path: Path) -> None:
    records = _records()
    cm = np.array(
        [
            [18, 0, 2, 0],
            [0, 20, 0, 0],
            [5, 0, 14, 1],
            [3, 0, 4, 13],
        ],
        dtype=np.int64,
    )
    clusters = analyze_lookalike_clusters(cm, records, clusters=(("0", "O", "o"),))
    assert len(clusters) == 1
    assert clusters[0]["cluster"] == "0/O/o"
    assert clusters[0]["total_confusions"] == 15

    images = np.zeros((8, 28, 28), dtype=np.uint8)
    images[:, 10:18, 10:18] = 220
    yt = np.array([0, 2, 2, 3, 0, 1, 2, 3], dtype=np.int64)
    yp = np.array([2, 0, 0, 2, 0, 1, 2, 3], dtype=np.int64)
    conf = np.array([0.8, 0.9, 0.7, 0.6, 0.95, 0.99, 0.85, 0.88], dtype=np.float32)
    top_pairs = [
        {"true_class": 2, "pred_class": 0},
        {"true_class": 0, "pred_class": 2},
    ]
    samples = select_representative_misclassifications(
        images, yt, yp, conf, records, top_pairs, max_samples=4
    )
    assert len(samples) == 3

    lat = benchmark_callable_latency(
        lambda: 1 + 1,
        lambda: 2 + 2,
        batch_size=8,
        warmup=1,
        repeats_single=3,
        repeats_batch=3,
    )
    assert lat["batch_throughput_samples_per_sec"] >= 0.0

    probs = np.array([[0.1, 0.1, 0.7, 0.1]] * 8, dtype=np.float64)
    cal = compute_calibration_metrics(probs, yt, n_bins=5)
    p1 = render_raw_confusion_matrix_heatmap(cm, records, "Raw CM", tmp_path / "raw_cm.png")
    p2 = render_per_class_f1_chart(
        [{"character": r["character"], "group": r["group"], "f1": 0.7} for r in records],
        "Per Class",
        tmp_path / "f1.png",
    )
    p3 = render_misclassified_gallery(samples, "Misclassified", tmp_path / "gal.png")
    p4 = render_calibration_chart(cal, cal, probs, yt, 1.0, tmp_path / "cal.png")
    for path in (p1, p2, p3, p4):
        assert path.is_file() and path.stat().st_size > 1000
        with Image.open(path) as img:
            assert img.width > 400 and img.height > 200
