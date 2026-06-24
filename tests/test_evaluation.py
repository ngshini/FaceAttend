from pathlib import Path

import cv2
import numpy as np
import pytest

from face_attendance.vision.evaluation import (
    calculate_classification_metrics,
    create_confusion_matrix,
    evaluate_thresholds,
    load_faces,
    parse_student_id,
    split_samples_by_person,
)
from face_attendance.vision.training import get_images_and_labels


def test_parse_student_id_reads_dataset_convention():
    assert parse_student_id(Path("User.15.20.jpg")) == 15


@pytest.mark.parametrize("name", ["face.jpg", "User.x.1.jpg", "User.2.jpg"])
def test_parse_student_id_rejects_invalid_names(name):
    with pytest.raises(ValueError):
        parse_student_id(Path(name))


def test_split_samples_keeps_each_identity_in_train_and_test():
    paths = [
        Path(f"User.{student_id}.{index}.jpg")
        for student_id in (1, 2)
        for index in range(1, 11)
    ]

    train, test = split_samples_by_person(paths, test_ratio=0.2)

    assert len(train) == 16
    assert len(test) == 4
    assert {parse_student_id(path) for path in train} == {1, 2}
    assert {parse_student_id(path) for path in test} == {1, 2}


def test_metrics_report_accuracy_and_macro_scores():
    metrics = calculate_classification_metrics(
        expected=[1, 1, 2, 2],
        predicted=[1, 2, 2, None],
    )

    assert metrics["accuracy"] == pytest.approx(0.5)
    assert metrics["rejection_rate"] == pytest.approx(0.25)
    assert 0 <= metrics["macro_precision"] <= 1
    assert 0 <= metrics["macro_recall"] <= 1
    assert 0 <= metrics["macro_f1"] <= 1


def test_confusion_matrix_includes_rejected_predictions():
    labels, matrix = create_confusion_matrix(
        expected=[1, 1, 2],
        predicted=[1, None, 1],
    )

    assert labels == [1, 2, "REJECTED"]
    assert matrix == [
        [1, 0, 1],
        [1, 0, 0],
    ]


def test_split_and_metrics_validate_arguments():
    with pytest.raises(ValueError):
        split_samples_by_person([], test_ratio=1)
    with pytest.raises(ValueError):
        calculate_classification_metrics([], [])


def test_split_keeps_single_sample_in_training():
    train, test = split_samples_by_person([Path("User.1.1.jpg")])
    assert train == [Path("User.1.1.jpg")]
    assert test == []


def test_evaluation_pipeline_writes_metrics_and_confusion_matrix(tmp_path):
    dataset = tmp_path / "dataset"
    output = tmp_path / "experiments"
    dataset.mkdir()
    rng = np.random.default_rng(123)

    for student_id in (1, 2):
        for index in range(1, 7):
            image = rng.integers(0, 35, size=(160, 160), dtype=np.uint8)
            center = (45, 80) if student_id == 1 else (115, 80)
            cv2.circle(image, center, 25, 180 + student_id * 20, -1)
            cv2.imwrite(str(dataset / f"User.{student_id}.{index}.jpg"), image)

    report = evaluate_thresholds(
        dataset_dir=dataset,
        thresholds=(40, 80),
        output_dir=output,
    )

    assert report["train_size"] == 10
    assert report["test_size"] == 2
    assert (output / "threshold_metrics.csv").exists()
    assert (output / "threshold_metrics.json").exists()
    assert (output / "confusion_matrix.csv").exists()


def test_load_faces_skips_unreadable_files(tmp_path):
    from face_attendance.vision.preprocessing import FacePreprocessor

    missing = tmp_path / "User.1.1.jpg"
    faces, labels = load_faces([missing], FacePreprocessor())
    assert faces == []
    assert labels == []


def test_training_loader_can_filter_orphan_student_ids(tmp_path):
    for student_id in (1, 2):
        image = np.full((80, 80), 80 + student_id * 40, dtype=np.uint8)
        cv2.circle(image, (40, 40), 20, 220, -1)
        cv2.imwrite(str(tmp_path / f"User.{student_id}.1.jpg"), image)

    faces, labels = get_images_and_labels(tmp_path, allowed_student_ids={2})

    assert len(faces) == 1
    assert labels == [2]
