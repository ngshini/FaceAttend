"""Đánh giá định lượng và khảo sát ngưỡng cho mô hình LBPH."""

import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from face_attendance.config import DATASET_DIR, EXPERIMENT_DIR
from face_attendance.vision.preprocessing import FacePreprocessor


def parse_student_id(path):
    parts = Path(path).name.split(".")
    if len(parts) != 4 or parts[0] != "User":
        raise ValueError(f"Tên file không đúng quy ước: {Path(path).name}")
    try:
        return int(parts[1])
    except ValueError as exc:
        raise ValueError(f"Student ID không hợp lệ: {Path(path).name}") from exc


def split_samples_by_person(paths, test_ratio=0.2):
    if not 0 < test_ratio < 1:
        raise ValueError("test_ratio phải nằm giữa 0 và 1.")

    grouped = defaultdict(list)
    for path in paths:
        grouped[parse_student_id(path)].append(Path(path))

    train_paths, test_paths = [], []
    for samples in grouped.values():
        samples.sort(key=lambda item: int(item.name.split(".")[2]))
        if len(samples) < 2:
            train_paths.extend(samples)
            continue
        test_count = max(1, int(round(len(samples) * test_ratio)))
        test_count = min(test_count, len(samples) - 1)
        train_paths.extend(samples[:-test_count])
        test_paths.extend(samples[-test_count:])
    return train_paths, test_paths


def calculate_classification_metrics(expected, predicted):
    if len(expected) != len(predicted) or not expected:
        raise ValueError("Hai danh sách nhãn phải cùng độ dài và không rỗng.")

    labels = sorted(set(expected))
    correct = sum(actual == guess for actual, guess in zip(expected, predicted))
    rejected = sum(guess is None for guess in predicted)
    precisions, recalls, f1_scores = [], [], []

    for label in labels:
        tp = sum(a == label and p == label for a, p in zip(expected, predicted))
        fp = sum(a != label and p == label for a, p in zip(expected, predicted))
        fn = sum(a == label and p != label for a, p in zip(expected, predicted))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        precisions.append(precision)
        recalls.append(recall)
        f1_scores.append(f1)

    count = len(expected)
    return {
        "samples": count,
        "accuracy": correct / count,
        "macro_precision": sum(precisions) / len(precisions),
        "macro_recall": sum(recalls) / len(recalls),
        "macro_f1": sum(f1_scores) / len(f1_scores),
        "rejection_rate": rejected / count,
    }


def create_confusion_matrix(expected, predicted):
    """Tạo ma trận nhầm lẫn; cột cuối biểu diễn mẫu bị từ chối."""
    labels = sorted(set(expected))
    label_to_index = {label: index for index, label in enumerate(labels)}
    matrix = [[0] * (len(labels) + 1) for _ in labels]
    for actual, guess in zip(expected, predicted):
        row = label_to_index[actual]
        column = label_to_index.get(guess, len(labels))
        matrix[row][column] += 1
    return labels + ["REJECTED"], matrix


def load_faces(paths, preprocessor):
    faces, labels = [], []
    for path in paths:
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            continue
        faces.append(preprocessor.process(image))
        labels.append(parse_student_id(path))
    return faces, labels


def evaluate_thresholds(
    dataset_dir=DATASET_DIR,
    thresholds=(40, 60, 80, 100),
    test_ratio=0.2,
    output_dir=EXPERIMENT_DIR,
):
    paths = sorted(Path(dataset_dir).glob("User.*.*.jpg"))
    train_paths, test_paths = split_samples_by_person(paths, test_ratio)
    if not test_paths:
        raise ValueError("Không đủ dữ liệu để tạo tập test.")

    processor = FacePreprocessor()
    train_faces, train_labels = load_faces(train_paths, processor)
    test_faces, test_labels = load_faces(test_paths, processor)
    if len(set(train_labels)) < 2:
        raise ValueError("Cần ít nhất 2 người có dữ liệu huấn luyện.")

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(train_faces, np.asarray(train_labels, dtype=np.int32))

    raw_predictions = [recognizer.predict(face) for face in test_faces]
    results = []
    predictions_by_threshold = {}
    for threshold in thresholds:
        predictions = [
            student_id if distance < threshold else None
            for student_id, distance in raw_predictions
        ]
        metrics = calculate_classification_metrics(test_labels, predictions)
        metrics["threshold"] = threshold
        results.append(metrics)
        predictions_by_threshold[threshold] = predictions

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    with (output_path / "threshold_metrics.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    with (output_path / "threshold_metrics.json").open("w", encoding="utf-8") as file:
        json.dump(results, file, ensure_ascii=False, indent=2)

    best = max(results, key=lambda item: (item["macro_f1"], item["accuracy"]))
    confusion_labels, confusion = create_confusion_matrix(
        test_labels,
        predictions_by_threshold[best["threshold"]],
    )
    with (output_path / "confusion_matrix.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.writer(file)
        writer.writerow(["actual/predicted", *confusion_labels])
        for actual_label, row in zip(sorted(set(test_labels)), confusion):
            writer.writerow([actual_label, *row])
    return {"best": best, "results": results, "train_size": len(train_faces), "test_size": len(test_faces)}


def cli_main():
    """Entry point console cho quy trình đánh giá."""
    report = evaluate_thresholds()
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    cli_main()
