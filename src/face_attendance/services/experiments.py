"""Tạo minh chứng khảo sát tham số theo yêu cầu bài tập lớn."""

import csv
import json
from pathlib import Path

import cv2

from face_attendance.config import DATASET_DIR, EXPERIMENT_DIR
from face_attendance.vision.evaluation import evaluate_thresholds
from face_attendance.vision.preprocessing import FacePreprocessor, PreprocessingConfig


def _label_image(image, label):
    output = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    cv2.rectangle(output, (0, 0), (output.shape[1], 28), (0, 0, 0), -1)
    cv2.putText(output, label, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (255, 255, 255), 1, cv2.LINE_AA)
    return output


def run_parameter_sweep(dataset_dir=DATASET_DIR, output_dir=EXPERIMENT_DIR):
    """Khảo sát CLAHE, Gaussian, ORB và ngưỡng LBPH trên dữ liệu thật."""
    dataset_paths = sorted(Path(dataset_dir).glob("User.*.*.jpg"))
    if not dataset_paths:
        raise ValueError("Không có ảnh trong dataset để khảo sát.")

    sample = cv2.imread(str(dataset_paths[0]), cv2.IMREAD_GRAYSCALE)
    if sample is None:
        raise ValueError("Không đọc được ảnh mẫu.")

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    panels = []
    rows = []

    for clip_limit in (1.0, 2.0, 3.0):
        for kernel in (1, 3, 5):
            processor = FacePreprocessor(PreprocessingConfig(
                clahe_clip_limit=clip_limit,
                gaussian_kernel=kernel,
            ))
            processed = processor.process(sample)
            panels.append(_label_image(processed, f"CLAHE={clip_limit}, K={kernel}"))

            for nfeatures in (200, 500, 1000):
                orb = cv2.ORB_create(nfeatures=nfeatures)
                keypoints, _ = orb.detectAndCompute(processed, None)
                rows.append({
                    "clahe_clip_limit": clip_limit,
                    "gaussian_kernel": kernel,
                    "orb_nfeatures": nfeatures,
                    "orb_keypoints": len(keypoints),
                    "brightness_mean": round(float(processed.mean()), 2),
                    "contrast_std": round(float(processed.std()), 2),
                })

    panel_rows = [
        cv2.hconcat(panels[index:index + 3])
        for index in range(0, len(panels), 3)
    ]
    cv2.imwrite(str(output / "preprocessing_parameter_sweep.jpg"), cv2.vconcat(panel_rows))

    with (output / "preprocessing_orb_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    threshold_report = evaluate_thresholds(
        dataset_dir=dataset_dir,
        thresholds=(40, 60, 80, 100),
        output_dir=output_dir,
    )
    summary = {
        "sample_image": str(dataset_paths[0]),
        "preprocessing_combinations": len(panels),
        "orb_experiments": len(rows),
        "lbph": threshold_report,
    }
    with (output / "experiment_summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)
    return summary


def cli_main():
    """Entry point console cho khảo sát tham số."""
    print(json.dumps(run_parameter_sweep(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    cli_main()
