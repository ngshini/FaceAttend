import numpy as np
import pytest

from face_attendance.vision.preprocessing import (
    FacePreprocessor,
    PreprocessingConfig,
    normalize_odd_kernel,
)


def test_normalize_odd_kernel_accepts_positive_odd_values():
    assert normalize_odd_kernel(3) == 3
    assert normalize_odd_kernel(7) == 7


@pytest.mark.parametrize("value", [0, -1, 2, 4])
def test_normalize_odd_kernel_rejects_invalid_values(value):
    with pytest.raises(ValueError):
        normalize_odd_kernel(value)


def test_preprocessor_returns_normalized_grayscale_face():
    image = np.zeros((80, 120, 3), dtype=np.uint8)
    image[:, :60] = (20, 40, 80)
    image[:, 60:] = (180, 200, 220)
    processor = FacePreprocessor(
        PreprocessingConfig(size=(100, 100), clahe_clip_limit=2.0, gaussian_kernel=3)
    )

    result = processor.process(image)

    assert result.shape == (100, 100)
    assert result.dtype == np.uint8
    assert result.std() > 0


def test_quality_rejects_dark_or_blurry_images():
    processor = FacePreprocessor(PreprocessingConfig())
    dark = np.zeros((100, 100), dtype=np.uint8)

    quality = processor.measure_quality(dark)

    assert quality.accepted is False
    assert quality.brightness < 10


def test_preprocessing_config_rejects_invalid_clahe():
    with pytest.raises(ValueError):
        PreprocessingConfig(clahe_clip_limit=0)


def test_grayscale_validation_and_quality_branches():
    processor = FacePreprocessor(PreprocessingConfig(minimum_sharpness=1))
    with pytest.raises(ValueError):
        processor.to_grayscale(np.array([], dtype=np.uint8))
    with pytest.raises(ValueError):
        processor.to_grayscale(np.zeros((10, 10, 4), dtype=np.uint8))

    bright = np.full((50, 50), 255, dtype=np.uint8)
    assert processor.measure_quality(bright).reason == "Ảnh quá sáng"

    blurry = np.full((50, 50), 120, dtype=np.uint8)
    assert processor.measure_quality(blurry).reason == "Ảnh bị mờ"

    textured = np.indices((50, 50)).sum(axis=0) % 2 * 255
    assert processor.measure_quality(textured.astype(np.uint8)).accepted is True
