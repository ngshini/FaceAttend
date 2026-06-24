"""Tiền xử lý khuôn mặt bằng các kỹ thuật trong Chương 2."""

from dataclasses import dataclass

import cv2
import numpy as np


def normalize_odd_kernel(value):
    """Kiểm tra kích thước kernel Gaussian là số lẻ dương."""
    if value <= 0 or value % 2 == 0:
        raise ValueError("Kích thước kernel phải là số lẻ dương.")
    return value


@dataclass(frozen=True)
class PreprocessingConfig:
    size: tuple = (160, 160)
    clahe_clip_limit: float = 2.0
    clahe_grid_size: tuple = (8, 8)
    gaussian_kernel: int = 3
    minimum_brightness: float = 35.0
    maximum_brightness: float = 225.0
    minimum_sharpness: float = 25.0

    def __post_init__(self):
        normalize_odd_kernel(self.gaussian_kernel)
        if self.clahe_clip_limit <= 0:
            raise ValueError("CLAHE clip limit phải lớn hơn 0.")


@dataclass(frozen=True)
class FaceQuality:
    brightness: float
    sharpness: float
    accepted: bool
    reason: str


class FacePreprocessor:
    """Chuẩn hóa kích thước, độ sáng và nhiễu trước khi nhận dạng."""

    def __init__(self, config=None):
        self.config = config or PreprocessingConfig()
        self._clahe = cv2.createCLAHE(
            clipLimit=self.config.clahe_clip_limit,
            tileGridSize=self.config.clahe_grid_size,
        )

    @staticmethod
    def to_grayscale(image):
        if image is None or image.size == 0:
            raise ValueError("Ảnh đầu vào rỗng.")
        if image.ndim == 2:
            return image.astype(np.uint8, copy=False)
        if image.ndim == 3 and image.shape[2] == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        raise ValueError("Ảnh phải là ảnh xám hoặc BGR 3 kênh.")

    def process(self, image):
        gray = self.to_grayscale(image)
        resized = cv2.resize(gray, self.config.size, interpolation=cv2.INTER_AREA)
        equalized = self._clahe.apply(resized)
        return cv2.GaussianBlur(
            equalized,
            (self.config.gaussian_kernel, self.config.gaussian_kernel),
            0,
        )

    def measure_quality(self, image):
        gray = self.to_grayscale(image)
        brightness = float(np.mean(gray))
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())

        if brightness < self.config.minimum_brightness:
            return FaceQuality(brightness, sharpness, False, "Ảnh quá tối")
        if brightness > self.config.maximum_brightness:
            return FaceQuality(brightness, sharpness, False, "Ảnh quá sáng")
        if sharpness < self.config.minimum_sharpness:
            return FaceQuality(brightness, sharpness, False, "Ảnh bị mờ")
        return FaceQuality(brightness, sharpness, True, "Đạt chất lượng")

