"""Các thành phần nhận dạng độc lập với camera và cơ sở dữ liệu."""

from collections import Counter, deque
from dataclasses import dataclass

import cv2
import numpy as np


class RecognitionStabilizer:
    """Chỉ xác nhận khi một ID xuất hiện đủ số lần trong cửa sổ frame."""

    def __init__(self, window_size=8, required_votes=5):
        if required_votes > window_size or required_votes <= 0:
            raise ValueError("required_votes phải nằm trong window_size.")
        self.window_size = window_size
        self.required_votes = required_votes
        self._history = deque(maxlen=window_size)

    def add(self, student_id):
        self._history.append(student_id)
        valid = [value for value in self._history if value is not None]
        if not valid:
            return None
        candidate, votes = Counter(valid).most_common(1)[0]
        return candidate if votes >= self.required_votes else None

    def reset(self):
        self._history.clear()


@dataclass(frozen=True)
class ORBVerification:
    accepted: bool
    good_matches: int
    match_ratio: float


class ORBReferenceIndex:
    """Xác minh dự đoán LBPH bằng đối sánh đặc trưng ORB (Chương 3)."""

    def __init__(self, nfeatures=500, ratio_threshold=0.75):
        self.orb = cv2.ORB_create(nfeatures=nfeatures)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.ratio_threshold = ratio_threshold
        self.references = {}

    def add_reference(self, student_id, face_image):
        _, descriptors = self.orb.detectAndCompute(face_image, None)
        if descriptors is not None and len(descriptors) > 0:
            self.references.setdefault(student_id, []).append(descriptors)

    def verify(self, student_id, face_image, minimum_good_matches=4):
        references = self.references.get(student_id, [])
        _, query = self.orb.detectAndCompute(face_image, None)
        if query is None or not references:
            return ORBVerification(False, 0, 0.0)

        best_good = 0
        best_ratio = 0.0
        for reference in references:
            if len(reference) < 2 or len(query) < 2:
                continue
            pairs = self.matcher.knnMatch(query, reference, k=2)
            good = [
                first
                for pair in pairs
                if len(pair) == 2
                for first, second in [pair]
                if first.distance < self.ratio_threshold * second.distance
            ]
            ratio = len(good) / max(1, len(pairs))
            if len(good) > best_good:
                best_good = len(good)
                best_ratio = ratio

        return ORBVerification(
            accepted=best_good >= minimum_good_matches,
            good_matches=best_good,
            match_ratio=best_ratio,
        )


def lbph_similarity(distance, threshold):
    """Chuẩn hóa khoảng cách LBPH để hiển thị, không gọi là accuracy."""
    if threshold <= 0:
        raise ValueError("Ngưỡng LBPH phải lớn hơn 0.")
    return float(np.clip(1.0 - (distance / threshold), 0.0, 1.0))

