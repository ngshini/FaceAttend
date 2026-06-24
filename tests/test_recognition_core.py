import cv2
import numpy as np
import pytest

from face_attendance.vision.recognition import (
    ORBReferenceIndex,
    RecognitionStabilizer,
    lbph_similarity,
)


def test_stabilizer_confirms_only_after_required_consistent_frames():
    stabilizer = RecognitionStabilizer(window_size=5, required_votes=3)

    assert stabilizer.add(7) is None
    assert stabilizer.add(7) is None
    assert stabilizer.add(None) is None
    assert stabilizer.add(7) == 7


def test_stabilizer_does_not_confirm_conflicting_predictions():
    stabilizer = RecognitionStabilizer(window_size=5, required_votes=4)
    predictions = [1, 2, 1, 2, 1]

    confirmed = [stabilizer.add(value) for value in predictions]

    assert all(value is None for value in confirmed)


def test_stabilizer_can_reset_after_attendance():
    stabilizer = RecognitionStabilizer(window_size=3, required_votes=2)
    stabilizer.add(4)
    assert stabilizer.add(4) == 4

    stabilizer.reset()

    assert stabilizer.add(4) is None


def test_stabilizer_rejects_impossible_vote_configuration():
    with pytest.raises(ValueError):
        RecognitionStabilizer(window_size=3, required_votes=4)


def test_lbph_similarity_is_clipped_and_validated():
    assert lbph_similarity(20, 40) == pytest.approx(0.5)
    assert lbph_similarity(100, 40) == 0
    with pytest.raises(ValueError):
        lbph_similarity(10, 0)


def test_orb_index_verifies_a_textured_reference():
    image = np.zeros((160, 160), dtype=np.uint8)
    for point in ((30, 30), (80, 30), (30, 80), (100, 100)):
        cv2.circle(image, point, 12, 255, 2)
        cv2.line(image, (point[0] - 10, point[1]), (point[0] + 10, point[1]), 180, 2)

    index = ORBReferenceIndex(nfeatures=300)
    assert index.verify(1, image).accepted is False
    index.add_reference(1, image)

    result = index.verify(1, image, minimum_good_matches=2)

    assert result.accepted is True
    assert result.good_matches >= 2
