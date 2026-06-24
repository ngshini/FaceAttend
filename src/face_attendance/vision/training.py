# =========================================================
# Chuc nang: Doc toan bo anh trong data/faces/, trich xuat nhan (label)
# tu ten file, va huan luyen mo hinh nhan dien khuon mat LBPH
# (Local Binary Patterns Histograms).
# =========================================================

import cv2
import numpy as np
import os
from PIL import Image
from face_attendance.config import (
    CLAHE_CLIP_LIMIT,
    DATASET_DIR,
    FACE_IMAGE_SIZE,
    GAUSSIAN_KERNEL,
    TRAINER_DIR,
    TRAINER_FILE,
)
from face_attendance.vision.preprocessing import FacePreprocessor, PreprocessingConfig


def get_images_and_labels(dataset_path, allowed_student_ids=None):
    """
    Duyet qua tat ca file trong data/faces/, voi quy uoc ten file
    'User.<student_id>.<so_thu_tu>.jpg':
      - Doc anh, chuyen ve numpy array (muc xam)
      - Dung lai Haar Cascade de cat chinh xac vung mat (phong truong hop
        anh du lieu co lan nen)
      - Tra ve 2 danh sach song song: face_samples (du lieu anh) va ids (nhan)
    """
    image_paths = [os.path.join(dataset_path, f) for f in os.listdir(dataset_path)
                   if f.lower().endswith((".jpg", ".jpeg", ".png"))]

    preprocessor = FacePreprocessor(PreprocessingConfig(
        size=FACE_IMAGE_SIZE,
        clahe_clip_limit=CLAHE_CLIP_LIMIT,
        gaussian_kernel=GAUSSIAN_KERNEL,
    ))
    face_samples = []
    ids = []

    for image_path in image_paths:
        # Mo anh va ep ve dang xam ('L' = grayscale 8-bit trong thu vien PIL)
        gray_img = Image.open(image_path).convert('L')
        img_numpy = np.array(gray_img, 'uint8')

        # Lay student_id tu ten file: vi du "User.3.15.jpg" -> id = 3
        filename = os.path.basename(image_path)
        try:
            student_id = int(filename.split(".")[1])
        except (IndexError, ValueError):
            print(f"[CANH BAO] Bo qua file ten khong dung quy uoc: {filename}")
            continue
        if allowed_student_ids is not None and student_id not in allowed_student_ids:
            continue

        # Anh trong data/faces da la vung mat duoc cat khi dang ky.
        # Phat hien lai bang Haar o day lam mat nhieu anh hop le.
        face_samples.append(preprocessor.process(img_numpy))
        ids.append(student_id)

    return face_samples, ids


def train(allowed_student_ids=None):
    """Huan luyen LBPH tu data/faces va luu model vao data/models."""
    os.makedirs(TRAINER_DIR, exist_ok=True)

    print("[INFO] Dang doc du lieu anh va huan luyen mo hinh, vui long doi...")
    faces, ids = get_images_and_labels(DATASET_DIR, allowed_student_ids)

    if len(faces) == 0:
        print("[LOI] Khong tim thay du lieu khuon mat trong data/faces/. "
              "Hay dang ky sinh vien truoc.")
        return

    # LBPHFaceRecognizer: thuat toan nhan dien dua tren histogram cua
    # cac mau nhi phan cuc bo (Local Binary Pattern) quanh moi pixel.
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(faces, np.array(ids))
    recognizer.write(TRAINER_FILE)

    num_people = len(set(ids))
    print(f"[OK] Da huan luyen xong voi {len(faces)} anh cua {num_people} nguoi.")
    print(f"[OK] Mo hinh duoc luu tai: {TRAINER_FILE}")


if __name__ == "__main__":
    train()
