# =========================================================
# config.py
# Cau hinh chung cho toan bo he thong
# =========================================================

import os
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

# ---- Cau hinh ket noi MySQL ----
# Doi lai thong tin nay cho phu hop voi may cua ban
DB_CONFIG = {
    "host": "localhost",
    "user": "root",
    "password": os.getenv("FACE_ATTENDANCE_DB_PASSWORD", ""),
    "database": "face_attendance_db",
    "port": 3306
}

# ---- Cau hinh thu muc ----
DATASET_DIR = DATA_DIR / "faces"
TRAINER_DIR = DATA_DIR / "models"
TRAINER_FILE = TRAINER_DIR / "trainer.yml"
EXPORT_DIR = DATA_DIR / "exports"
EXPERIMENT_DIR = ARTIFACTS_DIR / "experiments"

# ---- Cau hinh camera & nhan dang ----
# CAMERA_SOURCE co the la:
#   - SO NGUYEN (0, 1, 2...) -> dung webcam gan truc tiep vao may tinh
#   - CHUOI URL (vi du "http://192.168.1.5:8080/video") -> dung dien thoai
#     lam webcam qua wifi (app "IP Webcam" tren Android hoac "IP Camera Lite" tren iOS)
_camera_source = os.getenv("FACE_ATTENDANCE_CAMERA", "0")
CAMERA_SOURCE = int(_camera_source) if _camera_source.isdigit() else _camera_source
# Vi du dung dien thoai: CAMERA_SOURCE = "http://192.168.1.5:8080/video"

FACE_SAMPLES_PER_PERSON = 60     # So anh mau thu thap cho moi nguoi
CONFIDENCE_THRESHOLD = 80        # Camera truc tiep bien thien hon anh cung phien test
                                  # (LBPH tra ve confidence la khoang cach, < threshold moi nhan la khop)
MIN_FACE_SIZE = (80, 80)         # Kich thuoc khuon mat nho nhat de nhan dien (px)

# ---- Tien xu ly va xac minh ----
FACE_IMAGE_SIZE = (160, 160)
CLAHE_CLIP_LIMIT = 2.0
GAUSSIAN_KERNEL = 3
MIN_FACE_BRIGHTNESS = 35.0
MAX_FACE_BRIGHTNESS = 225.0
MIN_FACE_SHARPNESS = 25.0
STABILITY_WINDOW = 8
STABILITY_REQUIRED_VOTES = 5
ORB_NFEATURES = 500
ORB_MIN_GOOD_MATCHES = 4
ORB_RATIO_THRESHOLD = 0.75

# Haar Cascade dung de phat hien khuon mat (co san trong thu vien OpenCV)
HAAR_CASCADE_PATH = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
