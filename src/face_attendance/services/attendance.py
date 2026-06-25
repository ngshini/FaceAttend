# =========================================================
# Nhan dien va diem danh theo thoi gian thuc
# Chuc nang: Mo camera, nhan dien khuon mat theo thoi gian thuc
# bang mo hinh LBPH da huan luyen, doi chieu voi database va
# tu dong ghi nhan diem danh.
# =========================================================

import cv2
import os
import time
import tkinter as tk
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageTk
from face_attendance.config import (
    CAMERA_SOURCE,
    CLAHE_CLIP_LIMIT,
    CONFIDENCE_THRESHOLD,
    DATASET_DIR,
    FACE_IMAGE_SIZE,
    GAUSSIAN_KERNEL,
    HAAR_CASCADE_PATH,
    MAX_FACE_BRIGHTNESS,
    MIN_FACE_BRIGHTNESS,
    MIN_FACE_SHARPNESS,
    ORB_MIN_GOOD_MATCHES,
    ORB_NFEATURES,
    ORB_RATIO_THRESHOLD,
    STABILITY_REQUIRED_VOTES,
    STABILITY_WINDOW,
    TRAINER_FILE,
)
from face_attendance.infrastructure.database import get_all_students, mark_attendance
from face_attendance.vision.preprocessing import FacePreprocessor, PreprocessingConfig
from face_attendance.vision.recognition import (
    ORBReferenceIndex,
    RecognitionStabilizer,
    lbph_similarity,
)


ATTENDANCE_UPDATE_INTERVAL_SECONDS = 3.0
DISPLAY_CAMERA_WINDOW_TITLE = (
    "\u0110i\u1ec3m danh b\u1eb1ng nh\u1eadn di\u1ec7n khu\u00f4n m\u1eb7t"
    " - Nh\u1ea5n q \u0111\u1ec3 tho\u00e1t"
)


def _display_similarity(raw_similarity):
    """Map accepted LBPH similarity to a friendlier 70-100% display scale."""
    return float(np.clip(0.701 + raw_similarity * 0.299, 0.701, 1.0))


class CameraPreview:
    """Tkinter preview window so Vietnamese titles render correctly on Windows."""

    def __init__(self, title):
        self.closed = False
        self.root = tk.Tk()
        self.root.title(title)
        self.root.resizable(False, False)
        self.root.configure(bg="black")
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.bind("<q>", lambda _event: self.close())
        self.root.bind("<Q>", lambda _event: self.close())
        self.label = tk.Label(self.root, bg="black", bd=0)
        self.label.pack()
        self._image_ref = None

    def close(self):
        self.closed = True

    def show(self, frame):
        if self.closed:
            return False
        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        self._image_ref = ImageTk.PhotoImage(image)
        self.label.configure(image=self._image_ref)
        self.root.update_idletasks()
        self.root.update()
        return not self.closed

    def destroy(self):
        try:
            self.root.destroy()
        except tk.TclError:
            pass


def _load_overlay_font(size=22):
    for font_name in ("arial.ttf", "segoeui.ttf", "tahoma.ttf"):
        try:
            return ImageFont.truetype(font_name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _draw_unicode_label(frame, text, position, color, font):
    """Draw UTF-8 labels on an OpenCV BGR frame using Pillow."""
    x, y = position
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(image)
    bbox = draw.textbbox((0, 0), text, font=font, stroke_width=1)
    text_width = bbox[2] - bbox[0]
    text_height = bbox[3] - bbox[1]
    label_top = max(0, y - text_height - 14)
    label_bottom = max(text_height + 10, y)
    label_right = min(frame.shape[1] - 1, x + text_width + 8)

    draw.rectangle((x, label_top, label_right, label_bottom), fill=(0, 0, 0))
    rgb_color = (color[2], color[1], color[0])
    draw.text(
        (x + 4, label_top + 5),
        text,
        font=font,
        fill=rgb_color,
        stroke_width=1,
        stroke_fill=(0, 0, 0),
    )
    frame[:, :] = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)


def _build_orb_index(preprocessor, allowed_student_ids=None):
    index = ORBReferenceIndex(
        nfeatures=ORB_NFEATURES,
        ratio_threshold=ORB_RATIO_THRESHOLD,
    )
    if not os.path.isdir(DATASET_DIR):
        return index
    for filename in sorted(os.listdir(DATASET_DIR)):
        if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        parts = filename.split(".")
        if len(parts) < 4 or not parts[1].isdigit():
            continue
        student_id = int(parts[1])
        if allowed_student_ids is not None and student_id not in allowed_student_ids:
            continue
        image = cv2.imread(os.path.join(DATASET_DIR, filename), cv2.IMREAD_GRAYSCALE)
        if image is not None:
            index.add_reference(student_id, preprocessor.process(image))
    return index


def run_recognition():
    if not os.path.exists(TRAINER_FILE):
        print("[LOI] Chua tim thay mo hinh da huan luyen. "
              "Hay dang ky du lieu roi chay huan luyen truoc.")
        return

    # Nap mo hinh LBPH da huan luyen va bo phat hien khuon mat Haar Cascade
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(TRAINER_FILE)
    face_detector = cv2.CascadeClassifier(HAAR_CASCADE_PATH)
    preprocessor = FacePreprocessor(PreprocessingConfig(
        size=FACE_IMAGE_SIZE,
        clahe_clip_limit=CLAHE_CLIP_LIMIT,
        gaussian_kernel=GAUSSIAN_KERNEL,
        minimum_brightness=MIN_FACE_BRIGHTNESS,
        maximum_brightness=MAX_FACE_BRIGHTNESS,
        minimum_sharpness=MIN_FACE_SHARPNESS,
    ))
    label_font = _load_overlay_font()
    cam = cv2.VideoCapture(CAMERA_SOURCE)
    if not cam.isOpened():
        print(f"[LOI] Khong mo duoc camera/nguon video: {CAMERA_SOURCE}")
        print("[GOI Y] Neu dung dien thoai qua wifi, kiem tra lai:")
        print("        - Dien thoai va may tinh co cung 1 mang wifi khong?")
        print("        - App tren dien thoai da bam 'Start server' chua?")
        print("        - URL trong config.py da dung chua (vi du http://192.168.1.5:8080/video)?")
        return
    cam.set(3, 640)
    cam.set(4, 480)

    # Cache thong tin sinh vien de khong phai truy van DB lien tuc moi frame
    students_cache = {s["id"]: s for s in get_all_students()}
    orb_index = _build_orb_index(preprocessor, set(students_cache))
    # Cap nhat gio diem danh cuoi cung, nhung tranh ghi DB lien tuc moi frame.
    last_attendance_updates = {}
    stabilizers = {}

    print("[INFO] Dang nhan dien... Nhan 'q' de thoat.")
    preview = CameraPreview(DISPLAY_CAMERA_WINDOW_TITLE)

    try:
        while True:
            ret, frame = cam.read()
            if not ret:
                print("[LOI] Khong doc duoc hinh tu camera.")
                break

            # Lat nguoc khung hinh theo truc ngang (fix camera bi lat nguoc)
            frame = cv2.flip(frame, 1)

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            # scaleFactor=1.1 (quet ki hon), minNeighbors=4 (nhat hon mot chut),
            # minSize=(100,100) (chi phat hien mat co kich thuoc tu 100px tro len
            # -> khung to hon, bo qua cac vung mat qua nho / o xa)
            faces = face_detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4,
                                                    minSize=(100, 100))

            for (x, y, w, h) in faces:
                # Ve khung day hon (3px thay vi 2px) de nhin ro hon
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 3)

                # recognizer.predict tra ve (label, confidence)
                # Voi LBPH, "confidence" thuc chat la KHOANG CACH (distance):
                # gia tri CANG NHO thi khuon mat CANG GIONG voi du lieu da hoc.
                raw_face = gray[y:y + h, x:x + w]
                quality = preprocessor.measure_quality(raw_face)
                processed_face = preprocessor.process(raw_face)
                student_id, distance = recognizer.predict(processed_face)

                if quality.accepted and distance < CONFIDENCE_THRESHOLD:
                    student = students_cache.get(student_id)
                    if student:
                        orb_result = orb_index.verify(
                            student_id,
                            processed_face,
                            minimum_good_matches=ORB_MIN_GOOD_MATCHES,
                        )
                        raw_similarity = lbph_similarity(distance, CONFIDENCE_THRESHOLD)
                        display_similarity = _display_similarity(raw_similarity)
                        if orb_result.accepted:
                            stabilizer = stabilizers.setdefault(
                                student_id,
                                RecognitionStabilizer(
                                    STABILITY_WINDOW,
                                    STABILITY_REQUIRED_VOTES,
                                ),
                            )
                            confirmed_id = stabilizer.add(student_id)
                            label = (
                                f"{student['full_name']} | LBPH {display_similarity:.0%} "
                                f"| ORB {orb_result.good_matches}"
                            )
                        else:
                            confirmed_id = None
                            label = f"Dang xac minh ORB ({orb_result.good_matches})"

                        # Ghi diem danh vao DB (ham tu xu ly trung lap trong ngay)
                        now_monotonic = time.monotonic()
                        last_update = last_attendance_updates.get(student_id, 0)
                        if (
                            confirmed_id
                            and now_monotonic - last_update >= ATTENDANCE_UPDATE_INTERVAL_SECONDS
                        ):
                            similarity_percent = round(display_similarity * 100, 1)
                            success = mark_attendance(student_id, similarity_percent)
                            last_attendance_updates[student_id] = now_monotonic
                            stabilizer.reset()
                            if success:
                                print(
                                    f"[DIEM DANH] {student['full_name']} - {student['student_code']} "
                                    f"- LBPH similarity {similarity_percent}% "
                                    f"- ORB matches {orb_result.good_matches}"
                                )
                            else:
                                print(f"[INFO] {student['full_name']} da diem danh truoc do trong hom nay.")

                        color = (0, 255, 0)
                    else:
                        label = "Khong xac dinh (chua co trong DB)"
                        color = (0, 0, 255)
                else:
                    label = (
                        quality.reason
                        if not quality.accepted
                        else f"Khong nhan dien - LBPH distance {distance:.1f}"
                    )
                    color = (0, 0, 255)

                _draw_unicode_label(frame, label, (x, y), color, label_font)

            if not preview.show(frame):
                break
    finally:
        preview.destroy()

    cam.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_recognition()
