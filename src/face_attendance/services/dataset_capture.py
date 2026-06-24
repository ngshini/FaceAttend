# =========================================================
# Thu thap du lieu khuon mat
# Chuc nang: Mo webcam, phat hien khuon mat bang Haar Cascade,
# chup va luu nhieu anh khuon mat cua 1 sinh vien de lam du lieu
# huan luyen cho mo hinh LBPH.
# =========================================================

import cv2
import os
from face_attendance.config import (
    CAMERA_SOURCE,
    CLAHE_CLIP_LIMIT,
    DATASET_DIR,
    FACE_IMAGE_SIZE,
    FACE_SAMPLES_PER_PERSON,
    GAUSSIAN_KERNEL,
    HAAR_CASCADE_PATH,
    MAX_FACE_BRIGHTNESS,
    MIN_FACE_BRIGHTNESS,
    MIN_FACE_SHARPNESS,
)
from face_attendance.infrastructure.database import add_student, delete_student
from face_attendance.vision.preprocessing import FacePreprocessor, PreprocessingConfig


def collect_face_samples(student_id, student_code, full_name):
    """
    Mo camera va thu thap FACE_SAMPLES_PER_PERSON anh khuon mat.
    Anh duoc luu theo dinh dang: data/faces/User.<student_id>.<so_thu_tu>.jpg
    Quy uoc dat ten file nay RAT QUAN TRONG vi module training se doc
    nguoc lai student_id tu ten file de gan nhan (label) khi huan luyen.
    """
    os.makedirs(DATASET_DIR, exist_ok=True)

    face_detector = cv2.CascadeClassifier(HAAR_CASCADE_PATH)
    preprocessor = FacePreprocessor(PreprocessingConfig(
        size=FACE_IMAGE_SIZE,
        clahe_clip_limit=CLAHE_CLIP_LIMIT,
        gaussian_kernel=GAUSSIAN_KERNEL,
        minimum_brightness=MIN_FACE_BRIGHTNESS,
        maximum_brightness=MAX_FACE_BRIGHTNESS,
        minimum_sharpness=MIN_FACE_SHARPNESS,
    ))
    cam = cv2.VideoCapture(CAMERA_SOURCE)
    if not cam.isOpened():
        print(f"[LOI] Khong mo duoc camera/nguon video: {CAMERA_SOURCE}")
        print("[GOI Y] Neu dung dien thoai qua wifi, kiem tra lai:")
        print("        - Dien thoai va may tinh co cung 1 mang wifi khong?")
        print("        - App tren dien thoai da bam 'Start server' chua?")
        print("        - URL trong config.py da dung chua (vi du http://192.168.1.5:8080/video)?")
        return 0
    cam.set(3, 640)  # chieu rong khung hinh
    cam.set(4, 480)  # chieu cao khung hinh

    print(f"\n[INFO] Bat dau thu thap khuon mat cho: {full_name} ({student_code})")
    print("[INFO] Hay nhin thang vao camera, xoay nhe mat sang 2 ben de tang da dang du lieu.")
    print("[INFO] Nhan 'q' de dung som.\n")

    count = 0
    while True:
        ret, frame = cam.read()
        if not ret:
            print("[LOI] Khong doc duoc hinh tu camera.")
            break

        # Lat nguoc giong voi luc nhan dien de anh mau nhat quan
        frame = cv2.flip(frame, 1)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # scaleFactor=1.1, minNeighbors=4, minSize=(100,100): khop voi cau hinh nhan dien
        faces = face_detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4,
                                                minSize=(150, 150))

        quality_message = "Chua tim thay khuon mat"
        for (x, y, w, h) in faces[:1]:
            face_img = gray[y:y + h, x:x + w]
            quality = preprocessor.measure_quality(face_img)
            quality_message = (
                f"Sang={quality.brightness:.0f} Net={quality.sharpness:.0f} "
                f"- {quality.reason}"
            )
            color = (0, 255, 0) if quality.accepted else (0, 165, 255)
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 3)
            if not quality.accepted:
                continue

            count += 1
            face_img = preprocessor.process(face_img)
            file_path = os.path.join(DATASET_DIR, f"User.{student_id}.{count}.jpg")
            cv2.imwrite(file_path, face_img)

            cv2.putText(frame, f"Da chup: {count}/{FACE_SAMPLES_PER_PERSON}",
                        (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv2.putText(frame, quality_message, (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        cv2.imshow("Thu thap du lieu khuon mat - Nhan q de thoat", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        if count >= FACE_SAMPLES_PER_PERSON:
            break

    cam.release()
    cv2.destroyAllWindows()
    print(f"[OK] Da thu thap {count} anh cho {full_name}.")
    return count


def register_new_student():
    """Luong dang ky 1 sinh vien moi: nhap thong tin -> luu DB -> chup anh mau."""
    print("\n===== DANG KY SINH VIEN MOI =====")
    student_code = input("Nhap ma so sinh vien (vd: SV001): ").strip()
    full_name = input("Nhap ho ten: ").strip()
    class_name = input("Nhap lop: ").strip()

    student_id = add_student(student_code, full_name, class_name)
    if student_id is None:
        print("[LOI] Dang ky that bai (co the trung ma so sinh vien). Vui long thu lai.")
        return

    sample_count = collect_face_samples(student_id, student_code, full_name)
    if sample_count < max(10, FACE_SAMPLES_PER_PERSON // 3):
        delete_student(student_id)
        for filename in os.listdir(DATASET_DIR):
            if filename.startswith(f"User.{student_id}."):
                os.remove(os.path.join(DATASET_DIR, filename))
        print("[LOI] Khong du anh dat chat luong. Da huy ban dang ky de tranh du lieu rac.")
        return
    print("[OK] Dang ky thanh cong! Hay chon chuc nang huan luyen lai mo hinh.")


if __name__ == "__main__":
    register_new_student()
