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


def validate_student_data(student_code, full_name, class_name):
    """Chuẩn hóa và kiểm tra dữ liệu trước khi ghi database."""
    student_code = student_code.strip()
    full_name = " ".join(full_name.split())
    class_name = class_name.strip()

    if not student_code:
        raise ValueError("Mã số sinh viên không được để trống.")
    if not full_name:
        raise ValueError("Họ tên không được để trống.")
    if not class_name:
        raise ValueError("Lớp không được để trống.")
    if len(student_code) > 20:
        raise ValueError("Mã số sinh viên tối đa 20 ký tự.")
    if len(full_name) > 100:
        raise ValueError("Họ tên tối đa 100 ký tự.")
    if len(class_name) > 50:
        raise ValueError("Tên lớp tối đa 50 ký tự.")
    return student_code, full_name, class_name


def begin_student_registration(student_code, full_name, class_name):
    """Tạo bản ghi sinh viên trước khi phiên chụp bắt đầu."""
    student_code, full_name, class_name = validate_student_data(
        student_code, full_name, class_name
    )
    student_id = add_student(student_code, full_name, class_name)
    if student_id is None:
        raise RuntimeError(
            "Không thể thêm sinh viên. Hãy kiểm tra MySQL hoặc mã sinh viên bị trùng."
        )
    return {
        "student_id": student_id,
        "student_code": student_code,
        "full_name": full_name,
        "class_name": class_name,
    }


def rollback_student_registration(student_id):
    """Xóa bản ghi và ảnh khi phiên đăng ký bị hủy hoặc không đủ dữ liệu."""
    delete_student(student_id)
    removed = 0
    for image_path in DATASET_DIR.glob(f"User.{student_id}.*"):
        image_path.unlink()
        removed += 1
    return removed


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


def register_student(student_code, full_name, class_name):
    """Đăng ký sinh viên từ dữ liệu truyền vào, dùng chung cho GUI và CLI."""
    registration = begin_student_registration(student_code, full_name, class_name)
    student_id = registration["student_id"]
    student_code = registration["student_code"]
    full_name = registration["full_name"]
    class_name = registration["class_name"]

    sample_count = collect_face_samples(student_id, student_code, full_name)
    minimum_samples = max(10, FACE_SAMPLES_PER_PERSON // 3)
    if sample_count < minimum_samples:
        rollback_student_registration(student_id)
        raise RuntimeError(
            f"Chỉ thu được {sample_count}/{minimum_samples} ảnh đạt chất lượng. "
            "Đăng ký đã được hủy."
        )
    return {
        "student_id": student_id,
        "student_code": student_code,
        "full_name": full_name,
        "class_name": class_name,
        "sample_count": sample_count,
    }


def register_new_student():
    """Luong dang ky 1 sinh vien moi: nhap thong tin -> luu DB -> chup anh mau."""
    print("\n===== DANG KY SINH VIEN MOI =====")
    student_code = input("Nhap ma so sinh vien (vd: SV001): ").strip()
    full_name = input("Nhap ho ten: ").strip()
    class_name = input("Nhap lop: ").strip()

    try:
        result = register_student(student_code, full_name, class_name)
    except (ValueError, RuntimeError) as exc:
        print(f"[LOI] {exc}")
        return
    print(
        f"[OK] Dang ky {result['full_name']} voi {result['sample_count']} anh. "
        "Hay chon chuc nang huan luyen lai mo hinh."
    )


if __name__ == "__main__":
    register_new_student()
