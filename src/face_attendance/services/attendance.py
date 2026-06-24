# =========================================================
# Nhan dien va diem danh theo thoi gian thuc
# Chuc nang: Mo camera, nhan dien khuon mat theo thoi gian thuc
# bang mo hinh LBPH da huan luyen, doi chieu voi database va
# tu dong ghi nhan diem danh.
# =========================================================

import cv2
import os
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
    font = cv2.FONT_HERSHEY_SIMPLEX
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
    # Ghi nho nhung id da diem danh thanh cong trong phien chay nay,
    # de khong hien thong bao "Diem danh thanh cong" lap lai moi frame
    already_marked_this_session = set()
    stabilizers = {}

    print("[INFO] Dang nhan dien... Nhan 'q' de thoat.")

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
                    similarity = lbph_similarity(distance, CONFIDENCE_THRESHOLD)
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
                            f"{student['full_name']} | LBPH {similarity:.0%} "
                            f"| ORB {orb_result.good_matches}"
                        )
                    else:
                        confirmed_id = None
                        label = f"Dang xac minh ORB ({orb_result.good_matches})"

                    # Ghi diem danh vao DB (ham tu xu ly trung lap trong ngay)
                    if confirmed_id and student_id not in already_marked_this_session:
                        similarity_percent = round(similarity * 100, 1)
                        success = mark_attendance(student_id, similarity_percent)
                        already_marked_this_session.add(student_id)
                        stabilizer.reset()
                        if success:
                            print(f"[DIEM DANH] {student['full_name']} - {student['student_code']} "
                                  f"- LBPH similarity {similarity_percent}% "
                                  f"- ORB matches {orb_result.good_matches}")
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

            # Ve nen den mo phia sau chu de de doc hon
            (tw, th), _ = cv2.getTextSize(label, font, 0.7, 2)
            cv2.rectangle(frame, (x, y - th - 14), (x + tw, y), (0, 0, 0), -1)
            cv2.putText(frame, label, (x, y - 8), font, 0.7, color, 2)

        cv2.imshow("Diem danh bang nhan dien khuon mat - Nhan q de thoat", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cam.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_recognition()
