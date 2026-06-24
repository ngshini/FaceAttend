# Face Attendance

Đồ án môn **Xử lý ảnh và Thị giác máy tính (121036)**: điểm danh sinh viên bằng
Haar Cascade, CLAHE, Gaussian, LBPH và ORB.

## Cấu trúc dự án

```text
face_attendance/
├── app.py                         # Điểm chạy đơn giản
├── pyproject.toml                 # Package và command-line entry points
├── requirements*.txt              # Thư viện runtime/development
│
├── src/face_attendance/           # Toàn bộ mã nguồn ứng dụng
│   ├── config.py                  # Cấu hình, biến môi trường, đường dẫn
│   ├── cli.py                     # Menu dòng lệnh
│   ├── vision/                    # Thuật toán thị giác máy tính
│   │   ├── preprocessing.py       # Ảnh xám, CLAHE, Gaussian, quality check
│   │   ├── recognition.py         # ORB, LBPH score, xác nhận nhiều frame
│   │   ├── training.py            # Huấn luyện LBPH
│   │   └── evaluation.py          # Metrics và confusion matrix
│   ├── services/                  # Các luồng nghiệp vụ
│   │   ├── dataset_capture.py     # Đăng ký và thu ảnh khuôn mặt
│   │   ├── attendance.py          # Camera → nhận diện → điểm danh
│   │   ├── experiments.py         # Khảo sát tham số
│   │   └── reporting.py           # Xuất Excel
│   └── infrastructure/
│       └── database.py            # Kết nối và truy vấn MySQL
│
├── data/                          # Dữ liệu runtime, không phải source code
│   ├── faces/                     # Ảnh khuôn mặt User.<id>.<index>.jpg
│   ├── models/                    # Model trainer.yml
│   └── exports/                   # Báo cáo Excel
│
├── artifacts/experiments/         # CSV, JSON, ảnh kết quả thí nghiệm
├── tests/                         # Unit/integration tests
├── docs/                          # Báo cáo, demo và tài liệu kiến trúc
│   └── diagrams/                  # Sơ đồ kiến trúc và ERD
├── scripts/                       # Script tạo sơ đồ
├── resources/sql/                 # Schema MySQL
└── course_materials/              # Slide, đề cương và sách môn học
```

Chi tiết trách nhiệm từng lớp nằm tại [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Cài đặt

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
pip install -e .
```

Thiết lập cấu hình:

```bash
export FACE_ATTENDANCE_DB_PASSWORD="mat-khau-mysql"
export FACE_ATTENDANCE_CAMERA="0"
```

Camera điện thoại:

```bash
export FACE_ATTENDANCE_CAMERA="http://192.168.1.5:8080/video"
```

## Chạy

```bash
python app.py
```

Hoặc sau khi `pip install -e .`:

```bash
face-attendance
```

Các lệnh riêng:

```bash
face-attendance-train
face-attendance-evaluate
face-attendance-experiments
```

## Pipeline

```text
Camera
→ Haar Cascade
→ kiểm tra sáng/nét
→ ảnh xám
→ CLAHE
→ Gaussian
→ LBPH dự đoán
→ ORB xác minh
→ đồng thuận 5/8 frame
→ MySQL
→ Excel
```

## Kết quả hiện tại

- 182 ảnh, 4 danh tính.
- 145 ảnh train, 37 ảnh test.
- Ngưỡng LBPH được chọn: `40`.
- Accuracy: `97,30%`.
- Macro-F1: `75,00%`.
- 27 test, coverage lõi thuật toán: `97%`.

ID 14 chỉ có 2 ảnh, vì vậy cần thu lại dữ liệu trước khi dùng kết quả trong báo
cáo cuối cùng.

## Kiểm tra chất lượng

```bash
.venv/bin/pytest --cov=face_attendance --cov-report=term-missing
.venv/bin/ruff check .
```

## Hướng nâng cấp

Xem [docs/ROADMAP.md](docs/ROADMAP.md). Ưu tiên cao nhất là tập test độc lập,
người lạ, FAR/FRR, đo FPS và liveness detection.
