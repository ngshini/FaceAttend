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

## Yêu cầu

- Python 3.10 trở lên.
- MySQL Community Server.
- Webcam máy tính hoặc camera điện thoại có URL video.
- macOS, Windows hoặc Linux có hỗ trợ Tkinter.

## Cài đặt lần đầu

```bash
git clone https://github.com/ngshini/FaceAttend.git
cd FaceAttend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
pip install -e .
```

Trên Windows, kích hoạt môi trường bằng:

```powershell
.venv\Scripts\activate
```

### Chuẩn bị MySQL

Khởi động MySQL Server và kiểm tra đăng nhập:

```bash
mysql -u root -p
```

Nếu macOS đã cài MySQL nhưng báo `command not found`:

```bash
export PATH="/usr/local/mysql/bin:$PATH"
mysql -u root -p
```

Không cần chạy file SQL thủ công. Giao diện có nút **Kiểm tra / tạo database**
để tự tạo database `face_attendance_db` và các bảng cần thiết.

### Thiết lập cấu hình

Thay `mat-khau-mysql` bằng mật khẩu thật của tài khoản MySQL `root`:

```bash
export FACE_ATTENDANCE_DB_PASSWORD="mat-khau-mysql"
export FACE_ATTENDANCE_CAMERA="0"
```

Không ghi mật khẩu vào source code và không commit file chứa mật khẩu.

Nếu dùng camera điện thoại:

```bash
export FACE_ATTENDANCE_CAMERA="http://192.168.1.5:8080/video"
```

## Mở ứng dụng

```bash
source .venv/bin/activate
export FACE_ATTENDANCE_DB_PASSWORD="mat-khau-mysql"
python app.py
```

Ứng dụng mặc định mở giao diện desktop. Nếu cần menu terminal:

```bash
python app.py --cli
```

Hoặc sau khi `pip install -e .`:

```bash
face-attendance
face-attendance-cli
```

Các lệnh riêng:

```bash
face-attendance-train
face-attendance-evaluate
face-attendance-experiments
```

## Hướng dẫn sử dụng giao diện

### 1. Khởi tạo database

1. Mở trang **Cấu hình**.
2. Nhấn **Kiểm tra / tạo database**.
3. Chờ thông báo khởi tạo thành công.

Chỉ cần thực hiện lại khi database chưa tồn tại hoặc đã bị xóa.

### 2. Đăng ký sinh viên

1. Mở trang **Sinh viên**.
2. Nhập MSSV, họ tên và lớp.
3. Nhấn **Mở camera đăng ký**.
4. Đưa một khuôn mặt vào giữa camera.
5. Nhìn thẳng rồi nghiêng nhẹ trái/phải.
6. Theo dõi độ sáng, độ nét và số ảnh ngay trên cửa sổ xem trước.
7. Hệ thống tự hoàn tất khi thu đủ 60 ảnh đạt chất lượng.

Khung xanh nghĩa là ảnh đạt yêu cầu và được lưu. Không để nhiều người xuất hiện
trong camera. Nếu dừng sớm, cần tối thiểu 20 ảnh để có thể giữ đăng ký.

### 3. Huấn luyện model

Sau khi thêm, chụp lại hoặc xóa sinh viên:

1. Mở trang **Mô hình & đánh giá**.
2. Nhấn **Huấn luyện LBPH**.
3. Chờ thông báo hoàn tất.

Model chỉ sử dụng ảnh của các sinh viên đang tồn tại trong MySQL, tránh nhận nhầm
sang dữ liệu cũ. Train lại cùng một bộ ảnh không tự làm model tốt hơn; muốn cải
thiện cần bổ sung ảnh đa dạng và đúng chất lượng.

### 4. Điểm danh

1. Mở trang **Điểm danh**.
2. Nhấn **Mở camera điểm danh**.
3. Nhìn thẳng và giữ khuôn mặt ổn định khoảng 2–3 giây.
4. Khi nhận diện đủ số frame, hệ thống ghi điểm danh vào MySQL.
5. Nhấn `q` trong cửa sổ camera để kết thúc.
6. Danh sách có mặt hôm nay được tự động làm mới.

Mỗi sinh viên chỉ được ghi một lần trong ngày.

### 5. Đánh giá và khảo sát tham số

Trong trang **Mô hình & đánh giá**:

- **Đánh giá ngưỡng**: tính Accuracy, Precision, Recall, Macro-F1 và confusion
  matrix.
- **Khảo sát tham số**: chạy các cấu hình CLAHE, Gaussian, ORB và LBPH.

Kết quả được lưu trong:

```text
artifacts/experiments/
```

### 6. Xuất Excel

Trong trang **Báo cáo**:

- **Xuất hôm nay**: danh sách điểm danh ngày hiện tại.
- **Xuất 7 ngày**: báo cáo bảy ngày gần nhất.
- **Mở thư mục Excel**: mở `data/exports/`.

### 7. Xóa và đăng ký lại sinh viên

1. Mở trang **Sinh viên**.
2. Chọn sinh viên trong bảng.
3. Nhấn **Xóa sinh viên**.
4. Xác nhận xóa.
5. Đăng ký lại và huấn luyện model.

Thao tác xóa đồng thời xóa bản ghi MySQL, lịch sử liên quan và ảnh khuôn mặt.

## Xử lý lỗi thường gặp

### Camera đăng ký không hiện hình

Kiểm tra camera `0`:

```bash
export FACE_ATTENDANCE_CAMERA="0"
```

Trên macOS vào:

```text
System Settings → Privacy & Security → Camera
```

Cho phép `Python` hoặc ứng dụng Terminal đang dùng truy cập camera, rồi mở lại
FaceAttend.

### Camera điểm danh báo `Unknown C++ exception`

Đóng toàn bộ cửa sổ Python/OpenCV cũ và mở lại ứng dụng. Phiên bản hiện tại chạy
camera điểm danh trong tiến trình riêng để tránh lỗi GUI OpenCV trên macOS.

### Đã chụp đủ ảnh nhưng không nhận diện

1. Huấn luyện lại model sau khi đăng ký.
2. Đảm bảo sinh viên vẫn tồn tại trong MySQL.
3. Giữ mặt gần camera và đủ sáng.
4. Không dùng ảnh mờ hoặc chứa người khác.
5. Kiểm tra dòng `LBPH distance` trên cửa sổ camera.

Ngưỡng camera mặc định hiện tại là `80`, kết hợp ORB và đồng thuận 5/8 frame.

### Không kết nối được MySQL

Kiểm tra:

```bash
mysql -u root -p
```

Sau đó mở ứng dụng trong cùng terminal đã đặt:

```bash
export FACE_ATTENDANCE_DB_PASSWORD="mat-khau-mysql"
python app.py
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

## Dữ liệu và kết quả thí nghiệm

Ảnh khuôn mặt, model, Excel điểm danh và tài liệu môn học không được commit lên
GitHub vì chứa dữ liệu sinh trắc học, dữ liệu cá nhân hoặc tài liệu có bản quyền.
Mỗi máy cần tự đăng ký sinh viên và huấn luyện model.

Kết quả đánh giá phải được chạy lại trên dữ liệu thực tế của từng nhóm. Không nên
dùng Accuracy từ ảnh cùng phiên chụp làm kết luận cuối cùng; cần thêm tập test độc
lập và người lạ để đo FAR/FRR.

## Kiểm tra chất lượng

```bash
.venv/bin/pytest -q
.venv/bin/ruff check .
```

## Hướng nâng cấp

Xem [docs/ROADMAP.md](docs/ROADMAP.md). Ưu tiên cao nhất là tập test độc lập,
người lạ, FAR/FRR, đo FPS và liveness detection.
