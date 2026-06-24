# Kiến trúc dự án

## Nguyên tắc phân chia

- `vision/` chỉ chứa thuật toán xử lý ảnh và mô hình, không truy cập MySQL.
- `services/` điều phối nhiều bước thành một nghiệp vụ hoàn chỉnh.
- `infrastructure/` chịu trách nhiệm giao tiếp với hệ thống ngoài.
- `data/` là dữ liệu thay đổi khi chạy; không chứa mã nguồn.
- `artifacts/` là kết quả nghiên cứu có thể đưa vào báo cáo.

## Phụ thuộc

```text
cli
 ├── services
 │    ├── vision
 │    └── infrastructure
 └── vision/evaluation

vision  ── không phụ thuộc database
infrastructure ── chỉ phụ thuộc config
```

Không import ngược từ `vision` sang `services`, vì điều đó tạo vòng phụ thuộc.

## Trách nhiệm module

| Module | Trách nhiệm |
|---|---|
| `config.py` | Đọc biến môi trường và khai báo đường dẫn tuyệt đối |
| `vision/preprocessing.py` | CLAHE, Gaussian và đánh giá chất lượng ảnh |
| `vision/recognition.py` | ORB, chuẩn hóa khoảng cách LBPH, temporal voting |
| `vision/training.py` | Đọc dataset và tạo model LBPH |
| `vision/evaluation.py` | Chia train/test, metrics, confusion matrix |
| `services/dataset_capture.py` | Camera và quy trình đăng ký sinh viên |
| `services/attendance.py` | Pipeline nhận diện thời gian thực |
| `services/experiments.py` | Parameter sweep và sinh artifact |
| `services/reporting.py` | Xuất báo cáo Excel |
| `infrastructure/database.py` | CRUD MySQL |

## Quy tắc thêm tính năng

- Thuật toán mới như liveness hoặc face alignment đặt trong `vision/`.
- Luồng sử dụng thuật toán đó đặt trong `services/`.
- File sinh ra khi chạy đặt trong `data/` hoặc `artifacts/`.
- Mỗi module mới phải có test tương ứng trong `tests/`.
