# Lộ trình nâng cấp

## Mức 1 — Hoàn thiện dữ liệu và đánh giá

1. Thu 40–60 ảnh cho mỗi sinh viên, cân bằng số lượng.
2. Chụp tập test vào phiên khác với tập train.
3. Thu ảnh/video của ít nhất 5 người lạ.
4. Báo cáo Accuracy, Macro-F1, FAR, FRR và FPS.
5. So sánh ba pipeline:
   - LBPH gốc.
   - CLAHE + Gaussian + LBPH.
   - CLAHE + Gaussian + LBPH + ORB + temporal voting.

Đây là phần có giá trị điểm số cao nhất vì chứng minh giả thuyết bằng số liệu.

## Mức 2 — Chống điểm danh giả

Tạo `vision/liveness.py`:

- phát hiện chớp mắt bằng Eye Aspect Ratio;
- yêu cầu quay đầu trái/phải ngẫu nhiên;
- chỉ điểm danh khi hoàn thành thử thách trong thời gian giới hạn.

Đánh giá riêng ảnh thật, ảnh in và ảnh trên màn hình điện thoại.

## Mức 3 — Cải thiện hình học khuôn mặt

Tạo `vision/alignment.py`:

- phát hiện mắt;
- xoay khuôn mặt để đường nối hai mắt nằm ngang;
- crop và resize về cùng kích thước.

So sánh LBPH trước và sau alignment.

## Mức 4 — So sánh mô hình hiện đại

Thêm FaceNet hoặc ArcFace như một baseline:

- tạo embedding;
- cosine similarity;
- so sánh độ chính xác, tốc độ và tài nguyên với LBPH.

Không thay toàn bộ pipeline bằng mô hình hộp đen; vẫn giữ các kỹ thuật môn học
và giải thích rõ vai trò từng bước.

## Mức 5 — Sản phẩm hóa

- Giao diện quản lý sinh viên và lịch sử điểm danh.
- Phân quyền quản trị.
- Mã hóa hoặc kiểm soát truy cập dữ liệu khuôn mặt.
- Backup database và nhật ký lỗi.
- Đóng gói Docker cho MySQL và ứng dụng.
