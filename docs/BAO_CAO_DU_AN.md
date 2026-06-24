# Khung báo cáo đồ án

## 1. Phát biểu mục tiêu và giả thuyết

**Vấn đề:** Xây dựng hệ thống điểm danh tự động từ camera, giảm thao tác thủ
công và hạn chế ghi nhận trùng trong ngày.

**Giả thuyết:** CLAHE giúp ổn định ảnh dưới thay đổi ánh sáng; Gaussian giảm
nhiễu; kết hợp LBPH với ORB và xác nhận nhiều frame làm giảm nhận nhầm so với
chỉ dùng LBPH trên một frame.

**Tiêu chí thành công:** Accuracy và Macro-F1 trên tập test; tỷ lệ từ chối; thời
gian xử lý; số trường hợp nhận nhầm người lạ. Mục tiêu đề nghị: Accuracy ≥ 90%,
Macro-F1 ≥ 85% sau khi cân bằng dữ liệu.

## 2. Các kỹ thuật từ chương trình học

1. **CLAHE/cân bằng histogram – Chương 2:** tăng tương phản cục bộ khi ánh
   sáng không đều.
2. **Gaussian – Chương 2:** giảm nhiễu cao tần trước khi trích đặc trưng.
3. **ORB – Chương 3:** phát hiện FAST, gán hướng và mô tả BRIEF; đối sánh bằng
   khoảng cách Hamming và Lowe ratio test.
4. **LBPH – Chương 5:** mã hóa cấu trúc texture cục bộ và phân loại danh tính
   bằng khoảng cách histogram.

## 3. Thí nghiệm bắt buộc

- CLAHE clip limit: 1.0, 2.0, 3.0.
- Gaussian kernel: 1, 3, 5.
- ORB nfeatures: 200, 500, 1000.
- Ngưỡng LBPH: 40, 60, 80, 100.
- Trình bày ảnh `artifacts/experiments/preprocessing_parameter_sweep.jpg`.
- Trình bày bảng trong `artifacts/experiments/threshold_metrics.csv` và
  `artifacts/experiments/confusion_matrix.csv`.

## 4. Kết quả hiện tại

Tập dữ liệu có 182 ảnh của 4 ID. Chia theo từng người với tỷ lệ 80/20:

- 145 ảnh train.
- 37 ảnh test.
- Accuracy tốt nhất: 97,30%.
- Macro-F1: 75,00%.
- Tỷ lệ từ chối: 2,70%.

Không được chỉ báo cáo Accuracy. ID 14 chỉ có 2 ảnh nên dữ liệu mất cân bằng,
làm Macro-F1 giảm. Cần thu lại dữ liệu cân bằng và đánh giá thêm trên người lạ.

## 5. Các bảng cần có trong báo cáo

- Phân bố số ảnh theo sinh viên.
- So sánh trước/sau CLAHE.
- So sánh ba Gaussian kernel.
- Số keypoint ORB theo tham số.
- Accuracy, Precision, Recall, F1 theo ngưỡng LBPH.
- Confusion matrix.
- Phân tích ít nhất 5 trường hợp thành công và 5 trường hợp thất bại.

## 6. Phần thảo luận

- Vì sao Accuracy cao nhưng Macro-F1 thấp.
- Vì sao khoảng cách LBPH không phải phần trăm chính xác.
- ORB nhạy với ảnh mặt ít texture như thế nào.
- Ảnh cùng phiên quay có thể làm kết quả test lạc quan.
- Dữ liệu khuôn mặt là dữ liệu nhạy cảm; cần sự đồng ý, giới hạn truy cập và
  chính sách xóa dữ liệu.

## 7. Hướng phát triển

- Thu tập test độc lập vào ngày khác và tập người lạ.
- Đánh giá FAR, FRR và FPS.
- Bổ sung liveness detection: chớp mắt hoặc thử thách quay đầu ngẫu nhiên.
- So sánh LBPH với FaceNet/ArcFace, nhưng không thay toàn bộ pipeline bằng API
  hộp đen.
