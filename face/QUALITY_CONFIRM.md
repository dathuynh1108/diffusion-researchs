# Kiểm tra xác nhận sự phân bố lại lỗi

Đã xem kết quả của [phép gộp](QUALITY_ALIGNMENT.md) ở ba panel DigiFace. Trong phân tích sau khi xem điểm, các cặp có ít nhất một ảnh thuộc nhóm đồng thuận thấp chịu nhiều bỏ sót hơn và ít nhận nhầm hơn. Chia thêm cho mức đồng thuận của hai ảnh tăng TAR và làm hẹp chênh lệch FMR giữa hai nhóm ở cả ba tập. Chưa suy ra tính chất chung cho ảnh thật hay quan hệ nhân quả.

## Dự đoán trước khi chấm panel thứ tư

- Dùng vị trí 12.000–15.999 trong hoán vị năm ảnh đã định, 2.000 người hiệu chỉnh và 2.000 người test mới. Giữ nguyên bốn Graph512, ma trận trực giao, thứ tự và mốc seed 42. Tách cặp có ít nhất một ảnh với $r$ thấp hơn phân vị 10% ảnh hiệu chỉnh. Không dùng phân vị của test.
- So $C/R^2$ với cosine gộp $C/R$ và báo cả trung bình bốn cosine $S$. Không chọn lại số mũ. Tại FMR đích 0,1%, lấy ngưỡng riêng từ toàn bộ cặp âm hiệu chỉnh cho từng phương pháp. Test áp dụng ngưỡng này với điều kiện lớn hơn nghiêm ngặt.
- Ba hiệu kiểm tra là tăng log-TAR toàn bộ, tăng TAR nhóm đồng thuận thấp và giảm trị tuyệt đối của chênh lệch FMR giữa hai nhóm. Dùng 1.000 bootstrap ghép theo danh tính test với RNG 7861, có điều kiện trên hiệu chỉnh và bộ mô hình. Dùng cận dưới Bonferroni một phía phân vị 0,05/3 cho cả ba. Báo thành công của dự đoán nếu cả ba cận đều dương. Báo thêm TAR, FMR nhóm còn lại, FMR chung thực tế và mức đích 0,01%.
- Hiệu ứng về FMR được dự đoán trong tập tổng hợp. Nhóm đồng thuận thấp không phải phân nhóm nhân khẩu học. Đây là một bài toán phân bổ lỗi khi thay đổi hàm điểm. $C/R^2$ giữ 512 tọa độ, yêu cầu tích vô hướng và các ngưỡng riêng. Cosine của hai vector đã đổi độ dài vẫn bằng $C/R$.
