# Kiểm tra cơ chế trên embedding trước khi cân nhắc huấn luyện thêm

Mốc 31/12/2026 UTC, trước khi chạy các đầu học dưới đây. CFP đã được xem qua các chẩn đoán trước. Đây là sàng lọc có mục tiêu, không phải đăng ký trước trên người mới. Chỉ đọc cache CFP được phép nghiên cứu. Dừng ở phép thử ngắn trên CPU, không quét siêu tham số, không đổi backbone hay thêm bộ dữ liệu.

**Câu hỏi.** Tri thức từ các hướng biến thiên nội lớp của người khác có thể đi qua một mô hình dùng cho người chưa gặp, khi truy vấn là một ảnh nghiêng và chỉ đăng ký một ảnh thẳng? Đơn vị là người. Dùng lại 100 fit, 204 hiệu chỉnh, 170 đánh giá, 4×4 ca mỗi người. Kho phụ chỉ gồm người fit. Tất cả phương pháp trong một cặp so dùng cùng hai đầu vào khi chấm. So số nhận đúng (TA) cùng FA ở ROC chẩn đoán và TA cùng FA thực khi chuyển ngưỡng đã nhắm 10⁻⁴. Báo 10⁻³ như độ nhạy.

| Giải thích cạnh tranh từ bằng chứng đã thấy | Phép chẩn đoán và đối chứng phải vượt |
|---|---|
| Hướng theo góc có ích nhưng teacher tự sinh trùng A3 | Chuyển quan hệ từ ảnh khác qua encoder khác ở giai đoạn fit. So đích cứng cùng đầu học, self và đích tráo. Đã có PAD, EKD, CoupleFace. |
| Phần lặp lại là phương sai chung, không cần bắt chước teacher | Whitening hiệp phương sai của dịch chuyển P−F giữa những người fit, co OAS. So cosine, dịch trung bình, thay P bằng F, tráo người, WCCN. Whitening có tiền lệ. |
| Phần còn lại sau trừ dịch chung có thể dự đoán từ lân cận | Học khuếch tán dịch chuyển tiếp tuyến, tách hàng xóm trực tiếp, mở rộng một bước, cạnh tráo, đích đổi người. Khác với thay cosine bằng khoảng cách khuếch tán. |
| Điểm được cải thiện chỉ do thống kê kho tham chiếu | S-norm và điểm học trên cohort làm đối chứng của teacher. Dừng nếu không phân biệt được. |
| Khi có ba ảnh, học gộp có thể giữ lợi ích chụp nghiêng mà tránh đổi nhầm ở đuôi | Học cùng đầu với 3F và FPP, đối chiếu với trung bình, trọng số cố định và bỏ góc. Đây là kiểm tra khi thêm ảnh ở suy luận, tách hẳn khỏi teacher. |

**Quyết định.** Với teacher hay đồ thị, yêu cầu tăng TA ròng tại cùng ngân sách trên cả hai encoder so đối chứng cơ chế và cosine, không chỉ hơn cùng một mạng yếu. Nếu có khác biệt giữa các encoder hoặc giữa ngưỡng cố định với ROC, không nhận là ứng viên tăng độ chính xác tổng quát. Chỉ tái kiểm tra nhiều cách chia cho nhánh có dấu hiệu cụ thể hoặc để phân giải tranh chấp cơ chế gần nhất. Quan tâm cả độ lệch FMR khi chuyển ngưỡng. Không chọn bằng tổng điểm. Mọi phân tích trên người đã xem vẫn là thăm dò. Mục tiêu kế tiếp nếu qua sàng lọc là xác nhận độc lập, không khởi động train dài dựa trên thăm dò.
