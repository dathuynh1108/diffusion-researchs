# Giá trị riêng của teacher từ epoch 31 đến 77

## Câu hỏi và thời điểm

[Đề xuất gốc](https://github.com/dathuynh1108/diffusion-researchs/blob/adf568a/face/reviews/teacher_study/README.md) yêu cầu tách giá trị muộn của KL có điều kiện khỏi xác suất giữ đúng người. Chốt giao thức phụ này sau khi A0 mới đạt epoch 77, trong lúc chạy Move, trước khi A5v2 mới học và trước khi chấm phần 4. Đã xem probe A0 và TAR phát triển. Ở epoch 65 của A0 mới, cosine gradient A5v2 với A3 trên bốn lô đầu đã là 0,9972–0,9992. Phép đo đó chưa cho biết hiệu ứng của việc thay loss trong 47 epoch kế.

## Can thiệp

Với từng seed 42–45 lưu nguyên checkpoint cuối epoch 30 của nhánh A5v2 trong [lịch 77](IMAGE_PLAN.md). Không dùng checkpoint của lịch chỉ dài 30 epoch. Giữ encoder, đầu ArcFace, momentum và scheduler. Lô và lật ngang là hàm của seed và epoch. BF16 không cần GradScaler. Từ epoch 31, đối chiếu ba đường đi.

| Ký hiệu trong đánh giá phụ | Loss epoch 31–77 |
|---|---|
| A5v2 | Tiếp tục nhánh chính, ArcFace + 0,05 × (A3 + 10 × KL có điều kiện) |
| A3 | ArcFace + 0,05 × A3, cùng phân phối student và các bước 1–4 |
| A0 | Chỉ ArcFace, sau cùng 30 epoch đầu như hai nhánh trên |

Trong bảng này A0 là tắt muộn. A0 huấn luyện từ đầu của thí nghiệm chính là mô hình khác. Trước khi rẽ nhánh, chạy lại epoch 31 của A5v2 từ tệp đã lưu để đối chiếu các chỉ số học với quỹ đạo gốc. Lưu sai số, tách chỉ số thời gian, bộ nhớ. Không dùng tỷ lệ KL nhỏ để tự chọn lại thời điểm rẽ nhánh.

## Đánh giá

Dùng đúng ngưỡng từ 1.000 người hiệu chỉnh và 1.000 người kiểm tra ở phần 4, quy tắc ghép, 1.000 lượt bootstrap và seed 7811 theo kế hoạch chính. Chỉ tiêu của phép can thiệp là TAR khi chuyển ngưỡng FMR mục tiêu $10^{-3}$. Đo **A5v2 trừ A3** để cô lập việc duy trì thành phần KL có điều kiện. Hai so sánh phụ A3 trừ tắt muộn và A5v2 trừ tắt muộn đo tác dụng giữ phần khối lượng và giữ toàn bộ loss phụ. Mỗi tương phản chỉ có ý nghĩa với cùng tiền sử trước điểm rẽ.

- Dùng biên thực dụng 0,30 điểm phần trăm của nghiên cứu chính cho cả hai chiều. Chỉ xem chênh lệch nhỏ trong phạm vi này nếu khoảng ghép 95% nằm trọn trong (−0,30, +0,30) và chênh điểm ROC cùng ngân sách lỗi cũng nằm trong biên.
- Chỉ kết luận lợi hay hại có ý nghĩa thực dụng nếu độ lớn ước lượng ít nhất 0,30 điểm, khoảng 95% không chứa 0, ít nhất ba seed và ROC cùng dấu với ước lượng.
- Trường hợp khác ghi chưa phân giải được. Khoảng lấy mẫu lại theo người có điều kiện trên bốn seed và một bộ dữ liệu. Đối chiếu phụ dùng chung quỹ đạo A5v2, người và ảnh với nghiên cứu chính. Không dùng để thay quyết định về Move hay kết luận về các epoch trước điểm rẽ.
