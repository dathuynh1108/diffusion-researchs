# Kiểm tra phần biến thiên dự đoán từ lớp tích chập cuối

Ghi sau sàng lọc trên 69 người validation MUCT và trước khi chấm đầu mới trên 138 người còn lại hoặc trên FEI. Hai bộ dữ liệu đã xuất hiện trong nghiên cứu trước.

## Giả thuyết

Ước lượng phần thay đổi của embedding có thể dự đoán từ thay đổi của trung bình kênh trong cùng người và cùng phép biến đổi ảnh. Nếu có biến thiên chung, trừ phần dự đoán khi tạo từng embedding có thể cải thiện xác minh ở người mới so với WCCN có cùng ảnh học. Cũng có thể mất thông tin danh tính.

- Khóa A0 iResNet-18 epoch 77, seed 42–45. Ảnh học gồm gốc, lật, cắt giữa 106 nội suy về 112. Chỉ ảnh gốc khi chấm. Lớp 11 được chọn sau thăm dò các lớp 6, 8, 10, 11, cập nhật thống kê BN, phối hợp nhiều lớp và cách trừ tâm trên MUCT. Mức 58,12% trên validation so với 56,02% của WCCN cùng ảnh là kết quả sàng lọc.
- $u$ là trung bình không gian 512 kênh trước khi trải phẳng lưới 7 × 7, $z$ là embedding đơn vị. Trừ trung bình theo ảnh chụp trong từng nhóm người × phép biến đổi, xếp phần dư thành $U,Z$. Giải $B=(U^\top U+\mathrm{tr}(U^\top U) I /512)^{-1}U^\top Z$. Suy luận $r=(z-\mu_z)-(u-\mu_u)B$, tâm từ ảnh gốc nhóm học. Học WCCN trên phần dư quanh trung bình người gộp mọi biến đổi. Cuối cùng chuẩn hóa L2, giữ 512 chiều, một lượt mã hóa. Đối chứng chính đặt $B=0$.
- Đối chứng phụ khi học $B$ gồm trừ tâm chung, trừ tâm người gộp ba biến đổi, chỉ khác biến đổi cùng ảnh, tráo ghép ảnh trong cùng người và biến đổi. Thêm A0 gốc và WCCN chỉ dùng ảnh gốc. Từng nhánh WCCN chọn riêng $\lambda$ từ 0,1 / 1 / 10 / 30 / 100 / 300 / 1000 theo log-TAR trung bình bốn seed trên validation, lấy giá trị nhỏ hơn nếu bằng nhau.

## Thiết kế

- MUCT tách người 69/69/138 theo `camera_scores.split`, so mọi cặp giữa năm camera ở hai bộ ánh sáng. FEI hoán vị bằng `np.random.default_rng(8101)`, chia 50/50/100. So ảnh 1–5 với 6–10 trong chuỗi xoay, 25 tổ hợp mỗi cặp người, đủ detections. Không có nhãn yaw theo độ. Học lại trên từng bộ. FEI không tham gia chọn kiến trúc.
- Bổ sung trên MUCT bỏ từng camera khỏi fit, chọn hệ số và hiệu chỉnh. Dùng 12 cặp khác camera còn lại khi chọn và 8 cặp có camera giữ lại khi chấm. FEI bỏ 1 và 10 khỏi học, chọn và hiệu chỉnh, dùng 2–5 so 6–9 khi chọn, chấm 9 cặp có ít nhất một ảnh ở hai đầu. So với WCCN cùng ảnh.
- Mỗi bộ một so sánh chính, log-TAR tích phân trên trục log FMR từ 0,0001 tới 0,001 của đầu mới trừ WCCN cùng ảnh. Yêu cầu dương trên cả hai và cận dưới một phía sau Bonferroni cho hai so sánh lớn hơn 0 (phân vị 2,5%). Dùng 2.000 bootstrap theo người kiểm tra, ghép phương pháp, seed và lượt giữ camera. Cố định hiệu chỉnh. Báo thêm TAR cùng ngân sách nhận nhầm, TAR và FMR thực tại ngưỡng chuyển từ validation với đích 0,1%. Đo thêm ngưỡng 0,05% cho hai nhánh chính vì đã thấy lệch ngưỡng theo camera.
- Nếu thiếu lặp lại, báo giới hạn theo miền. Nếu cải thiện thứ hạng nhưng FMR tăng, không kết luận tốt hơn tại ngưỡng triển khai. Ghi rõ các phân tích thăm dò sau khi mở kết quả.
