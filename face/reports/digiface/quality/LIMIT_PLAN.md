# Giới hạn điều chỉnh cho ảnh ít đồng thuận

Kết quả [nhóm lỗi trên bộ năm ảnh](mirror-risk/summary.csv) cho thấy nâng góc với $b=r^2/2$ tăng FMR khi cả hai đầu ít đồng thuận. Sàng lọc bổ sung trên validation năm ảnh cũ và phần 4 ở seed 42, 43 dùng các phân vị sàn 0, 10, 25, 50, 75, 100%. Ở 25%, FMR nhóm này vẫn có thể vượt mục tiêu trong cả bốn lượt tại 0,1%. Ở 50%, các lượt đều dưới mục tiêu và log-TAR vẫn tăng.

**Kiểm tra lặp** trên phần 5 cân bằng, từng dùng trong nghiên cứu khác nhưng chưa chấm ảnh lật. Cùng seed và hai lượt tính mỗi ảnh. Lấy trung vị $m$ của $r$ trên tập hiệu chỉnh từng seed. Dùng $b=\max(r,m)^2/2$. Tính trước từng vector, giữ cosine. So với $d$, bản không giới hạn và sàn 25%. Nhóm ít đồng thuận vẫn lấy theo phân vị 10% trên hiệu chỉnh cho từng ảnh trước khi giới hạn.

Yêu cầu cho sàn trung vị trên phần 5 tại đích 0,1% gồm tăng log-TAR với cận dưới dương so $d$, giảm FMR nhóm cả hai ảnh ít đồng thuận với cận dưới dương so bản không giới hạn và FMR trung bình nhóm đó không quá 0,1%. Dùng 1.000 bootstrap ghép theo danh tính test, RNG 7847, giữ ngưỡng đã hiệu chỉnh, cận dưới phân vị 2,5% cho mỗi hiệu. Báo cả cận trên FMR và nhóm một ảnh hoặc không ảnh nào dưới phân vị 10%. Điểm dưới mục tiêu chưa xác nhận được giới hạn FMR cho quần thể. Báo riêng phép đo lại trên bộ năm ảnh đã dùng, mang tính thăm dò.
