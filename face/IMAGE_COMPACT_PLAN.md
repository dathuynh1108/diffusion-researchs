# Đối chứng phụ về đường quay về và nén embedding

Ghi trong lúc học các encoder của [kế hoạch chính](IMAGE_PLAN.md), trước khi có checkpoint cuối hoặc mở điểm kiểm tra phần 4. Không thay nhánh, lịch, tiêu chí hay phép so chính. Kết quả cũ trên [CFP](reviews/teacher_study/SINGLE.md) và các probe đầu của A0 đã được xem khi thiết kế. Mục đích là kiểm tra một giới hạn của kết luận cũ trên CNN mới biết rõ dữ liệu học. So sánh này dùng lại bốn A0 đã huấn luyện và cùng panel, không phải lần lặp độc lập của thí nghiệm ảnh.

## Câu hỏi

Khi chỉ được giữ 128 trong 512 chiều, việc trả xác suất về đúng ảnh gốc có làm phép chiếu thiên về hướng nhiều phương sai và làm giảm TAR? Nếu có, thay đổi có cần đồ thị nhiều bước hay có thể giải thích bằng đích đều hay chuẩn hóa? Với khối hai ảnh, $P^2=I$ và chuyển toàn bộ phần quay về chính là ghép ảnh kia. Đây là đối chứng có mức quay về tối đa. Với tám ảnh, quan hệ ngoài đường chéo còn có thể khác đều.

## Quy ước trước khi chấm

- Chỉ dùng A0 epoch 77 của bốn seed. Lấy đủ 1.400 × 32 ảnh học không lật. Trong mỗi danh tính sắp bốn khối chỉ số nguồn 0–17, 18–35, 36–53, 54–71 theo thứ tự số tăng dần rồi đọc xen kẽ bốn khối cho từng vị trí. Cắt liên tiếp thành nhóm 2, 4, 8. Giữ nguyên các ảnh và tổng số hàng. Các nhóm của cùng người cùng tham gia ước lượng, không coi chúng là những người độc lập.
- Dùng [cách fit cũ](reviews/teacher_study/analysis/compact_teacher.py) với nhiệt độ 0,07 và đích hai bước. So giữ nguyên, Move, Cut và chuyển đều trong từng cỡ khối. Đặt $a=0$ cho các phép so này. Kiểm tra thêm $a=0{,}5$ cố định cho giữ nguyên và Move ở khối 2 và 8. Đối chứng gốc 512 chiều, PCA có tâm, LDA điều chuẩn hệ số 1 dùng nhãn thật đủ 32 ảnh. Với khối 2, Cut dùng quy tắc dự phòng đích đều của nghiên cứu nén. Ba đích đã sửa hoặc đều trùng chính xác nên chỉ tính một lần. Đích hai bước gốc khối 2 tương đương PCA không trừ tâm.
- Không chọn đầu tốt nhất. Lưu và nạp lại [đầu chiếu](reviews/teacher_study/analysis/compact_head.py) float32 trước khi chấm. Áp dụng cùng ảnh, thứ tự người, seed bootstrap 7811 và 1.000 lượt theo người như nghiên cứu chính. Thước đo ưu tiên cho đối chiếu với CFP là TAR tích phân theo log FMR từ $10^{-4}$ đến $10^{-3}$, kèm TAR và FMR khi chuyển ngưỡng. So Move trừ giữ nguyên theo từng cỡ, cùng các đối chứng Cut, đều, PCA, LDA và gốc. So chênh giữa hai mức chuẩn hóa và giữa hai cỡ 2 và 8. Thay cỡ khối cũng thay tập cạnh khả dụng nên không suy diễn thành hiệu ứng thuần của một đơn vị xác suất.
- Các khoảng là mô tả có điều kiện trên bốn encoder. Nếu không vượt đích đều và LDA, không gán lợi ích cho khuếch tán. Nếu vượt giữ nguyên, chỉ kết luận về thay đổi đích trong phép chiếu tĩnh. Không dùng số đo phụ để đảo kết luận chính.
