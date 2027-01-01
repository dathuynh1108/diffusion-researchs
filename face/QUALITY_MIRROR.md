# Một encoder và hai hướng của cùng một ảnh

[Các phép thử trước](QUALITY_ALIGNMENT.md) cho thấy độ đồng thuận mang thông tin khi gộp bốn encoder. Nhân điểm với nghịch đảo độ đồng thuận cần đổi hàm so khớp và chưa vượt các đối chứng hiệu chỉnh đơn giản trên mọi miền. Câu hỏi mới là liệu có thể đưa thông tin đồng thuận vào **một vector đơn vị 512 chiều** của một encoder, dùng nguyên phép so cosine.

## Quy tắc cố định

Với $x,x'$ là hai embedding đơn vị của cùng ảnh và bản lật ngang, đặt $c=(x+x')/2$, $r=\|c\|$, $d=c/r$. Trên 44.800 hàng huấn luyện A0, lấy vector riêng đơn vị $u$ ứng với trị riêng nhỏ nhất của moment bậc hai không trừ tâm, chọn tọa độ lớn nhất theo trị tuyệt đối có dấu dương. Tính

$$
b=\tfrac12 r^2,\qquad z=\mathrm{norm}\left(bd+\sqrt{1-b^2}\,u\right).
$$

Không loại tọa độ nào của $d$. Thành phần chung làm tăng cả cosine của người khác nhau, vì vậy cần hiệu chỉnh lại ngưỡng và kiểm tra nguy cơ tập trung vector. Hệ số đã chọn sau khi xem validation seed 42 và 43 trên hai tập cũ với $b=m r^p$, $m\in\{1,0.5\}$, $p\in\{0,1,2\}$. Không thay hệ số khi chuyển tập.

## Kiểm tra

1. Dùng vị trí 16.000–19.999 trong hoán vị năm ảnh, 2.000 người hiệu chỉnh và 2.000 người test mới. So $z$ với $d$ dùng cùng hai lần suy luận. Đòi hỏi cận dưới 95% cho chênh log-TAR lớn hơn 0,50 điểm phần trăm và dấu dương ít nhất ba trong bốn seed. 1.000 bootstrap ghép theo danh tính test với RNG 7863, trung bình bốn seed trong mỗi lần. Ghi TAR và FMR thực khi chuyển ngưỡng.
2. Đối chứng gồm một ảnh, trung bình hai điểm cosine, trục ngẫu nhiên, đổi dấu $u$, hệ số hằng, tráo $r$ giữa ảnh, $m=1$, $p=1$, tích vô hướng $d/r$ và $d/r^2$, hiệu chỉnh cộng theo độ đồng thuận thấp nhất chọn trên hiệu chỉnh. Hai biến thể tích vô hướng và cách cộng điểm là đối chứng ngoài nhóm cosine. Báo riêng mức tập trung vào trục chung và hạng hiệu dụng sau trừ tâm.
3. MUCT dùng bốn mô hình và trục cố định từ DigiFace, giao thức camera cũ, 2.000 bootstrap theo người. MUCT đã được xem trong các nghiên cứu khác. Đây là kiểm tra chuyển miền, không dùng để chọn hệ số. CFP chỉ có embedding lưu trước, chưa có phép lật khớp cho thử nghiệm này.
