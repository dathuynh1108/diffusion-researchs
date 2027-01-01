# Nâng chất lượng xác minh ở 512 chiều

Chốt sau khi xem val phần 4 cân bằng và val năm ảnh gốc ở seed 42, 43, trước khi chấm ứng viên trên test. [Kết quả giữ đủ số chiều](reports/digiface/camera/width/README.md) và [đổi ảnh trong lớp](reports/digiface/activation/PHOTOS.md) dẫn đến câu hỏi liệu thay ảnh dùng để học quan hệ sau khi huấn luyện backbone có thay đổi khả năng tổng quát hóa sang người mới.

## Biến đổi được kiểm tra

- A0 iResNet-18 sau 77 epoch, bốn seed 42–45. Graph 512 học trên 32 ảnh mỗi người của 1.400 người. Dùng thêm [8 ảnh khác cùng người](studies/metric_views.py) không tham gia huấn luyện backbone. Phân biệt ngân sách dữ liệu này khi so với mô hình chỉ thấy 32 ảnh.
- Với $z$ là đầu ra Graph chuẩn hóa L2, học $u=\mathrm{norm}(z(I+D))$, khởi tạo $D=0$. Loss bằng trung bình cosine của 0,1% cặp giả cao nhất trừ trung bình cosine của 20% cặp thật thấp nhất trên toàn bộ 11.200 ảnh. Một bước giảm theo gradient qua chuẩn hóa, chuẩn phổ bước bằng 0,1. Hợp thành một đầu 512 × 512 và một vector trừ tâm cố định. Không dùng ảnh tham chiếu khi suy luận.
- Hiệu ứng dữ liệu theo thiết kế 2 × 2. Mỗi phía dương hoặc âm dùng một trong hai nguồn, tám ảnh backbone đã học hoặc tám ảnh khác. Ảnh học lấy tám vị trí đầu trong thứ tự đan khối, mỗi khối hai ảnh như nhóm bổ sung. Trộn hai gradient rồi chuẩn hóa bước chung. Tính hiệu thay nguồn dương và âm bằng trung bình hai hiệu khi giữ nguồn còn lại. Trên val, thay ảnh dương có dấu dương trên cả hai tập trong khi đổi ảnh âm không ổn định. Không gán nhân quả cho việc đã thấy từng ảnh khi chưa tráo vai trò lúc huấn luyện backbone.
- Đối chứng cùng chiều gồm A0 gốc, Graph chưa cập nhật, cùng loss bỏ Graph, cùng loss dùng cả hai nguồn đã thấy, dùng mọi cặp dương, chỉ kéo dương hoặc chỉ đẩy âm. Báo thêm cập nhật ArcFace với tâm lớp cố định. Tách các nhánh mạng khác ở val nếu tín hiệu thêm vào nhỏ hoặc không ổn định.

## Kiểm định

1. Tập xác nhận độc lập là 4.000 người ở vị trí 8.000–11.999 của hoán vị năm ảnh RNG Python 2030 sau hai panel cũ. Chia đôi hiệu chỉnh và kiểm tra. Không chọn thêm tham số bằng hai nhóm này. Câu hỏi chính là log-TAR trên test có tăng so với **Graph 512** hay không. Yêu cầu cận dưới 95% dương và hiệu dương ít nhất ba trong bốn seed. Kiểm tra riêng so A0 gốc. Hai panel cân bằng phần 4 và 5 là kiểm tra lặp có điều kiện trên danh tính từng đánh giá. Báo đầy đủ mọi dấu.
2. Log-TAR là trung bình TAR theo log FMR trong khoảng 0,01–0,1% trên ROC. Dùng thêm TAR và FMR thực tại ngưỡng chuyển từ hiệu chỉnh, và số quyết định thay đổi ở cùng ngân sách nhận nhầm 0,1% và 0,01%. Đo riêng 20% điểm thật thấp nhất, 0,1% điểm giả cao nhất và tỷ trọng lỗi ở 10% danh tính tham gia nhiều lượt nhận nhầm nhất. Mỗi phương pháp tự sắp xếp. Điểm xác minh cao hơn chưa đủ để tuyên bố cả hai đuôi đều cải thiện.
3. Dùng 1.000 bootstrap ghép theo người cho chỉ tiêu chính và đối chứng, hai đầu cặp giả cùng tham gia. Lấy trung bình bốn seed trong mỗi lượt. RNG 7851 cho mẫu mới, 7845 và 7847 cho hai mẫu cân bằng. Dải riêng 95% cho câu hỏi chính. Dải đồng thời 95% cho hai hiệu thay nguồn dương và âm trong từng tập. Các so sánh khác là bổ sung.
4. Kiểm tra chuyển miền riêng trên CFP bằng hai backbone có sẵn, giữ cấu hình, fit Graph trên LFW, cập nhật trên 158 người development CFP, đánh giá trên 158 người check, ngưỡng dùng 158 người calibration. Cả ba tập từng được phân tích. Chỉ dùng các cache benchmark công khai được phép, chỉ xuất số tổng hợp. Không gộp CFP với DigiFace. Không tuyên bố tổng quát cho ảnh thật khi chưa có lặp độc lập.

Các phép thăm dò khác về thông tin không gian, nhiều encoder và thay đổi góc nhìn được tách khỏi kiểm định chính. Không thuê GPU để theo đuổi nhánh chưa qua sàng lọc.
