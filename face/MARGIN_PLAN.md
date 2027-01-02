# Hình học khuếch tán có giúp chọn biên góc theo cặp lớp?

Khóa sau khi xem các kết quả phát triển trên DigiFace phần 4 và 5, MUCT và FEI. Chưa chấm các đầu margin mới trên test hoặc trên lượt rút thứ sáu của DigiFace năm ảnh. Toàn bộ lựa chọn trong tài liệu này là cho thí nghiệm đầu 512 chiều, không phải huấn luyện lại backbone.

## Biến đổi được thử

Cố định A0 iResNet-18 epoch 77, seed 42–45. Dùng [Graph512](reports/digiface/camera/width/README.md) và tâm chuẩn hóa $c_i$ của 32 ảnh mỗi lớp huấn luyện. 1.400 lớp, tám ảnh khác mỗi lớp để cập nhật ma trận 512 × 512, bắt đầu từ đơn vị. Ba bước gradient toàn tập, mỗi bước chuẩn phổ 0,04 như [đối chứng ArcFace trước](studies/quality_train.py). Cố định tâm và đồ thị, chỉ tính lúc học. Xác minh bằng một ảnh mỗi phía, một lượt encoder, so cosine hai vector 512 chiều.

Với $K_{ij}=\exp(c_i^\top c_j/0{,}05)$ nếu $i\ne j$, đặt $K_{ii}=0$, $d_i=\sum_j K_{ij}$, $P_{ij}=K_{ij}/d_i$. Điểm $S_{ij}=(P^2)_{ij}$ là xác suất đi qua một lớp thứ ba. Bỏ đường chéo khi xếp hạng. $r_{ij}$ là thứ hạng tăng dần trong hàng $i$, đổi về đoạn $[-1,1]$, giá trị bằng nhau nhận hạng trung bình.

Với nhãn $y$, logit tương đối của đối thủ $j$ là $64[\cos\theta_j-\cos(\theta_y+m_{yj})]$, logit của lớp đúng bằng 0. Dùng phần nối đơn điệu như [ArcFace trong repo](models.py). Khi mọi biên như nhau, trừ cùng một logit khỏi mọi lớp bảo toàn loss và gradient. Khi biên phụ thuộc đối thủ, đây là biến thể của ArcFace. [Công thức thực thi](studies/margin_geometry.py).

- Ban đầu thử $m_{ij}=0{,}5+0{,}1r_{ij}$ (two) và đảo dấu (reverse). Chọn **reverse** sau khi xem validation. Two thua 0,082 và 0,055 điểm log-TAR so với biên 0,5. Reverse tăng 0,149 và 0,086 điểm, nhưng chưa vượt đối chứng chỉ dùng bậc trên cả hai phần. Trên đầu spatial, reverse không có tín hiệu nhất quán. Không chọn lại ứng viên sau khi chấm.
- [Đối chứng ban đầu](reports/digiface/margin/digi/validation.csv) gồm biên cố định 0,4 / 0,5 / 0,6, thứ hạng cosine trực tiếp, bậc lớp đích, tráo ngẫu nhiên trong hàng. [Đối chứng bổ sung](reports/digiface/margin/controls/validation.csv) đảo cosine và bậc, chia $P^2_{ij}$ cho xác suất dừng $\pi_j=d_j/\sum_k d_k$, tráo hạng reverse trong các ô đồng thời gần nhau về cosine và bậc, thử khoảng cách diffusion tại $t=1,2$ cùng hai chiều biên và riêng thành phần đường chéo. Mỗi cấu hình thích nghi dùng cùng dải biên. Lịch học và số ảnh như nhau trên DigiFace.

## Phép xác nhận

1. Tập chính là 4.000 danh tính ở vị trí [20000,24000) của hoán vị năm ảnh DigiFace với seed 2030. Chia 2.000 hiệu chỉnh, 2.000 kiểm tra. Đối chiếu ảnh và danh tính với năm lượt trước. Kiểm tra lặp trên hai phần 4 và 5 có tám ảnh mỗi người, mỗi phần 1.000 người hiệu chỉnh và 1.000 người kiểm tra. Hai phần kiểm tra cũ đã dùng cho các phương pháp trước đây.
2. Giữ các đầu đã lưu theo [SHA-256 chính](reports/digiface/margin/digi/train.csv) và [bổ sung](reports/digiface/margin/controls/train.csv). Chấm reverse, two, fixed, high, direct, shuffle, reverse_direct, reverse_degree, conditional, reverse_lift, far2, Graph512 chưa cập nhật và [both](reports/digiface/quality/EVIDENCE.md) với cùng tám ảnh học thêm. Các cấu hình khác dừng ở validation.
3. Chỉ tiêu chính là log-TAR trung bình bốn seed ở FMR từ 0,01% đến 0,1%. Lấy 1.000 bootstrap ghép theo người kiểm tra, cùng trọng số cho hai đầu cặp giả và cùng lượt cho mọi phương pháp và seed. Dùng seed 9150 trên tập mới, 7845 và 7847 trên hai tập cũ. Báo thêm TAR theo ROC, TAR/FMR khi mang ngưỡng từ nhóm hiệu chỉnh sang, chấp nhận khi cosine lớn hơn ngưỡng.
4. Để kết luận **reverse cải thiện so với ArcFace biên cố định**, yêu cầu cận dưới khoảng 95% ghép theo người dương so với cả fixed và high trên tập mới, hiệu trung bình cùng chiều trên cả hai phần cũ. Để quy lợi ích cho **cấu trúc hai bước**, yêu cầu thêm cùng điều kiện với direct, reverse_direct, reverse_degree, shuffle và conditional. Đây là yêu cầu đồng thời, khoảng theo từng so sánh. Để ưu tiên đầu này cho chất lượng embedding còn cần vượt cả Graph512 và both theo cùng tiêu chí. Các đối chiếu còn lại mang tính giải thích. Không kết luận được tác dụng trên khuôn mặt thật từ dữ liệu tổng hợp.
