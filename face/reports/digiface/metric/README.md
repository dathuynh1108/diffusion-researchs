# Khi nào đồ thị ảnh cùng người giúp nén embedding khuôn mặt?

**[Kết quả tiếp theo trên hai mẫu cân bằng và MUCT](../camera/README.md).** Đã thực hiện phép kiểm tra chuyển miền đề xuất ở cuối báo cáo. Hiệu so WCCN đổi dấu trên cả hai mẫu DigiFace. Chưa ghi nhận lợi ích trên MUCT.

**Tiếp tục nghiên cứu biến thiên nội lớp khi xác minh một ảnh.** Trên 400 danh tính DigiFace dự trữ, phép chiếu 128 chiều tăng log-TAR **0,344 điểm phần trăm** so với ArcFace 512 và **0,360 điểm** so với chuẩn hóa hiệp phương sai nội lớp (WCCN) 128. Cả bốn seed đều tăng. Khi hai ảnh đến từ cùng khối số tệp, WCCN lại tốt hơn. **Trên ảnh thật CFP, lợi thế của đồ thị chưa lặp lại ổn định.** Kết quả ủng hộ một câu hỏi về điều kiện áp dụng. Chưa đủ cơ sở khuyến nghị thay bộ xác minh hiện có trên ảnh thật.

[Kế hoạch đã khóa trước khi chấm](https://github.com/dathuynh1108/diffusion-researchs/blob/28086a3f304cba2a2d072ee1a1b100336db3b6a2/face/METRIC_PLAN.md) · [Mô hình](../../../studies/metric_head.py) · [Xuất mô hình](../../../studies/metric_export.py) · [Tái lập và kiểm tra](REPRODUCE.md)

![Chênh lệch log-TAR so với ArcFace 512 và TAR theo từng loại cặp so với WCCN 128](verification.png)

## 1. Vì sao đổi cách dùng đồ thị?

Trong [thí nghiệm teacher](../image/MECHANISM.md), khớp quan hệ có điều kiện suy yếu dần trên ảnh học. [Bật teacher từ epoch 31](../activation/README.md) và [dự báo ai sẽ hưởng lợi từ KL](../risk/README.md) chưa cho hiệu quả thực dụng ổn định. Dừng tối ưu KL, lịch bật muộn và số bước đi. Hai quan sát khác vẫn hữu ích.

- [Các ảnh của cùng một người vẫn phân nhóm](../ATTRIBUTION.md#does-the-embedding-retain-within-person-block-structure). Trên A0 cũ, sau hiệu chỉnh ngẫu nhiên, bốn khối tên tệp giải thích khoảng 16% biến thiên nội lớp.
- [PCA trừ tâm](../image/COMPACT.md) giữ được chất lượng xác minh ở 128 chiều trên phần 4. Do đó có thể thử thay cách đo khoảng cách trên cùng không gian con và giữ nguyên backbone.

**Giả thuyết.** Trung bình các ảnh tương tự giúp làm yếu dao động riêng lẻ. Khi các trung bình này vẫn khác nhau rõ giữa các nhóm ảnh cùng người, giảm trọng số những hướng đó có thể giúp nhận ra cùng người qua nhóm khác. Nếu hai ảnh rất giống về điều kiện chụp, những hướng vừa bị giảm trọng số có thể đang giúp phân biệt hai người.

## 2. Phép chiếu học từ 32 ảnh mỗi người

Dùng bốn iResNet-18 ArcFace A0 tại epoch 77, seed 42–45. Trích 44.800 vector đơn vị từ 1.400 danh tính học, không lật. Với một người, $X$ có 32 hàng. $P$ là softmax theo hàng của cosine chia cho 0,07, loại đường chéo trước softmax. $H$ trừ trung bình 32 hàng. Tính hai ma trận trên toàn bộ tập học.

$$
W=\sum_c (HX_c)^\top HX_c,\qquad
G=\sum_c (HP_c X_c)^\top HP_c X_c.
$$

$W$ đo độ phân tán quanh tâm của người đó. $G$ đo độ phân tán **giữa các trung bình lân cận** sau một bước. Tích $P^\top H P$ xuất hiện do tính hiệp phương sai. Không dùng đích $P^2$. Nếu mọi ảnh khác mốc được gán trọng số đều, $HPX=-HX/31$ và $G=W/31^2$. Chuẩn hóa vết khi đó làm hai thành phần trùng nhau. Đây là một đối chứng giải tích cho WCCN khi số ảnh mỗi người giống nhau.

Đặt $N(A)=A/\operatorname{tr}(A)$, $S=(2N(W)+N(G))/3$. Với $V$ gồm 128 trục PCA đầu và $\mu$ là trung bình toàn bộ tập học, dùng vector hàng

$$
z(x)=\operatorname{norm}_2\left[(x-\mu)V(I+0.1\cdot512\,V^\top SV)^{-1/2}\right].
$$

Hàm chuẩn hóa chia vector cho chuẩn L2. Khi xác minh, chỉ tính cosine giữa hai vector. Cần 512 byte mỗi ảnh ở FP32, giảm 75% so với 2.048 byte. Dữ liệu số của đầu chiếu dùng chung là 258 KiB. Backbone vẫn chạy đầy đủ. Không cần kho tham chiếu, nhãn, đồ thị hay thông tin khối lúc suy luận.

[Thăm dò trên val](validation.csv) dùng hai seed 42, 43 để chọn cấu hình trước khi chấm. Chỉ dùng $G$ ở 512 chiều làm giảm điểm nhóm năm ảnh. Ở cả hai seed, tăng số bước từ một lên hai rồi bốn làm giảm log-TAR phần 4. Bổ sung 11.200 ảnh chưa học của cùng 1.400 người cho WCCN cũng không cải thiện phần 4. Đầu chiếu cuối chỉ dùng 32 ảnh học ban đầu.

## 3. Kết quả đã khóa

Chỉ tiêu chính là TAR trung bình theo log FMR trên đoạn 0,01%–0,1% của ROC kiểm tra. Bảng dùng %, cột cuối là **điểm phần trăm**. Mỗi tập dùng riêng người hiệu chỉnh và kiểm tra. Tập chính gồm 1.000 người hiệu chỉnh thuộc dải từng dùng cho routing, 400 danh tính kiểm tra còn lại của phần 5, 18.000 cặp thật và 7.980.000 cặp giả. Ba tập phụ từng được sử dụng cho các nghiên cứu trước.

| Tập kiểm tra | A0 512 | PCA 128 | WCCN 128 | Tráo đồ thị 128 | Đồ thị 128 | Hiệu so A0 |
|---|---:|---:|---:|---:|---:|---:|
| [400 người dự trữ](fresh/metrics.csv) | 80,419 | 80,458 | 80,403 | 80,431 | **80,763** | +0,344 |
| [Phần 4, 1.000 người](main/metrics.csv) | 80,286 | 80,406 | 80,401 | 80,436 | **80,872** | +0,586 |
| [Năm ảnh, 2.000 người](five/metrics.csv) | 93,148 | 93,164 | **93,437** | 93,431 | 93,260 | +0,112 |
| [Năm ảnh dự trữ, 2.000 người](reserve/metrics.csv) | 92,693 | 92,728 | **92,996** | 92,987 | 92,820 | +0,127 |

**Quyết định theo kế hoạch.** Đạt mốc +0,30 điểm so A0, cùng dấu trên phần 4, vượt cả bốn đối chứng chính theo dải đồng thời. Ngưỡng +0,30 áp dụng cho ước lượng điểm. Dữ liệu chưa chứng minh mức tăng tối thiểu trong quần thể là +0,30. Hai khoảng 95% từng hiệu so A0 ở nhóm năm ảnh lần lượt là [+0,055, +0,168] và [+0,066, +0,187], đều trên biên −0,20. Tuy nhiên, so với WCCN, chênh lệch ở hai tập này là **−0,178 và −0,176 điểm**, cùng dấu âm trên mọi seed.

| Đồ thị 128 trừ đối chứng, 400 người | Hiệu | Dải đồng thời 95%, 1.000 lượt | Kiểm tra 10.000 lượt |
|---|---:|---:|---:|
| A0 512 | +0,3438 | [+0,0426, +0,6451] | [+0,0519, +0,6358] |
| PCA 128 | +0,3048 | [+0,0035, +0,6061] | [+0,0128, +0,5968] |
| WCCN 128 | +0,3603 | [+0,0590, +0,6616] | [+0,0684, +0,6523] |
| Tráo đồ thị 128 | +0,3319 | [+0,0306, +0,6332] | [+0,0399, +0,6238] |

Bootstrap ghép theo người trên hai tập độc lập, giữ cả hai đầu cặp giả, lấy trung bình bốn seed trong từng lượt. Dải đồng thời dùng phân vị 95% của sai lệch tuyệt đối lớn nhất đã trừ hiệu quan sát. Cận so với PCA sát 0 nên đã [kiểm tra thêm 10.000 lượt](sensitivity.csv). Các khoảng có điều kiện trên bốn seed. Tăng lượt không bổ sung danh tính. Các khoảng ngoài bốn so sánh chính là khoảng từng hiệu, mang tính mô tả.

**Khi dùng ngưỡng từ tập hiệu chỉnh**, tại mục tiêu FMR 0,1%, TAR trên 400 người tăng từ 85,585% lên 85,938%, hiệu +0,353 [+0,147, +0,542] điểm. FMR thực 0,09776% và 0,09775%. Với cùng 7.980 lần nhận nhầm trên ROC, TAR tăng từ 85,676% lên 86,035%. Tại mục tiêu 0,01%, TAR chuyển ngưỡng tăng +0,190 [−0,108, +0,481] điểm, còn bất định. So SupCon U 512, hiệu log-TAR là +0,116 [−0,391, +0,571]. Chưa xác lập vượt U.

[Hiệu ghép phần 5](fresh/contrasts.csv) · [Phần 4](main/contrasts.csv) · [Năm ảnh](five/contrasts.csv) · [Năm ảnh dự trữ](reserve/contrasts.csv)

## 4. Phân tích cơ chế

Giữ nguyên ảnh, người và ngưỡng trong mỗi mô hình. Chia các cặp thật theo khối số tệp của hai ảnh. Mỗi người có 8 cặp cùng khối và 37 cặp khác khối. Các số dưới đây là TAR tại ngưỡng hiệu chỉnh ở FMR 0,1%, lấy **đồ thị trừ WCCN** cùng 128 chiều, đơn vị điểm phần trăm.

| Tập | Cùng khối | Khác khối | Hiệu khác trừ cùng [95%] |
|---|---:|---:|---:|
| 400 người dự trữ | −0,164 | +0,476 | +0,640 [+0,472, +0,817] |
| 1.000 người phần 4 | −0,141 | +0,604 | +0,745 [+0,630, +0,859] |

[Dữ liệu ghép](interaction.csv) · [Số cặp phần 5](fresh/blocks.csv) · [Số cặp phần 4](main/blocks.csv). Cả hai dấu lặp lại trên từng seed. Đây là bằng chứng trực tiếp hơn việc đối chiếu hai tập có danh tính khác nhau. Phân tích tương tác được thực hiện sau khi xem kết quả. [Mô tả của Microsoft](https://github.com/microsoft/DigiFace1M) nêu bốn bộ phụ kiện, 18 ảnh mỗi bộ ở nhóm 72 ảnh, một bộ ở nhóm năm ảnh. Chưa xác minh mỗi đoạn số tệp liên tiếp ứng với đúng một bộ. Chưa tách tác động của phụ kiện, góc mặt hay ánh sáng.

**Các giải thích cạnh tranh.** Trên 400 người, ghép một phần ba scatter hiệu cặp trực tiếp theo trọng số ưu tiên hàng xóm gần hoặc xa đạt 80,376% và 80,426% log-TAR. Dùng trung bình bốn khối thay trung bình lân cận đạt 80,694%. Đồ thị cao hơn cách dùng khối +0,069 [−0,017, +0,155] điểm. Chỉ dùng $G$ đạt 80,816% nhưng thấp hơn A0 khoảng 0,49 điểm trên cả hai tập năm ảnh. Chưa có cơ sở xem tỉ lệ trộn đã chọn là tối ưu.

[Hai kiểm tra bổ sung](mechanism.csv) giữ nguyên 44.800 ảnh và số chiều đầu ra.

1. Giữ tất cả giá trị kỳ dị của đầu đồ thị, thay các hướng bằng hướng WCCN cùng thứ tự. Đầu gốc cao hơn +0,371 [+0,152, +0,606] điểm trên 400 người, +0,487 trên phần 4. Chỉ thay cường độ co theo thứ hạng phương chưa tái hiện hiệu quả.
2. Chia ngẫu nhiên 32 ảnh của mỗi người thành tám nhóm bốn. Chỉ cho phép lấy trung bình lân cận trong nhóm, rồi vẫn trừ tâm trên 32 ảnh. Đồ thị đầy đủ cao hơn +0,353 [+0,140, +0,578] điểm trên 400 người, +0,463 trên phần 4. Kiểm tra này dùng một hoán vị. Nó thay cả số cạnh lẫn thành phần lân cận.

## 5. Giới hạn khi chuyển sang ảnh thật

Kiểm tra sau khi mở kết quả DigiFace. Giữ công thức, học lại đầu chiếu trên 901 người LFW có 3–4 ảnh trong cache, 3.313 ảnh tổng cộng. Hai encoder của cache được ghi là ArcFace CNN và LVFace-B ViT. Đây là các bộ đặc trưng khác với iResNet-18 ở trên. [Giao thức riêng trên CFP](../../../reviews/teacher_study/SINGLE.md) dùng 158 người hiệu chỉnh, 158 phát triển và 158 kiểm tra. Mỗi phần có 6.320 cặp thật và 992.240 cặp giả chính diện–nghiêng. Người trong các tập này từng được phân tích. Chưa loại trừ trùng danh tính giữa LFW, CFP và dữ liệu tiền huấn luyện.

| Log-TAR kiểm tra (%) | Gốc 512 | Hỗn hợp 512 | PCA 128 | WCCN 128 | Đồ thị 128 | LDA1 128 |
|---|---:|---:|---:|---:|---:|---:|
| CNN | 97,520 | 97,493 | 95,963 | 96,139 | 96,126 | 95,728 |
| ViT | 98,223 | 98,298 | 84,912 | 88,797 | 88,885 | 95,657 |

[Điểm](real/scores.csv) · [Hiệu ghép](real/contrasts.csv). Giữ đủ 512 chiều cho chênh lệch với gốc −0,027 điểm ở CNN và +0,075 ở ViT. Ở 128 chiều, hiệu so gốc là −1,393 và −9,337 điểm. Phần suy giảm lớn đi kèm bước giới hạn không gian con. So WCCN cùng 128 chiều, chênh lệch là −0,012 và +0,088 điểm. Trên ViT, LDA1 cao hơn đầu đề xuất 6,772 điểm.

Để xem số ảnh có đủ giải thích sự khác biệt hay không, [học lại trên 158 người phát triển CFP](support/scores.csv), mỗi người đủ 14 ảnh, giữ nguyên người hiệu chỉnh và kiểm tra. So với giới hạn lân cận trong bốn nhóm ngẫu nhiên 4/4/3/3, đồ thị đủ 14 ảnh cho hiệu −0,050 [−0,112, +0,012] điểm ở CNN và −0,252 [−0,353, −0,166] ở ViT. [So với WCCN](support/contrasts.csv), hai hiệu lần lượt −0,045 và −0,063 điểm. Tăng số ảnh khả dụng riêng lẻ chưa tái hiện kết quả DigiFace. Các khoảng trên CFP lấy 2.000 mẫu lại theo người kiểm tra cho chỉ tiêu thứ hạng.

## 6. Khoảng trống nghiên cứu và quyết định

- [Barkan và cộng sự, ICCV 2013](https://openaccess.thecvf.com/content_iccv_2013/papers/Barkan_Fast_High_Dimensional_2013_ICCV_paper.pdf#page=3) đã dùng WCCN và cosine trong nhận diện khuôn mặt, có cả biến thể giảm chiều bằng Diffusion Maps. [Radenović và cộng sự](https://filipradenovic.github.io/publications/rtc19.pdf#page=6) học phép làm trắng từ hiệu cặp khớp trong truy hồi ảnh.
- [Local Fisher Discriminant Analysis](https://www.jmlr.org/papers/volume8/sugiyama07b/sugiyama07b.pdf#page=7) và [Locality Sensitive Discriminant Analysis](https://ijcai.org/proceedings/2007/0113.pdf) đã khai thác cấu trúc lân cận trong học phép chiếu. Các đối chứng hiệu cặp ở đây chỉ kiểm tra thành phần trọng số. Chưa so với toàn bộ thuật toán của các bài đó.
- **Đóng góp có thể bảo vệ** là phép thử về độ phân tán giữa các trung bình lân cận khi nén embedding, có đối chứng cùng kích thước, hoán vị, phổ kỳ dị, giới hạn số cạnh, kiểm tra theo loại cặp và một lần lặp trên danh tính dự trữ. Kết quả cho thấy lợi ích đảo dấu theo loại cặp. Tra cứu có mục tiêu chưa đủ để khẳng định công thức là mới tuyệt đối. Các đối chứng WCCN dùng mức co đã khóa, chưa phải cực đại sau tối ưu riêng.

**Hướng luận án đề xuất** là *Ảnh hưởng của cấu trúc lân cận nội lớp đến xác minh khuôn mặt với embedding nén ở tỷ lệ nhận nhầm thấp*. Ưu tiên xác nhận độc lập trên ảnh thật có nhiều lần chụp được gắn nhãn, dùng cùng danh tính kiểm tra cho cả cặp trong và khác lần chụp. Khóa trước chênh lệch tương tác so với WCCN và so chất lượng với LDA cùng số chiều. Chỉ nên mở rộng huấn luyện nếu phép thử đó xác nhận lợi ích. Chưa có bằng chứng để đầu tư thêm vào KL nhiều bước, thay đổi lịch teacher hay thuê GPU cho vòng này.
