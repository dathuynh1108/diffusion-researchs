# Điều chỉnh biên góc bằng hình học giữa các lớp

**Dừng cấu hình này trước khi huấn luyện toàn bộ mạng.** Biên theo xác suất hai bước cho tín hiệu tốt trên hai phần DigiFace tám ảnh. Trên nhóm xác nhận mới, hiệu log-TAR so với biên 0,5 là **−0,0037 điểm phần trăm** với khoảng 95% từ −0,0377 đến +0,0272. So với loss cặp khó dùng cùng lượng ảnh, hiệu là **−0,0535 điểm** [−0,0806 đến −0,0245]. Chưa có bằng chứng phần hình học thêm vào giúp xác minh người mới một cách ổn định.

[Kế hoạch khóa trước khi chấm](https://github.com/dathuynh1108/diffusion-researchs/blob/8114ee4/face/MARGIN_PLAN.md) · [Công thức và đối chứng](../../../studies/margin_geometry.py) · [Tái lập](REPRODUCE.md) · [Kết quả thích nghi lớp cuối](../transfer/readout/README.md)

![Hiệu log-TAR của biên hai bước đảo dấu so với từng đối chứng trên ba nhóm DigiFace](effects.png)

## Câu hỏi có thể bác bỏ

Một đối thủ gần nhiều lớp có thể vừa dễ tới sau hai bước vừa có bậc cao. **Biết đường đi qua lớp thứ ba có giúp phân bổ biên tốt hơn khi đã biết cosine trực tiếp và bậc của đối thủ?** Đây là câu hỏi hẹp hơn việc dùng biên thích nghi. [AdaptiveFace](https://openaccess.thecvf.com/content_CVPR_2019/papers/Liu_AdaptiveFace_Adaptive_Margin_and_Sampling_for_Face_Recognition_CVPR_2019_paper.pdf#page=4) đã học biên theo lớp và chọn mẫu theo lân cận. [InterFace](https://arxiv.org/pdf/2210.02018#page=3) đã điều chỉnh biên với các lớp cạnh tranh trong nhận dạng mặt. [TAM](https://proceedings.mlr.press/v162/song22a.html) điều chỉnh biên theo cấu trúc lân cận trong phân loại nút. Các tiền lệ này chưa đủ để xác lập tính mới cho biến thể ở đây.

Trên 1.400 tâm lớp $c_i$ chuẩn hóa, đặt $K_{ij}=\exp(c_i^\top c_j/0{,}05)$ khi $i\ne j$, $K_{ii}=0$, $d_i=\sum_jK_{ij}$, $P_{ij}=K_{ij}/d_i$ và $\pi_i=d_i/\sum_k d_k$. Thử hai đại lượng riêng.

- $S_{ij}=(P^2)_{ij}$ đo xác suất đến $j$ qua một lớp trung gian. Với $r_i$ là hạng trong hàng đã đưa về $[-1,1]$ và bỏ đường chéo, `two` dùng $m_{ij}=0{,}5+0{,}1r_i(S_{ij})$. Ứng viên `reverse` đổi dấu cộng thành trừ, giảm biên cho đối thủ dễ tới. Chiều bước đi giữ nguyên.
- [Khoảng cách khuếch tán](https://doi.org/10.1016/j.acha.2006.04.006) so hai phân phối đích, $D_t^2(i,j)=\sum_k [(P^t)_{ik}-(P^t)_{jk}]^2/\pi_k$. Thử cả hai dấu của hạng với $t=1,2$. `far2` tăng biên theo khoảng cách ở $t=2$. Với đồ thị thuận nghịch, tích vô hướng có trọng số là $(P^{2t})_{ij}/\pi_j$. Khoảng cách còn phụ thuộc hai phần tử đường chéo. Xếp hạng $P^2$ và xếp hạng khoảng cách có thể khác nhau.

Với nhãn thật $y$, đặt logit đúng bằng 0 và với từng $j\ne y$ dùng

$$
l_j=64\left[\cos\theta_j-\cos(\theta_y+m_{yj})\right].
$$

Dùng phần nối đơn điệu của ArcFace khi góc vượt miền. Nếu biên cố định, trừ logit đúng khỏi mọi logit bảo toàn cross-entropy và gradient. Nếu chỉ đổi một biên chung cho mỗi ảnh, tỷ lệ xác suất giữa hai đối thủ vẫn giữ nguyên tại cùng cosine. Biên theo cặp cho phép đổi tỷ lệ này. [Kiểm thử](../../../tests/test_margin_geometry.py) đối chiếu loss và gradient trong trường hợp cố định.

## Kết quả xác nhận trên DigiFace

Giữ iResNet-18 A0 đã học ArcFace 77 epoch, seed 42–45, và [Graph512](../camera/width/README.md). Tâm lấy từ 32 ảnh mỗi người. Dùng tám ảnh khác của cùng người để học ma trận 512 × 512 từ đơn vị, ba bước toàn tập với chuẩn phổ mỗi bước 0,04. Cố định tâm và đồ thị lúc học. Khi xác minh, mỗi ảnh cho một vector 512 chiều qua một lượt, chỉ so cosine. `fixed` và `high` là hai đối chứng ArcFace **cùng đầu, cùng lịch học** với biên 0,5 và 0,6. [`both`](../quality/EVIDENCE.md) dùng cùng tám ảnh với loss cặp khó và lịch riêng.

Trên [validation phần 4 và 5](digi/validation.csv), `two` kém `fixed` 0,082 và 0,055 điểm. `reverse` hơn 0,149 và 0,086 điểm. [Chỉ dùng bậc đảo dấu](controls/validation.csv) đã hơn `reverse` 0,052 điểm ở phần 4. Khóa `reverse` trước khi chấm test. Biên cố định 0,4 và các biến thể khác ngoài kế hoạch dừng ở validation.

| Log-TAR, % | [Phần 4](check/balanced/effects.csv) | [Phần 5](check/part5/effects.csv) | [Nhóm mới, chính](check/margin/effects.csv) |
|---|---:|---:|---:|
| Graph512 chưa cập nhật | 80,1048 | 81,2393 | 93,4500 |
| Biên 0,5 | 80,0959 | 81,2589 | 93,4478 |
| Biên 0,6 | 80,1305 | 81,2874 | 93,4643 |
| Hạng cosine trực tiếp | 80,1114 | 81,2725 | 93,4616 |
| Hai bước, tăng biên | 80,0224 | 81,2010 | 93,4590 |
| **Hai bước, đảo dấu** | **80,2372** | **81,3557** | **93,4441** |
| Bậc đối thủ, đảo dấu | 80,2632 | 81,3433 | 93,3895 |
| Tráo trong hàng | 80,1460 | 81,2911 | 93,4516 |
| Tráo trong nhóm cosine và bậc | 80,1749 | 81,3136 | 93,4519 |
| Khoảng cách khuếch tán `far2` | 80,2525 | 81,3294 | 93,4239 |
| Loss cặp khó `both` | 80,2371 | 81,4018 | 93,4977 |

Chỉ tiêu là TAR trung bình theo trục log FMR từ 0,01% đến 0,1%. Nhóm mới gồm 2.000 người hiệu chỉnh và 2.000 người kiểm tra, năm ảnh mỗi người. Mỗi nửa có 20.000 cặp thật và 49.975.000 cặp giả. Mỗi phần cũ có 1.000 người hiệu chỉnh và 1.000 người kiểm tra, tám ảnh mỗi người. Hai phần kiểm tra cũ từng được dùng cho phương pháp trước. So sánh trong từng cột. Khác biệt giữa các cột có thể liên quan cả quần thể lẫn cách lấy ảnh.

| `reverse` trừ đối chứng, điểm phần trăm | Phần 4 | Phần 5 | Nhóm mới và khoảng 95% |
|---|---:|---:|---:|
| Biên 0,5 | +0,1413 | +0,0968 | −0,0037 [−0,0377 đến +0,0272] |
| Biên 0,6 | +0,1067 | +0,0683 | −0,0202 [−0,0604 đến +0,0166] |
| Tráo trong nhóm | +0,0623 | +0,0421 | −0,0078 [−0,0198 đến +0,0037] |
| Bậc đối thủ, đảo dấu | −0,0260 | +0,0125 | +0,0546 [+0,0243 đến +0,0851] |
| Loss cặp khó | +0,0001 | −0,0461 | −0,0535 [−0,0806 đến −0,0245] |

Khoảng phân vị 95% cho từng hiệu dùng 1.000 lượt bootstrap ghép theo người kiểm tra, nhân trọng số hai đầu cặp giả và lấy trung bình bốn seed trong cùng lượt. Mô hình và tập hiệu chỉnh được giữ cố định. Cận dưới trên nhóm mới phải dương, đồng thời hai hiệu trên nhóm cũ phải dương với từng đối chứng bắt buộc. **Không đạt ngay ở hai biên cố định.** So với bậc, dấu thay đổi giữa các nhóm. Với phép tráo trong nhóm, giữ gần đúng cosine và bậc bằng cách chia ô, ô đơn giữ nguyên. Các khoảng có chứa 0 chưa chứng minh tương đương.

Ở riêng FMR 0,1% trên [ROC nhóm mới](check/margin/points.csv), `reverse` đạt 96,1413% và `fixed` đạt 96,1213%. Tại 0,01% thứ tự đổi lại, 90,0938% và 90,1075%. Khi mang ngưỡng 0,1% từ tập hiệu chỉnh sang, TAR tương ứng 96,0613% và 96,0713%, FMR thực 0,09644% và 0,09699%. Chọn một điểm ROC sau khi xem kết quả có thể làm đổi kết luận.

## Tác động lên đối thủ cạnh tranh

- [Dự báo tâm sai có cosine cao nhất](probe/summary.csv) trên tám ảnh bổ sung cho top-1 20,87% bằng cosine giữa tâm và 2,17% bằng $P^2$. Thêm $\log(P^2)_{ij}$ vào mô hình có cosine và log bậc chỉ đổi top-1 [+0,0268 điểm](probe/effects.csv) [−0,0379 đến +0,0915]. Hai nửa 700 lớp truy vấn thay nhau học và đánh giá hệ số. Cả hai dùng chung đồ thị tâm. Đây là phép đo trên lớp huấn luyện.
- [Trước bước cập nhật đầu tiên](probe/mass.csv), `reverse` đổi đối thủ đứng đầu trên 22,28% ảnh, giảm tổng xác suất lớp sai từ 41,31% xuống 24,12%. Tỷ trọng đạo hàm theo cosine âm của 10% lớp bậc cao nhất giảm từ 14,95% xuống 11,56%. Cùng dải biên vẫn cho độ khó khác nhau. Khi cân theo phân phối đối thủ của `fixed` trên từng ảnh, biên trung bình là 0,5894 cho `two` và 0,4106 cho `reverse`. Các số này chưa tính đạo hàm theo lớp thật, Jacobian của encoder hay chuẩn hóa bước học.
- Mỗi tâm tóm tắt cả lớp. Hai lớp với cùng tâm và độ phân tán theo pose khác nhau cho cùng bảng biên nếu các tâm khác giữ nguyên. Thiết kế này không phân biệt trực tiếp nguy cơ chồng lấn riêng ở một góc chụp. Kết quả dừng áp dụng cho đồ thị tâm cố định và lịch cập nhật đã thử.

## Thử trên lớp chiếu không gian với dữ liệu thật

Chỉ dùng [tập phát triển](spatial/summary.csv) MUCT và FEI, chưa chấm thêm trên test. Mỗi miền có 68 hoặc 49 người học với 30 ảnh mỗi người kể cả biến đổi. Cập nhật trọng số lớp cuối trên đầu vào đã trừ tâm, không học bias riêng. Tâm lớp và đồ thị được tạo lại cho mỗi khởi tạo rồi cố định. Độ dịch chuyển đầu ra trên tập học ở bước đầu bằng 2% chuẩn Frobenius ban đầu. Các bước sau giữ tốc độ học của từng phương pháp. Học lại WCCN ở mỗi mốc, cùng hệ số 100 trên MUCT và 10 trên FEI. So sánh biên trong cùng khởi tạo.

| Log-TAR validation sau WCCN, % | MUCT | FEI |
|---|---:|---:|
| Lớp gốc + 6 bước biên 0,5 | 56,262 | 85,649 |
| Spatial chưa cập nhật thêm | 58,442 | 87,016 |
| Spatial + 6 bước biên 0,5 | 58,668 | 86,951 |
| Spatial + 6 bước biên 0,6 | 58,891 | 87,116 |
| Spatial + 6 bước cosine trực tiếp | 58,889 | 87,110 |
| Spatial + 6 bước `two` | 58,846 | 86,994 |
| Spatial + 6 bước `reverse` | 58,551 | 86,818 |
| Spatial + 6 bước [`far2`](spatial-controls/summary.csv) | 58,620 | 86,837 |

Với khởi tạo spatial, `reverse` thấp hơn biên 0,5 ở cả bước 1, 3 và 6 trên cả hai bộ. Tại bước 6, `two` kém cosine trực tiếp 0,043 và 0,115 điểm. Biên 0,6 đơn giản cho kết quả gần như trùng với cosine trực tiếp. Đây là so sánh ngắn với tâm cố định, chưa đánh giá fine-tune đồng thời cả encoder và bộ phân lớp.

**Quyết định nghiên cứu.** Giữ [thích nghi lớp cuối với ít danh tính đích có nhãn](../transfer/readout/README.md) làm hướng chính. Đối chứng cần vượt tiếp theo là fine-tune phân biệt có ngân sách chọn tham số tương đương trên một miền độc lập. Chưa có căn cứ để chi GPU cho biên khuếch tán hoặc tuyên bố loại bỏ riêng biến thiên tư thế.
