# Bằng chứng chọn hướng nghiên cứu 512 chiều

Xác minh 1:1 với danh tính kiểm tra tách khỏi danh tính huấn luyện. A0 là iResNet-18 học ArcFace 77 epoch trên 44.800 ảnh của 1.400 danh tính DigiFace. **Graph512** là [phép biến đổi cố định](../camera/width/README.md) 512 × 512 học trên toàn bộ 32 ảnh mỗi người. Không cần kho tham chiếu lúc suy luận.

**Log-TAR** là diện tích dưới đường TAR theo $\log_{10}(\mathrm{FMR})$ từ −4 đến −3, khoảng rộng một đơn vị. Giá trị này đo xếp hạng trên ROC. **TAR ở ngưỡng chuyển** lấy ngưỡng trên tập hiệu chỉnh riêng, rồi đếm cả TAR lẫn FMR trên test. Các bảng ghi hiệu theo điểm phần trăm, CSV lưu tỉ lệ trừ cột có hậu tố `_pct`. Khoảng bootstrap ghép theo người, giữ chung các ảnh của một người, nhân trọng số hai đầu cặp giả. Với bốn seed, lấy trung bình hiệu trong mỗi lượt. Khoảng có điều kiện trên các mô hình đã học. Bốn mô hình gộp thành một ensemble chỉ cho một ensemble.

## Vì sao dừng teacher–student

Ở [lần đầu](../../../reviews/teacher_study/README.md), tỷ trọng $10C$ trong loss phụ A5v2 từ 59,70% ở epoch 3 xuống 0,00639% ở epoch 77. Trong [bốn lần chạy sau](../image/MECHANISM.md), tỷ trọng gộp dưới 1% liên tục từ epoch 32, còn 0,00576% ở epoch 77. Cosine giữa gradient A5v2 và A3 lúc đó bằng 0,99942. Tuy nhiên student vẫn kết thúc sai người sau bốn bước với xác suất 14,94%, teacher bằng 0. Thành phần mô tả phân bố trong cùng lớp gần cạn. Hai chuỗi chuyển tiếp vẫn khác nhau và embedding còn phân biệt được người. [Can thiệp riêng vào KL](../risk/README.md) cũng cho thấy giảm KL có thể đi cùng giảm xác suất kết thúc đúng người.

Một [phép thử khác](distill/validation.csv) dùng trung bình điểm ba encoder ngoài seed của student làm đích. Một bước trên ma trận 512 × 512 với MSE cân bằng thật và giả giảm MSE học 4,88% ở seed 42 và 3,61% ở seed 43. Trên validation cân bằng, log-TAR của student Graph lần lượt đổi từ 78,281% lên 78,352% và từ 80,543% xuống 80,131%, trong khi teacher đạt 82,920% và 82,258%. Trên validation năm ảnh cả hai tăng nhẹ. Kết quả đủ để dừng cấu hình một bước này. Chưa kiểm tra mọi dạng distillation.

## Loss cặp khó và vai trò của ảnh dành riêng

[Thiết kế trước test](https://github.com/dathuynh1108/diffusion-researchs/blob/808663a/face/QUALITY_PLAN.md) · [Khai thác cặp](../../../studies/quality_loss.py) · [Huấn luyện](../../../studies/quality_train.py) · [Kiểm tra các đầu](fit/heads.csv)

Trên 11.200 ảnh bổ sung của chính 1.400 danh tính cũ, lấy 7.840 cosine thật thấp nhất và 62.675 cosine giả cao nhất. Giảm hiệu trung bình giả trừ thật qua chuẩn hóa L2 bằng một bước có chuẩn phổ 0,1. Hợp ma trận vào Graph, dùng cosine. Đầu `both` cần thêm tám ảnh học mỗi người so với Graph ban đầu. Hai nhánh gradient kéo dương và đẩy âm có [cosine từ −0,821 đến −0,812](fit/fit.csv), nên kiểm tra tác dụng riêng từng nhánh.

| Tập test | A0 | Graph | Dùng lại 8 ảnh cũ | 8 ảnh bổ sung | Hiệu so Graph và khoảng 95% |
|---|---:|---:|---:|---:|---:|
| [Mới, 2.000 người × 5 ảnh](study/fresh/scores.csv) | 93,202 | 93,275 | 93,234 | 93,355 | [+0,080](study/fresh/effects.csv) [0,044, 0,117] |
| [Phần 4, 1.000 × 8](study/balanced/scores.csv) | 79,558 | 80,105 | 79,964 | 80,237 | [+0,132](study/balanced/effects.csv) [0,069, 0,201] |
| [Phần 5, 1.000 × 8](study/part5/scores.csv) | 80,834 | 81,239 | 81,182 | 81,402 | [+0,163](study/part5/effects.csv) [0,088, 0,235] |

Hiệu dương trên 4/4 seed từng tập. Hai phần cũ từng được đánh giá. Tập mới lấy vị trí 8.000–11.999 của hoán vị năm ảnh, chia đều hiệu chỉnh và test. Khi chuyển ngưỡng 0,1% trên tập mới, Graph và `both` cho TAR 96,086% và 96,119%, FMR thực 0,10482% và 0,10441%. Ở cùng ngân sách nhận nhầm 0,1% trên ROC, [qua bốn lượt](study/fresh/audit.csv) có 117 quyết định thật được sửa và 68 quyết định thật bị mất trên cùng 20.000 cặp lặp lại mỗi seed. Trung bình 20% điểm thật thấp nhất tăng 0,00358 nhưng trung bình 0,1% điểm giả cao nhất cũng **tăng 0,00267**. Không thể gán kết quả cho việc đẩy các cặp giả ra xa.

Thiết kế 2 × 2 đổi nguồn ảnh riêng cho từng nhánh. Trên tập mới, đổi ảnh dương tăng 0,152 điểm [0,108, 0,195], đổi ảnh âm giảm 0,031 điểm [−0,075, 0,013]. Dải đồng thời 95% cho hai hiệu. Hai phần cũ cũng có dải dương cho hiệu đổi nguồn dương và chứa 0 cho nhánh âm. [Chia ngẫu nhiên 32 ảnh đã học thành bốn nhóm cân bằng khối](exposure/effects.csv), giữ nguồn âm là ảnh bổ sung, thay nguồn dương bằng ảnh bổ sung tăng log-TAR ở cả 48 so sánh. Những lượt này dùng chung người, là kiểm tra độ nhạy. [Trung bình 20% cosine thật thấp nhất khi học](exposure/fit.csv) khoảng 0,700 với ảnh cũ và 0,451 với ảnh bổ sung. Chưa hoán đổi vai trò ảnh trong lúc huấn luyện backbone nên chưa xác nhận nguyên nhân là ghi nhớ ảnh.

**Giới hạn của đóng góp về loss.** Chỉ kéo dương tốt hơn `both` trên phần 4, kém trên tập mới, chưa phân biệt rõ trên phần 5. Trên tập mới, chênh giữa `both` và dùng toàn bộ cặp dương là +0,023 điểm, khoảng [−0,015, 0,062]. [Cập nhật khối CNN cuối](spatial/metrics.csv) trên MPS ở seed 42 cho 78,387% trên validation, kém cập nhật đầu 78,483%. Mức dịch chuyển RMS [khác nhau](spatial/audit.csv), chỉ sàng lọc sơ bộ. Trên [CFP](cfp/contrasts.csv), fit Graph trên LFW, học loss trên 158 người development và kiểm tra trên 158 người khác. Hiệu so Graph ở CNN +0,00030 và ViT −0,00068 điểm, cả hai khoảng chứa 0. Quy tắc tách ảnh khi học quan hệ có tín hiệu rõ hơn tuyên bố mới về loss.

## Tách hình học gộp và hiệu chỉnh điểm

[Thiết kế](https://github.com/dathuynh1108/diffusion-researchs/blob/3c3499e/face/QUALITY_ALIGNMENT.md) · [Sàng lọc 2, 3, 4 encoder](alignment/validation.csv) · [Phép gộp](../../../studies/quality_fusion.py)

Căn trực giao từng encoder về seed 42 bằng 44.800 ảnh học khớp hàng. Mỗi ảnh cho trung bình $c$ của bốn vector đơn vị sau căn và độ dài $r$. Với hai ảnh, đặt $C=c_1^\top c_2$, $R=r_1r_2$, $S$ là trung bình bốn cosine trước gộp. Đại lượng $1-r^2$ bằng tổng bình phương khoảng cách giữa sáu cặp vector của cùng ảnh chia cho 16, theo khai triển chuẩn bình phương của tổng. Do đó $r$ đo đồng thuận. Chỉ $C/R$ là cosine của hai vector gộp. $C/R^2$ là tích vô hướng của hai vector $c/r^2$, có thể vượt 1.

| Test, bốn Graph512 | $S$ | $C$ | $C/R$ | $S/R$ | $C/R^2$ | Hiệu cosine gộp so $S$, khoảng 95% |
|---|---:|---:|---:|---:|---:|---:|
| [Mới](fusion/fresh/scores.csv) | 95,466 | 95,202 | 96,618 | 96,751 | 97,523 | [+1,153](fusion/fresh/effects.csv) [1,023, 1,290] |
| [Phần 4](fusion/balanced/scores.csv) | 84,098 | 83,980 | 85,813 | 85,862 | 87,114 | [+1,715](fusion/balanced/effects.csv) [1,548, 1,889] |
| [Phần 5](fusion/part5/scores.csv) | 84,872 | 84,768 | 86,526 | 86,593 | 87,858 | [+1,654](fusion/part5/effects.csv) [1,503, 1,815] |

Trên tập mới, riêng phép chia $C$ cho $R$ nâng log-TAR 1,416 điểm, dải đồng thời [1,246, 1,586]. Chia $S$ cho $R$ tăng 1,285 điểm [1,115, 1,456]. So $C/R$ với $S/R$ cho −0,133 điểm [−0,303, 0,038]. Khi tráo $r$ giữa ảnh, điểm còn 94,988%. Bỏ phép căn cho 94,526%. Đây là phân rã số học trên cùng mô hình. Căn theo tâm người và căn theo từng ảnh cho chênh lệch chỉ 0,002 điểm trên tập mới. [Trên CPU](fusion-export/audit.json), trung vị mỗi ảnh là 56,49 ms cho bốn encoder và 14,04 ms cho một Graph.

**Đối chứng ngoài kế hoạch.** Với A0 gốc, cộng $a(1-\min(r_1,r_2))$ vào cosine gộp, chọn $a$ trên hiệu chỉnh, vượt $C/R^2$ lần lượt 0,194, 0,233 và 0,280 điểm trên [tập mới](ablation/fresh/effects.csv), [phần 4](ablation/balanced/effects.csv) và [phần 5](ablation/part5/effects.csv). Chỉ phần 5 tách khỏi 0 với dải đồng thời. Cũng trên ba tập đó, $C/R^3$ hơn $S/R^2$ khoảng 0,39–0,49 điểm. Cả hai hiệu chỉnh mạnh đều cần thay hàm so điểm. Chưa có cơ sở để chọn lũy thừa chung cho nhiều miền.

## Các lỗi được phân bổ lại ra sao?

Sau khi xem [ba tập trên](risk.csv), [đặt trước ba dự đoán](https://github.com/dathuynh1108/diffusion-researchs/blob/4e484f4/face/QUALITY_CONFIRM.md) trên tập thứ tư ở vị trí 12.000–15.999, gồm 2.000 người hiệu chỉnh và 2.000 người test. Một cặp thuộc nhóm ít đồng thuận nếu ít nhất một ảnh có $r$ dưới phân vị 10% của ảnh hiệu chỉnh. Ngưỡng xác minh cho mỗi phương pháp lấy ở FMR chung 0,1% trên hiệu chỉnh.

| [Test mới](confirm/rates.csv), bốn Graph | $C/R$ | $C/R^2$ | Hiệu có lợi | [Cận dưới đồng thời](confirm/effects.csv) |
|---|---:|---:|---:|---:|
| Log-TAR | 96,772% | 97,658% | +0,886 | +0,761 |
| TAR nhóm ít đồng thuận | 91,443% | 93,895% | +2,452 | +1,847 |
| Chênh FMR tuyệt đối giữa hai nhóm | 0,05424 điểm | 0,00447 điểm | giảm 0,04977 | giảm 0,04021 |

Cả ba cận một phía Bonferroni dương. Tuy nhiên, FMR nhóm ít đồng thuận **tăng** từ 0,06140% lên 0,10300%. Nhóm này nhận đúng thêm 94 cặp và nhận nhầm thêm 4.543 cặp. Ở nhóm còn lại, số nhận nhầm giảm từ 45.161 xuống 41.967. Toàn bộ test tăng 95 cặp thật được nhận và tăng 1.349 cặp giả được nhận trên 49.975.000 cặp giả. FMR thực từ 0,10379% lên 0,10649%. Thu hẹp chênh lệch khác với giảm số lỗi.

## Giới hạn trên ảnh thật

- [MUCT](muct/README.md) dùng các encoder DigiFace giữ nguyên, 138 người hiệu chỉnh và 138 người test, 3.450 cặp thật và 472.650 cặp giả. Với $C/R^2$, A0 gốc đạt 32,048%, Graph đạt 31,049%. Đối chứng đơn giản [cộng theo mức đồng thuận nhỏ nhất](calibration/scores.csv) đạt 35,395% và $S/R^2$ đạt 35,103%. Đây là bài toán chuyển miền còn khó. Ở A0, [151 trong 152 ảnh test ít đồng thuận](boundary/agreement.csv) thuộc điều kiện ánh sáng cuối, nên chưa tách được tác động ánh sáng.
- [CFP](cfp-alignment/scores.csv) dùng hai mô hình khác kiến trúc, phép căn fit trên 8.938 hàng LFW, 158 người check, 6.320 cặp thật và 992.240 cặp giả. Trung bình điểm đạt 98,797%, cosine gộp 98,744% và chia thêm cho $R$ đạt 98,763%. [Khoảng 95%](cfp-alignment/contrasts.csv) của cả hai hiệu so trung bình điểm chứa 0. [Từ cosine gộp sang $C/R^2$](boundary/rates.csv), số nhận đúng giữ nguyên 6.252, số nhận nhầm tăng từ 832 lên 967 ở ngưỡng chuyển 0,1%. FMR nhóm ít đồng thuận vượt nhóm còn lại.
- MUCT và CFP từng được xem. Cả tập dữ liệu, mô hình và cách tạo cặp đều thay đổi. Các kết quả trên không cô lập nguyên nhân khác biệt giữa miền. Các [hệ số chọn trên hiệu chỉnh](calibration/selection.csv) và [khoảng ghép](calibration/effects.csv) cho thấy cần so với cách điều chỉnh điểm cơ bản trước khi tuyên bố lợi thế của vector mới.
