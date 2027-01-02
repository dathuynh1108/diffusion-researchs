# Học lại lớp cuối của ArcFace trên bản đồ không gian

**Hướng có bằng chứng là thích nghi với miền đích có ít danh tính được gán nhãn.** Trên người khác cùng bộ dữ liệu, điều chỉnh lớp cuối trước khi tạo embedding tăng log-TAR **2,02 điểm phần trăm trên MUCT** và **2,27 điểm trên FEI** so với WCCN trên embedding đơn vị. Kết quả cũng vượt WCCN trên đầu ra trước L2 ở cả hai bộ. Khi mang mô hình đã học sang Pgu-Face, chưa xác nhận được lợi thế so với WCCN và ngưỡng chuyển sang gây nhận nhầm nghiêm trọng.

[Kế hoạch khóa trước khi chấm](https://github.com/dathuynh1108/diffusion-researchs/blob/6ae6ccd/face/READOUT_PLAN.md) · [Mã học](../../../../studies/readout.py) · [Đánh giá](../../../../studies/readout_check.py) · [Tái lập và mô hình](REPRODUCE.md)

![Hiệu log-TAR của spatial so với WCCN trước và sau L2 theo nguồn học và bộ kiểm tra](effects.png)

[Thí nghiệm tiếp theo](../budget/README.md) bổ sung đối chứng fine-tune đồng thời lớp chiếu và bộ phân lớp, khảo sát 16 người học và đánh giá riêng khi có nhãn đích trên Pgu-Face.

## 1. Vấn đề và phương pháp

Sau phép chiếu của encoder A0 học với ArcFace từ 25.088 giá trị về 512 chiều, mọi biến thiên trong hạt nhân của phép chiếu đều cho thay đổi đầu ra bằng 0. Một ma trận học trên 512 đầu ra chỉ có thể kết hợp lại các hướng đã được đọc. Câu hỏi thực nghiệm là liệu thay đổi các hướng mà lớp cuối đọc được có cải thiện xác minh khi điều kiện chụp thay đổi.

Đóng băng phần tích chập của A0 iResNet-18 đã học trên DigiFace. $X$ chứa bản đồ 512 × 7 × 7 sau BN cuối của phần tích chập. Gộp lớp tuyến tính cũ và BN đầu ra thành $XF+b$. $H$ trừ tâm theo từng nhóm người và phép biến đổi. Học $W$ bằng

$$
\min_W \|HXW\|_F^2 + \frac{4\|HX\|_F^2}{m}\|W-F\|_F^2.
$$

$m$ là số ảnh học kể cả biến đổi. Giải hệ theo số ảnh, học WCCN trên $XW+b$ rồi [gộp](../../../../studies/readout_fold.py) tâm chung và WCCN vào cùng lớp cuối. Mỗi ảnh qua mô hình một lần, trả về một vector đơn vị 512 chiều để so cosine. Không cần ảnh tham chiếu khác hay nhãn khi suy luận. Hai lớp cuối trước và sau thích nghi có cùng kích thước.

Phạt phân tán quanh tâm có tiền lệ trong [center loss](https://ydwen.github.io/papers/WenECCV16.pdf#page=5), phạt độ lệch khỏi tham số gốc có trong [L²-SP](https://proceedings.mlr.press/v80/li18a.html). [WCCN](https://www.isca-archive.org/interspeech_2006/hatch06_interspeech.pdf#page=2) xử lý phân tán nội lớp trên đầu ra. Giá trị nghiên cứu ở đây là kiểm tra **vị trí thích nghi**, tách tác dụng của đổi không gian đọc khỏi đổi chuẩn hóa và đánh giá chi phí chuyển miền. Chưa xác lập tính mới của thuật toán hoặc ưu thế so với mọi cách fine-tune.

## 2. So sánh đã khóa

Bốn seed 42–45, epoch 77. Tập học, validation và kiểm tra sau [sàng lọc](../centering/README.md) lần lượt gồm 68/68/138 mã MUCT và 49/50/99 mã FEI. Cả hai phần kiểm tra đã dùng ở nghiên cứu trước. Bộ lọc đã nhìn đặc trưng của encoder ngoài trên toàn bộ nhãn. Cấu hình mới được chọn trên tập phát triển của cả hai bộ. Mỗi người học có 10 ảnh gốc và hai biến đổi của mỗi ảnh. Chỉ dùng ảnh gốc khi xác minh.

MUCT so năm camera ở hai bộ ánh sáng. FEI so vị trí 1–5 với 6–10 của chuỗi xoay. Mỗi người có 25 cặp thật. Log-TAR là trung bình TAR trên trục log FMR từ 0,01% đến 0,1%. [Khoảng 95% từng hiệu](check/effects.csv) ghép theo người kiểm tra với 2.000 lượt bootstrap, giữ cố định mô hình, ngưỡng và bốn seed. Các khoảng không bao gồm bất định khi thay người học hay chọn lại cấu hình.

| Đầu xác minh | MUCT log-TAR | FEI log-TAR | MUCT TAR tại FMR 0,1% | FEI TAR tại FMR 0,1% |
|---|---:|---:|---:|---:|
| A0 gốc, không thích nghi | 17,47% | 61,30% | 22,92% | 69,26% |
| WCCN sau L2, matched | 58,18% | 79,22% | 68,60% | 85,82% |
| WCCN trước L2, affine | 57,56% | 79,93% | 68,00% | 86,49% |
| Đầu kênh cũ, channel | 59,89% | 78,52% | 70,31% | 85,41% |
| **Đầu không gian, spatial** | **60,20%** | **81,49%** | **70,89%** | **87,34%** |

| Hiệu log-TAR của spatial, điểm phần trăm | MUCT | FEI |
|---|---:|---:|
| So với matched | +2,02 [0,45 đến 3,82] | +2,27 [0,92 đến 3,57] |
| So với affine | +2,64 [1,68 đến 3,68] | +1,56 [0,53 đến 2,82] |
| So với channel | +0,31 [−1,70 đến 2,40] | +2,97 [1,25 đến 4,94] |

Cả bốn cận dưới so với WCCN đều dương, đúng tiêu chí đã khóa. Hiệu so với từng WCCN dương ở [8/8 tổ hợp seed và bộ dữ liệu](check/points.csv). Ở cùng ngân sách 472 và 242 lần nhận nhầm, spatial nhận đúng thêm trung bình 79/3.450 và 37,75/2.475 cặp thật so với matched. So với channel trên MUCT, chỉ 2/4 seed tăng. Chưa thể kết luận hơn đầu cũ trên cả hai bộ.

Đối chứng áp dụng cùng kiểu ridge trên 512 đầu ra rồi WCCN đạt 58,10% và 79,66%. Trộn thêm trung bình kênh đạt 60,24% và 81,41%. Đổi mục tiêu để phạt thêm dịch chuyển tâm nhóm đạt 60,48% và 81,45%. Khoảng chênh lệch của hai cách sau so với spatial đều chứa 0. Giữ lựa chọn ban đầu.

## 3. Lớp cuối học thêm điều gì?

[Phân rã sau thí nghiệm](dev/span.csv) chỉ dùng validation. Viết cập nhật $D=F-W=D_{\parallel}+D_{\perp}$ với $D_{\parallel}=F(F^\top F)^{-1}F^\top D$. Có thể tính $XD_{\parallel}$ từ đầu ra cũ sau trừ bias. $D_{\perp}$ dùng các hướng vuông góc với không gian cột của $F$. Giữ từng phần của cùng một cập nhật rồi học lại WCCN ở cùng hệ số 100 trên MUCT, 10 trên FEI.

| Phần cập nhật giữ lại | MUCT log-TAR | FEI log-TAR |
|---|---:|---:|
| Không đổi lớp cuối | 55,93% | 85,21% |
| Chỉ phần song song | 56,09% | 85,28% |
| Chỉ phần vuông góc | 57,89% | 86,96% |
| Cả hai | 58,44% | 87,02% |

Phần vuông góc giữ phần lớn mức tăng quan sát được. Hai thành phần được học chung, mức tăng không cộng được. Không suy ra mọi phép biến đổi phi tuyến trên 512 chiều đều kém hơn. Khi [giữ lại từng camera hoặc hai vị trí đầu cuối](dev/held.csv) khỏi bước học, hiệu so với matched trên validation còn +2,20 và +1,82 điểm. Các hệ số đã được chọn với đầy đủ góc nhìn nên đây chỉ là kiểm tra độ nhạy.

**Rủi ro thay đổi tâm danh tính vẫn còn.** Trước WCCN, phương sai giữa các tâm trên validation giảm 38,99% và 25,24%, phương sai trong người giảm 47,30% và 34,93%. Đây là phép đo trên đầu ra affine, khác thang đo của [đầu kênh cũ](../variation/README.md). Thay đổi phương sai không định lượng trực tiếp lượng thông tin định danh đã mất. Phương pháp chưa chứng minh tách được riêng pose, ánh sáng hay nhiễu.

## 4. Kiểm tra ngoài miền và rủi ro chuyển ngưỡng

[Pgu-Face](https://data.mendeley.com/datasets/znpyrgbfdr/1) có hai phiên cách ít nhất sáu ngày. Phiên chụp đi kèm thay đổi tình trạng râu, mỗi phiên có ảnh không và có kính râm. Theo [mô tả dữ liệu](https://www.sciencedirect.com/science/article/pii/S2352340916305741), mẫu chỉ gồm nam giới. Trong 224 mã, loại 16 thiếu ít nhất một lần phát hiện và hai mã có cả bốn tệp trùng nhau. [Còn 206 mã](dev/pgu.json), 824 cặp thật và 168.920 cặp giả. Không học hay đặt ngưỡng trên Pgu-Face.

| Nguồn → đích | WCCN sau L2 | WCCN trước L2 | Spatial | Spatial trừ WCCN sau L2, điểm |
|---|---:|---:|---:|---:|
| MUCT → Pgu-Face | 30,30% | 30,08% | 29,90% | −0,40 [−0,83 đến 0,13] |
| FEI → Pgu-Face | 27,97% | 27,76% | 27,75% | −0,23 [−0,66 đến 0,28] |

A0 gốc đạt 25,18% trên Pgu-Face. Spatial cao hơn A0 lần lượt 4,72 và 2,56 điểm phần trăm nhưng chưa vượt hai WCCN. **Không đạt tiêu chí chuyển miền.** Khi dùng ngưỡng validation nhắm FMR 0,1%, kết quả spatial trên bốn seed như sau.

| Nguồn → đích | TAR chuyển ngưỡng | FMR thực |
|---|---:|---:|
| MUCT → MUCT | 73,14% | 0,1311% |
| FEI → FEI | 88,66% | 0,1322% |
| MUCT → Pgu-Face | 94,57% | 38,4355% |
| FEI → Pgu-Face | 82,43% | 13,7943% |

[Chạy lại từ ảnh căn chỉnh qua TorchScript trên MPS](check/replay.csv) với seed 42 cho cùng số nhận nhầm và nhận đúng như bảng từng seed. Với nguồn MUCT, cosine trung bình giữa người khác nhau tăng từ 0,0036 trên validation lên 0,2411 ở Pgu-Face, gần ngưỡng 0,2583. Có 69.474 lần nhận nhầm trên 168.920 cặp giả. [Theo điều kiện](check/views.csv), FMR cao nhất khi cả hai đeo kính râm, 70,99%. Cặp đều không đeo kính vẫn có FMR 50,35%.

[Kiểm tra sau khi thấy sai lệch](check/shift.csv) giữ nguyên đầu ra affine A0, bật tắt trừ tâm nguồn và WCCN, hiệu chỉnh lại từng ngưỡng **chỉ trên validation nguồn**. Bảng ghi FMR trên Pgu-Face.

| Nguồn | A0 gốc | Chỉ trừ tâm | Chỉ làm trắng | Trừ tâm và làm trắng |
|---|---:|---:|---:|---:|
| MUCT | 0,38% | 32,22% | 3,37% | 38,46% |
| FEI | 0,26% | 7,73% | 1,66% | 17,02% |

Trừ tâm làm thay đổi mạnh phân bố điểm nguồn dùng để đặt ngưỡng. Với MUCT, ngưỡng trung bình khi chỉ làm trắng là 0,431 và khi thêm trừ tâm là 0,270. Cosine âm trung bình trên đích gần như giữ nguyên ở 0,244 và 0,243. Hiện tượng xuất hiện ngay ở đối chứng không chỉnh lớp cuối. Phép thử chưa xác định riêng vai trò của thiết bị, quần thể, căn chỉnh hoặc điều kiện chụp. Bỏ trừ tâm vẫn không đạt FMR 0,1%.

## 5. Phạm vi kết luận

Có thể phát triển đề tài về **thích nghi lớp chiếu cuối cho xác minh khuôn mặt ít danh tính đích có nhãn**. Cần tách hai câu hỏi về chất lượng xếp hạng và khả năng chuyển ngưỡng. Trọng tâm bằng chứng hiện tại là người mới trong miền đã thích nghi. Chưa xác nhận trên backbone lớn, bộ thu ảnh độc lập có nhãn thích nghi riêng hoặc với cách fine-tune phân biệt mạnh hơn. Chưa đủ căn cứ để thuê GPU huấn luyện lại toàn bộ hoặc dùng ngưỡng trên môi trường thực tế.
