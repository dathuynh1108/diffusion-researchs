# Độ đồng thuận với ảnh lật và rủi ro nhận nhầm

Trên DigiFace năm ảnh, đưa độ đồng thuận vào vector 512 chiều tăng log-TAR **1,067 điểm phần trăm** so với gộp thường. Với các cặp có cả hai ảnh ít đồng thuận, tỷ lệ nhận nhầm (FMR) tăng từ **0,0751% lên 0,3657%**. Giới hạn điều chỉnh bằng trung vị giảm rủi ro này và giữ lại một phần mức tăng nhận đúng.

[Bằng chứng từ teacher–student, loss cặp khó và gộp bốn encoder](EVIDENCE.md) · [Tiền lệ và phân tích hình học](PRIOR.md) · [Tái lập](REPRODUCE.md)

## Một encoder, hai hướng ảnh

Theo [thiết kế ban đầu](../../../QUALITY_MIRROR.md), cùng encoder ArcFace A0 xử lý ảnh gốc và bản lật ngang. Trung bình hai vector đơn vị có độ dài $r$ và hướng đơn vị $d$. Gộp thường dùng $d$. Bản điều chỉnh dùng $z=\mathrm{norm}(bd+\sqrt{1-b^2}\,u)$ với $b=r^2/2$ và $u$ là hướng có moment bậc hai nhỏ nhất trên 44.800 ảnh huấn luyện. Cả hai đều dùng cosine ở 512 chiều.

Tập năm ảnh có 2.000 người hiệu chỉnh và 2.000 người test mới. Log-TAR đo diện tích dưới đường TAR theo $\log_{10}(\mathrm{FMR})$ từ −4 đến −3. [Mức tăng](mirror/effects.csv) dương ở 4/4 seed, khoảng 95% từ +0,940 đến +1,181 điểm, đạt yêu cầu cận dưới vượt +0,50 điểm và ít nhất 3/4 seed dương. Mỗi khoảng DigiFace dùng 1.000 lượt bootstrap ghép theo danh tính test, lấy trung bình bốn seed trong từng lượt.

## Sai số khi chuyển ngưỡng

TAR và FMR dùng ngưỡng riêng từng phương pháp tại FMR chung 0,1% trên tập hiệu chỉnh. Ba cột cuối tách cặp theo số ảnh có $r$ dưới phân vị 10% của tập hiệu chỉnh từng seed. Bảng ghi phần trăm trung bình bốn seed.

| Tập và cách tính | Log-TAR | TAR | FMR chung | FMR 0 ảnh | FMR 1 ảnh | FMR 2 ảnh |
|---|---:|---:|---:|---:|---:|---:|
| Năm ảnh · gộp thường | 95,263 | 97,203 | 0,0962 | 0,1034 | 0,0639 | 0,0751 |
| Năm ảnh · điều chỉnh | 96,330 | 98,014 | 0,0968 | 0,0873 | 0,1263 | 0,3657 |
| Năm ảnh · `add_min` | 96,531 | 98,143 | 0,0974 | 0,0790 | 0,1744 | 0,2591 |
| Năm ảnh · sàn trung vị | 95,466 | 97,311 | 0,0964 | 0,1019 | 0,0709 | 0,0899 |
| Phần 5 · gộp thường | 83,589 | 88,363 | 0,0979 | 0,1054 | 0,0656 | 0,0645 |
| Phần 5 · điều chỉnh | 84,584 | 89,251 | 0,0964 | 0,0878 | 0,1234 | 0,3239 |
| Phần 5 · sàn trung vị | 83,855 | 88,601 | 0,0977 | 0,1036 | 0,0722 | 0,0773 |

[Điểm năm ảnh](mirror/scores.csv) · [Phân nhóm](mirror-risk/summary.csv) · [Rủi ro của `add_min`](additive-risk/summary.csv) · [Sàn trên năm ảnh](limit/mirror/scores.csv) · [Phần 5](limit/part5/scores.csv)

- **Hiệu chỉnh điểm.** `add_min` cộng $a(1-\min(r_1,r_2))$ vào cosine của hai hướng $d$, với [$a=2$ ở cả bốn seed](mirror/screen.csv). Cách này cần thêm $r$ khi so cặp và hơn $z$ 0,200 điểm log-TAR [0,151 đến 0,250].
- **Hình học.** Thêm tọa độ trực giao thứ 513 đạt 96,331%. [Hiệu 512 trừ 513](mirror/effects.csv) là −0,00052 điểm [−0,00128 đến +0,00037]. Khi chuyển từ $d$ sang $z$, [chuẩn vector trung bình](mirror/geometry.csv) tăng từ 0,063 lên 0,883 nhưng hạng hiệu dụng sau trừ tâm chỉ đổi từ 77,89 xuống 77,83.

## Giới hạn điều chỉnh và kiểm tra chuyển miền

[Sàng lọc trên hai tập cũ](limit/screen/scores.csv) dẫn tới [quy tắc](LIMIT_PLAN.md) $b=\max(r,m)^2/2$ với $m$ là trung vị của $r$ trên tập hiệu chỉnh từng seed. Phần 5 có 1.000 người hiệu chỉnh và 1.000 người test, mỗi người tám ảnh. Tập này từng được dùng nhưng đây là lần đầu chấm ảnh lật.

![Chênh log-TAR so với gộp thường và FMR của cặp có hai ảnh ít đồng thuận trên hai tập DigiFace](risk.png)

[Phần 5 đạt ba tiêu chí](limit/part5/effects.csv). Log-TAR tăng 0,266 điểm [0,224 đến 0,312] so với gộp thường. Trong nhóm hai ảnh ít đồng thuận, FMR giảm 0,247 điểm [0,218 đến 0,280] so với điều chỉnh không giới hạn, còn 0,0773% [0,0631% đến 0,0931%]. Đổi lại, TAR nhóm này giảm từ 67,60% xuống 54,56%. Trên [năm ảnh đã dùng để phát hiện rủi ro](limit/mirror/effects.csv), cận trên FMR của nhóm vẫn là 0,1092%. Các khoảng phụ thuộc mô hình và ngưỡng đã hiệu chỉnh.

[MUCT](mirror-muct/scores.csv) có 138 người hiệu chỉnh và 138 người test qua hai điều kiện ánh sáng. Log-TAR đạt 21,058% khi gộp thường, 23,338% khi điều chỉnh và [21,799% khi dùng sàn trung vị](limit/muct/scores.csv), tăng 0,741 điểm [0,372 đến 1,084] so với gộp thường. Tích vô hướng của $d/r^2$ đạt 27,035%. Tập này từng được khảo sát. [Nhóm hai ảnh ít đồng thuận](limit/muct/rates.csv) có 0 lần nhận nhầm nhưng chỉ gồm 931–2.278 cặp giả mỗi seed, quá ít để xác nhận mức rủi ro 0,1%.

## Kiểm tra gói suy luận

[Kiểm tra TorchScript cục bộ](mirror-median-export/audit.json) dùng seed 42 và sàn 0,972297 từ 10.000 ảnh hiệu chỉnh DigiFace năm ảnh. Phần 5 và MUCT dùng trung vị riêng. Trên 16 ảnh `fresh/val`, sai số tối đa so với tính lại độc lập là 1,63 × 10⁻⁷ theo chuẩn L2 và 8,04 × 10⁻⁸ theo cosine của 120 cặp. CPU hai luồng mất trung vị 40,11 ms/ảnh, so với 41,52 ms cho gộp thường và 23,01 ms cho ảnh gốc.

**Phạm vi kết luận.** Nghiên cứu dừng ở phép chẩn đoán phụ về cách phân bổ lỗi. Các đối chứng và giới hạn chuyển miền chưa cho phép xác lập lợi thế tổng quát để chọn làm đóng góp chính của luận văn.
