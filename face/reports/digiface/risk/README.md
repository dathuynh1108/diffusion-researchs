# KL cao có chỉ ra những cặp khuôn mặt được lợi từ diffusion?

**Quyết định sau thí nghiệm — dừng dùng độ lớn KL có điều kiện để chọn mẫu hoặc điều khiển lịch học trong cấu hình hiện tại.** Giữ kết quả phân tích cơ chế làm hướng nghiên cứu. Trên phần 4 của DigiFace, ở nhóm có KL cao, ArcFace từ chối nhầm 29,21% cặp thật so với 10,51% ở phần còn lại. Tuy nhiên, trên chính nhóm KL cao đó, thêm KL vào loss chỉ tăng TAR trung bình 0,068 điểm phần trăm so với nhánh giữ hạng xác suất đúng người. Hai nhóm năm ảnh cho chênh lệch −0,127 và −0,014 điểm. Nhóm nhiều lỗi và nhóm hưởng lợi từ teacher là hai khái niệm cần đo riêng.

[Thiết kế trước phân tích](https://github.com/dathuynh1108/diffusion-researchs/blob/a70fa6b/face/IMAGE_RISK_PLAN.md) · [Can thiệp vào đồ thị](https://github.com/dathuynh1108/diffusion-researchs/blob/12512ff/face/IMAGE_RETENTION_PLAN.md) · [Công trình liên quan](PRIOR.md) · [Tái lập](REPRODUCE.md)

## 1. Tách ảnh dùng để dự báo khỏi cặp xác minh

[Thí nghiệm trước](../activation/PHOTOS.md) cho thấy KL có điều kiện bước bốn, ký hiệu $C_4$, trên ảnh mới của người đã học cao gấp 129,91 lần trên ảnh đã học ở một nhóm A5v2. Kết quả đó so sánh đầu ra của encoder cuối lịch. Ở đây, để loại ảnh hưởng của việc đã chọn nhánh huấn luyện, đo trên **checkpoint chung ArcFace ở cuối epoch 30**. Các danh tính dùng trong dự báo chưa từng dùng để cập nhật encoder.

Với mỗi người, lần lượt giữ ngoài hai ảnh để xác minh. Cả hai ảnh không tham gia xây đồ thị trong lượt tương ứng. Với 16 người mỗi lô, tính $C_4$ trên ảnh còn lại. Tại epoch 77, dùng đúng cặp giữ ngoài để kiểm tra ba quyết định cosine của các encoder đã được huấn luyện từ cùng checkpoint, cùng thứ tự lô và lịch học.

- A0 tiếp tục ArcFace, dùng để đo khả năng dự báo lỗi.
- A3 bổ sung âm log xác suất kết thúc đúng danh tính ở các bước 1–4.
- A5v2 bổ sung vào A3 mười lần KL có điều kiện. So A5v2 với A3 để đo tác dụng riêng của việc thêm KL.

Mỗi encoder dùng ngưỡng riêng tại FMR mục tiêu 0,1% từ [lần chạy trước](../activation/README.md). Tập hiệu chỉnh dùng khớp các mô hình dự báo và đặt ngưỡng chia nhóm. Chỉ báo cáo chất lượng dự báo trên người thuộc tập kiểm tra. Đặc trưng nhiều ảnh cần nhãn cùng người và chỉ dùng trong phép phân tích. Xác minh vẫn dùng một ảnh mỗi bên.

| Giao thức | Người mỗi phía sau ghép lô | Ảnh hỗ trợ mỗi người | Cặp kiểm tra mỗi seed | Lô |
|---|---:|---:|---:|---:|
| Phần 4 | 992 | 8 | 44.640 | 62 |
| 5 ảnh, nhóm 1 | 2.000 | 3 | 20.000 | 125 |
| 5 ảnh, nhóm 2 | 2.000 | 3 | 20.000 | 125 |

Tổng cộng 84.640 cặp kiểm tra khác nhau, lặp qua bốn seed 42–45. Bỏ tám người sau hoán vị ở mỗi phía phần 4 cho đủ lô. Mỗi người có 45 hoặc 10 cặp, không độc lập. Dùng 1.000 lượt bootstrap ghép theo lô 16 người, cùng trọng số giữa các cặp và seed. Khoảng 95% có điều kiện theo bốn seed, cách ghép lô, ngưỡng và mô hình dự báo đã khớp. Ba tập đã được xem TAR tổng thể trong nghiên cứu trước. Đây là phép phân tích bổ sung, chưa có xác nhận trên nguồn khác.

## 2. Giá trị dự báo tăng thêm của KL

AUROC dưới đây đo khả năng **dự báo một cặp cùng người bị A0 từ chối nhầm**. Mức 0,5 tương ứng xếp hạng ngẫu nhiên. Đây là nhiệm vụ khác với phân biệt cặp thật và cặp giả.

| Điểm dự báo ở epoch 30 | Phần 4 | 5 ảnh, nhóm 1 | 5 ảnh, nhóm 2 |
|---|---:|---:|---:|
| $C_4$ trung bình theo người | 0,70985 | 0,57834 | 0,58453 |
| 1 trừ cosine trung bình | 0,71367 | 0,60435 | 0,61191 |
| Bốn thống kê cosine | 0,72242 | 0,60867 | 0,61756 |
| Đối chứng gồm cosine và bốn biến xác suất | 0,72206 | 0,60514 | 0,61051 |
| Đối chứng cộng log KL | 0,72303 | 0,60577 | 0,60676 |
| Log KL khi dịch nhãn lỗi sang lô khác | 0,50841 | 0,49889 | 0,51589 |

Ba mô hình phối hợp dùng cùng hồi quy logistic tuyến tính. Bốn thống kê cosine gồm trung bình, nhỏ nhất, trung vị và độ lệch chuẩn. Bốn biến còn lại mô tả xác suất ở lại lớp, sự không đồng đều giữa các ảnh và đường đi rời lớp rồi quay lại. Các phép đo theo cặp vị trí dùng cùng lượt hoán vị. AUROC lấy trung bình đều qua vị trí và seed. Khi dịch nhãn lỗi một lô, cả ba khoảng AUROC của KL đều chứa 0,5.

| Khi thêm log KL vào đối chứng | ΔAUROC [95%] | ΔBrier [95%], nhân $10^6$ |
|---|---:|---:|
| Phần 4 | +0,00096 [−0,00146, +0,00316] | −216,6 [−515,7, +124,7] |
| 5 ảnh, nhóm 1 | +0,00063 [−0,00036, +0,00174] | −0,5 [−5,8, +4,3] |
| 5 ảnh, nhóm 2 | −0,00375 [−0,00611, −0,00141] | +17,5 [+7,3, +28,3] |

Brier càng thấp càng tốt. Cả ba cận trên của ΔAUROC đều dưới mức tăng 0,01 đặt trước. Kiểm tra ghép bổ sung sau khi xem hai tập đầu cho thấy khi so riêng KL với 1 trừ cosine trung bình, chênh AUROC ở hai nhóm năm ảnh là −0,02600 [−0,03656, −0,01533] và −0,02737 [−0,03895, −0,01632]. Kết quả giới hạn trong họ đặc trưng, mô hình và dữ liệu đã thử.

![Hai phép kiểm tra lợi ích tăng thêm của KL ở ba giao thức](decision.png)

## 3. Cặp có KL cao có được lợi từ huấn luyện thêm KL?

Trên hiệu chỉnh, khớp hồi quy ridge từ tám biến đối chứng đến log KL. Phần dư dương lớn nghĩa là KL cao hơn mức mô hình tuyến tính dự báo. Lấy phân vị 80% trên hiệu chỉnh rồi giữ cố định ngưỡng khi phân tích kiểm tra. Đặt $\Delta$ bằng TAR của A5v2 trừ TAR của A3. Tương tác là $\Delta$ của nhóm phần dư cao trừ $\Delta$ của phần còn lại, tính trực tiếp trong mỗi lượt lấy mẫu ghép.

| Giao thức | Δ nhóm phần dư cao, điểm % [95%] | Tương tác, điểm % [95%] | Seed tăng | Cặp sửa được / làm sai |
|---|---:|---:|---:|---:|
| Phần 4 | +0,0967 [−0,2244, +0,4039] | +0,1441 [−0,2333, +0,4958] | 2/4 | 761 / 725 |
| 5 ảnh, nhóm 1 | +0,0355 [−0,1611, +0,2320] | +0,0183 [−0,2117, +0,2329] | 2/4 | 133 / 128 |
| 5 ảnh, nhóm 2 | +0,0635 [−0,1593, +0,2651] | +0,1110 [−0,1217, +0,3411] | 2/4 | 154 / 143 |

Số cặp sửa và làm sai cộng theo lượt cặp × seed. Mẫu số nhóm cao là 33.993, 15.660 và 16.752 lượt. Chênh lệch TAR là trung bình đều của bốn tỷ lệ theo seed. Mỗi seed có thể chọn nhóm khác nhau. Khoảng của phần 4 vẫn cho phép hiệu ứng dương trên 0,30 điểm. Cả ba ước lượng điểm đều dưới ngưỡng ấy và toàn bộ khoảng tương tác đều chứa 0.

**Không qua cả hai tiêu chí** đã đặt trước. Chưa đủ căn cứ để chi thêm cho huấn luyện lấy mẫu theo KL. Nghiên cứu này đo các mô hình học toàn cục trên nhóm cặp kiểm tra. Chưa trực tiếp huấn luyện một bộ chọn mẫu. Không thể từ đây khẳng định mọi bộ chọn mẫu đều vô ích.

## 4. Vì sao mức đồng thuận với teacher có thể gây hiểu nhầm?

Một phép đo khác dùng các encoder A0 và A5v2 **gốc** ở epoch 77, trên hai nhóm rời nhau, mỗi nhóm có 288 người học. Mỗi người có tám ảnh đã học và tám ảnh chưa từng dùng. Đây là hai nhóm của [thí nghiệm đổi ảnh](../activation/PHOTOS.md), khác với các danh tính trong ba tập xác minh ở trên.

Tách hàng student thành $P_i=p_i T_i+(1-p_i)N_i$. Trong đó $p_i$ là xác suất đi đúng người ở bước một, $T_i$ là teacher, $N_i$ là phân phối khi đi sai người. Thay duy nhất $p_i$ bằng trung bình của tám ảnh cùng người, giữ nguyên $T_i$ và $N_i$ rồi tính lại bốn bước. Do đó xác suất một bước trung bình của từng người được bảo toàn. Phép tính diễn ra trên ma trận chuyển tiếp đóng băng, không cập nhật encoder.

| Nhóm và encoder | $C_4$ ảnh mới trước → sau, phần triệu nat | $m_4$ ảnh mới trước → sau | Chênh KL ảnh mới với ảnh học còn lại |
|---|---:|---:|---:|
| 1 · A0 | 134,67 → 93,41 | 64,78% → 59,96% | 69,90% |
| 1 · A5v2 | 143,45 → 93,41 | 64,55% → 59,73% | 65,58% |
| 2 · A0 | 96,87 → 51,35 | 65,45% → 61,03% | 53,59% |
| 2 · A5v2 | 97,68 → 54,15 | 65,55% → 61,10% | 56,01% |

Cột cuối là tỷ số giữa hai hiệu trung bình, sau can thiệp chia cho trước can thiệp. Trong cả 16 tổ hợp nhóm, encoder và seed, trên ảnh mới, **KL giảm đồng thời với xác suất kết thúc đúng người ở bước bốn**. Ví dụ ở nhóm 1, A5v2 cho KL thấp hơn gần 35% nhưng $m_4$ mất 4,83 điểm phần trăm. $m_4$ là xác suất của đường đi, không phải TAR. Việc ép phân phối có điều kiện khớp hơn và việc đưa thêm xác suất về đúng người có thể đi theo hai hướng khác nhau.

Nếu chỉ giữ các đường chưa từng rời lớp, ma trận con mới là $\bar p T$, nên $(\bar p T)^4=\bar p^4 T^4$. Sau chuẩn hóa, KL phải bằng 0. Sai số lớn nhất đo được dưới $2,2\times10^{-31}$. Khi cho phép rời rồi quay lại, phần chênh lệch còn hơn một nửa trên cả bốn cấu hình. Số lô giảm chênh lệch là 13–17 trên 18 mỗi seed. [Giả thuyết rằng làm đều xác suất sẽ loại được hơn một nửa chênh lệch](../../../IMAGE_RETENTION_PLAN.md) không đạt. Không thể quy toàn bộ hiệu ứng đổi ảnh cho sự chênh lệch $p_i$.

## 5. Hướng có thể viết thành luận án

**Câu hỏi nên giữ** là khi nào sự đồng thuận giữa teacher và student trên đồ thị nhiều bước phản ánh khả năng xác minh trên ảnh mới. Có ba kết quả liên kết được bằng thực nghiệm.

1. [Thay ảnh trong khối cùng người](../activation/PHOTOS.md) làm thay đổi $C_4$ ngay cả khi giữ nguyên ảnh mốc.
2. Can thiệp vào xác suất đi đúng người giữ nguyên teacher cho thấy hai mục tiêu thành phần có thể thay đổi trái chiều.
3. Độ lệch trước khi bật loss có liên hệ với rủi ro từ chối nhầm. Trong thiết kế đã thử, nó bổ sung rất ít so với đối chứng và chưa chỉ ra nhóm hưởng lợi ổn định từ hạng KL.

Kết quả hỗ trợ một nghiên cứu phân tích và kiểm định cơ chế. Nếu đóng góp bắt buộc là thuật toán mới nâng TAR, dữ liệu hiện có chưa đáp ứng mục tiêu đó. Dừng quét hệ số và lịch bật của teacher cùng kernel. Chưa có bằng chứng để chuyển sang một kiến trúc cụ thể khác. Một phép lặp độc lập cần khóa lại giao thức trên nguồn ảnh khác trước khi suy rộng.

## 6. Dữ liệu kiểm chứng

| Tập | Ước lượng, khoảng ghép và seed | Cặp bất đồng |
|---|---|---|
| Phần 4 | [metrics](main/metrics.csv) | [pairs](main/pairs.csv) |
| 5 ảnh, nhóm 1 | [metrics](five/metrics.csv) | [pairs](five/pairs.csv) |
| 5 ảnh, nhóm 2 | [metrics](reserve/metrics.csv) | [pairs](reserve/pairs.csv) |

[Đối chiếu MPS và CPU](audit.csv) trên 96 lượt ảnh trong 240.000 lượt suy luận ở epoch 30 cho sai số L2 lớn nhất dưới $3,05\times10^{-6}$. [Can thiệp xác suất](retention.csv) khớp các giá trị gốc dùng chung với phép đo ảnh trước. [Kiểm tra từ CSV](check.py) tái lập các quyết định và đối chiếu số cặp đúng ở từng nhóm. Không cần thuê GPU cho các phép đo này.
