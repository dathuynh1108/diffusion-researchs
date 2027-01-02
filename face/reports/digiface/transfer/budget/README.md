# Thích nghi lớp chiếu cuối cho xác minh khuôn mặt với ít danh tính có nhãn

**Kết quả chính.** Khi cùng dùng hồi quy có điều chuẩn để giảm biến thiên nội lớp, cập nhật lớp chiếu trên bản đồ đặc trưng giúp tăng log-TAR so với hiệu chỉnh trên đầu ra 512 chiều. Mức tăng đạt **2,10 điểm phần trăm trên MUCT, 1,83 trên FEI và 1,49 trên Pgu-Face** khi học riêng trên từng miền. Trên FEI, giữ thông tin từng vị trí còn có lợi so với lấy trung bình kênh. Fine-tune phân biệt đạt điểm trung bình cao hơn trên MUCT và FEI, với chi phí học lớn hơn ở lịch 128 bước.

[Kế hoạch trước khi chấm](https://github.com/dathuynh1108/diffusion-researchs/blob/f38af54/face/BUDGET_PLAN.md) · [Bảng chọn tham số](dev/selection.csv) · [Tái lập và mô hình](REPRODUCE.md) · [Thí nghiệm chuyển trực tiếp trước đây](../readout/README.md)

![Hiệu log-TAR so với hồi quy trên embedding, trung bình kênh và fine-tune theo từng bộ](effects.png)

## 1. Đóng góp và phương pháp

Câu hỏi của thí nghiệm là **nên học phép thích nghi ở đâu khi chỉ có vài chục người đích có nhãn?** Encoder A0 iResNet-18 đã học ArcFace 77 epoch trên 1.400 danh tính DigiFace. Đóng băng các lớp tích chập. Gọi $X$ là bản đồ $512\times7\times7$ trải phẳng, $Y=XF+b$ là đầu ra cũ trước L2. Một phép biến đổi chỉ nhận $Y$ cho cùng kết quả với hai đầu vào chênh nhau một vector $v$ thỏa $vF=0$. Thay đổi lớp chiếu cho phép phản ứng với một phần biến thiên đó.

Đặt $H$ là phép trừ trung bình theo từng nhóm người × phép biến đổi trên tập học. Với đặc trưng phụ $Z$, giải

$$
D^*=\arg\min_D \|H(Y-ZD)\|_F^2+
\rho\,\frac{\|HZ\|_F^2}{m}\|D\|_F^2,
$$

trong đó $m$ là số hàng học. Ba biến thể dùng $Z=Y$ (`output`), trung bình của 49 vị trí từng kênh (`pool`), hoặc $Z=X$ (`spatial`). Với spatial, nghiệm tương đương đổi lớp cuối thành $F-D^*$ và phạt độ lệch khỏi trọng số gốc. Sau đó học WCCN trên đầu ra mới, trừ tâm chung tính trên ảnh gốc tập học và chuẩn hóa L2. Gộp các phép tuyến tính và bias vào một lớp cuối. Mỗi ảnh đi qua encoder một lần, nhận một vector 512 chiều, so cosine trực tiếp.

Đóng góp thực nghiệm gồm cách gộp phép thích nghi vào lớp cuối, đối chứng có cùng mục tiêu ở ba vị trí, kiểm tra theo lượng người học và so với fine-tune. [Zheng và cộng sự](https://liris.cnrs.fr/Documents/Liris-7042.pdf#page=2) đã nghiên cứu học độ tương đồng tuyến tính từ cặp mặt và điều chuẩn quanh ma trận tham chiếu. [L²-SP](https://proceedings.mlr.press/v80/li18a.html) dùng phạt lệch khỏi tham số gốc. Với $S=X^\top HX$ và $\lambda=\rho\,\mathrm{tr}(S)/m$, nghiệm spatial là $(I-S(S+\lambda I)^{-1})F$. Phép co phổ này cũng xuất hiện trong [conceptor negation](https://cdn.aaai.org/ojs/4652/4652-13-7691-1-10-20190707.pdf#page=3) trên vector từ. [WCCN](https://www.isca-archive.org/interspeech_2006/hatch06_interspeech.pdf#page=2) là phương pháp chuẩn hóa hiệp phương sai nội lớp đã có. Chưa xác lập tính mới của từng phép toán.

## 2. So sánh trên người ngoài tập học

Dùng bốn seed 42–45. MUCT chia 68/68/138 người cho học, hiệu chỉnh và kiểm tra. FEI chia 49/50/99. Pgu-Face chia 50/56/100. MUCT và FEI có 10 ảnh gốc mỗi người, so chéo hai nhóm 5 × 5. Pgu-Face so hai phiên 2 × 2. Học trên ảnh gốc, lật và zoom. Khi chấm chỉ dùng ảnh gốc. Log-TAR là diện tích TAR trên trục $\log_{10}(\mathrm{FMR})$ từ −4 đến −3.

Mỗi nhánh hồi quy và `joint` có 96 cấu hình. `joint` học đồng thời lớp chiếu và trọng số phân lớp ArcFace với SGD. Sau khi quan sát hai bộ chọn biên trên của lưới, bổ sung hai lưới 192 cấu hình. `long` bắt đầu với lớp gốc. `warm` bắt đầu từ spatial với $\rho=4$. Mỗi phương pháp chọn một cấu hình chung cho bốn seed trên validation từng bộ. Giới hạn 128 bước vẫn được chọn cho `long` trên MUCT và FEI. Đây là đối chứng trong ngân sách xác định, chưa kiểm tra hội tụ toàn cục.

| Log-TAR trung bình, % | [MUCT](check/muct/effects.csv) | [FEI](check/fei/effects.csv) | [Pgu-Face](check/pgu/effects.csv) |
|---|---:|---:|---:|
| WCCN sau L2, matched | 58,18 | 79,22 | 56,61 |
| WCCN trước L2, affine | 57,56 | 79,93 | 56,89 |
| Hồi quy trên 512 chiều, output | 58,10 | 79,66 | 56,74 |
| Trung bình kênh, pool | 59,66 | 80,28 | 56,98 |
| **Bản đồ đầy đủ, spatial** | **60,20** | **81,49** | **58,22** |
| Fine-tune, joint | 60,68 | 82,48 | 56,94 |
| Fine-tune mở rộng, long | 61,04 | 82,54 | 56,89 |
| Spatial rồi fine-tune, warm | 60,43 | 81,49 | 57,73 |

| Hiệu của spatial, điểm phần trăm và khoảng 95% | MUCT | FEI | Pgu-Face |
|---|---:|---:|---:|
| So với output | +2,10 [1,34 đến 2,92] | +1,83 [0,80 đến 3,21] | +1,49 [0,19 đến 2,55] |
| So với pool | +0,55 [−0,82 đến 2,25] | +1,22 [0,32 đến 2,26] | +1,25 [−0,30 đến 2,52] |
| So với joint | −0,48 [−2,39 đến 1,65] | −0,99 [−3,06 đến 1,17] | +1,28 [0,13 đến 2,29] |
| So với long | −0,83 [−3,37 đến 2,05] | −1,05 [−3,17 đến 1,16] | +1,33 [−1,46 đến 3,24] |

Khoảng phân vị theo từng hiệu từ 2.000 bootstrap ghép theo danh tính kiểm tra. Giữ cố định mô hình, ngưỡng và tập hiệu chỉnh. Mỗi lượt lấy trung bình bốn seed. Cả MUCT và FEI đạt tiêu chí so với output và hai WCCN. **Chưa xác nhận vượt fine-tune hoặc lợi ích của khởi tạo warm.** Trên Pgu-Face, spatial hơn output và affine, nhưng so với matched khoảng 95% còn chứa 0. Không suy ra hai phương pháp tương đương từ khoảng chứa 0.

## 3. Khi chỉ học trọng số từ 16 người

Sau [khảo sát 8, 16 và 32 người](size/summary.csv) trên tập phát triển, chọn mốc 16 cho kiểm tra bổ sung. Cố định $\rho=4$ và hệ số WCCN 30 trên cả ba bộ, không tìm lại siêu tham số theo từng nhóm. Các nhóm dùng chung người kiểm tra. Đặt ngưỡng vẫn cần tập hiệu chỉnh riêng.

| [Kết quả tám tập con](low/effects.csv) | MUCT | FEI | Pgu-Face |
|---|---:|---:|---:|
| Spatial, log-TAR | 44,72% | 71,73% | 36,85% |
| So với output, điểm | +0,71 [0,18 đến 1,20] | +2,57 [1,79 đến 3,22] | +0,36 [−0,01 đến 0,68] |
| So với pool, điểm | +0,28 [−0,19 đến 0,76] | +0,68 [0,31 đến 1,13] | −0,22 [−0,43 đến 0,04] |

Trung bình bốn seed của spatial vượt output trong 8/8 lần chọn người học ở mỗi bộ. Trên Pgu-Face, bất định theo người kiểm tra vẫn lớn. Tám tập con có giao nhau. Mỗi lượt bootstrap lấy trung bình trên cả tám nhóm và bốn seed. Không coi 32 kết quả là các mẫu độc lập.

FEI là bộ duy nhất cho cận dưới dương so với pool ở cả hai quy mô. FEI so các nhóm ảnh trong chuỗi quay đầu, MUCT so nhóm điều kiện chụp và Pgu-Face so hai phiên. Khác biệt có thể đến từ thiết bị, dữ liệu, căn chỉnh, độ khó hoặc số tham số hiệu dụng. Chưa tách riêng tác dụng của tư thế.

## 4. Giữ tâm danh tính có giải quyết được mất thông tin?

[Thử nghiệm trên validation](anchor/summary.csv) ràng buộc $CD=0$ với $C$ gồm tâm bản đồ của từng người học trên 30 ảnh. Chiếu đặc trưng dùng cho phần cập nhật vào phần bù trực giao của các tâm, giữ nguyên hệ số ridge tuyệt đối. Trước WCCN và L2, sai lệch tương đối lớn nhất của các tâm huấn luyện dưới $4{,}2\times10^{-15}$ trong phép tính Gram.

| Phép đo trên người validation | MUCT gốc → giữ tâm | FEI gốc → giữ tâm |
|---|---:|---:|
| Phương sai giữa tâm bị giảm | 38,99% → 20,98% | 25,24% → 13,05% |
| Phương sai trong người bị giảm | 47,30% → 41,79% | 34,93% → 30,84% |
| Log-TAR sau WCCN | 58,442% → 58,430% | 87,016% → 86,623% |

Ràng buộc bảo vệ đúng tâm người học trước chuẩn hóa. Người mới vẫn bị dịch tâm. Việc giảm tổn thất phương sai giữa các tâm đi kèm giảm khả năng co biến thiên trong người. Không thấy cải thiện xác minh trung bình, nên dừng biến thể này ở validation.

## 5. Chi phí và giới hạn

[Thời gian trung vị](check/timing.csv) trên CPU Apple M1 Pro, giới hạn hai luồng, seed 42, một lượt làm nóng và ba lần đo luân phiên. Tính từ khi đã có ma trận Gram đến khi có vector validation, gồm học đầu và WCCN. Loại thời gian trích bản đồ, tạo Gram, tìm tham số, chấm ROC và xuất mô hình. Các lần SGD ở đây cập nhật cả đầu ra validation qua tích Gram để phát lại, chỉ lấy gradient từ tập học. Đây là số đo cho cách cài đặt hiện tại.

| Thời gian mỗi lần, giây | Spatial | Joint | Long |
|---|---:|---:|---:|
| MUCT | 0,112 | 0,738 (32 bước) | 2,825 (128 bước) |
| FEI | 0,070 | 0,414 (32 bước) | 1,580 (128 bước) |
| Pgu-Face | 0,036 | 0,034 (1 bước) | 0,302 (64 bước) |

Ở ngưỡng validation nhắm FMR 0,1%, FMR thực của spatial đạt 0,1311%, 0,1322% và 0,1383%. Với long là 0,1449%, 0,1556% và 0,1351%. Lợi thế xếp hạng không bảo đảm đúng mức nhận nhầm yêu cầu. Pgu-Face chỉ có 400 cặp thật và 39.600 cặp giả trên phần kiểm tra, chỉ khoảng bốn lần nhận nhầm ở mốc 0,01%.

Cả ba bộ đã xuất hiện trong nghiên cứu trước. [Bộ lọc nhãn MUCT và FEI](../centering/README.md) dùng đặc trưng ngoài trên toàn bộ danh sách. [Pgu-Face](https://data.mendeley.com/datasets/znpyrgbfdr/1) chỉ gồm nam giới, thay đổi phiên đi kèm thay đổi tình trạng râu. Lần này dùng nhãn tại Pgu-Face để thích nghi và đặt ngưỡng. [Kết quả chuyển thẳng](../readout/README.md) vẫn thất bại. Chưa kiểm tra trên backbone độc lập hoặc thu thập mới.
