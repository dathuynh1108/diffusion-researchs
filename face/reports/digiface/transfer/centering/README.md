# Phép trừ theo kênh có làm mất thông tin phân biệt người?

**Có tín hiệu phân biệt trong phần bị trừ. Chưa xác định được việc mất tín hiệu này gây ra kết quả FEI.** Ràng buộc tuyến tính giữ nguyên mọi tâm trên tập học suy biến khi ma trận tâm đủ hạng. Dừng hướng ràng buộc cứng trước khi huấn luyện quy mô lớn. Giữ đầu kênh gốc làm đối chứng trên MUCT.

Đây là các kiểm tra **hậu nghiệm** sau [kết quả chính](../README.md). Dùng lại bốn A0 đã đóng băng, seed 42–45. Log-TAR là diện tích theo log FMR từ 0,01% tới 0,1%. Khoảng 95% dưới đây dùng 2.000 lượt bootstrap theo mã người, ghép các phương pháp và lấy trung bình qua bốn seed trong từng lượt. Đây là các khoảng riêng lẻ với mô hình và hiệu chỉnh cố định. Các phép kiểm tra dùng lại cùng dữ liệu không tạo thêm lần lặp độc lập.

## 1. Mục tiêu học bỏ sót một thành phần

Đặt $x=z-\mu_z$, $p=(u-\mu_u)B$ và $r=x-p$. Với ảnh gốc $j$ của người $i$, đặt $\bar u_i$ là trung bình mười ảnh gốc. Khi đó

$$
r_{ij}=x_{ij}-\underbrace{(u_{ij}-\bar u_i)B}_{\text{thay đổi trong người}}-\underbrace{(\bar u_i-\mu_u)B}_{c_i}.
$$

[Hồi quy](../../../../studies/channel_transfer.py) học các sai khác trong người, riêng cho từng phép biến đổi. Mọi dịch chuyển hằng theo người biến mất khỏi các sai khác này. Ridge vẫn xác định một nghiệm duy nhất nhưng hàm mục tiêu không trực tiếp phạt $c_i$. Dùng tâm chung khi có một ảnh là khả thi. Rủi ro nằm ở giả định rằng ánh xạ học từ sai khác nội lớp cũng phù hợp với phần khác biệt giữa các lớp.

Trước chuẩn hóa L2, $c_i$ triệt tiêu trong hiệu của hai ảnh cùng người, kể cả khi nhân cùng ma trận WCCN. Với hai người khác nhau còn $c_i-c_k$. Sau L2, độ dài thay đổi theo ảnh nên cả hai loại cosine đều có thể đổi. [Giảm phương sai giữa tâm](../variation/README.md) 17,98% trên MUCT và 14,24% trên FEI không định lượng phần thông tin nhận dạng đã mất. Chẳng hạn, nhân tất cả vector với cùng hệ số dương nhỏ hơn 1 làm giảm phương sai mà giữ nguyên cosine.

## 2. Kiểm tra nhãn và độ nhạy của kết quả

Cả 4.760 crop gốc đều khác nhau theo SHA-256 và các hàng của ba tập không giao nhau. [MUCT](https://milbo.org/muct/muct-details.html) mã hóa số người, bộ ánh sáng và camera trong tên tệp. Mã người là đơn vị phân chia. Không có xác nhận độc lập rằng mọi mã tương ứng với người khác nhau.

Dùng MobileFaceNet riêng để so cosine giữa các tâm chuẩn hóa của mười ảnh gốc. Trên MUCT, giá trị cao nhất trong 37.950 cặp mã là 0,9433 giữa tập học và validation. Trên FEI, giá trị cao nhất trong 19.900 cặp là 0,8890 giữa tập học và kiểm tra. Giá trị cao thứ hai lần lượt là 0,6901 và 0,4160. Mỗi cặp dẫn đầu có 100/100 so sánh chéo trên 0,5. Các số này là dấu hiệu cần kiểm tra, chưa xác nhận trùng danh tính.

[Phân tích độ nhạy](screen/audit.csv) loại cả hai mã của mỗi cặp trên 0,8, giữ nguyên vai trò của các mã còn lại. Ngưỡng thăm dò được đặt sau khi xem phân bố toàn bộ mã, bao gồm tập kiểm tra. Học lại từ đầu cả hai phép biến đổi, chọn lại $\lambda$ và ngưỡng trên validation theo cùng lưới. Giữ nguyên kết quả lịch sử. Không gộp hay gán lại nhãn.

| Bộ và số mã học / validation / kiểm tra | Log-TAR WCCN → kênh (%) | Hiệu, điểm % [95%] | FMR khi chuyển ngưỡng đích 0,1% |
|---|---:|---:|---:|
| MUCT gốc 69 / 69 / 138 | 58,17 → 59,97 | +1,80 [0,54 đến 2,95] | 0,1342% → 0,1252% |
| MUCT đã loại 68 / 68 / 138 | 58,18 → 59,89 | +1,70 [0,46 đến 2,82] | 0,1308% → 0,1249% |
| FEI gốc 50 / 50 / 100 | 79,47 → 78,98 | −0,48 [−2,72 đến 1,28] | 0,1288% → 0,1206% |
| FEI đã loại 49 / 50 / 99 | 79,22 → 78,52 | −0,70 [−2,86 đến 1,25] | 0,1261% → 0,1155% |

[Điểm từng seed](screen/points.csv) · [Hiệu và khoảng](screen/effects.csv). Kết luận chính giữ nguyên. Chưa đạt tiêu chí hai bộ. Mức giảm trung bình trên FEI còn bất định và FMR trung bình vẫn vượt đích trên cả hai bộ.

## 3. Tách phép trừ khỏi thay đổi WCCN

Gọi $M_0$ là ma trận WCCN học trên $x$ và $M_1$ là ma trận học trên $r$. Mỗi vector đều được chuẩn hóa L2 sau khi nhân. Trên phân hoạch gốc, hai đầu dùng $\lambda=100$ ở MUCT và lần lượt 10, 30 ở FEI.

| So sánh trên cùng ảnh | MUCT, điểm % log-TAR [95%] | FEI, điểm % log-TAR [95%] |
|---|---:|---:|
| Trừ $p$ với $M_0$ cố định, $xM_0$ → $rM_0$ | +1,68 [0,55 đến 2,67] | −0,73 [−2,79 đến 0,94] |
| Đổi ma trận sau khi trừ, $rM_0$ → $rM_1$ | +0,11 [−0,64 đến 0,86] | +0,25 [−1,00 đến 1,32] |
| Trừ $p$ với $M_1$ cố định, $xM_1$ → $rM_1$ | +17,49 [14,13 đến 20,93] | +8,38 [4,14 đến 12,74] |

Hai dòng đầu cộng thành chênh lệch chính trước làm tròn. Dòng ba xuất phát từ một ma trận đã thích nghi với phần dư nhưng lại áp lên $x$. Mức tăng phụ thuộc mạnh vào điểm xuất phát. Khi học lại ma trận riêng nhưng cố định cùng $\lambda$ trên FEI, chênh lệch là −0,43 điểm ở 10 và −0,39 điểm ở 30. Lựa chọn $\lambda$ riêng chưa giải thích được dấu của kết quả.

[Điểm từng seed](center/points.csv) · [Điểm và khoảng](center/scores.csv) · [So sánh ghép](center/effects.csv)

## 4. Phần bị trừ và phép kiểm tra dùng nhãn

- Chỉ dùng $\mathrm{norm}(p)$ của một ảnh, log-TAR là **2,12%** [1,36 đến 3,16] trên MUCT và **10,02%** [8,12 đến 12,40] trên FEI. Hoán vị mã ở phía thứ hai, giữ nguyên cả nhóm năm ảnh, cho trung bình 0,040% và 0,037% qua 199 hoán vị ghép seed. Có tín hiệu liên quan đến mã người. Tín hiệu này có thể trùng với phần còn lại hoặc yếu tố chụp gắn với người.
- Cộng lại $c_i$ từ cả mười ảnh cần biết nhóm thật và dùng chính hai ảnh đang chấm. Log-TAR tăng lên 68,03% và 83,50%. Khi dùng **tâm sai** của một người khác nhưng vẫn gán cùng tâm cho mọi ảnh mang cùng mã, trung bình 32 phép gán cho **79,45% và 90,11%**. Việc gắn chung một vector đã làm lộ quan hệ cùng nhóm. Không dùng phép thử này để ước lượng lợi ích có thể đạt khi suy luận.
- Với từng cặp vị trí, bỏ cả hai ảnh đang chấm và chia tám vị trí còn lại thành hai nhóm rời nhau, mỗi nhóm lấy hai vị trí từ mỗi nửa. Mỗi phía nhận trung bình $p$ từ bốn ảnh khác của chính người ở phía đó. Đổi vai hai nhóm rồi lấy trung bình hai log-TAR. Kết quả 66,94% và 82,15%. Chỉ cộng bình thường năm vector $rM_1$ rồi chuẩn hóa với đúng cùng ảnh đã đạt trần log-TAR 100% ở cả hai bộ. Hai phía nay đều quan sát cả hai nhóm điều kiện. Đây là bài toán nhiều ảnh dễ hơn, không phù hợp để đánh giá đóng góp một ảnh.

[Phép hoán vị](center/controls.csv) · [Mã và thứ tự chia ảnh](../../../../studies/channel_center.py)

## 5. Bảo toàn tâm khi học có giải quyết được vấn đề?

Tạo ma trận $C$ có hàng $\bar u_i-\mu_u$ từ **ảnh gốc tập học**. Thử hai cách trên cùng $C$. Cách mềm cộng $\gamma\,\mathrm{tr}(U^\top U)\|CB\|_F^2/\mathrm{tr}(C^\top C)$ vào ridge, $\gamma$ bằng 1 hoặc 10. Cách cứng giải ridge với $CB=0$ qua cơ sở hạt nhân của $C$. Mỗi nhánh học lại WCCN và chọn hệ số trên validation. Các hàng lịch sử `center_penalty_*` dùng tâm gộp cả ba biến đổi. Chỉ `original_penalty_*` dùng cùng tâm với ràng buộc cứng.

| Validation sau khi loại mã nghi vấn | MUCT giảm giữa / trong người | MUCT log-TAR | FEI giảm giữa / trong người | FEI log-TAR |
|---|---:|---:|---:|---:|
| WCCN | 0 / 0% | 55,85% | 0 / 0% | 84,79% |
| Trừ theo kênh | 17,51 / 24,69% | 57,90% | 13,02 / 16,80% | 83,72% |
| Phạt mềm 10, tâm gốc | 6,17 / 18,97% | 57,77% | 4,05 / 14,81% | 83,99% |
| Giữ tâm gốc tuyệt đối khi học | 5,16 / 17,86% | 57,72% | 3,67 / 14,47% | 84,03% |

[Tập phát triển gốc](constraint/best.csv) · [Sau loại mã](constraint_screened/best.csv). Phương sai đo trước WCCN. Bảo vệ tâm đồng thời làm giảm lượng biến thiên nội lớp được loại bỏ, nên không nhận diện được tác động nhân quả riêng của từng thành phần. Tâm ảnh gốc trên tập học được giữ đến sai số số học trước L2. Sau chuẩn hóa từng ảnh, độ lệch Frobenius tương đối giữa các tâm có và không trừ, giữ cùng ma trận của nhánh cứng, là 6,20% và 7,71% trên tập học đã lọc. Trên validation, nhánh này vẫn kém đầu kênh trên MUCT và kém WCCN trên FEI. Chưa chấm các phương án bảo vệ tâm mới trên test.

**Giới hạn khi tăng số danh tính.** Nếu $\mathrm{rank}(C)=512$, mọi cột của $B$ phải bằng 0. Khi ấy đầu có ràng buộc trở về WCCN với cùng $\lambda$. Trên tập học gốc MUCT và FEI, số chiều hạt nhân là 444 và 463. Trên 640 mã đầu của validation DigiFace phần 5, mười ảnh gốc mỗi mã, cả bốn seed cho cùng kết quả sau.

| Số mã lồng nhau | 50 | 69 | 512 | 513 | 640 |
|---|---:|---:|---:|---:|---:|
| Hạng của C | 49 | 68 | 511 | 512 | 512 |
| Số chiều hạt nhân | 463 | 444 | 1 | 0 | 0 |

[Phổ giá trị kỳ dị](rank/rank.csv) · [Kiểm tra MPS với CPU](rank/audit.csv). Dùng ngưỡng $\sigma_{\max}\max(n,512)\epsilon_{64}$ trên đặc trưng FP32 được lấy trung bình ở FP64. Ở 513 mã, tỷ số nhỏ nhất trên lớn nhất là khoảng 0,00000067 đến 0,0000122, nhạy với ngưỡng. Ở 640 mã, tỷ số là 0,000936 đến 0,000977. Đây là kết quả trên các nhóm đã đo. Số mã trên 512 tự nó chưa bảo đảm đủ hạng. Kết luận suy biến áp dụng cho ràng buộc cứng với một $B$ tuyến tính chung.

## 6. Tín hiệu bổ sung cho ảnh đơn

Kiểm tra thăm dò với trọng số 0,1 cố định, không tìm trọng số tốt nhất. Dùng lại mười lần chia [tập phát triển](../resplit/summary.csv), loại mã nghi vấn theo mục 2 và giữ nguyên phân công từng lần. Dữ liệu phát triển còn 136 mã MUCT, 99 mã FEI. Các lượt trùng người. Cố định hệ số WCCN theo hai đầu gốc. Tính hiệu so với đầu kênh trong từng seed rồi lấy trung bình bốn seed trước khi đếm số lượt thắng.

| Phép thử | MUCT, điểm % log-TAR, số lượt thắng | FEI, điểm % log-TAR, số lượt thắng |
|---|---:|---:|
| $\mathrm{norm}((r+0{,}1p)M_1)$ | −0,163 (2/10) | +0,103 (8/10) |
| 90% điểm kênh + 10% cosine của $p$ | −8,077 (0/10) | −4,408 (0/10) |
| 90% điểm kênh + 10% điểm WCCN | −0,028 (5/10) | +0,357 (9/10) |

[Bảng tổng hợp](addback/summary.csv) · [Từng lượt](addback/effects.csv) · [Từng seed](addback/points.csv). Dòng đầu chỉ giảm cường độ trừ xuống 0,9, vẫn trả một vector 512 chiều. Hai dòng còn lại cần hai điểm so sánh. Thang và độ phân tán của các điểm có thể khác nhau. Kết quả giới hạn ở đúng các cách kết hợp này, chưa chứng minh $p$ hoàn toàn dư thừa khi biết $r$.

## Quyết định

Dừng ràng buộc cứng và chưa đưa các cách cộng lại trên vào huấn luyện full. Giữ câu hỏi liệu có thể cải thiện thứ hạng các cặp thật gần ngưỡng khi thay đổi điều kiện chụp, với cùng ngân sách nhận nhầm, cùng 512 chiều và một ảnh mỗi phía. Chỉ mở rộng khi có lợi ích trên người và điều kiện độc lập so với cả WCCN lẫn đầu kênh hiện tại. Cần khóa cách xử lý mã nghi vấn trước khi chia dữ liệu mới.

[Projection bù biến thiên cho nhận dạng mặt](https://bidalab.eps.uam.es/static/files/jrbp2012_Tome_NAP.pdf) và [LEACE](https://proceedings.neurips.cc/paper_files/paper/2023/hash/d066d21c619d0a78c5b557fa3291a8f4-Abstract-Conference.html) đã nghiên cứu các khía cạnh của việc loại thành phần trong biểu diễn. LEACE giới hạn phát biểu theo lớp mô hình đọc thông tin. Bài toán ở đây đánh giá phép trừ từ nhánh phụ bằng cosine trên mã mới. Chưa có cơ sở tuyên bố tính mới từ riêng phép chiếu hay điều kiện tâm.

## Tái lập

Dùng [các đầu vào gốc](../REPRODUCE.md), thêm `runs/multiview/muct/mobile.npy`, `runs/quality/fei/mobile.npy` và validation `data/face-metric` của DigiFace phần 5. Chạy từ gốc repo với thư mục đầu ra mới. Phép đo hạng dùng MPS, các phép còn lại dùng CPU.

~~~bash
set -e
export VECLIB_MAXIMUM_THREADS=2 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
out=runs/quality/centering-replay
for study in center screen constraint addback rank; do
  python -B -m "face.studies.channel_$study" --runs runs --out "$out/$study"
done
python -B -m face.studies.channel_constraint --screened --runs runs --out "$out/constraint_screened"
python -B -m pytest -q -p no:cacheprovider face/tests/test_channel*.py
~~~
