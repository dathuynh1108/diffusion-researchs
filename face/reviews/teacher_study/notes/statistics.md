# Độ chắc chắn của kết quả xác minh khuôn mặt

**Kết luận.** Với MobileFaceNet trên một tập MS1MV2 mới, hai thành phần của điểm số đều cải thiện TAR gộp theo tiêu chí đã ghi trước. Tại cùng 12.796 lần chấp nhận sai, thêm thành phần thứ hai sửa ròng 26/32.000 lượt cùng người. Tuy nhiên, **ít nhất 22,21% các cặp sai được chấp nhận bởi công thức đầy đủ từng bị đường cơ sở loại bỏ**. Mức tăng TAR trong phạm vi từng hồ sơ còn bất định. Nếu mục tiêu là hạn chế rủi ro khi chuyển ngưỡng, thí nghiệm có giá trị nhất tiếp theo là kiểm tra ngưỡng đã cố định trên người mới và ở các phiên thu hình khác nhau, có ràng buộc sai số theo nhóm hồ sơ.

Phụ lục đối chiếu mã nguồn và bảng số công khai tại [`7741fb8`](https://github.com/dathuynh1108/diffusion-researchs/tree/7741fb8ec7dd2406cbb14daf4178d6f85c94385b/face). Mọi đường dẫn nguồn dưới đây tính từ `face/`. Dữ liệu riêng của thí nghiệm MS1MV2 chưa được tái chấm. Các phép tính bổ sung từ bảng tổng hợp, mô phỏng và khuyến nghị thiết kế được ghi riêng. Mốc tra cứu là ngày 31/12/2026 theo UTC.

## 1. Ba câu hỏi cần ba phép so sánh

Gọi $M$ là cosine giữa truy vấn và trung bình đã chuẩn hóa của hai ảnh đăng ký, $C$ là cosine giữa hai ảnh đăng ký, $D$ là hình chiếu của truy vấn lên hiệu đã chuẩn hóa của hai vector đăng ký. Ký hiệu $S=M-0{,}1C$, $U=M+D^2$ và $F=S+D^2$. Cả bốn dùng cùng ảnh. Trong phép đánh giá hai ảnh, mỗi lượt so khớp đối chiếu một ảnh truy vấn với một hồ sơ. Theo cách dùng của [NIST FRTE 1:1](https://pages.nist.gov/frvt/html/frvt11.html), tỷ lệ chấp nhận sai trên cặp khác người ở tầng so khớp là FMR. Repo dùng tên FAR. Phụ lục biểu diễn đại lượng này bằng **lỗi trên một triệu cặp khác người**. TAR là tỷ lệ chấp nhận trên cặp cùng người. Chênh lệch TAR dùng điểm phần trăm.

| Câu hỏi | Nguồn xác định ngưỡng | Kết quả $F-M$ trên 4.000 nhãn mới | Phạm vi diễn giải |
|---|---|---:|---|
| Xếp hạng gộp tốt hơn bao nhiêu? | Tìm ngưỡng riêng của mỗi phương pháp trên tập đánh giá để khớp tổng lỗi | +79 đúng, 0 sai ròng | ROC thực nghiệm |
| Khi giữ phân bổ lỗi theo 5 nhóm $C$ của $M$? | Dùng nhãn đánh giá để đặt 5 ngưỡng của $F$ | +46 đúng, 0 sai ròng | Chẩn đoán hậu kiểm. Vẫn chuyển lỗi được trong nhóm |
| Khi mỗi hồ sơ có đúng 3 lỗi? | Ngưỡng riêng cho từng hồ sơ trên tập đánh giá | +21 đúng, 0 sai ròng | Chẩn đoán thứ tự truy vấn trong từng hồ sơ |
| Chuyển một ngưỡng từ người khác? | Cố định từ 2.000 nhãn hiệu chỉnh | +92 đúng, +513 sai | Hiệu năng tại ngưỡng thực sự chuyển sang tập mới |
| Chuyển 5 ngưỡng theo $C$? | Cố định cả ranh giới và ngưỡng từ 2.000 nhãn hiệu chỉnh | +55 đúng, +134 sai | Thủ tục đề xuất sau khi xem kết quả gộp. Chưa có kiểm định độc lập |

Nguồn gồm `reviews/robust/audit/decisions.csv:2–13`, `reviews/robust/audit/conditional.csv:2–4` và `reviews/robust/budget/groups.csv:2–81`. Mỗi hồ sơ có $8(4000-1)=31\,992$ cặp khác người. Phép chẩn đoán từng hồ sơ có tổng 12.000 lỗi, tương ứng 93,77 trên một triệu. Các phép ROC gộp và theo nhóm có 12.796 lỗi, tương ứng 99,994 trên một triệu. Không thể lấy $79-21$ để định lượng phần lợi ích do phân bổ lỗi.

### Điều gì đã được dự kiến trước?

- **Trước lần lặp đầu.** Tập 2.000 nhãn đầu cung cấp hệ số hồi quy logistic. Sau khi chuẩn hóa theo hệ số của $M$, hai hệ số là $0{,}91069$ và $-0{,}10325$. Các thử nghiệm trước đó đã xét nhiều hệ số, chính sách chọn ảnh và mức FMR. Chọn $1$ và $-0{,}1$ rồi khóa trong `reviews/local/AXIS_PLAN.md:3–12`, đối chiếu `reviews/local/axis/metadata.json:51–72`. Xác suất cùng người trong hồi quy tất cả các cặp là 1/2.000 theo thiết kế lấy mẫu. Điểm đã làm tròn không phải xác suất một giao dịch thật.
- **Lần lặp đầu.** Trong 3.999 nhãn đủ điều kiện, $F-M$ tăng 63/31.992, tương đương +0,197 [0,106 đến 0,284] điểm. $F-S$ tăng 14/31.992, tương đương +0,044 [−0,013 đến 0,103] điểm. Hai khoảng ở mức danh nghĩa 95%. Xem `reviews/local/axis/paired.csv:2–4`.
- **Lần đánh giá mới nhất.** Kế hoạch [`fd80ba0`](https://github.com/dathuynh1108/diffusion-researchs/blob/fd80ba0/face/reviews/robust/PLAN.md) đứng trước commit chứa bảng điểm `c84385c`. Lịch sử Git cho thấy thứ tự lưu tài liệu, chưa cho phép xác minh thời điểm chấm ngoài repo. Kế hoạch chỉ chọn hai so sánh chính, trên MobileFaceNet với cặp ảnh có độ lệch mũi tuyệt đối nhỏ nhất và lớn nhất. Áp dụng Bonferroni ở mức 5% cho hai khoảng hai phía 97,5%. Hai cận dưới đều dương. Sai số toàn họ đạt mức danh nghĩa nếu từng khoảng đạt độ bao phủ dự kiến. Phép hiệu chỉnh không khắc phục sai số bootstrap và không bao trùm các phân tích khác.

| So sánh ROC mới | Sửa đúng / làm mất | Nhãn tăng / giảm ròng | Δ TAR, điểm | Khoảng bootstrap, điểm |
|---|---:|---:|---:|---:|
| $S-M$, chính | 80 / 27 | 71 / 25 | +0,1656 | 97,5% [0,0875 đến 0,2469] |
| $F-S$, chính | 47 / 21 | 43 / 21 | +0,0813 | 97,5% [0,0250 đến 0,1594] |
| $F-M$, phụ | 112 / 33 | 88 / 29 | +0,2469 | 95% [0,1719 đến 0,3469] |

Nguồn `reviews/robust/audit/paired.csv:2–4` và `studies/axis_study.py:30–40`. Tổng 112 lượt sửa và 33 lượt mất gộp trên tám ảnh mỗi người, có thể cùng xảy ra trong một nhãn. Chỉ 64/4.000 nhãn có số lượt chấp nhận đúng thay đổi khi chuyển từ $S$ sang $F$, tương đương 1,6%. Khoảng cũ của $F-S$ chứa 0, khoảng mới loại 0. Điều này chưa chứng minh hiệu ứng thay đổi giữa hai mẫu. Cả hai điểm ước lượng đều dương.

Các đối chiếu với đường thẳng đặc trưng gần nhất và PSDA đã chọn sau khi xem số đếm. $F$ vượt hai cách này lần lượt 32 và 50 lượt đúng tại cùng ngân sách. Khoảng 95% từng so sánh có giá trị thăm dò theo `reviews/robust/prior/README.md:17–29`. Tương tự, phép kiểm tra 5 nhóm được định trước ở mức **mô tả sự phân bố lỗi**. Phương án đặt 5 ngưỡng để khớp ngân sách từng nhóm được xây dựng sau đó.

## 2. Rủi ro bị che bởi tỷ lệ gộp

### Cận dưới số cặp sai đã thay đổi

Tính lại từ `reviews/robust/budget/groups.csv:2–21`. Mỗi nhóm theo $C$ của **hồ sơ được khai nhận** có 800 nhãn, 6.400 lượt cùng người và 25.593.600 lượt khác người. Phép chia nhóm này dùng chính mẫu đánh giá.

| Nhóm $C$ từ thấp đến cao | Δ đúng $F-M$ | Δ sai $F-M$ | FMR $M$, mỗi triệu | FMR $F$, mỗi triệu |
|---|---:|---:|---:|---:|
| 1 | +102 | +2.426 | 86,86 | 181,65 |
| 2 | +5 | +416 | 114,44 | 130,70 |
| 3 | −2 | −444 | 105,46 | 88,11 |
| 4 | −6 | −966 | 101,47 | 63,73 |
| 5 | −20 | −1.432 | 91,74 | 35,79 |

Gọi $E_M,E_F$ là hai tập cặp khác người được chấp nhận và $d_g$ là chênh số lượng trong nhóm $g$. Vì tổng lượng bằng nhau,

$$
|E_F\setminus E_M|=|E_M\setminus E_F|\geq\sum_g\max(d_g,0)
=\tfrac12\sum_g|d_g|=2\,842.
$$

Chia cho 12.796 được **22,21%**. Đây là cận dưới chính xác từ số đếm, không cần giả định độc lập. Trong từng nhóm cũng có thể có cặp thay nhau mà tổng giữ nguyên. Khi phân tích dữ liệu gốc, cần xuất số cặp sai đồng thời, chỉ $M$, chỉ $F$, số chủ truy vấn và số chủ hồ sơ khác nhau cho từng nhóm.

Ngay cả với cùng số lỗi tối đa quan sát được là 39 trên một hồ sơ, $M$ có 621 hồ sơ không ghi nhận lỗi, $F$ có 863. Nhóm 40 hồ sơ nhiều lỗi nhất của mỗi cách chiếm lần lượt 840/12.796 và 940/12.796. Hai nhóm 40 có thể khác nhau. Thứ hạng xấu nhất ước lượng và đánh giá trên cùng dữ liệu dễ chịu ảnh hưởng của nhiễu chọn cực trị. Để kiểm tra tính ổn định, chọn hồ sơ nhiều lỗi trên một tập truy vấn khác người rồi đo lại cùng các hồ sơ với tập truy vấn độc lập.

### Nhóm cố định khi chuyển ngưỡng

Tính lại từ `reviews/robust/budget/groups.csv:42–81`. Ranh giới được lấy từ tập hiệu chỉnh. Năm nhóm đánh giá nay có 863, 790, 781, 793 và 773 hồ sơ. Sự khác biệt với 800 ở bảng trên giải thích vì sao `audit/risk.csv` và `budget/groups.csv` có thể cùng đúng nhưng số đếm ở hàng `cal` và `transfer_global` khác nhau.

| Quy tắc chuyển ngưỡng | Δ đúng / sai so với $M$ | FMR gộp | Nhóm 1 | Nhóm 2 | Nhóm 3 | Nhóm 4 | Nhóm 5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| $M$, một ngưỡng | 0 / 0 | 95,32 | 83,41 | 111,18 | 99,18 | 96,73 | 87,06 |
| $S$, một ngưỡng | +62 / +420 | 98,60 | 171,03 | 127,33 | 86,21 | 63,15 | 37,28 |
| $U$, một ngưỡng | +51 / +102 | 96,12 | 87,83 | 112,45 | 100,10 | 95,07 | 85,73 |
| $F$, một ngưỡng | +92 / +513 | 99,33 | 177,33 | 128,28 | 84,41 | 62,83 | 35,18 |
| $F$, năm ngưỡng | +55 / +134 | 96,37 | 85,70 | 109,32 | 101,58 | 97,12 | 89,00 |

Tất cả cột FMR tính trên một triệu cặp khác người. $F$ với năm ngưỡng vẫn có nhóm 2 và 3 vượt 100. Thủ tục khớp phân bổ của $M$ trên tập hiệu chỉnh, trong khi $M$ cũng có nhóm vượt 100. Hai mục tiêu “không tăng so với $M$” và “không vượt 100 trong nhóm” cần được kiểm tra riêng. So với $U$ một ngưỡng, $F$ năm ngưỡng tăng 4 lượt đúng và 32 lượt sai. Đây là lý do đưa $U$ vào danh sách đối chứng đã khóa, chưa đủ để xếp hạng hai chính sách.

**Kiểm tra độ nhạy với cơ cấu lượt truy vấn.** Với $F$ một ngưỡng, gọi $w$ là tỷ trọng cặp khác người khai nhận hồ sơ thuộc nhóm 1. Giữ nguyên xác suất lỗi từng nhóm và tỷ lệ tương đối giữa bốn nhóm còn lại, FMR mỗi triệu là

$$
R(w)=10^6\left(w\frac{4896}{27\,609\,096}+
 (1-w)\frac{7815}{100\,358\,904}\right)
=77{,}871+99{,}462w.
$$

Tỷ trọng thực nghiệm là 21,575%. $R(w)$ chạm 100 khi $w$ xấp xỉ 22,249%, tức chỉ tăng 0,674 điểm phần trăm. Tại $w=25\%$, $F$ một ngưỡng cho 102,74, $M$ cho 94,80, $U$ cho 95,76 và $F$ năm ngưỡng cho 95,90 lỗi mỗi triệu. Đây là **phép tái trọng số trên ước lượng điểm**. Chưa có phép đo lưu lượng thực tế hay khoảng tin cậy cho điểm giao. Khi phân phối camera, điều kiện thu nhận hoặc người thay đổi trong nhóm, quan hệ này có thể mất hiệu lực.

Không nên chia 513 lượt sai cho 92 lượt đúng rồi diễn giải là chi phí ngoài thực tế. Mỗi truy vấn sinh ra 3.999 lần so khác người và một lần so cùng người do thiết kế. Nếu $\pi$ là tỷ trọng lượt khác người và $c_{FA},c_{FR}$ là chi phí hai lỗi, thay đổi chi phí kỳ vọng trên một lượt là $\pi c_{FA}\Delta FMR-(1-\pi)c_{FR}\Delta TAR$. Cần đặt các trọng số theo tình huống nghiên cứu trước khi lựa chọn quy tắc.

## 3. Kiểm tra chia tập, chọn ảnh và ước lượng bất định

### Chia tập và chọn ảnh

`studies/distance_real_data.py:121–127` lấy hoán vị nhãn có ít nhất 20 ảnh. `studies/motion_data.py:25–37,63–93` dùng seed 7301, loại ảnh trùng RGB và ảnh gần trùng theo tương quan ảnh xám 16×16 trong cùng nhãn. `studies/local_panel.py:92–113` thay các nhãn không đủ ảnh bằng nhãn dự phòng. `studies/axis_panel.py:14–43` xác minh ranh giới các lần lấy mẫu và dấu vân tay của bốn tập trước. Metadata `reviews/robust/audit/metadata.json:8–42` ghi 64.000 ảnh thuộc 4.000 nhãn, không trùng RGB với 192.000 ảnh cũ, 92 lần không đủ ảnh, 9.527 lượt bỏ do ảnh gần trùng và 143 lượt xác định mốc mặt thất bại. Bộ lọc này ưu tiên người có nhiều ảnh khác nhau. Các ảnh cắt sẵn không đại diện cho toàn bộ quá trình phát hiện và thu nhận.

`studies/axis_model.py:25–44` chỉ xét điều kiện hai độ lệch tuyệt đối khác nhau trên nửa đăng ký. Tám ảnh còn lại đều được chấm. `studies/local_model.py:28–47` cho thấy `random` lấy hai ảnh hợp lệ đầu trong thứ tự lấy mẫu ngẫu nhiên, cùng điều kiện đủ ảnh như `extent`. Mức tăng của $F-M$ còn +56 ở ROC và FMR đạt 103,65 mỗi triệu khi chuyển ngưỡng theo chính sách này (`reviews/robust/audit/decisions.csv:20–25`). Cần phân biệt **hai ảnh được mã hóa để đăng ký** với **tám ảnh được kiểm tra để chọn hai ảnh**.

Cách chia trên ngăn tái sử dụng nhãn theo hoán vị và ảnh trùng chính xác ở các tập đã kiểm. Không có bằng chứng loại hết ảnh gần trùng khác nhãn, danh tính bị tách thành nhiều nhãn, trùng tập tiền huấn luyện hay trùng phiên thu hình. Bootstrap nhãn còn giả định mỗi nhãn là một đơn vị lấy mẫu hợp lý. Nếu một người có nhiều nhãn, cả mẫu số cặp khác người và sai số chuẩn đều có thể bị ảnh hưởng.

### Bootstrap gộp

Gọi $n$ là số nhãn, $k=8$, $w_i$ là số lần nhãn $i$ xuất hiện trong một lần lấy mẫu lại. Tại ngưỡng $t$, đặt $a_{ij}(t)$ bằng số truy vấn của nhãn $i$ vượt ngưỡng khi so với hồ sơ $j$. Mã thực hiện

$$
TAR^*(t)=\frac{\sum_i w_i a_{ii}(t)}{kn},\qquad
FMR^*(t)=\frac{\sum_{i\ne j}w_iw_j a_{ij}(t)}
{k(n^2-\sum_i w_i^2)}.
$$

Một lần rút nhãn mang cả hàng truy vấn lẫn cột hồ sơ của người đó. Mọi bản sao cùng nhãn đều bị loại khỏi cặp khác người. Cùng trọng số cho mọi phương pháp, rút riêng tập hiệu chỉnh và đánh giá. Cách này giữ được phụ thuộc giữa các phương pháp, chiều ngược của cặp và các ảnh lặp. Xem `studies/motion_bootstrap.py:20–26` và `studies/axis_intervals.py:102–152`.

- `studies/axis_audit.py:142–189` đối chiếu ngưỡng chuyển với bản công bố trước cho $M,S,F$, kiểm số lỗi ROC thực nghiệm và chọn mức $\alpha$ cho hai so sánh chính. `studies/axis_intervals.py:35–87,102–107` giữ phần đuôi có điểm cao, dùng điểm đầu tiên bị loại và điều kiện nghiêm ngặt $>$. Nếu dữ liệu lưu không đủ để tính ngưỡng hoặc đếm lỗi chuyển thì mã dừng.
- Cột `roc_low/high` tính lại ngưỡng trên từng mẫu đánh giá. Cột `tar_low/high` và `far_low/high` **tái hiệu chỉnh** trên từng mẫu hiệu chỉnh rồi áp dụng trên mẫu đánh giá. Với $F-M$, ΔFMR quan sát là +4,009 mỗi triệu, khoảng 95% cho thủ tục tái hiệu chỉnh là [−3,189 đến 10,623]. Khoảng này bao hàm cả giảm lẫn tăng đáng kể. Không thể dùng nó để kết luận tương đương hoặc để suy ra cận trên FMR tuyệt đối của $F$. Nếu cần bất định của đúng ngưỡng đã bàn giao, giữ ngưỡng bất biến và chỉ lấy mẫu lại phía đánh giá.
- `studies/axis_budget.py:62–72,94–131,138–173` phân biệt nhóm theo mẫu đánh giá với nhóm theo tập hiệu chỉnh. Trong 2.000 lần bootstrap, nhãn mang nhóm đánh giá ban đầu, ngưỡng $M$ được tính lại rồi dùng số lỗi từng nhóm làm ngân sách. Vì thế `reviews/robust/budget/intervals.csv:14–15` chỉ hỗ trợ +46 đúng ở phép ROC năm nhóm. **Không có khoảng tương ứng cho +55 đúng và +134 sai** của năm ngưỡng chuyển. Để đánh giá toàn thủ tục, mỗi lần rút lại tập hiệu chỉnh phải xác định lại ranh giới $C$, ngân sách theo $M$, cả năm ngưỡng và nhóm của từng hồ sơ đánh giá.
- Mỗi đuôi của khoảng 97,5% chỉ có khoảng 50 trong 4.000 lần rút. Độ lệch chuẩn Monte Carlo của vị trí đuôi xấp xỉ $\sqrt{4000\times0{,}0125\times0{,}9875}=7{,}0$ thứ hạng. Đây là sai số tính phân vị, chưa phải sai số do tập người. Có thể đặt trước 20.000 lần rút cho phép xác nhận và ghi cả số lỗi thực tế ở ngưỡng khi có đồng điểm.

Kỹ thuật trên gần với bootstrap đỉnh trong [Fogliato, Patil và Perona, IJCV 2024, mục 4.2 và 5.2](https://pratikpatil.io/papers/confintv-errorrates-matching.pdf). Bài báo lấp phần đường chéo bằng FMR ước lượng, còn mã loại đường chéo và điều chỉnh mẫu số. Không thể chuyển nguyên cam kết độ bao phủ sang sai khác của hai ROC có ngưỡng ước lượng ở đuôi hiếm. [Conti và Clémençon, ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/file/8d2c36836fb0e7d78fe68762ff8b5f1e-Paper-Conference.pdf) chỉ ra sai lệch khi lấy mẫu ảnh có hoàn lại trong từng người, tạo ra so khớp ảnh với chính nó. Mã ở đây rút nguyên người, giữ các vai trò ảnh đã tách. Không có cơ sở quy trực tiếp lỗi cụ thể đó cho mã hiện tại.

### Kiểm tra bổ sung ở ngưỡng cố định

Khi ngưỡng đã cố định độc lập và các gói dữ liệu người được lấy độc lập cùng phân phối, đặt $h_{ij}=(a_{ij}+a_{ji})/(2k)$ cho $i<j$. FMR là trung bình của hạt nhân đối xứng $h$. Đếm các cặp cạnh dùng chung một người cho phương sai

$$
\operatorname{Var}(\widehat{FMR})=
\frac{2}{n(n-1)}\operatorname{Var}(h_{12})+
\frac{4(n-2)}{n(n-1)}\operatorname{Cov}(h_{12},h_{13}).
$$

Công thức là phiên bản đối xứng hóa của phương trình (4) trong Fogliato và cộng sự. Với ΔFMR, thay $h$ bằng hiệu hạt nhân giữa hai cách. Với ΔTAR, dùng phương sai mẫu của hiệu tỷ lệ chấp nhận theo người chia $n$. Khi hiệp phương sai khác 0, thành phần $1/n$ có thể chi phối thành phần $1/n^2$. Không thể coi 127.968.000 cặp là bấy nhiêu giao dịch độc lập.

Để kiểm chéo phương sai trên dữ liệu gốc mà không lưu mọi cặp, đặt $L=\binom n2$, $A=\sum_{i<j}h_{ij}$, $B=\sum_{i<j}h_{ij}^2$, $d_i=\sum_{j\ne i}h_{ij}$, $W=(\sum_i d_i^2-2B)/2$. Các tích trung bình của cùng cạnh, hai cạnh chung một người và hai cạnh rời lần lượt là

$$
u=B/L,\quad v=W/[L(n-2)],\quad
r=\frac{(A^2-B)/2-W}{3\binom n4}.
$$

Ước lượng hai thành phần phương sai và hiệp phương sai ở trên bằng $u-r$ và $v-r$. Đây là kiểm tra phương sai ở **ngưỡng cố định**. Công thức có thể cho ước lượng âm khi dữ liệu rất thưa. Trường hợp đó phải báo bất ổn, tránh diễn giải như độ bất định bằng 0. Đã kiểm tra đồng nhất thức tổng trên ma trận giả 11 người bằng liệt kê trực tiếp cả cạnh chung và cạnh rời. Bảng công khai thiếu các tổng cần thiết để thực hiện bước này cho MS1MV2. Với FMR tuyệt đối có thể bổ sung khoảng Wilson điều chỉnh phương sai theo Fogliato. Hiệu hai tỷ lệ và ngưỡng thích nghi vẫn cần phân tích ghép cặp riêng.

### Ngưỡng từng hồ sơ và mô phỏng ảnh hưởng của đồng điểm

$S-M$ là hằng số trong một cột, nên khi khống chế lỗi riêng từng hồ sơ, thứ tự không đổi. Mã kiểm tra điều này tại `studies/axis_audit.py:125–139`. $F-M$ cho 54 sửa, 33 mất, ΔTAR +0,0656 [−0,0188 đến 0,1438] điểm theo `reviews/robust/audit/within.json:1–16`. Không đủ bằng chứng về tăng phân tách. Mỗi lỗi trong một hồ sơ đã là 31,26 lỗi mỗi triệu.

`studies/axis_within.py:54–64,84–102` loại cả cụm đồng điểm ở biên. Bản sao của cùng nhãn tạo đồng điểm ngay cả khi điểm gốc khác nhau. **Mô phỏng minh họa**, không dùng điểm gốc, giả sử 32 điểm cao nhất của một cột có 32 chủ truy vấn khác nhau. Đánh dấu một bản sao hồ sơ, rồi rút 3.999 nhãn còn lại để có phân phối của một cột được tính theo số bản sao. Trong 500.000 lần mô phỏng chỉ 63,32% lượt tiêu đủ 3 lỗi, trung bình 2,500 lỗi. Khi một chủ có nhiều điểm ở đuôi, kết quả còn phụ thuộc thứ tự xuất hiện. Chưa xác định hướng sai lệch của ΔTAR trên dữ liệu thật.

~~~python
import numpy as np

rng = np.random.default_rng(1443)
n = 4000
w = rng.multinomial(n - 1, [1/n]*32 + [1 - 32/n], size=500_000)[:, :32]
mass = np.cumsum(w, axis=1)
assert np.all(mass[:, -1] > 3)
j = np.argmax(mass > 3, axis=1)
spent = np.where(j == 0, 0, mass[np.arange(len(j)), j - 1])
print(np.mean(spent == 3), np.mean(spent))  # 0.633216, 2.49992
~~~

Nên báo phân phối số lỗi thực tế theo từng cách trong bootstrap và kiểm tra độ nhạy bằng nội suy giữa hai điểm ROC kề nhau. Nội suy biểu diễn kỳ vọng của quy tắc ngẫu nhiên ở biên, cần tách riêng với quy tắc chấp nhận nghiêm ngặt. Kiểm tra khả năng xếp hạng trong hồ sơ còn có thể dùng AUC theo hồ sơ hoặc AUC cục bộ trên một khoảng FMR có đủ dữ liệu. Các chỉ số đó bổ sung cho kết quả ở $10^{-4}$.

## 4. Đánh giá lại các thí nghiệm trước

### Huấn luyện trên DigiFace

Tính lại từ `reports/digiface/verification_by_seed.csv:2–154`. Trung bình và độ lệch chuẩn mẫu từ 153 hàng khớp các ô có số của 51 hàng tổng hợp `reports/digiface/verification.csv:2–52`. Ở lịch 77 epoch trên tập 500 nhãn hiệu chỉnh và 500 nhãn đánh giá, ΔTAR so với A0 tại FMR hiệu chỉnh $10^{-3}$ như sau.

| Nhánh | Seed 42 | Seed 43 | Seed 44 | Trung bình ± độ lệch chuẩn giữa seed | Khoảng 95% theo nhãn |
|---|---:|---:|---:|---:|---:|
| A3 | −0,253 | −0,418 | +0,387 | −0,095 ± 0,425 | [−0,373 đến 0,169] |
| A5v2 | −0,009 | +0,129 | +0,058 | +0,059 ± 0,069 | [−0,276 đến 0,325] |
| A6 | −0,236 | +0,058 | +0,413 | +0,079 ± 0,325 | [−0,246 đến 0,363] |
| A7 | +0,280 | −0,329 | +0,204 | +0,052 ± 0,332 | [−0,273 đến 0,310] |

- Cả bốn cách giảm EER ở cả ba seed, song cả 12 khoảng ΔTAR của bốn cách tại ba mức FMR đều chứa 0. Các so sánh cùng dùng A0 và cùng danh tính. Riêng A6 có ΔFMR đánh giá +10,5, +4,5, +37,8 mỗi triệu ở mức hiệu chỉnh $10^{-3}$. Tại cùng số lỗi trên tập đánh giá, TAR trung bình của A6 và A0 lần lượt 86,481% và 86,477% (`reports/digiface/README.md:23–35`).
- `studies/paired_test.py:44–68,94–117,180–225` dùng cùng lần rút nhãn cho các mô hình và seed rồi lấy trung bình trên đúng ba seed. Khoảng này mô tả biến động người và hiệu chỉnh có điều kiện trên mô hình đã huấn luyện. Độ lệch chuẩn giữa seed phản ánh một nguồn biến thiên khác và chỉ có ba quan sát. Muốn kiểm tra hiệu ứng huấn luyện, cần chạy nhiều seed ghép cặp trên cùng cách chia dữ liệu và báo riêng từng seed. Nếu cần ngoại suy qua cả mô hình lẫn người, lấy mẫu lại hai trục độc lập, dùng chung trọng số người qua mọi seed và phương pháp. Ba seed hiện tại quá ít để ước lượng ổn định phân phối qua các lần huấn luyện.
- **Positive77.** Trên tập dành riêng, Residual tăng 32 lượt đúng và 328 lượt sai so với A0 ở ngưỡng chuyển. Khi khớp số lỗi còn +19 lượt đúng. Cả bảy dải đồng thời ΔTAR đều chứa 0. Pooled so với Cosine có khoảng đơn [0,024 đến 0,749] nhưng dải đồng thời [−0,098 đến 0,871] điểm. `studies/positive_eval.py:135–171` dùng phân vị 95% của độ lệch tuyệt đối lớn nhất đã trừ ước lượng gốc qua bảy so sánh TAR. Dải này không áp dụng cho EER, các nhóm con hay seed khác. Xem `reports/digiface/positive77/confirm_metrics.csv:2–6` và `reports/digiface/positive77/confirm_contrasts.csv:2–36`.

### Hậu kiểm 81 so sánh cập nhật một bước

Đã tính lại cả 81 khoảng đơn của `reviews/transfer/transfer.csv:2–82` từ 540 hàng `reviews/transfer/updates.csv`, khớp mã `studies/transfer_trial.py:158–187`. Mỗi mốc có 18 lượt thử ghép cặp, 10 nhánh. Các mốc dùng lại cùng lượt thử, epoch 30 thuộc lịch ngắn riêng. Đơn vị là một lượt thử, không phải một bộ ba ảnh. Chỉ số là thay đổi biên cosine trên người phát triển.

Để kiểm tra độ nhạy với nhiều so sánh, lấy lại cùng 5.000 mẫu chỉ số của 18 lượt thử bằng `default_rng(1310)`. Với từng hàng $j$, gọi $s_j$ là độ lệch chuẩn mẫu của 5.000 giá trị $\Delta^*_{bj}$. Tính phân vị 95% theo quy tắc `higher` của $\max_j|(\Delta^*_{bj}-\widehat\Delta_j)/s_j|$. Hệ số chung là 3,2501. Dải hậu kiểm $\widehat\Delta_j\pm3{,}2501s_j$ dùng cùng chỉ số rút qua các mốc để giữ phụ thuộc. Hàng đảo thứ tự của cùng cặp phương pháp lặp thông tin nhưng không đổi trị tuyệt đối lớn nhất.

| H4 tại epoch 30 so với | Thay đổi trung bình, phần triệu cosine | Khoảng đơn 95% | Dải đồng thời thăm dò |
|---|---:|---:|---:|
| A0 | +51,56 | [15,91 đến 87,78] | [−7,29 đến 110,42] |
| Chọn trực tiếp mẫu khó | +27,09 | [2,81 đến 51,02] | [−13,12 đến 67,29] |
| Trọng tâm có trọng số | +26,92 | [13,78 đến 39,68] | [5,40 đến 48,43] |

Trong 81 hàng, 20 khoảng đơn loại 0 và 12 dải đồng thời loại 0. Trong 12 hàng này, 11 ở epoch 2 so sánh với A0 theo một trong hai chiều, hàng còn lại là H4 so với trọng tâm ở epoch 30. Tại epoch 77 không còn hàng nào loại 0. Phép tính này thăm dò trên 18 lượt thử, độ bao phủ hữu hạn chưa được kiểm chứng. H4 chưa vượt nhất quán ba đối chứng, và thay đổi biên sau một bước chưa xác định thay đổi TAR sau huấn luyện.

**Sau 60 bước**, H3 đối xứng so với A0 tăng +0,059 [−0,119 đến 0,237] điểm ở ngưỡng chuyển. Tại cùng 1.117 lỗi, H3 đối xứng, trọng tâm có trọng số và chọn mẫu theo phân phối đều cùng đạt TAR 75,422%. Các khoảng từ `studies/transfer_short.py:71–116` ứng với một luồng huấn luyện và 150 người mỗi phía, đã sử dụng người phát triển trong thử nghiệm một bước. Xem `reviews/transfer/short/README.md:9–28`. Một lần chạy lặp cho kết quả số giống nhau xác nhận tính tái lập phép tính, chưa đo được biến thiên khi đổi seed.

### Các phép thử chuyển miền

- **CFP.** Cộng lại `reviews/robust/profile/draws.csv:2–81` theo chế độ và mức FMR. Ở 19 lỗi mỗi lượt, $S$ nhận 7.925, $F$ nhận 7.774, tổng 45 sửa và 196 mất. $F$ dùng ngưỡng của $S$ nhận 8.057 đúng nhưng 720 sai thay cho 380. Ở mức 199 lỗi mỗi lượt, chênh lệch còn −4. Với phép chéo theo nhóm thành phần, $S$ và $F$ lần lượt có 234 và 239 lỗi trên 1.992.040 cặp khác người ở mục tiêu nghiêm ngặt. Chỉ 4–5 lỗi định ngưỡng mỗi phía. 20 lượt dùng lại 447 thành phần định danh và nhiều ảnh. Không dùng kiểm định nhị thức trên số lượt thắng, không xem 8.940 lượt cùng người là độc lập. Nếu chạy lại, lấy mẫu toàn bộ thành phần qua mọi lần chia, giữ hai vai trò và tính lại ngưỡng từng lần. `reviews/robust/profile/README.md:31–39` còn cho thấy 380 lỗi của $F$ chỉ thuộc 198 cặp thành phần có hướng.
- **MPIIFaceGaze.** 15 người, 414 truy vấn và 5.796 cặp khác người. Ở $10^{-4}$, ngân sách nguyên bằng 0. Kết quả trần 414/414 của MobileFaceNet tại 57 lỗi tương ứng FMR gần 0,98%, cách xa điểm quan tâm. 100 lần chọn lại ảnh trong cùng người đánh giá độ nhạy quy tắc chọn ảnh. Xem `reviews/robust/days/README.md:5–20,30–38`.
- **Ảnh đăng ký lẫn người.** Tỷ lệ 91,93% là xác suất chấp nhận truy vấn của chủ ảnh bị gán nhầm trong tình huống dựng sẵn. Mẫu thử không cung cấp tần suất xảy ra lỗi gán. Khoảng lấy mẫu lại hồ sơ nhận ảnh chưa bao phủ biến động người cho ảnh, tập truy vấn hay ngưỡng (`reviews/robust/mix/README.md:23–37`). Phép kiểm bền vững nên chỉ định trước cách tạo cặp người rời nhau hoặc lấy mẫu lại theo thành phần liên thông của quan hệ nhận và cho ảnh.

## 5. Thiết kế xác nhận đề xuất

Đây là phương án đăng ký trước cho nghiên cứu tiếp theo. Các ngưỡng thực dụng dưới đây minh họa cách đặt tiêu chí, chưa phải yêu cầu vận hành đã được xác nhận.

1. **Khóa giả thuyết trước khi xem dữ liệu mới.** Với cùng số ảnh được xem xét, số ảnh mã hóa, bộ mã hóa và cách hiệu chỉnh, một điểm ứng viên có tăng TAR chuyển ngưỡng hơn $M$ và $U$ mà vẫn giữ FMR theo nhóm không? Nếu đóng góp là khuếch tán, đối chứng chính bổ sung phải dùng cùng biến góc và chất lượng, cùng dữ liệu huấn luyện, cùng bộ điều chỉnh, chỉ thay phép khuếch tán bằng làm trơn thông thường. Khóa thêm đối chứng tráo cạnh để kiểm cơ chế. Mọi lựa chọn ứng viên, số nhóm, hệ số, băng thông và số bước hoàn tất trên tập phát triển.
2. **Tách vai trò theo người.** Dùng người rời nhau cho khớp mô hình, chọn siêu tham số, hiệu chỉnh cuối và kiểm tra. Dùng một tập tham chiếu rời nếu cần chuẩn hóa bằng người ngoài. Gộp nhãn trùng và loại ảnh trùng khác nhãn trước khi chia. Trong mỗi người, tách phiên đăng ký và phiên truy vấn. Đặt trước cách xử lý ảnh không đủ chuẩn, tỷ lệ thất bại đăng ký, tỷ lệ không thể chấm và hiệu năng có điều kiện chấm được. Chạy trên ít nhất một nguồn ngoài dữ liệu phát triển và một bộ mã hóa mạnh thứ hai. Tách kiểm tra **chuyển nguyên ngưỡng** khỏi **hiệu chỉnh lại bằng người mới ở miền đích**.
3. **Đặt mục tiêu và biên rủi ro.** Ví dụ, chọn cận dưới ΔTAR vượt +0,05 điểm, cận trên FMR gộp và từng nhóm không quá 100 mỗi triệu, cận trên ΔFMR so với $M$ không quá +5 mỗi triệu. Nếu cần bảo vệ tình huống nghiêng rõ, thêm cận dưới ΔTAR ở góc nghiêng vượt biên không kém đã định. Chọn biên dựa trên chi phí và khả năng đo. Phải đạt đồng thời các điều kiện đã khóa. Cần hiệu chỉnh có dự phòng dưới 100 nếu muốn chứng minh cận trên dưới 100. Với yêu cầu an toàn từng nhóm, ngay cả $M$ hiện tại cũng có thể không đạt.
4. **Quy tắc ra quyết định.** Chọn một thước đo chính là ΔTAR ở ngưỡng đã cố định. Báo số sửa, mất, ΔFMR và FMR tuyệt đối theo người, nhóm $C$, góc đo, phiên và bộ mã hóa. Nếu chỉ công nhận khi đồng thời đạt toàn bộ điều kiện có thể dùng kiểm định giao–hợp, với giả thuyết không là ít nhất một điều kiện không đạt. Nếu muốn công bố thắng riêng từng đối chứng hay nhóm, dùng nhiều cận một phía điều chỉnh Bonferroni hoặc dải đồng thời đã kiểm chứng. Không chọn sau giữa FMR gộp, FMR thực đo, EER, hạng 1 hoặc mức $10^{-3}$ và $10^{-4}$. Trường hợp thiếu độ chính xác được ghi là chưa kết luận.
5. **Hai loại bất định.** Báo riêng bất định của ngưỡng đã khóa và của quy trình tái hiệu chỉnh. Hoán vị hoặc rút lại nguyên người qua mọi lượt chụp và phương pháp. Ở phân tích nhiều phiên, nếu một sự kiện chụp chung tạo phụ thuộc giữa người, cần chọn cụm lấy mẫu bao phủ sự kiện đó hoặc thêm tầng điểm thu nhận. Kiểm toán số lượt độc lập, số cặp danh tính có lỗi, tỷ trọng lỗi thuộc 1% hồ sơ nhiều lỗi nhất, độ bền khi bỏ từng cụm và số lỗi thực tế sau xử lý đồng điểm.
6. **Giữ chuẩn tham chiếu công bố.** Nếu chạy IJB-C, báo giao thức chính thức bên cạnh thí nghiệm hai ảnh tùy biến. Cố định vai trò ảnh, video và trọng số từng phương tiện. Việc cắt còn hai ảnh hoặc tạo lại mọi cặp thay đổi nhiệm vụ. Thử nghiệm cơ chế trên tập có góc đo rõ ràng và phép xác minh FMR hiếm trên tập lớn có thể bổ trợ nhau, nhưng không gộp thành một ước lượng.

### Cỡ mẫu và độ phân giải

**Ước lượng sơ bộ cho ROC gộp $F-S$.** Từ độ rộng khoảng 97,5% [0,0250 đến 0,159375] điểm, xấp xỉ đối xứng chuẩn cho sai số chuẩn $s_0=0{,}02998$ điểm ở 4.000 người. Nếu tiếp tục tám truy vấn/người, cùng miền, cùng phụ thuộc và $s(n)\approx s_0\sqrt{4000/n}$, với xác suất phát hiện 80% và cùng hai kiểm định hai phía thì

$$
n\approx 4000\left(\frac{(z_{0{,}9875}+z_{0{,}80})s_0}{\delta}\right)^2.
$$

| Khoảng cách $\delta$ từ hiệu ứng thật tới biên kiểm định, điểm | Số nhãn đánh giá xấp xỉ |
|---:|---:|
| 0,05 | 13.666 |
| 0,08 | 5.338 |
| 0,10 | 3.417 |

Ví dụ, hiệu ứng thật +0,10 và biên cần vượt +0,05 cho $\delta=0{,}05$. Dùng khoảng đơn 95% ở lần lặp đầu làm đầu vào thay thế cho kết quả khoảng 13,2 nghìn nhãn ở cùng khoảng cách. Đây là phép tính quy hoạch cho **ROC gộp $F-S$**. Không dùng nguyên cỡ mẫu này cho cơ chế mới, FMR nhóm hay chuyển ngưỡng. Nếu chỉ tăng số người đánh giá mà giữ tập hiệu chỉnh nhỏ, sai số do hiệu chỉnh có thể chi phối.

**Quy hoạch thật cho ngưỡng chuyển.** Từ tập phát triển có dữ liệu mức người, lập lưới số người hiệu chỉnh và đánh giá, tỷ lệ nhóm, số phiên, bộ mã hóa và mức dịch chuyển giả định. Với mỗi điểm, mô phỏng nhiều lần toàn quy trình ghép người, chọn ảnh, ước lượng ngưỡng, cấu hình nhóm và ra quyết định đồng thời. Kiểm tra cả kịch bản đúng biên để ước lượng tỷ lệ kết luận sai lẫn kịch bản có lợi ích tối thiểu để ước lượng xác suất đạt. Với 2.000 lần lặp ngoài độc lập, sai số chuẩn Monte Carlo của xác suất 80% xấp xỉ 0,89 điểm phần trăm. Cần báo sai số này, số người có lỗi và số nhóm không đủ dữ liệu. Với đuôi hiếm, lấy mẫu lại từ bảng tổng hợp không sinh được kiểu nhầm chưa từng xuất hiện. Phải kiểm độ nhạy bằng cơ chế sinh sai lệch theo người và xác nhận trên nguồn mới.

**Ví dụ về giới hạn bằng chứng.** Ở ngưỡng cố định, nếu có $m$ phép thử khác người thực sự độc lập và không có lỗi, cận trên nhị thức một phía 95% là $1-0{,}05^{1/m}$. Để cận này không vượt $10^{-4}$, cần tối thiểu 29.956 phép thử độc lập. Với 5 nhóm và Bonferroni cho 5 cận, con số minh họa là 46.050 mỗi nhóm. Đây là trường hợp lý tưởng có 0 lỗi. Không thay $m$ bằng số cặp mọi người với mọi người. Cũng không nên coi phép tính này là yêu cầu bắt buộc cho phương pháp ước lượng có mô hình phụ thuộc.

**Quy tắc xếp hạng trên ma trận chữ nhật.** Theo lập luận trong [phụ lục lý thuyết](frontier.md), nếu hai trục có tính trao đổi riêng dưới giả thuyết khác người, phân giải biên là $1/[(m+1)(n+1)]$. Với 102 người mỗi trục, $103^2=10\,609$, chỉ hạng 1 qua mức $10^{-4}$. Khi dùng trần một lượt chấp nhận mỗi hàng và cột trên cùng ma trận, điều kiện tự động thỏa với hạng đầu duy nhất. Hai chính sách khó phân biệt ở mức này. Ở $10^{-3}$ có 10 vị trí nên trần mới có khả năng thay đổi kết quả. Bảo đảm biên không thay thế ước lượng có điều kiện cho từng hồ sơ đã cố định.

## 6. Nguồn và khả năng kiểm tra

Tra cứu trực tiếp trên web ngày 31/12/2026 UTC theo các cụm `biometric verification false match rate variance identity bootstrap`, `ROC similarity scoring recentering U statistics`, `verification threshold transfer uncertainty 2025 2026`, `IJB-C template verification protocol` và `separately exchangeable conformal biometric verification`. Ưu tiên kỷ yếu, bản tác giả, báo cáo kỹ thuật của cơ quan đánh giá và hồ sơ arXiv. Đây là khảo sát có mục tiêu. Các công trình dưới đây hỗ trợ lựa chọn phương pháp, không xác nhận độc lập số đo trong repo.

| Nguồn gốc và trạng thái | Vai trò |
|---|---|
| Maze và cộng sự, [IARPA Janus Benchmark – C: Face Dataset and Protocol](https://noblis.org/wp-content/uploads/2018/03/icb2018.pdf), ICB 2018, kỷ yếu | Giao thức xác minh hồ sơ và phân biệt với nhận dạng theo danh sách |
| NIST, [Face Recognition Vendor Test Part 3: Demographic Effects](https://nvlpubs.nist.gov/nistpubs/ir/2019/NIST.IR.8280.pdf), NISTIR 8280, 2019, báo cáo kỹ thuật | Phân tích lỗi theo nhóm tại cùng ngưỡng. Nhóm $C$ trong repo là thuộc tính hồ sơ, không đại diện cho nhân khẩu học |
| Fogliato, Patil và Perona, [Confidence Intervals for Error Rates in 1:1 Matching Tasks: Critical Statistical Analysis and Recommendations](https://pratikpatil.io/papers/confintv-errorrates-matching.pdf), IJCV 2024, bản tác giả | Phương sai phụ thuộc cặp, bootstrap theo người, độ bao phủ gần biên |
| Conti và Clémençon, [Assessing Uncertainty in Similarity Scoring: Performance & Fairness in Face Recognition](https://proceedings.iclr.cc/paper_files/paper/2024/file/8d2c36836fb0e7d78fe68762ff8b5f1e-Paper-Conference.pdf), ICLR 2024, kỷ yếu | Bất định ROC và ảnh hưởng của đường chéo khi lấy mẫu lại ảnh |
| You và cộng sự, [LVFace: Progressive Cluster Optimization for Large Vision Models in Face Recognition](https://openaccess.thecvf.com/content/ICCV2025/papers/You_LVFace_Progressive_Cluster_Optimization_for_Large_Vision_Models_in_Face_ICCV_2025_paper.pdf), ICCV 2025, kỷ yếu | Ứng viên bộ mã hóa mạnh thứ hai. Kết quả công bố không chuyển trực tiếp sang giao thức hai ảnh |
| Wu và cộng sự, [Goldilocks Test Sets for Face Verification](https://openaccess.thecvf.com/content/CVPR2026/papers/Wu_Goldilocks_Test_Sets_for_Face_Verification_CVPR_2026_paper.pdf), CVPR 2026, kỷ yếu | Hạn chế tái sử dụng ảnh, tách người giữa các phần đánh giá và phân biệt tập thử khó với lưu lượng thông thường |
| Lee và Park, [Decision-Threshold Transferability and Robustness in Masked Face Verification](https://doi.org/10.3390/s26227234), Sensors 26(22), 7234, 2026, tạp chí | Minh họa tách chất lượng phân biệt khỏi khả năng chuyển ngưỡng. Khác điều kiện ảnh và điểm vận hành với MS1MV2 |
| Ahmed và Imtiaz, [Beyond ROC-AUC: Operating-Point Performance Reporting for Biometric Verification](https://arxiv.org/abs/2606.20680), 2026, bản thảo arXiv | Đối chiếu lựa chọn điểm vận hành thay vì chỉ tóm tắt bằng EER hoặc AUC |
| Khazem, [Identities, Not Pairs: Distribution-Free False-Accept Control for Embedding-Based Verification](https://arxiv.org/abs/2610.35277), 2026, bản thảo arXiv v1 | Ý tưởng xếp hạng dưới giả định trao đổi danh tính. Mở rộng hình chữ nhật là lập luận riêng cho vai trò bất đối xứng |

**Kiểm tra cục bộ.** Đã đối chiếu mẫu số và tỷ lệ của 30 hàng `audit/decisions.csv`, tổng chênh lệch và lượt sửa/mất của 80 hàng `budget/groups.csv`, 80 hàng `profile/draws.csv`, 153 hàng theo seed, 51 hàng trung bình và 81 khoảng của cập nhật một bước. Lệnh sau chạy từ gốc `diffusion-researchs` bằng Python 3.12, NumPy 2.5.4 và PyTorch 2.10.0, đạt **107 kiểm thử**. Đây là kiểm tra mã và bảng công khai. Lệnh chấm lại dữ liệu riêng cần ảnh, trọng số và bộ nhớ đệm được mô tả tại [hướng dẫn tái tạo](../../robust/REPRODUCE.md).

~~~sh
python -B -m pytest -p no:cacheprovider -q \
  face/tests/test_axis_*.py face/tests/test_positive_eval.py \
  face/tests/test_transfer_trial.py face/tests/test_transfer_short.py \
  face/tests/test_verification_errors.py face/tests/test_attribution.py \
  face/tests/test_residual_eval.py face/tests/test_residual_benchmark.py
~~~
