# Độ nhạy khi thay vai trò của 204 người hiệu chuẩn

**Kết luận.** Trên CFP, chỉ đổi cách chia người hiệu chuẩn thành nhóm cung cấp truy vấn và nhóm cung cấp hồ sơ đã đủ làm biến động mạnh số lần nhận nhầm. Với CNN, điểm trung bình chuẩn hóa $M$ và mục tiêu $10^{-4}$, quy tắc xếp hạng trong ma trận mở rộng cho từ **17 đến 82 lần nhận nhầm** trên cùng 344.760 cặp khác người. Phần lớn mức giảm so với ngưỡng cố định ban đầu xuất hiện ngay khi siết ngưỡng hiệu chuẩn thêm một bậc. Chỉ phần còn lại đo được tác động của việc đưa hàng và cột của giao dịch vào quyết định.

Đây là kiểm tra **hậu nghiệm** trên cùng ảnh đã dùng cho [thí nghiệm hình chữ nhật](../results/v1/rectangle.csv) và [giới hạn theo hồ sơ](../results/v2/caps.csv). [Mã phân tích](../analysis/rosters.py) và [bảng 792 dòng](../results/v3/rosters.csv) chỉ báo kết quả gộp. Phần [cơ sở lý thuyết](frontier.md) giải thích điều kiện hoán đổi cần thiết để diễn giải một cận sai số.

## 1. Cái gì thay đổi và cái gì được giữ nguyên?

Dữ liệu có 100 người dành cho phần ước lượng ban đầu, 204 người hiệu chuẩn, 170 người đánh giá. Ba điểm được xét ở đây không cần ước lượng tham số từ 100 người đầu. Chỉ xét truy vấn nghiêng. Mỗi người đánh giá có bốn cách chọn hồ sơ gồm một ảnh thẳng và một ảnh nghiêng. Mỗi cách dùng ba ảnh nghiêng còn lại làm truy vấn. Tổng cộng có $4\times3\times170=2.040$ cặp cùng người và $2.040\times169=344.760$ cặp khác người. Với mỗi mô hình CNN hoặc ViT, giữ nguyên toàn bộ ảnh, vector, hồ sơ, phép ghép cặp và ba điểm $M$, $S=M-0{,}1C$, $F=S+D^2$. $C$ là cosine giữa hai ảnh đăng ký. Nếu $a,b$ là hai vector đăng ký đơn vị và $u$ là vector truy vấn, $D=u^\top(a-b)/\lVert a-b\rVert$.

Cách chia gốc mang số 0. Sáu hoán vị ngẫu nhiên của 204 người hiệu chuẩn, dùng NumPy với seed 18463, tạo sáu cặp cách chia 1–2, 3–4, …, 11–12. Mỗi cách lấy 102 người làm truy vấn và 102 người khác làm hồ sơ. Cách chẵn đổi hai vai cho cách lẻ liền trước. Cả sáu cặp đều dùng lại đúng 204 danh tính. Đây là 13 phép kiểm tra độ nhạy trên cùng dữ liệu. Chúng không phải 13 mẫu quần thể độc lập hay 13 lần lặp huấn luyện. Xem [hàm chia nhóm và tính điểm](../analysis/rosters.py#L15-L62) cùng [cách dựng cặp](../analysis/cfp.py).

## 2. Tách hiệu ứng của ngưỡng khỏi hiệu ứng của giao dịch

Mỗi lượt có ma trận hiệu chuẩn $A$ kích thước $102\times102$, chỉ gồm cặp khác người. Ký hiệu $s$ là điểm cặp đang xét, $q$ là 102 điểm truy vấn mới so với hồ sơ hiệu chuẩn, $e$ là 102 điểm truy vấn hiệu chuẩn so với hồ sơ mới. Gọi $N_X(s)$ là số phần tử của $X$ lớn hơn hoặc bằng $s$. Điểm cao hơn là tốt hơn. Tất cả ngưỡng dưới đây đều loại điểm bằng ranh giới.

| Nhãn CSV | Quy tắc chấp nhận | Ý nghĩa của đối chứng |
|---|---|---|
| `fixed` | $N_A(s)\le\lfloor10404\alpha\rfloor$ | Chọn ngưỡng thực nghiệm riêng từng lượt, như phiên bản đầu. |
| `pooled` | Dùng cùng công thức sau khi gộp 12 ma trận $A$ của cùng cách chia, tổng 124.848 điểm | Một ngưỡng cho đủ 12 lượt, giữ nguyên hai nhóm 102 người. |
| `pooled204` | Gộp mọi cặp khác người của cả 204 người trong 12 lượt, tổng 496.944 điểm | Mốc ngưỡng chuyển giao trong [bảng điểm v1](../results/v1/scores.csv). Không đổi khi phân vai nên chỉ lưu một lần ở nhóm 0. |
| `cal_rank` | $1+N_A(s)\le k$, với $k=\lfloor10609\alpha\rfloor$ | Giữ cùng hạng tối đa với ma trận mở rộng, bỏ hàng và cột mới. |
| `rect` | $1+N_A(s)+N_q(s)+N_e(s)\le k$ | Tính đúng hạng của giao dịch trong ma trận $103\times103$. |

Ở $10^{-4}$, `fixed` đòi hỏi vượt **điểm lớn thứ hai**, trong khi `cal_rank` đòi hỏi vượt **điểm lớn nhất**. Ở $10^{-3}$, hai mốc lần lượt là thứ 11 và thứ 10. Trên cả hai mức, tập chấp nhận của `rect` nằm trong tập của `cal_rank`, tiếp đó nằm trong tập của `fixed`. Vì vậy có thể tách chính xác số lượt bị loại thành hai phần. Bước thứ nhất chỉ đổi bậc, bước thứ hai thêm các điểm liên quan trực tiếp tới giao dịch. Dù dùng dữ liệu hiệu chuẩn khác nhau, cả `fixed` lẫn `pooled` đều cố định ngưỡng trước khi xét cặp đánh giá.

Một minh họa riêng, nếu mọi ô là các điểm độc lập cùng phân phối liên tục dưới giả thuyết khác người, ba xác suất nhận nhầm tại $10^{-4}$ lần lượt là $2/10405$, $1/10405$ và $1/10609$ cho `fixed`, `cal_rank` và `rect`. Quan hệ dùng chung người khiến giả thiết độc lập từng ô không phù hợp với CFP. Ví dụ chỉ giải thích vì sao chênh một bậc có thể lớn. Cận của `rect` dựa trên tính hoán đổi thích hợp của hàng và cột, yếu hơn giả thiết độc lập từng ô. Cận biên này không bảo đảm FMR cho mỗi lần phân vai sau khi đã khóa nhóm hiệu chuẩn.

## 3. Đếm tác động ở cùng điểm và cùng danh tính

### Cách chia gốc, CNN và điểm M

| Quy tắc | Đúng ở $10^{-4}$ | Nhầm ở $10^{-4}$ | Đúng ở $10^{-3}$ | Nhầm ở $10^{-3}$ |
|---|---:|---:|---:|---:|
| `fixed` | 2.000 | 87 | 2.009 | 416 |
| `cal_rank` | 1.980 | 44 | 2.009 | 387 |
| `rect` | 1.980 | 42 | 2.009 | 379 |
| `pooled` | 1.994 | 42 | 2.010 | 419 |
| `pooled204` | 1.994 | 48 | 2.010 | 376 |

Nguồn là [rosters.csv](../results/v3/rosters.csv), dòng 2–6 và 55–61. Ở $10^{-4}$, siết thêm một bậc bỏ 43 lượt nhầm và mất 20 lượt đúng. Thêm hàng và cột chỉ loại thêm hai lượt nhầm. Trên cách chia này, `pooled` nhận thêm 14 lượt đúng so với `rect` ở cùng 42 lượt nhầm. Việc tình cờ khớp số lượt nhầm không kéo dài qua mọi cách chia.

### Cả hai bộ mã hóa và cả ba điểm

Mỗi dòng sau cộng chênh lệch qua $2\times3\times13=78$ cấu hình. Các lần đếm lặp trên cùng giao dịch được giữ nguyên để mô tả kết quả của từng cấu hình. Tỷ lệ là tỷ số giữa hai tổng, không phải phần trăm người khác nhau được bảo vệ.

| Mục tiêu | Thay đổi | Nhầm bị loại | Đúng bị mất |
|---|---|---:|---:|
| $10^{-4}$ | `fixed` sang `cal_rank` | 3.007 | 640 |
| $10^{-4}$ | `cal_rank` sang `rect` | 136 | 45 |
| $10^{-3}$ | `fixed` sang `cal_rank` | 2.294 | 36 |
| $10^{-3}$ | `cal_rank` sang `rect` | 613 | 11 |

Ở $10^{-4}$, bước đổi bậc chiếm **95,67%** số lượt nhầm giảm đi và 93,43% số lượt đúng mất đi. Ở $10^{-3}$, các tỷ lệ tương ứng là 78,91% và 76,60%. Tác động còn lại của hàng và cột tập trung ở các hồ sơ có $C$ thấp. Trong 136 và 613 lượt nhầm giảm thêm, nhóm dưới ngưỡng phân vị 20% của $C$ hiệu chuẩn lần lượt chiếm 102 và 336. Nhóm này gồm 414/2.040 lượt hồ sơ ở CNN và 450/2.040 ở ViT. Tỷ lệ giảm cao ở một nhóm cần được đọc cùng số lỗi nền vốn đã tập trung ở nhóm đó.

## 4. Cùng số lỗi có thể là những lỗi khác nhau

Bảng dưới ghi nhỏ nhất đến lớn nhất của số lần nhận nhầm trên 13 cách phân vai cho $M$. Mỗi ô dùng cùng 344.760 cặp khác người. Số trong ngoặc là số cách có FMR quan sát cao hơn mục tiêu, tức vượt 34 hoặc 344 lần nhận nhầm tùy mức. Không nên diễn giải tỷ lệ số cách vượt đích như xác suất vi phạm trên một tập hiệu chuẩn mới.

| Mô hình và mục tiêu | `fixed` | `pooled` | `cal_rank` | `rect` |
|---|---:|---:|---:|---:|
| CNN $10^{-4}$ | 48–139 (13) | 34–95 (12) | 17–86 (11) | 17–82 (11) |
| ViT $10^{-4}$ | 50–77 (13) | 28–60 (12) | 21–52 (6) | 20–51 (6) |
| CNN $10^{-3}$ | 352–433 (13) | 329–431 (12) | 327–409 (9) | 323–400 (9) |
| ViT $10^{-3}$ | 269–399 (1) | 253–360 (1) | 258–346 (1) | 252–338 (0) |

Một ví dụ từ dòng 5 và 14 của [rosters.csv](../results/v3/rosters.csv) cho thấy tại sao cần ghi cả các quyết định thay đổi. Với CNN, $M$, $10^{-4}$, `rect` nhận nhầm 42 lần ở cả cách chia 0 lẫn 2. Tuy nhiên, **46 quyết định khác người đổi chiều**. Có 23 lỗi biến mất, 23 lỗi mới xuất hiện và chỉ 19 lỗi trùng nhau. Trong các cặp cùng người, 19 lượt được sửa và 8 lượt trước đó đúng nay bị bỏ, tăng ròng 11. Đây là đếm lượt so sánh, một người có thể xuất hiện nhiều lần.

Ở $10^{-3}$, quy tắc `intersect` yêu cầu hạng chung đạt chuẩn và điểm thử là cực đại duy nhất trong cột hồ sơ. `refill` thay hạng chung bằng hạng của cực đại cột giữa các cực đại cột để bù những vị trí trống. [Mã giới hạn cột](../analysis/caps.py#L13-L27) dùng từng ma trận tăng cường riêng cho từng giao dịch. So với `rect`, `refill` giảm lượt nhầm ở 60 cấu hình, tăng ở 16 và giữ nguyên ở 2. Lượt đúng giảm ở 42, tăng ở 12 và giữ nguyên ở 24. Chưa có lợi thế nhất quán về số nhận đúng. Ở $10^{-4}$, $k=1$ nên hạng chung đòi hỏi cực đại duy nhất của cả ma trận, tự thỏa giới hạn cột.

## 5. Hệ quả khi thiết kế phép kiểm chứng tiếp theo

* **Đối chứng cần giữ là `cal_rank`.** Chỉ so với ngưỡng phân vị thông thường có thể làm tác động của thông tin theo giao dịch trông lớn hơn thực tế. Cần báo cả số lượt đúng và nhầm bị loại ở từng bước.
* **Ngưỡng gộp là mốc thực dụng.** Cách `pooled` có cùng nguồn ảnh và cùng phân vai với `rect`, chỉ đổi cách sử dụng các lượt. Cách `pooled204` tận dụng nhiều tổ hợp ảnh hơn nhưng vẫn chỉ dựa trên 204 người. Cả hai cho phép dùng một ngưỡng cố định mà không cần so với các ảnh đối chứng khi vận hành. Việc gộp ảnh không tạo thêm danh tính độc lập.
* **Cần kiểm tra trên nhiều nhóm người hiệu chuẩn thực sự tách biệt**, giữ tập đánh giá chung để đo độ nhạy của từng quyết định, rồi đổi cả tập đánh giá và miền thu nhận để kiểm tra khả năng khái quát. Muốn công bố mức rủi ro sau khi khóa một kho, cần chứng minh hoặc ước lượng đại lượng có điều kiện tương ứng. Chọn cách phân vai có FMR thấp nhất trên 170 người đã xem sẽ đưa thông tin đánh giá vào quyết định.

### Kiểm tra khả năng tái lập

[Hàm `run(panel)`](../analysis/rosters.py#L80-L115) sử dụng cùng đối tượng dữ liệu đã chia của pilot. [Bộ kiểm thử](../tests/test_rosters.py) xác nhận hai vai tách biệt, thứ tự đảo cặp nhóm, hạng đúng khi dựng ma trận trực tiếp, quy ước điểm hòa, và kết quả so với hàm gốc trên dữ liệu giả. Đối chiếu độc lập với kết quả CFP gốc cho thấy 24 hàng của [rectangle.csv](../results/v1/rectangle.csv), 12 hàng ngưỡng chuyển giao của [scores.csv](../results/v1/scores.csv) và 18 hàng của [caps.csv](../results/v2/caps.csv) khớp các số đếm tương ứng ở cách chia 0.

Trong [rosters.csv](../results/v3/rosters.csv), cột `rule=fixed` chỉ tên quy tắc. Hai cột số `fixed` và `lost` lần lượt đếm lượt cùng người được sửa và bị mất so với **chính quy tắc đó ở cách chia 0**. `changed_fa` đếm tổng số lượt khác người đổi quyết định theo cả hai chiều. Đã kiểm tra các mẫu số, tỷ lệ và tính nhất quán của chênh lệch gộp trên cả 792 hàng. Không dùng kết quả này để chọn mô hình hoặc ngưỡng.


## 6. Phản ví dụ tính được chính xác khi điểm phụ thuộc người

**Mục đích.** Có thể đồng thời giảm rất nhiều lượt nhận nhầm, gần như loại bỏ một nhóm truy vấn cùng người và vẫn thỏa điều kiện hoán đổi của mô hình. Ví dụ sau là dẫn xuất trên phân phối giả định, độc lập với CFP. Các hằng số được chọn để kiểm tra giới hạn của lập luận. Mục [cận rủi ro](risk_limits.md) xét lớp mô hình rộng hơn. Ví dụ ở đây không chứng minh xác suất vi phạm lớn nhất trong lớp đó. Từ đó không ước lượng được mức độ phổ biến của cơ chế này trên dữ liệu thật.

### 6.1. Cùng một luật khác người, hai ngưỡng cực đại

Giả sử mỗi người có hai biến độc lập $X,Y$ phân phối đều trên $[0,1]$. Các danh tính độc lập. Với hai người khác nhau, điểm là $S_{ij}=X_i+\varepsilon Y_j$, trong đó $\varepsilon=10^{-6}$. $X_i$ là xu hướng một truy vấn cho điểm cao với nhiều hồ sơ. Hàng và cột hoán đổi được riêng rẽ khi hai tập người rời nhau. Các ô trong cùng hàng vẫn phụ thuộc rất mạnh. Đây là mô hình của điểm bất đối xứng giữa truy vấn và hồ sơ, không giả định chúng là hai ảnh có vai trò giống nhau.

Cho $m=n=102$, $A=\max_i X_i$ và $B=\max_j Y_j$ trên hai nhóm hiệu chuẩn. Điểm cực đại bên ngoài là $A+\varepsilon B$. Với giao dịch khác người mới $(X,Y)$, có hai quy tắc.

* `cal_rank` chấp nhận nếu $X+\varepsilon Y>A+\varepsilon B$. Với mỗi nhóm hiệu chuẩn đã khóa, FMR cách $1-A$ nhiều nhất $\varepsilon$, vì ngưỡng trên $X$ chỉ dịch tối đa $\varepsilon$. FMR biên nằm trong $1/103\pm10^{-6}$, xấp xỉ **9.709 lần trên một triệu**.
* `rect` chấp nhận nếu và chỉ nếu $X>A$ và $Y>B$. Thật vậy, để thắng trong hàng của chính nó, giao dịch phải có $Y>B$. Thắng trong cột của nó buộc $X>A$. Hai điều kiện này đồng thời đủ để thắng toàn bộ ma trận. FMR sau khi khóa nhóm là $(1-A)(1-B)$. Lấy trung bình qua nhóm cho đúng **$1/103^2$, tức 94,26 lần trên một triệu**.

Số ô khác người của hai nhóm hiệu chuẩn là 10.404 nhưng chỉ 102 biến $X$ quyết định hầu như toàn bộ thang điểm. Ở cực hạn này, đưa giao dịch vào ma trận giảm FMR khoảng 103 lần so với ngưỡng cực đại bên ngoài. Đây là đối trọng với kết quả thực nghiệm ở mục 3, nơi phần đóng góp của hàng và cột nhỏ.

### 6.2. Xác suất vi phạm khi khóa nhóm

Đặt $U=1-A,\ V=1-B$. Hai biến độc lập có phân phối Beta$(1,102)$. Với quy tắc `rect`, xác suất lấy phải nhóm hiệu chuẩn khiến FMR sau khi khóa vượt $a$ là

$$
\Pr(UV>a)
=\int_a^1 102(1-u)^{101}\left(1-\frac{a}{u}\right)^{102}\,du.
$$

Tại $a=10^{-4}$, giá trị là **0,26798486**. Với `cal_rank`, xác suất tương ứng nằm giữa $(1-a-\varepsilon)^{102}$ và $(1-a+\varepsilon)^{102}$, khoảng 98,98%–99,00%. Như vậy, ngay trong mô hình thuận lợi cho `rect`, một yêu cầu kiểu PAC rằng ít nhất 95% lần rút nhóm phải thỏa FMR $10^{-4}$ vẫn thất bại. Đại lượng này khác tỷ lệ cách chia vượt đích ở mục 4, nơi mọi cách chia dùng lại cùng 204 người.

Giá trị tích phân được tính bằng khai triển hai lũy thừa với độ chính xác thập phân 110 chữ số. Công thức hữu hạn để kiểm tra là

$$
102\sum_{i=0}^{101}\sum_{j=0}^{102}(-1)^{i+j}
\binom{101}{i}\binom{102}{j}a^j L(i-j+1),\qquad
L(r)=
\begin{cases}
(1-a^r)/r & r\ne 0,\\
-\log a & r=0.
\end{cases}
$$

Tích phân số độc lập theo quy tắc hình thang với 5.000 điểm cách đều trên trục log cho 0,26798501.

### 6.3. Lợi ích trung bình và chi phí cho truy vấn hiếm ở cùng FMR

Giữ nguyên phân phối hai đầu. Để mô phỏng giao dịch cùng người, đặt điểm quan sát bằng $T=t$ nếu $X\le t$, và $T=X+0{,}95\varepsilon$ nếu $X>t$, với $t=0{,}999$. Đây là luật sinh điểm theo loại giao dịch. Mỗi quy tắc ra quyết định chỉ thấy các điểm số, không được biết loại giao dịch. Nhóm hiếm chiếm 0,1% truy vấn. Mỗi lượt đúng của nhóm này vẫn đánh bại 95% hồ sơ sai so với chính truy vấn đó. Tuy nhiên, xác suất thắng đồng thời cả 102 hồ sơ độc lập chỉ là $0{,}95^{102}\approx0{,}005343$.

Để đối chiếu công bằng về FMR biên, bổ sung một ngưỡng cố định biết trước phân phối khác người. Với $\alpha_*=1/103^2$, đặt $\tau=1-\alpha_*+\varepsilon/2$. Do $\varepsilon<\tau<1$, tích phân theo $Y$ cho $\Pr(X+\varepsilon Y>\tau)=1-\tau+\varepsilon/2=\alpha_*$. Đây là ngưỡng lý tưởng trong họ quy tắc dùng duy nhất điểm thô và một ngưỡng chung.

| Quy tắc | FMR biên trên triệu | TAR nhóm thường | TAR nhóm hiếm |
|---|---:|---:|---:|
| Cực đại hiệu chuẩn `cal_rank` | xấp xỉ 9.709 | 90,29–90,30% | xấp xỉ 95,07% |
| Hạng nhất `rect` | 94,26 | 90,29–90,30% | 0,508% |
| Ngưỡng cố định biết phân phối | 94,26 | 0% | 9,471% |

**Cách tính.** Trên nhóm thường, $A<t-\varepsilon$ đủ cho `cal_rank` nhận đúng. Với `rect`, thêm $X<t-\varepsilon$ là đủ. Cả hai đều cần $A<t$. Do đó TAR của `rect` nằm trong $[(t-\varepsilon)^{103}/t,\ t^{102}]$. Trên nhóm hiếm, đặt $h=E[X^{102}\mid X>t]=(1-t^{103})/[103(1-t)]$. Điều kiện cực đại bên ngoài dịch mốc $X$ tối đa $\varepsilon$, nên TAR của `cal_rank` cách $h$ không quá $102\varepsilon$. Với `rect`, phải có $B<0{,}95$ và $A<X+\varepsilon(0{,}95-\max(B,Y))$. Hai điều kiện này cho TAR trong $0{,}95^{102}(h\pm102\varepsilon)$. Ngưỡng cố định loại mọi điểm thường vì $t<\tau$, còn TAR nhóm hiếm là $(\alpha_*+0{,}45\varepsilon)/(1-t)$.

Ở cùng FMR biên, `rect` hơn ngưỡng cố định khoảng 90 điểm phần trăm TAR trên nhóm thường, nhưng kém gần 9 điểm trên nhóm hiếm. Đối chiếu với `cal_rank` cho thấy mức mất lớn hơn nữa nếu chấp nhận đánh đổi FMR. Lợi ích lớn trên nhóm thường xuất phát từ cách đặt điểm thật gần như hằng số bên dưới ngưỡng lý tưởng toàn cục và thường cao hơn cực đại của nhóm đối chứng. Thay luật điểm thật có thể đảo kết luận về lợi ích. Một phép thử trên dữ liệu thật vì thế cần báo riêng nhóm truy vấn có điểm nền cao, chẳng hạn xác định trước trên một kho đối chứng khác với kho dùng để tính hạng.

### 6.4. Gộp các lượt có cùng danh tính

Nếu lấy lại đúng $X_i,Y_j$ ở 12 lượt, cực đại của 12 ma trận trùng hệt cực đại của một ma trận. Số điểm đã tăng 12 lần nhưng xác suất đuôi ở mục 6.1 giữ nguyên. Trong mô hình này, nếu gộp cả 12 lượt trùng nhau bằng `pooled` tại $10^{-4}$, thứ hạng bị loại đầu tiên là 13 trên 124.848 điểm. Do mỗi điểm lặp 12 lần, ngưỡng thực ra là điểm cao thứ hai của ma trận ban đầu. Điều này cho thấy gộp mọi lượt không tự giải quyết phụ thuộc.

Lặp ảnh hoặc lặp người trong **cùng một vai trò** khác với trùng danh tính **giữa hai vai trò**. Nếu một danh tính hiệu chuẩn xuất hiện ở cả hai phía và cặp cùng người lọt vào tập điểm khác người, công thức cực đại $A+\varepsilon B$ có thể sai. Nếu người thử trùng một người hiệu chuẩn, hàng hoặc cột bổ sung cũng có thể chứa một điểm cùng người. Khi đó phải kiểm tra lại giả thiết của phép xếp hạng. Đây là điều kiện cần kiểm toán trong các thử nghiệm mới, chưa có bằng chứng từ CSV rằng hiện tượng ấy đã xảy ra trên CFP.
