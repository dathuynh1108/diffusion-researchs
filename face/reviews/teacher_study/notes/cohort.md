# Khi nào nên dùng ảnh tham chiếu để thay đổi quyết định xác minh?

**Kết luận chính.** Với bộ mã hóa ArcFace cố định trên DigiFace, đối chiếu hai ảnh qua cùng một kho phụ cải thiện khả năng phân biệt khi kho chứa nhiều ảnh của đúng người. Việc lựa chọn lúc nào sử dụng kho có ảnh hưởng lớn. Phần tăng thêm do đi qua một cạnh giữa hai ảnh tham chiếu nhỏ hơn nhiều. Có hai giới hạn thực nghiệm rõ rệt. Cổng chọn có thể đưa các cặp dễ nhầm vào đúng nhánh kém tin cậy nhất. Khi chuyển sang ảnh thật, cổng cũng có thể loại gần hết các cặp có khả năng hưởng lợi.

Các đường dẫn dưới đây tính từ `face/` trong [diffusion-researchs, phiên bản 7741fb8](https://github.com/dathuynh1108/diffusion-researchs/tree/7741fb8ec7dd2406cbb14daf4178d6f85c94385b/face). Số sau tên tệp là dòng, tính cả tiêu đề CSV. Phép kiểm tra độc lập dùng mã nguồn và bảng công bố. Ảnh, vector riêng và trọng số của các lượt chạy gốc không có trong bản sao này.

## 1. Thông tin nào được phép dùng khi ra quyết định?

Có ba bài toán có thể bị nhầm lẫn ở đây.

* **Xác minh hai ảnh độc lập.** Với vector đơn vị $q_i,q_j$, điểm gốc là $s_{ij}=q_i^\top q_j$. Mọi thông tin bổ sung chỉ có trong huấn luyện phải thể hiện được qua hai vector này.
* **Xác minh 1:1 có kho phụ.** Vẫn là cùng một cặp ảnh và cùng nhãn đúng. Một tập ảnh tham chiếu $R$ có thể chứa ảnh khác của một hoặc cả hai người. Chương trình dựng kho dùng nhãn để thực hiện thí nghiệm. Hàm tính điểm chỉ nhận vector. *Covered* có tám ảnh khác cho mỗi danh tính truy vấn, *Half* có cho một nửa số danh tính, *External* chỉ có ảnh người ngoài. Kích thước kho luôn là 640 ảnh. Cùng một thuật toán ở ba điều kiện này nhận lượng thông tin về người cần xác minh rất khác nhau.
* **Nhận dạng 1:N trong tập mở.** Hệ thống tìm một danh tính trong danh sách đăng ký và có thể từ chối toàn bộ danh sách. Một lần tìm kiếm có nhiều cơ hội nhầm. Tỷ lệ nhận nhầm trên từng cặp trong thí nghiệm 1:1 không ước lượng trực tiếp tỷ lệ xác định nhầm trên mỗi lượt tìm kiếm.

Trong bài toán thứ hai, một kiểm tra bổ sung là ảnh của các lượt xác minh khác có được đồng thời đưa vào phép tính hay không. Quy tắc theo lô và quy tắc chỉ dùng kho tĩnh dẫn tới hai yêu cầu vận hành khác nhau. Xem `studies/routing_replication.py:83–110`, `studies/path_audit.py:43–64` và `reviews/ROUTING_REPLICATION.md:5–15`.

### Cạnh thứ ba mang thêm gì?

Ma trận $W$ nối từng truy vấn tới 30 ảnh tham chiếu gần nhất, với trọng số $\exp(s/0{,}07)$. Ma trận $G$ nối các ảnh tham chiếu theo cùng quy tắc, bỏ tự nối và lấy giá trị lớn hơn giữa hai chiều. Đặt $d_i=\sum_r W_{ir}$, $a_i=W_{i:}/d_i$ và $z_i=W_{i:}R$. Các điểm đem so là

$$
\begin{aligned}
C(i,j)&=\frac{z_i z_j^\top}{\lVert z_i\rVert\lVert z_j\rVert},\\
H_{2,s}(i,j)&=\sqrt{d_i d_j}\,a_iD^{-1}a_j^\top,\\
B_3(i,j)&=a_iD^{-1}GD^{-1}a_j^\top,\\
H_{3,s}(i,j)&=\sqrt{d_i d_j}\,B_3(i,j),\qquad
H_3(i,j)=d_j B_3(i,j).
\end{aligned}
$$

$C$ so sánh hai trọng tâm có trọng số. $H_{2,s}$ cộng bằng chứng từ **cùng ảnh tham chiếu**, còn $H_{3,s}$ cộng bằng chứng từ **hai ảnh tham chiếu có kết nối**. Ngay cả $H_{2,s}$ vẫn dùng bậc của đồ thị tham chiếu trong $D$. Vì thế so sánh H3 với H2 ở đây kiểm tra giá trị của việc đi qua một cạnh, khi đã cho cả hai cách dùng thông tin bậc. Trọng tâm cũng đã khai thác hình học của kho qua $RR^\top$. Xem `studies/connectivity.py:7–9,59–75`, `studies/path_audit.py:43–88` và `studies/routing_depth.py:15–28`.

* Bản **theo lô** dùng $D=\operatorname{diag}(G\mathbf 1+W^\top\mathbf 1)$. Cả 960 truy vấn đóng góp vào mẫu số, kể cả ảnh bị loại ở cổng. Điểm của cặp cố định có thể thay đổi khi thêm người khác vào lô.
* Bản **tĩnh** dùng $D=\operatorname{diag}(G\mathbf 1)$. Chỉ cần cặp ảnh và kho cố định. Việc đổi mẫu số cũng đổi trọng số tương đối của các tham chiếu, nên chênh lệch giữa hai bản không tách riêng được tác động của từng truy vấn ngoài cặp.

## 2. Tại sao một thứ hạng tốt có thể đi cùng xác minh kém?

### Thống kê từng ảnh đã giải thích một phần kết quả

Với mỗi ảnh, tính trung bình $\mu_i$ và độ lệch chuẩn tổng thể $\sigma_i$ của dãy cosine đến kho. S-norm lấy trung bình hai số chuẩn hóa $(s_{ij}-\mu_i)/\sigma_i$ và $(s_{ij}-\mu_j)/\sigma_j$. AS-norm giữ 30 điểm cao nhất riêng cho từng ảnh trước phép chuẩn hóa. Hai cách này không tính cạnh giữa các tham chiếu. Trong Covered, tối đa 8 trong 30 điểm có thể là ảnh của chính người đó. Khi ấy phân phối nền trộn cả ảnh cùng người và khác người. Chỉ External cho phép diễn giải kho là tập đối chứng khác danh tính. Xem `studies/cohort_check.py:16–39` và `reviews/cohort.md:17–23`.

| Quy tắc | Xếp đúng khi gần hòa, Covered | TAR / FAR, Covered | Xếp đúng khi gần hòa, External | TAR / FAR, External |
|---|---:|---:|---:|---:|
| Cosine | 51,04% | 87,31% / 0,10180% | 51,04% | 87,31% / 0,10180% |
| S-norm | 72,35% | 89,73% / 0,10564% | 55,39% | 86,79% / 0,09402% |
| AS-norm | 64,01% | 91,32% / 0,09734% | 55,28% | 85,46% / 0,10280% |
| Trọng tâm | 91,96% | 94,59% / 0,09977% | 56,82% | 22,63% / 0,07632% |
| H3 đối xứng | 92,80% | 95,15% / 0,08958% | 54,95% | 6,91% / 0,09394% |

DigiFace phần 4, A0 seed 43, chưa áp dụng cổng. Cột xếp hạng là trung bình đều của 25 nhóm trên 23.944 bộ ba có chênh lệch cosine dưới 0,005. Ngưỡng xác minh từng quy tắc và từng loại kho được đặt trên 12 nhóm đầu, sau đó tính TAR và FAR trên toàn bộ các cặp ở 13 nhóm sau. FAR đạt được khác nhau. Nguồn số liệu là `reviews/cohort.csv:2–9` và `reviews/intervention/paths/summary.csv:2–5`.

Việc chọn bộ ba yêu cầu biết nhãn và điểm cosine gốc. Trong 12.134 bộ ba ở phần đánh giá, chỉ 34 có điểm của hai ứng viên nằm hai phía ngưỡng cosine. Chọn ứng viên có mật độ thấp hơn, bỏ qua ảnh neo sau bước chọn mẫu, vẫn đúng 80,38% trên tập gần hòa Covered. Đây là dấu hiệu mạnh của thiên lệch chọn mẫu. Trên tập lấy đối xứng hai phía trong khoảng 0,001, cosine đúng 50% do cách dựng tập, còn AS-norm chỉ đúng 41,73% dù TAR của nó cao hơn ở bảng trên. Xem `studies/connectivity.py:23–56`, `reviews/statistics.md:15–29` và `reviews/cohort.csv:2–4`.

### Giữ nguyên ba ảnh, thay đúng một người trong kho

Ở phần 2, mỗi danh tính đủ điều kiện đóng góp một bộ ba chọn ngẫu nhiên, tổng cộng 536 trên 800 danh tính truy vấn. Mỗi lần giữ 78 danh tính nền. Vị trí thứ nhất chứa người đúng hoặc một người ngoài. Vị trí thứ hai chứa tám ảnh người ngoài đối chứng hoặc tám ảnh người đang bị nhầm. Tất cả liên kết được tính lại. Bảng dưới lấy trung bình đều của 10 nhóm từ `reviews/intervention/disjoint/support.csv:2–101`. Mũi tên chỉ thay vị trí thứ hai. Xem `studies/support_swap.py:26–66,80–139`.

| Quy tắc | Vắng người đúng | Có người đúng |
|---|---:|---:|
| Cosine | 52,39 → 52,39% | 52,39 → 52,39% |
| H3 có hướng | 48,69 → 7,44% | 96,98 → 86,94% |
| H3 đối xứng | 49,40 → 11,95% | 94,36 → 94,87% |
| $B_3$, bỏ hệ số ứng viên | 52,47 → 28,68% | 82,66 → 96,02% |
| Trọng tâm | 54,97 → 36,28% | 79,86 → 97,83% |
| Trừ mật độ hai đầu theo công thức `local_scaling` | 59,81 → 99,06% | 14,66 → 82,43% |

Khi thiếu người đúng, bỏ $d_j$ giảm tổn hại từ 41,25 xuống 23,79 điểm phần trăm. Cả ba kiểm định một phía đã hoạch định về mức hại ban đầu, phần giảm và phần còn lại đều có $p_{Holm}=0{,}00293$ trên 10 nhóm. Các hàng khác chỉ có tính mô tả. Đặc biệt, công thức $2s_{ij}-\bar s_{i,30}-\bar s_{j,30}$ gần như luôn thắng khi chỉ người sai được đại diện, nhưng thua nặng trong tình huống ngược lại. Cả ưu tiên và phạt ứng viên có nhiều ảnh giống đều có thể dẫn đến sai lệch. Xem `reviews/intervention/disjoint/primary.csv:2–4`, `studies/support_replication.py:66–108`.

Điểm $B_3$ cho thấy rủi ro khi đem ngưỡng từ Covered sang External. Trên cùng 9.100.800 cặp khác người ở phần 2, ngưỡng Covered cho TAR 92,33% và **FAR 18,65%**. Với ngưỡng External học riêng ở phần 4, TAR còn 5,71% và FAR 0,0904%. Cả hai đều dùng kho ở mọi cặp. Đây là ví dụ mà điều chỉnh thang điểm và khả năng phân biệt phải được kiểm tra riêng. Nguồn là `reviews/intervention/disjoint/rates.csv:6,22–23`.

### Những đối chứng nào bác bỏ giải thích đơn giản?

1. **Đổi kết nối và giữ bậc.** Phép đổi cạnh rồi cân bằng lại giữ bậc nhị phân, tổng trọng số ở mỗi nút và mẫu số khi chấm điểm. Xếp đúng của H4 chuẩn hóa đường chéo giảm từ 93,46% xuống 80,91%, TAR từ 93,13% xuống 75,32%. Với H3 đối xứng, TAR từ 95,15% xuống 0,12%. Cách sắp xếp cạnh có ý nghĩa đối với hai điểm này. Tuy vậy, chỉ 16.392/281.111 cạnh gốc còn hiện diện và 137.654 trọng số đã đổi ít nhất mười lần khi cân bằng. Mỗi nhóm chỉ có một đồ thị tráo. Đây là can thiệp mạnh, chưa ước lượng được độ biến thiên qua các lần tráo hay ưu thế trước H2. Xem `studies/topology_check.py:26–88`, `reviews/topology.csv:2–376,381–382,389–390` và `reviews/topology.md:26–30`.
2. **Mô phỏng không có tư thế.** Với một tâm Gaussian mỗi danh tính cộng nhiễu độc lập từng ảnh, tương quan trước chuẩn hóa 0,45, H3 xếp đúng 96,44% ở Covered và 50,23% ở External. Chỉ cần nhiều quan sát có chung thành phần danh tính đã có thể sinh ra hiệu ứng. Từ kết quả đó chưa suy ra mô hình khử được tư thế, ánh sáng hay phụ kiện. Đây là kết quả mô phỏng trong kho mã, `reviews/null.md:5–15,21–37`.
3. **Đổi bộ mã hóa đã huấn luyện.** Trên hai kho bổ sung cho nhau, H3 có hướng đổi lựa chọn theo bên có ảnh trong 10.617/12.981, 9.977/12.059 và 11.394/13.944 bộ ba tương ứng seed 42, 43, 44. H3 đối xứng chưa có cổng đạt TAR Covered 94,28%, 95,15%, 94,10%, nhưng ở Half chỉ còn 47,31%, 47,61%, 47,28%. Ba checkpoint A0 dùng lại cùng danh tính. Tập gần hòa thay đổi theo mô hình và môi trường huấn luyện cũng khác. Bằng chứng này xác nhận độ nhạy với kho trên nhiều lần huấn luyện cùng kiến trúc. Chưa có phép lặp độc lập của **lợi ích sau cổng** trên kiến trúc thứ hai. Xem `reviews/replication/seed42.csv:2–5`, `reviews/intervention/paths/summary.csv:2–5`, `reviews/replication/seed44.csv:2–5` và `reviews/replication/README.md:20–26`.

## 3. Phép lặp có cổng trên 1.600 danh tính mới

Phần 5 chia ngẫu nhiên 1.600 danh tính thành 10 nhóm rời nhau. **800 người cung cấp truy vấn**, 800 còn lại là người ngoài có thể được đưa vào kho. Mỗi nhóm có 80 × 12 ảnh truy vấn. Tổng số phép so sánh có hướng là 105.600 cùng người và 9.100.800 khác người ở mỗi điều kiện. Hai chiều của một điểm đối xứng lặp cùng quyết định. Mã kiểm tra các mã danh tính và điểm ảnh RGB giải mã không trùng với 8.000 danh tính trước. Kiểm tra này không phát hiện ảnh gần trùng hay hai nhãn cho cùng một người. Xem `studies/routing_data.py:22–64,83–100`, `reviews/routing/cpu/metadata.json:10–26` và `studies/routing_replication.py:83–100`.

Cổng chọn ảnh nếu **cosine lớn thứ hai** tới kho đạt 0,5254714. Ngưỡng lấy từ kho toàn người ngoài ở phần 4, cho qua 115/11.520 ảnh. Chỉ khi cả hai ảnh qua cổng mới thay quyết định cosine bằng quyết định dựa trên kho. Hai ảnh tham chiếu gần nhất có thể thuộc hai người khác nhau hoặc cùng một lần chụp. Do đó cổng chỉ đo bằng chứng gián tiếp về sự hiện diện của người cần tìm. Xem `studies/routing.py:19–42,63–95`, `reviews/routing/discovery.csv:1–2`.

### Kết quả theo hai cách đặt ngưỡng

* **Ngưỡng khóa** dùng các ngưỡng đã chọn ở Covered phần 4 trước khi áp dụng cổng. Mục tiêu FAR 0,1% của một nhánh riêng không tự động được duy trì khi trộn hai nhánh.
* **Cùng số nhận nhầm** giữ nguyên mọi quyết định ngoài cổng, rồi dùng nhãn các cặp khác người qua cổng trong từng nhóm đánh giá để khớp số nhận nhầm của cosine. Mã loại toàn bộ trường hợp hòa tại ranh giới. Quy tắc cho phép dùng ít hơn ngân sách, nhưng các hàng dưới thực tế đều khớp đúng 9.336 lần nhận nhầm cộng trên 10 nhóm. Đây là một điểm ROC có điều kiện trên từng nhóm, không có một ngưỡng chung có thể triển khai từ phép so này. Xem `studies/routing_replication.py:23–51,101–124`.

| Quy tắc | Covered, TAR / FAR khóa | Covered, TAR cùng số nhầm | Half, TAR / FAR khóa | Half, TAR cùng số nhầm |
|---|---:|---:|---:|---:|
| Cosine | 88,485 / 0,10258% | 88,485% | 88,485 / 0,10258% | 88,485% |
| Trọng tâm | 91,157 / 0,06646% | 91,528% | 89,782 / 0,09949% | 89,763% |
| H2 đối xứng theo lô | 91,867 / 0,06516% | 92,201% | 90,193 / 0,09658% | 90,333% |
| H3 đối xứng theo lô | 92,159 / 0,08103% | 92,316% | 90,366 / 0,10283% | 90,383% |
| H2 tĩnh | 91,708 / 0,05905% | 92,167% | 90,091 / 0,09430% | 90,278% |
| H3 tĩnh | 92,178 / 0,06824% | 92,424% | 90,350 / 0,09707% | 90,424% |

Nguồn là `reviews/routing/depth/rates.csv:2–7,14–19`. Với Half ở ngưỡng khóa, H3 theo lô nhận thêm 1.986 cặp đúng và 22 cặp sai so với cosine. So với H2 theo lô, H3 nhận thêm 182 cặp đúng và **568 cặp sai**. Khi cùng số nhận nhầm, chênh lệch H3 so với H2 chỉ còn 52 cặp có hướng, tương đương 26 cặp không phân biệt chiều.

### Độ bất định tính lại từ CSV

Bốn phép so đầu có trong kế hoạch `reviews/ROUTING_REPLICATION.md:11–15`, commit `f64545b`. Cả bốn cùng đạt 10/10 nhóm theo chiều dự kiến, $p=1/1024$ một phía, $p_{Holm}=0{,}00390625$ theo `reviews/routing/cpu/primary.csv:2–5`. Các phép so độ sâu có trong commit kết quả `8836cd1` và được mô tả là hậu kiểm. Các khoảng dưới đây được tính thêm trong lần rà soát, theo chênh lệch TAR tại **cùng số nhận nhầm**, đơn vị điểm phần trăm.

| Phép so | Kho | Chênh lệch | Khoảng bootstrap 95% | Tăng / hòa / giảm |
|---|---|---:|---:|---:|
| H3 theo lô trừ cosine | Covered | +3,831 | [3,438 đến 4,271] | 10 / 0 / 0 |
| H3 theo lô trừ trọng tâm | Covered | +0,788 | [0,508 đến 1,108] | 10 / 0 / 0 |
| H3 theo lô trừ cosine | Half | +1,898 | [1,631 đến 2,191] | 10 / 0 / 0 |
| H3 theo lô trừ trọng tâm | Half | +0,619 | [0,303 đến 0,973] | 10 / 0 / 0 |
| H3 theo lô trừ H2 theo lô | Covered | +0,116 | [0,055 đến 0,186] | 9 / 1 / 0 |
| H3 theo lô trừ H2 theo lô | Half | +0,049 | [0,011 đến 0,089] | 6 / 1 / 3 |
| H3 tĩnh trừ H2 tĩnh | Covered | +0,258 | [0,146 đến 0,366] | 9 / 0 / 1 |
| H3 tĩnh trừ H2 tĩnh | Half | +0,146 | [0,059 đến 0,261] | 8 / 1 / 1 |

Cách tính có thể tái lập trực tiếp từ `reviews/routing/{cpu,cuda,depth}/panels.csv:2–181`. Đã đối chiếu 540 dòng theo nhóm với 54 dòng trong ba tệp `reviews/routing/{cpu,cuda,depth}/rates.csv:2–19`, gồm các tổng đếm, số nhận nhầm khớp từng nhóm, và đẳng thức số nhận mới trừ số bị mất bằng chênh lệch với cosine ở ngưỡng khóa. Các dòng cosine, trọng tâm, H3 đối xứng chung giữa CPU và bảng độ sâu trùng khớp. CUDA dùng cùng người và checkpoint, khớp ở 9.334 lần nhận nhầm và lặp chiều của cả bốn phép so. Xem `reviews/routing/cuda/rates.csv:2–5,14–17` và `reviews/routing/cuda/primary.csv:2–5`.

Với $d_b$ là hiệu số chấp nhận đúng có hướng giữa hai quy tắc trong nhóm $b$, lấy lại 10 nhóm có hoàn lại và ghép hai phương pháp trong mỗi lần rút. Lập bảng tần số nguyên $h(k)=\#\{b:d_b=k\}$. Tích chập 10 bản sao của $h$ thành $h^{*10}$ cho phân phối tổng trên $10^{10}$ dãy rút có thứ tự. Lấy phân vị trái 2,5% và 97,5%, nhân $100/105600$. Đây là phân phối bootstrap tính đầy đủ, **không** phải bảo đảm bao phủ chính xác 95% trên quần thể. Chỉ có 10 nhóm gốc, không lấy lại tập hiệu chuẩn, không lấy lại seed huấn luyện, không điều chỉnh các khoảng cho nhiều phép so. Kiểm định dấu đánh giá chiều, còn khoảng trên tóm tắt độ lớn trung bình. Chẳng hạn với Half, H3 trừ H2 theo lô có dãy $18,-2,8,8,-2,-2,0,12,10,2$. Tổng dương phần lớn nhờ vài nhóm tăng nhiều, mặc dù ba nhóm giảm.

**Diễn giải.** H2 theo lô đã đạt 3.924 trong 4.046 lượt tăng ròng của H3 so với cosine ở Covered và 1.952 trong 2.004 ở Half, tức khoảng 97% về độ lớn ở cả hai điều kiện. Đây là tỷ lệ giữa hai chênh lệch ròng. Không có dữ liệu từng cặp để kết luận H2 và H3 cứu đúng cùng các cặp đó. Chênh lệch nhỏ còn lại đáng kiểm tra trên người mới với cùng phép chuẩn hóa, thay vì gán toàn bộ mức tăng cho khuếch tán nhiều bước.

### Sai số ẩn trong nhóm nhỏ qua cổng

Ở External, 97/9.600 ảnh qua cổng. Hai ảnh cùng người có thể cùng gần một người ngoài. Nếu nhân độc lập hai tỷ lệ đơn ảnh, dự kiến chỉ $105600(97/9600)^2=10{,}78$ cặp cùng người được định tuyến. Quan sát là **290 cặp**, gấp 26,9 lần. Ngay cả khi cố định đúng số ảnh qua cổng $m_b$ từng nhóm rồi phân ngẫu nhiên vào 960 vị trí, kỳ vọng cũng chỉ là $\sum_b m_b(m_b-1)11/959=11{,}15$. Đây là đối chứng mô tả sự tập trung theo danh tính, không phải bằng chứng về một nguyên nhân hình ảnh cụ thể. Có thêm 682 cặp khác người qua cổng. Xem `reviews/routing/depth/panels.csv:8–13` và các khối External cách nhau 18 dòng.

Với $E$ là biến cố cả hai ảnh qua cổng và $Y=1$ là cùng người, do các quyết định còn lại giữ nguyên nên

$$
\Delta\mathrm{TAR}
=\Pr(E\mid Y=1)\,\big[\mathrm{TAR}_{\text{kho}\mid E}-\mathrm{TAR}_{\text{cosine}\mid E}\big].
$$

Tương tự với FAR khi $Y=0$. **H3 tĩnh** ở ngưỡng khóa lấy lại 4 và làm mất 168 trên 290 cặp cùng người ấy. Chênh lệch có điều kiện là $-164/290=-56{,}55$ điểm phần trăm. Trên toàn bộ 105.600 cặp, mức giảm chỉ 0,155 điểm, khoảng bootstrap theo nhóm từ −0,254 đến −0,068 điểm. Cả 10 nhóm đều giảm. Số nhận nhầm giảm ròng 4. **H3 theo lô** trên cùng các cặp lấy lại 4, không làm mất cặp đúng nào và thêm 2 nhận nhầm. Tại cùng ngân sách ROC, cả hai báo 88,489% TAR. Vì thế rủi ro này thuộc cấu hình **tĩnh và ngưỡng đã chuyển**, không nên gán chung cho mọi H3. Xem `reviews/routing/depth/rates.csv:8–13`. Không có nhãn từng cặp trong CSV để xác định chính xác bao nhiêu người chịu phần lớn tổn thất.

## 4. Chuyển miền và chuyển tín hiệu vào bộ mã hóa

### Ảnh thật, cùng trọng số DigiFace

Trên mẫu MS1MV2 từ kho **huấn luyện** của bộ dữ liệu này, A0 vẫn là checkpoint DigiFace seed 43, epoch 77. Có 1.600 nhãn hiệu chuẩn và 1.600 nhãn đánh giá riêng. Mã đã bỏ bản sao trùng RGB, không xác minh được mọi ảnh gần trùng hoặc tên khác của cùng người. Đây là phép thử chuyển miền thăm dò, không phải giao thức đánh giá chuẩn của MS1MV2. Xem `reviews/distance/real/README.md:7–13` và `reviews/distance/real/metadata.json:2–32`.

| Đại lượng | DigiFace phần 5 | Mẫu MS1MV2 |
|---|---:|---:|
| Trung vị cosine cùng người | 0,639 | 0,429 |
| Trung vị cosine khác người | 0,0001 | 0,238 |
| Phân vị 99,9% khác người | 0,414 | 0,662 |
| Ngưỡng cosine hiệu chuẩn riêng | 0,413 | 0,658 |
| TAR / FAR | 88,48% / 0,1026% | 7,86% / 0,1120% |
| Ngưỡng cổng hiệu chuẩn riêng | 0,5255 | 0,7379 |
| Ảnh qua cổng khi Covered | 9.056 / 9.600 | 562 / 9.600 |
| Cặp cùng người qua cổng khi Covered | 94.352 / 105.600 | 1.380 / 105.600 |

Nguồn là `reviews/distance/real/shift.csv:2–4`, `reviews/distance/real/summary.csv:2–6,56–60`, `reviews/routing/depth/rates.csv:2–5`. Trung vị cùng người giảm trong khi đuôi trên khác người tăng. Trừ vector trung bình ước lượng trên mẫu hiệu chuẩn rồi chuẩn hóa lại làm chuẩn của trung bình trên mẫu đánh giá giảm từ 0,492 xuống 0,024, nhưng TAR giảm còn 5,85% ở FAR 0,1244%. Giả thuyết chỉ có một dịch chuyển trung bình chung chưa giải thích được kết quả. Thiết kế này không tách được ảnh hưởng của căn chỉnh, chất lượng ảnh, độ đa dạng danh tính, nhãn và khoảng cách giữa ảnh tổng hợp với ảnh thật.

Tại cùng 10.192 lần nhận nhầm, H2 đối xứng dùng cho mọi cặp Covered tăng từ 8.298 lên 12.396 lượt đúng, tức thêm 4.098. **Ngay cả cổng hoàn hảo sau khi chọn 1.380 cặp cùng người cũng chỉ có thể thay đổi tối đa 1.380 quyết định** nếu giữ nguyên mọi cặp ngoài cổng. Ở cùng ngân sách, H2 qua cổng tăng 74 lượt so với cosine. Ở ngưỡng khóa, H2 qua cổng giảm 40 lượt. Với Half, H2 không cổng chỉ được 8.062 lượt đúng ở cùng ngân sách. Sự hiện diện thực trong kho và khả năng nhận ra sự hiện diện đó là hai đại lượng phải đo riêng.

Trong các thử nghiệm khác của dự án, MobileFaceNet dùng trên MS1MV2 hoặc CFP có lịch sử huấn luyện khác A0. Tách nhãn và ảnh giữa các đợt lấy mẫu của nghiên cứu chưa xác nhận được danh tính chưa từng xuất hiện khi tiền huấn luyện mô hình công khai. Các giới hạn này đã được ghi tại `reviews/manifold/README.md:33`, `reviews/local/README.md:81` và `reviews/robust/README.md:75`. Chưa có cơ sở để quy đổi những kết quả đó thành một lần lặp kiểm chứng H3 có cổng.

### Dùng đồ thị để chọn ví dụ huấn luyện

Kiểm tra một bước gồm 18 tình huống ghép cặp × 10 nhánh × 3 checkpoint. Mỗi nhánh xuất phát từ cùng trạng thái mô hình và SGD. Mỗi danh tính có bốn bộ ba khó theo cosine, chọn hai bộ. Bộ chọn dùng kho ưu tiên biên nhỏ hơn trong hai lần lấy ảnh tham chiếu, sau đó chọn các biên lớn nhất. Nhãn quyết định chiều của mất mát xếp hạng softplus. Đồ thị đã tách gradient. Chuẩn gradient phụ được đặt bằng 10% chuẩn gradient ArcFace trước cắt. Do đó phép thử đánh giá **lợi ích của chọn ví dụ khi nhãn đã cho sẵn chiều cập nhật**. Xem `studies/transfer_select.py:18–27,70–107`, `studies/transfer_step.py:15–25,46–84` và `studies/transfer_trial.py:126–150`.

| Checkpoint | H3 đúng trên cả hai lần lấy ảnh | Biến thiên biên trên người phát triển, H3 trừ A0 | Chọn đều trừ A0 | H3 trừ trọng tâm, khoảng 95% |
|---|---:|---:|---:|---:|
| Epoch 2 | 0% | +799,3 | +910,3 | +5,2 [−151,3 đến 136,4] |
| Epoch 30 | 82,29% | +38,0 | +36,9 | +13,4 [−5,3 đến 31,3] |
| Epoch 77 | 100% | +4,2 | +5,0 | +2,4 [−11,4 đến 16,2] |

Đơn vị ba cột cuối là một phần triệu cosine. Biên tính bằng điểm đúng khó nhất trừ điểm sai gần nhất với chỉ số được khóa trước khi cập nhật. Epoch 30 thuộc lịch huấn luyện khác, vì thế không được nối ba hàng thành cùng một đường học. Tại epoch 77, biên H3 trừ A0 trên chính ảnh cập nhật là +1.513,2, trên ảnh khác của cùng người +181,1, trên người phát triển +4,2. H3 và trọng tâm trùng 49,31% lựa chọn, gần mức kỳ vọng 50% khi chọn hai trong bốn độc lập, dù đều xếp đúng toàn bộ 1.152 bộ ba ở cả hai lượt. Xem `reviews/transfer/choices.csv:2–55`, `reviews/transfer/transfer.csv:4,17–19,31,44–46,58,71–73` và `studies/transfer_trial.py:21–32,158–188`.

Trong phép tiếp tục 60 bước từ epoch 30, lựa chọn của bộ dạy được khóa ở đầu. H3 đối xứng thêm 4 lượt đúng so với A0 tiếp tục và 1 lượt so với checkpoint ban đầu trong 6.750 cặp cùng người ở ngưỡng riêng. Chênh lệch TAR so với A0 là +0,059 điểm phần trăm, khoảng bootstrap ghép danh tính [−0,119 đến 0,237]. Tại 1.117 lần nhận nhầm, H3 đối xứng, trọng tâm và chọn đều cùng đạt 75,422%. Đây là một luồng huấn luyện ngắn. Chưa có bằng chứng đủ để mở rộng bộ chọn này thành thí nghiệm huấn luyện dài. Nguồn là `studies/transfer_short.py:45–116`, `reviews/transfer/short/metadata.json:2–14`, `reviews/transfer/short/rates.csv:2–10` và `reviews/transfer/short/contrasts.csv:9,31`.

Một giới hạn xác định được ngay với **bắt chước lựa chọn**. Trên 12.059 bộ ba chuyển đổi seed 43, H3 có hướng đổi lựa chọn ở $9977+51=10028$ trường hợp khi thay kho. Bộ mã hóa chỉ nhìn ảnh buộc phải trả cùng lựa chọn ở hai trạng thái. Nếu hai trạng thái có trọng số bằng nhau, độ đồng ý tối đa với H3 là $1-10028/(2\times12059)=58{,}42\%$. Độ chính xác so với nhãn thật vẫn có thể cao hơn vì nhãn không đổi. Giới hạn này không áp dụng trực tiếp cho A7 hay mục tiêu chọn bộ ba. Nguồn đếm là `reviews/intervention/paths/summary.csv:4`.

## 5. Công trình liên quan và phần còn có thể kiểm chứng

### Chuẩn hóa, hiệu chuẩn và bằng chứng lân cận

* Tistarelli, Sun và Poh, [On the Use of Discriminative Cohort Score Normalization for Unconstrained Face Recognition](https://yunliansun.github.io/papers/DiscriminativeCohort.pdf), IEEE TIFS 2014. Điểm so với tập nền tự mang thông tin phân biệt. Kích thước và chất lượng tập nền ảnh hưởng kết quả. Cần đối chứng chỉ dùng thống kê từng ảnh trước khi quy lợi ích cho đường đi.
* Mandasari và cộng sự, [Score calibration in face recognition](https://ietresearch.onlinelibrary.wiley.com/doi/10.1049/iet-bmt.2013.0066), IET Biometrics 2014, nghiên cứu hiệu chuẩn điểm thành bằng chứng theo tỷ số hợp lý. Linghu và cộng sự, [Score Normalization for Demographic Fairness in Face Recognition](https://publications.idiap.ch/attachments/papers/2024/Linghu_IJCB_2024.pdf), IJCB 2024, đánh giá chuẩn hóa theo mẫu và theo nhóm. Chuẩn hóa điểm, đặt phân vị để kiểm soát FAR và hiệu chuẩn xác suất là ba mục tiêu khác nhau. Phép biến đổi tăng nghiêm ngặt dùng chung giữ nguyên thứ tự ROC, còn biến đổi phụ thuộc từng ảnh có thể đổi thứ tự.
* Wolf, Hassner và Maoz, [Face Recognition in Unconstrained Videos with Matched Background Similarity](https://www.cs.tau.ac.il/~wolf/ytfaces/WolfHassnerMaoz_CVPR11.pdf), CVPR 2011, lựa chọn tập nền theo mẫu. Arandjelović, [Learnt Quasi-Transitive Similarity for Retrieval from Large Collections of Faces](https://arxiv.org/abs/1603.00560), CVPR 2016, khai thác tập ảnh trung gian để so khớp gián tiếp. Ý tưởng chung dùng người lân cận để cải thiện so khớp đã có tiền lệ.
* **Đối chứng gần nhất về cơ chế H2** là Uyanhewage và cộng sự, [SigID: Signature-based open-set face identification without additional training](https://www.sciencedirect.com/science/article/pii/S0925231226029590), Neurocomputing 712, 135561, trực tuyến 02/11/2026, số tạp chí 2027. SigID so chữ ký mềm của truy vấn và ứng viên đứng đầu qua các láng giềng chung, đồng thời phân biệt hiệu chuẩn điểm gốc với hiệu chuẩn toàn quy trình. Bài dùng nguyên mẫu danh tính đã đăng ký cho nhận dạng 1:N. Khi chuyển sang kho ảnh không nhãn của dự án, cần công bố rõ phiên bản đối chứng ở mức ảnh và không gọi đó là tái lập nguyên bản.

### Nhận diện sự hiện diện và rủi ro khi đổi miền

* Bhatta và cộng sự, [Are you In or Out (of gallery)? Wisdom from the Same-Identity Crowd](https://openaccess.thecvf.com/content/ICCV2025W/CV4BIOM/papers/Bhatta_Are_you_In_or_Out_of_gallery_Wisdom_from_the_ICCVW_2025_paper.pdf), workshop ICCV 2025, dùng thứ hạng các ảnh khác thuộc danh tính đứng đầu. Pangelinan và cộng sự, [Rank-1 Identity Consensus Predicts Gallery Enrollment in 1:N Face Matching More Accurately than Score Thresholding](https://arxiv.org/abs/2607.12903), bản thảo arXiv 07/2026, kiểm tra đồng thuận giữa nhiều mô hình dưới 36 cấu hình chất lượng và quy mô kho. Cả hai đặt câu hỏi hiện diện trong nhận dạng 1:N. Bài toán 1:1 ở đây còn phải biết **dùng kho có sửa được quyết định đang sai hay làm hỏng quyết định đang đúng**.
* Erlygin và Zaytsev, [Holistic Uncertainty Estimation for Open-Set Recognition](https://doi.org/10.1109/ACCESS.2026.3654179), IEEE Access 2026, [bản tác giả](https://arxiv.org/abs/2408.14229), tách độ mơ hồ do các lớp trong kho chồng lấn khỏi độ bất định của vector ảnh. Erlygin, Proskura và Zaytsev, [Mixed-Prior Decision Risk for Open-Set Recognition](https://arxiv.org/abs/2609.35043), bản thảo arXiv 09/2026, phân biệt rủi ro của các kiểu quyết định. Trong xác minh có cổng, hai đại lượng tương ứng cần đo trực tiếp là chênh lệch nhận đúng và nhận nhầm giữa hai hành động, cùng điều kiện quan sát.
* Lee và Park, [Decision-Threshold Transferability and Robustness in Masked Face Verification](https://www.mdpi.com/1424-8220/26/22/7234), Sensors 2026, tách sự suy giảm điểm cùng người khỏi hiện tượng đuôi khác người dịch lên. Apila, [On the Use of Synthetic Data for Threshold Calibration in Face Recognition: Performance and Security Implications for Border Control Systems](https://arxiv.org/abs/2607.25990), bản thảo arXiv 07/2026, kiểm tra chuyển ngưỡng từ tổng hợp sang ảnh thật. Hai cơ chế đều cần xem xét trên dự án. Riêng thí nghiệm MS1MV2 đã hiệu chuẩn lại trên miền đích, vì vậy kết quả thấp không thể giải thích chỉ bằng dùng nhầm ngưỡng DigiFace.
* Phuangpan và Visutsak, [Quality-Aware Score Adaptation with a Fixed Operating Threshold for 1:1 Face Verification Under Low-Resolution Conditions: A SurvFace Protocol-Based Empirical Study](https://www.mdpi.com/2411-5134/11/6/141), Inventions 2026. Hồi quy logistic từ đặc trưng đối xứng của cặp ảnh và chênh lệch chất lượng cho một đối chứng không cần kho. So sánh với cổng dựa trên chất lượng giúp tách mức độ rõ của ảnh khỏi sự có mặt của đúng người trong kho.

### Phụ thuộc thống kê và trùng danh tính

* Khazem, [Identities, Not Pairs: Distribution-Free False-Accept Control for Embedding-Based Verification](https://arxiv.org/abs/2610.35277), bản thảo arXiv 10/2026. Phương pháp COVE xếp hạng cặp thử trong tập mở rộng có tính trao đổi ở mức danh tính và kiểm soát FAR biên. Kết quả cho điểm chuẩn hóa bằng tập nền độc lập không tự suy rộng sang Covered, nơi danh tính ở kho phụ được chọn có chủ đích theo truy vấn. Cũng không suy ra bảo đảm riêng cho từng người hay từng kho đã khóa.
* Wu và cộng sự, [Identity Overlap Between Face Recognition Train/Test Data: Causing Optimistic Bias in Accuracy Measurement](https://arxiv.org/abs/2405.09403), bản arXiv 2024, kiểm tra MS1MV2 với họ LFW. Dai và cộng sự, [Contamination at the Operating Point: Train-Test Identity Overlap Inflates Low-FMR Face Recognition Accuracy by an Order of Magnitude](https://arxiv.org/abs/2611.29629), bản thảo arXiv 11/2026, nghiên cứu tác động ở đuôi phân phối. Các bài này chỉ ra lý do phải kiểm tra nguồn tiền huấn luyện riêng cho mỗi encoder. Từ đó không thể suy ra tỷ lệ trùng cụ thể của bộ dữ liệu đang xét.
* Wu và cộng sự, [Goldilocks Test Sets for Face Verification](https://arxiv.org/abs/2405.15965), CVPR 2026, thiết kế bộ thử khó từ khác biệt thuộc tính và người giống nhau. Đây là cơ sở cho một nhóm thử thách có định nghĩa độc lập với điểm cosine của chính mô hình được kiểm tra. Kết quả nhóm thử thách nên báo riêng với kết quả toàn bộ cặp.

## 6. Thí nghiệm có khả năng phân biệt các giả thuyết

**Câu hỏi hẹp còn giá trị** là với cặp ảnh giữ nguyên và kho phụ không nhãn có độ bao phủ thay đổi, liên kết giữa các tham chiếu có cải thiện quyết định vượt quá bằng chứng láng giềng chung, trong khi giới hạn tổn hại khi kho thiếu đúng người hay không?

1. Dùng hai bộ mã hóa khác họ có tài liệu nguồn huấn luyện, tách người và phiên chụp giữa phát triển, hiệu chuẩn và đánh giá. Tách một kho nền độc lập chỉ dùng chuẩn hóa khỏi kho hỗ trợ có thể chứa đúng người. Không dùng lại tập đã chọn phương pháp để kiểm chứng giả thuyết.
2. Trong từng nhóm, giữ nguyên cặp và số ảnh trong kho. Thay một người ngoài bằng một trong hai người được so hoặc một người ngoài giống họ. Với cặp cùng người có hai trạng thái có hoặc không có người đó. Với cặp khác người có bốn trạng thái không có ai, chỉ bên thứ nhất, chỉ bên thứ hai và cả hai. Thử riêng ảnh gần trùng, số ảnh mỗi người, kích thước kho, chất lượng và khác phiên. Đối chứng thay người ngoài bằng người ngoài đo độ nhạy khi chỉ nền thay đổi.
3. So cosine, hiệu chỉnh theo chất lượng, S-norm và AS-norm trên nền độc lập, trừ mật độ, trọng tâm, chữ ký láng giềng chung, H2 tĩnh và H3 tĩnh. Dùng cùng điều kiện được phép xem kho, cùng cổng và cùng ngân sách hiệu chuẩn. Đặt ngưỡng **sau khi ghép hai nhánh** trên tập hiệu chuẩn. Giữ một nhánh cosine ngoài cổng với ngưỡng đã khóa, trừ số nhận nhầm ngoài cổng khỏi ngân sách rồi mới chọn ngưỡng nhánh trong cổng. Nếu riêng nhánh ngoài đã vượt ngân sách, báo cấu hình bất khả thi. Không bù bằng điều chỉnh trên tập đánh giá.
4. Khóa trước phép so H3 tĩnh trừ H2 tĩnh, mức cải thiện tối thiểu hữu ích và giới hạn tổn hại chấp nhận được theo các trạng thái trên. Báo số ảnh và cặp đi qua cổng, số quyết định sửa đúng và làm sai, TAR và FAR thực cùng độ bất định theo nhóm danh tính. Báo thêm ROC cùng ngân sách ở mục phụ. Nếu chỉ có lợi khi mọi danh tính đều đủ ảnh, kết luận giới hạn ở xác minh có kho phụ bao phủ cao. Nếu H2 giữ phần lớn lợi ích, đóng góp phù hợp hơn là đánh giá độ tin cậy của kho thay vì khẳng định ưu thế của nhiều bước khuếch tán.

**Phạm vi tra cứu.** Tra cứu có chủ đích đến 31/12/2026 UTC trên CVF Open Access, trang nhà xuất bản, kho tác giả và arXiv. Các cụm tìm chính gồm `face verification cohort score normalization`, `open-set face recognition gallery enrollment uncertainty`, `face verification score calibration domain shift`, `shared neighbour signature face identification`, `identity overlap low FMR MS1MV2` và `identities not pairs FAR`. Đối chiếu tiêu đề, thời điểm và trạng thái công bố khi có hồ sơ xuất bản. Các bản thảo được ghi riêng. Đây là tổng quan theo cơ chế, không phải rà soát hệ thống và không xác lập quyền ưu tiên.
