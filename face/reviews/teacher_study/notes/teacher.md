# Tín hiệu nào còn lại sau khi ArcFace đã khớp dữ liệu huấn luyện?

**[Kiểm chứng tiếp trên DigiFace](../../../reports/digiface/image/MECHANISM.md)** đã đo các cận bằng FP64 và [tách ba nhánh tại epoch 30](../../../reports/digiface/image/README.md). Phân tích bên dưới sử dụng các log cũ, trước lần huấn luyện này.

*Phụ lục về teacher, cơ chế tối ưu và các thí nghiệm đối chứng. Phạm vi là kho [diffusion-researchs, phiên bản 7741fb8](https://github.com/dathuynh1108/diffusion-researchs/tree/7741fb8ec7dd2406cbb14daf4178d6f85c94385b/face). Các đường dẫn trong bài lấy gốc tại `face/`. Ký hiệu đpt chỉ điểm phần trăm.*

**Nhận định “teacher đóng góp gần như bằng 0” đúng với phần hình học bổ sung của A5v2 ở cuối quá trình học.** Tại epoch 77, sau khi đã nhân 10, phần này chiếm **0,00639%** loss phụ. Gần như toàn bộ phần còn lại là âm logarit của xác suất kết thúc tại đúng danh tính, tức đại lượng A3 đã tối ưu. Gradient của phần bổ sung trên embedding bằng **0,02012%** chuẩn gradient ArcFace trong phép đo độc lập. Quan sát đặc biệt quan trọng đến từ đối chứng A0. Khi tính thử hai loss trên cùng embedding của A0 ở epoch 77, tỷ lệ đó cũng chỉ **0,01806%**, dù A0 chưa hề học với teacher. Vì vậy, quá trình học phân biệt danh tính thông thường đã đủ tạo ra hiện tượng này trong thí nghiệm.

Ba nhận định cần tách riêng. **Tín hiệu riêng của teacher suy giảm** có bằng chứng từ cả giá trị loss và gradient. **Biểu diễn khuôn mặt suy biến** không phù hợp với hạng hiệu dụng và độ chính xác truy hồi đã đo. **Teacher gây hại ở cuối lịch học** vẫn là giả thuyết vì các nhánh huấn luyện dài đã khác quỹ đạo từ epoch 3. Một độ lệch nhỏ tại điểm cuối không đo được ảnh hưởng tích lũy từ những bước đầu.

## 1. Teacher trong mã thực sự nhìn thấy gì?

Mỗi lô gồm 16 danh tính, mỗi người 8 ảnh. Với một ảnh mốc, đồ thị có 7 ảnh cùng người và 120 ảnh của 15 người khác. Trung bình một danh tính âm cụ thể chỉ xuất hiện với xác suất $15/1399\approx1{,}07\%$ khi lấy mẫu đều có điều kiện trên người mốc. Đầu phân loại ArcFace vẫn so với trọng số của cả 1.400 lớp. Do đó một đồ thị thuần nhất trên lô chưa đảm bảo phân biệt tốt cặp dễ nhầm nhất trên toàn tập. Xem `configs/pilot.json:8–35`, `data.py:202–211`, `models.py:76–119` và `long_study.py:15–42`. Thí nghiệm dài ghi đè lịch mặc định thành 77 epoch, mỗi epoch 150 lô.

Trên vector đơn vị $z_i$, đặt $s_{ij}=z_i^\top z_j$, $M_{ij}=\mathbf 1[y_i=y_j]$, $K_{ij}=\mathbf 1[i\ne j]\exp(8(s_{ij}-1))$. Hệ số 8 xuất phát từ bình phương khoảng cách dây cung chia cho $\epsilon=0{,}25$. Với cấu hình A5v2, $\gamma=\alpha=0$, không thêm bước đứng yên. Đặt

$$
P=\operatorname{rowNorm}(K),\quad A=P\odot M,\quad
p=A\mathbf 1,\quad T=\operatorname{rowNorm}(K\odot M).
$$

$P$ là student. $T$ là teacher cứng, dựng trực tiếp từ **cùng** ma trận tương đồng, thêm nhãn để loại cạnh khác người rồi chuẩn hóa lại. `torch.no_grad()` và `detach()` cố định đích trong lần lan truyền ngược hiện tại. Đích lại được dựng từ trọng số mới ở bước tiếp theo. Ở đây không có mạng teacher mạnh hơn, ảnh tham chiếu độc lập hay bản sao trung bình trượt. Xem [graph.py, dòng 11–64](https://github.com/dathuynh1108/diffusion-researchs/blob/7741fb8/face/graph.py#L11-L64), [losses.py, dòng 94–151](https://github.com/dathuynh1108/diffusion-researchs/blob/7741fb8/face/losses.py#L94-L151) và `experiments.py:181–222`. Tham số `gamma=0.02` trong tệp mặc định chỉ được giữ cho A6.

Đặt $m_{it}=\sum_{j:y_j=y_i}(P^t)_{ij}$, $S_{it,j}=M_{ij}(P^t)_{ij}/m_{it}$ và $C_{it}=D_{\mathrm{KL}}((T^t)_i\Vert S_{it})$. Với mỗi hàng hợp lệ và khi ngưỡng chặn log không hoạt động,

$$
D_{\mathrm{KL}}((T^t)_i\Vert(P^t)_i)=-\log m_{it}+C_{it}.
$$

Lấy trung bình trên ảnh mốc và $t=1,2,3,4$ với cùng trọng số cho bốn độ sâu cho ta $L_{\mathrm{A3}}=\overline{-\log m}$, $L_{\mathrm{A5}}=L_{\mathrm{A3}}+\bar C$, $L_{\mathrm{A5v2}}=L_{\mathrm{A3}}+10\bar C$. Huấn luyện tối ưu $L_{\mathrm{Arc}}+\beta L_{\mathrm{aux}}$ và bỏ qua đồ thị ở hai epoch đầu. `train.py:29–36,57–81` còn cho thấy chuẩn gradient được cắt ở 5 trên toàn mô hình sau khi bỏ hệ số AMP. Hệ số $\beta$ đạt 0,05 ở cuối epoch 4.

Tại $t=1$, $A=\operatorname{diag}(p)T$ nên $S_{i1}=T_i$ và $C_{i1}=0$ **với mọi embedding hợp lệ**. Đạo hàm theo logit có hướng của cả KL đầy đủ và $-\log p_i$ đều là $P_i-T_i$ khi dừng gradient teacher. Đây là đồng nhất thức nên kết quả một bước không cho biết mô hình đã học tốt đến đâu. `losses.py:130–142` loại sai số triệt tiêu một bước của A5v2. `tests/test_conditional_loss.py:16–52` kiểm cả giá trị lẫn gradient. Không áp dụng trực tiếp khi chuẩn hóa bậc sau mặt nạ, trộn bước đứng yên, dùng teacher mềm hay hai encoder độc lập.

## 2. Vì sao KL nhỏ sau nhiều bước?

### 2.1. Phân biệt giữ nguyên danh tính với quay về đúng danh tính

Đặt $q_{it}=(A^t\mathbf 1)_i$. Đây là xác suất đi theo $P$ và chưa từng rời người ban đầu. $m_{it}-q_{it}$ là xác suất rời rồi quay về. Một đường đi có thể quay về chính ảnh mốc ở bước chẵn dù đường chéo $P$ bằng 0. A3 thưởng mọi điểm cuối đúng danh tính, bao gồm ảnh mốc. Một đồ thị trong lớp gồm các cặp ảnh tương tự khép kín vẫn có thể cho loss nhỏ mà ảnh chụp từ hai phía khác nhau hầu như không trao đổi xác suất. `graph.py:84–93` và `tests/test_graph.py:164–175` cho cách đo và một trường hợp suy biến.

**Một cận suy ra từ đúng cấu hình này.** Cố định điểm đầu $i$, lấy đường đi $X_0=i,\ldots,X_t$ theo $T$ và đặt $W=\prod_{k=0}^{t-1}p_{X_k}$. Vì mọi bước của $T$ đều ở trong cùng lớp, xác suất của đường đi ấy theo $P$ bằng xác suất theo $T$ nhân $W$. Do đó $\mathbb E_T W=q_{it}$. Nếu chỉ giữ các đường của $P$ kết thúc trong lớp ban đầu thì xác suất đường của $T$ tương ứng được nhân $W/m_{it}$. KL trên toàn đường bằng $\log m_{it}-\mathbb E_T\log W$. Lấy điểm cuối là một phép thu gọn thông tin, nên

$$
0\le C_{it}\le
B_{it}=\log m_{it}-\sum_{k=0}^{t-1}(T^k\log p)_i
\le \log\frac{m_{it}}{q_{it}}
+\frac{(t-1)^2}{8}
  \left(\max_{j:y_j=y_i}\log p_j-\min_{j:y_j=y_i}\log p_j\right)^2 .
$$

Để thấy bất đẳng thức cuối, tách $B_{it}=\log(m_{it}/q_{it})+\log\mathbb E_T W-\mathbb E_T\log W$. Hạng sau là khoảng cách Jensen cho $\log W$. Hàm $f(u)=\log\mathbb E_T \exp(u\log W)$ có đạo hàm bậc hai bằng phương sai của $\log W$ theo phân phối đã đổi trọng số, tối đa bằng một phần tư bình phương độ rộng miền giá trị. Tích phân $f''(u)(1-u)$ từ 0 đến 1 cho hệ số $1/8$. Bước đầu có $p_i$ cố định, nên độ rộng chỉ tích lũy từ $t-1$ bước còn lại. Hiệu $B_{it}-C_{it}$ chính là KL trung bình giữa các phân phối đường đi có cùng điểm cuối, theo quy tắc chuỗi của KL.

Cận này giải thích vì sao **rò rỉ sang người khác vẫn có thể đáng kể khi KL có điều kiện gần 0**. Khi xác suất giữ lớp đồng đều trong từng người và phần quay về ít, chuẩn hóa theo điểm cuối gần như xóa tác động của việc rời lớp. Mệnh đề chỉ là điều kiện đủ. Nếu nhiều đường quay về nhưng phân phối điểm cuối của chúng gần với teacher thì KL vẫn nhỏ. Không được thay cực trị của từng người trong công thức bằng trung bình hay RMS của cả tập. CSV hiện có không đủ để tính $B_{it}$ chính xác cho DigiFace.

### 2.2. Kiểm tra chặt hơn tại điểm cuối

Với đồ thị dày có 8 ảnh mỗi người và $t\ge 2$, mọi điểm cuối cùng người đều có xác suất dương ở cả hai phía. Đặt $U_j=(T^t)_{ij}$, $v_j=S_{it,j}/U_j$, $V=\sum_j U_j(v_j-1)^2$, chỉ lấy $j$ cùng lớp. Khi đó $\sum_j U_jv_j=1$. Khai triển $-\log v$ quanh 1 làm mất hạng bậc nhất, cho

$$
\frac{V}{2(\max_j v_j)^2}\le C_{it}\le
\frac{V}{2(\min_j v_j)^2}.
$$

Vì thế gần trạng thái khớp, KL giảm **bậc hai** theo sai lệch tương đối ở điểm cuối. Với logit của phân phối có điều kiện, đạo hàm là $S_{it}-U$ và giảm bậc nhất. Đạo hàm thực tế còn đi qua tích ma trận, chuẩn hóa và encoder. Tỷ trọng loss không thể thay thế phép đo gradient. Cận này không áp dụng trực tiếp khi hai bên khác miền hỗ trợ, ví dụ đồ thị thưa hoặc một đích mới có cạnh mà student không thể tới.

Một phép kiểm CPU FP64 với sáu mức tách lớp nhân tạo và năm độ sâu xác nhận cận đường đi trên **3.840 hàng**, cận điểm cuối trên **3.072 hàng**. Ví dụ ở độ sâu 4, với cường độ vector chung của lớp bằng 2, trung bình $p=0{,}969985$, KL bằng $2{,}630\cdot10^{-8}$, cận theo đường đi bằng $4{,}268\cdot10^{-4}$, hai cận theo điểm cuối lần lượt là $2{,}628$ và $2{,}632$ nhân $10^{-8}$. Đây là tính toán trên vector sinh ngẫu nhiên để kiểm công thức. Kết quả cũng cho thấy cận đường đi có thể rất lỏng. Mã ở cuối phụ lục.

## 3. Từ epoch nào teacher gần như biến mất?

`reports/digiface/teacher_signal.csv:2–76` có đủ 75 epoch hoạt động. `studies/teacher_signal.py:10–28,31–57` lấy trung bình ba seed 42–44 trước khi chia, tính $10(C_2+C_3+C_4)/4$ vì $C_1=0$. Bảng sau dùng đúng tỷ số của các trung bình trước khi nhân $\beta$. Cột cuối là tỷ số tổng khối lượng đã rời rồi quay về so với tổng khối lượng kết thúc đúng lớp ở bước 4.

| Epoch | $L_{\mathrm{aux}}$ | $10\bar C$ | Tỷ trọng của $10\bar C$ | $1-m_4$ | $(m_4-q_4)/m_4$ |
|---:|---:|---:|---:|---:|---:|
| 3 | 6,51601 | 3,89027 | 59,703% | 91,639% | 99,150% |
| 10 | 1,75174 | 0,19299 | 11,017% | 84,470% | 33,448% |
| 30 | 0,32621 | 0,003295 | 1,010% | 35,735% | 1,288% |
| 77 | 0,099338 | 0,000006347 | 0,00639% | 14,526% | 0,123% |

Tỷ trọng thấp hơn 10%, 1%, 0,1% và 0,01% liên tục từ các epoch **11, 31, 47 và 65** đến hết lịch. Tại epoch 77, $\beta\cdot 10\bar C\approx3{,}17\cdot10^{-7}$, còn $\beta L_{\mathrm{A3}}\approx0{,}004967$ trên cùng embedding. Không thể dùng tỷ lệ 0,00639% làm tỷ lệ đóng góp vào tổng loss gồm cả ArcFace. Tỷ lệ quay về cao ở đầu lịch cũng chưa chứng minh đường đi có ích. Với ma trận chuyển đều trên 127 ảnh khác, $q_4=(7/127)^4$ và $m_4=1/16+(15/16)(-1/127)^4$, tỷ lệ này đã xấp xỉ 99,985%.

**Tích lũy theo thời gian.** Tính lại trên cùng quỹ đạo A5v2, đến hết epoch 10 đã tích lũy 95,956% tổng $10\bar C$ trước $\beta$, trong khi phần khối lượng mới tích lũy 45,731%. Hai epoch 3–4 dùng ramp theo lô nên nhân hai trung bình theo epoch sẽ không cho chính xác trung bình của tích. Có thể chặn tổng bằng hệ số nhỏ nhất và lớn nhất của mỗi epoch trong ramp, giả sử các hạng không âm và bỏ qua sai số làm tròn. Từ epoch 5, $\beta$ cố định.

| Đến hết epoch | Phần tích lũy của $\beta\cdot10\bar C$ | Phần tích lũy của $\beta L_{\mathrm{A3}}$ |
|---:|---:|---:|
| 10 | 93,48–95,33% | 39,52–43,80% |
| 30 | 99,80–99,86% | 78,31–79,85% |

Độ rộng của khoảng phản ánh việc thiếu dữ liệu từng lô ở hai epoch tăng hệ số. Khoảng này không đo bất định thống kê. Các tổng bao gồm lô đã tính loss, kể cả bước có thể bị AMP bỏ qua. Chúng không đo tổng dịch chuyển tham số. Nếu chỉ tắt đồ thị từ epoch 31, phần giá trị bị bỏ trên quỹ đạo cũ chủ yếu thuộc về A3. Mọi quỹ đạo huấn luyện khác đều cần đo lại.

### 3.1. Gradient và biểu diễn

Mỗi điểm đo dùng 16 lô huấn luyện cố định trên mỗi snapshot và ba seed. Cùng embedding được dùng để tính các phương án giả định với $\beta=0{,}05$, kể cả ở epoch 2 khi hệ số thật là 0 và trên A0 vốn không huấn luyện đồ thị. $g$ là gradient của loss phụ sau hệ số $\beta$ theo embedding thô. Cột cuối so chênh lệch gradient của **tổng loss** tại lớp chiếu cuối với chuẩn gradient của ArcFace cộng A3 tại chính lớp ấy. Xem `gradient_probe.py:44–88,91–129` và `reports/digiface/gradient_metrics.csv:2–37`.

| Snapshot FP32 | $\cos(g_{\mathrm{A5v2}},g_{\mathrm{A3}})$ | $\lVert g_{\mathrm{A5v2}}-g_{\mathrm{A3}}\rVert/\lVert g_{\mathrm{Arc}}\rVert$ | Chênh lệch tại lớp chiếu |
|---|---:|---:|---:|
| A0 dùng chung, epoch 2 | 0,509474 | 1,44262% | 1,07116% |
| A0, epoch 77 | 0,999318 | 0,01806% | 0,01697% |
| A3, epoch 77 | 0,999343 | 0,01589% | 0,01477% |
| A5v2, epoch 77 | 0,999251 | 0,02012% | 0,01862% |

Toàn bộ gradient phụ của A5v2 ở điểm cuối vẫn bằng 0,5476% gradient ArcFace theo embedding. Hai gradient phụ gần song song do phần A3 chiếm ưu thế. Không có dữ liệu gradient từng epoch để gán một mốc chính xác cho thời điểm chúng trở nên song song. Phép đo trên lớp chiếu diễn ra trước cắt gradient và momentum. Nó không phải độ lệch cập nhật của toàn encoder.

Đo lại bằng FP64 trên các nhóm ảnh cố định không lật cho thấy A5v2 ở epoch 77 giữ lớp một bước trung bình 0,95035 trên train và 0,81076 trên development. RMS nội lớp của xác suất này lần lượt 0,01073 và 0,11417. KL có điều kiện bước 4 là $1{,}065\cdot10^{-6}$ và $1{,}866\cdot10^{-3}$ nat. Trên development, khoảng cách biến phân toàn phần giữa hai phân phối vẫn chỉ 0,00969. Hạng hiệu dụng trên 3.000 ảnh development tăng từ 5,43 tại epoch 2 đến 75,92 ở A5v2, gần với 76,54 của A0. Tỷ lệ ảnh có ảnh cùng người gần hơn mọi ảnh khác người đạt 98,44% ở A5v2. Các phép đo này không loại trừ mất thông tin về từng góc mặt cụ thể. Xem `geometry.py:49–86,89–146` và `reports/digiface/geometry_metrics.csv:2–13,22–33,42–53`. Đồ thị dùng 18 nhóm 16 người × 8 ảnh, còn hạng và truy hồi dùng cả 300 người × 10 ảnh.

Thay băng thông từ 0,25 sang 0,5 trên cùng biểu diễn A5v2 làm KL bước 4 trên train tăng tới 0,000252 và trên development lên 0,01103. Đây là phép đo lại, không hề có nhánh huấn luyện mới. Làm tăng sai khác giữa hai phân phối không bảo đảm tăng chất lượng nhận dạng.

## 4. Mỗi nhánh đối chứng đã loại được lời giải thích nào?

### 4.1. A0, A3 và các biến thể teacher

Trên 500 người hiệu chuẩn và 500 người đánh giá khác, ở FAR danh định 0,1%, A0 đạt TAR 86,216% và FAR thực 0,09415%. A5v2 đạt 86,276% và 0,09397%. Chênh lệch TAR A5v2 trừ A0 là +0,059 đpt với khoảng 95% [−0,276, +0,324]. So với A3, chênh lệch là +0,154 [−0,138, +0,413]. Kết quả tương thích với lợi nhỏ lẫn hại nhỏ. Các khoảng được tính theo danh tính với hiệu chuẩn lại, có điều kiện trên ba seed. Nguồn là `reports/digiface/verification.csv:38–52` và `reports/digiface/README.md:23–35`.

- **A6** giảm trọng số cạnh khác người xuống $\gamma=0{,}02$. Tại một bước, gradient logit là $p_i(1-\gamma)/(p_i+\gamma(1-p_i))$ nhân $P_i-T_i$. Đây là đổi trọng số từng hàng so với A2. Không thể kéo một hệ số chung ra khỏi gradient của cả lô. Trên snapshot A6 cuối, cosine giữa gradient A6 và A3 ở embedding lên tới 0,999993.
- **A7** dùng phân phối một bước để khớp các đích nhiều bước đã bỏ xác suất tự quay về. Trong một lần lan truyền ngược, A7 tương đương cross-entropy với đích trung bình của các phân phối $T^2,T^3,T^4$ sau khi bỏ đường chéo và chuẩn hóa từng hàng ở từng độ sâu. Trên snapshot A7 cuối, đích có 6,904 láng giềng hiệu dụng trong 7 ảnh cùng người và cách đều theo TV 0,0646. Cosine gradient với A1 đạt 0,839. Vẫn còn khác biệt, nhưng nhánh dài chưa có A1 cùng lịch 77 epoch để quy kết lợi ích cho các đường đi. Nguồn là `losses.py:88–126`, `gradient_probe.py:25–40,66–78` và `reports/digiface/gradient_metrics.csv:10–13,22–25,34–37`.
- **A4** bỏ hình học cạnh để lấy phân phối đều trong lớp trước khi nhân ma trận. Đây là đối chứng về vai trò trọng số hình học, khác với việc cho mọi cặp cùng người xác suất đều ở mọi độ sâu vì vẫn có đường quay về. A4, A1 và A2 chỉ thuộc các thí nghiệm ngắn trong bảng hiện tại. Xem `graph.py:55–63` và `long_study.py:15–18`.

### 4.2. Residual và Positive77

Residual thay nhiệm vụ. Với $D$ là đích trung bình của A7, nhánh này dùng $w_{ij}=[D_{ij}-T_{ij}]_+$, loại các trọng số không vượt $10^{-7}$ rồi tính $\sum w_{ij}(1-s_{ij})/\sum w_{ij}$ với trọng số dừng gradient. Cosine thay $D$ bằng đích đều. Degree thay $D$ bằng đích tỷ lệ bậc, tức giới hạn dừng của bước đi đối xứng liên thông, không tuần hoàn sau khi bỏ chính ảnh mốc. Pooled dùng độ tương đồng tham chiếu chung cho cả lô. Xem `losses.py:154–212` và `POSITIVE77.md`.

Ba khác biệt làm thay đổi cách diễn giải. Thứ nhất, tổng trọng số giảm chưa chắc làm gradient giảm vì đã chia cho tổng. Thứ hai, với từng danh tính, cộng một hằng số vào mọi cosine ngoài đường chéo trong lớp không làm đổi trọng số của Residual, Cosine hay Degree do hệ số nhân chung bị triệt tiêu. Khả năng trượt ngưỡng xác minh vẫn có thể đổi. Thứ ba, hệ số trực tiếp lên điểm khác người bằng 0 ở loss phụ này, dù cập nhật encoder có thể dịch chuyển cả đuôi phân phối khác người.

| Thí nghiệm và phép so sánh | Δ TAR ở FAR danh định 0,1%, đpt | Cách đọc |
|---|---:|---|
| 30 epoch, seed 42, Residual − A0 | +0,609 [+0,267, +1,058] | Có tín hiệu trong lần chạy thăm dò |
| Cùng lần chạy, Cosine − A0 | +0,707 [+0,320, +1,138] | Đối chứng không dùng đường đi cũng tăng |
| Cùng lần chạy, Residual − Cosine | −0,098 [−0,480, +0,342] | Không tách được đóng góp của đường đi |
| 77 epoch, seed 43, tập dành riêng, Residual − Degree | +0,258 [−0,227, +0,742] | Chưa vượt được đối chứng dừng |
| Cùng tập, Residual − Cosine | +0,451 [−0,033, +0,936] | Cosine thấp hơn A0 0,380 đpt |
| Cùng tập, Residual − A0 | +0,071 [−0,413, +0,556] | Lợi ích thực dụng chưa chắc chắn |
| Cùng tập, Pooled − A0 | +0,007 [−0,478, +0,491] | Khó khăn của danh tính chưa chuyển thành lợi ích rõ |

Khoảng ở 30 epoch là khoảng riêng lẻ, ở 77 epoch là dải đồng thời trên bảy phép so sánh TAR. Cả bảy dải trên tập dành riêng đều chứa 0. Lịch học, seed và tập đánh giá cùng thay đổi giữa hai nghiên cứu, nên không thể kết luận chỉ riêng việc học lâu hơn làm mất lợi ích. Xem `reports/digiface/residual/benchmark_contrasts.csv:2–12` và `reports/digiface/positive77/confirm_contrasts.csv:2–32`.

**Đường đi hữu hạn gần giống độ trung tâm ở cuối lịch ngắn.** Từ 64 hàng của `reports/digiface/residual/frozen.csv:2–65`, cosine gradient tham số của Degree so với Residual là 0,221 ở epoch 2 và 0,988 trên A0 ở epoch 30. Tại epoch 2, trung bình cosine các cặp được Residual ưu tiên là +0,199, trong khi đối chứng Cosine là −0,302. Tăng xác suất sau nhiều bước không đồng nghĩa với cặp khó nhất. Ở epoch 77, trên các checkpoint A0 lịch sử, phần trọng số danh tính rơi vào người có cặp ảnh bị giấu mà mô hình bỏ sót là 13,90% với Uniform, 17,06% với Cosine, 17,03% với Residual và 19,65% với Pooled. Khả năng xác định người khó không cho biết học trên ảnh của người đó có cải thiện quyết định hay không. Xem `reports/digiface/positive77/coverage.csv:20–37`.

**Đuôi phân phối giải thích vì sao trung bình đẹp hơn nhưng quyết định thay đổi ít.** Trên 1.000 người đánh giá ở Positive77, so với A0, Residual tăng cosine thật phân vị 10 thêm 0,00633, còn biên điểm khác người tương ứng ngân sách 0,1% tăng 0,00773. Giữ ngưỡng số của A0 cho Residual sẽ thu thêm 337 cặp thật nhưng chấp nhận nhầm thêm 9.922 cặp. Hiệu chuẩn riêng trên 1.000 người khác cho thêm 32 cặp thật và thêm 328 cặp nhầm. Khi buộc cùng 49.950 lần chấp nhận nhầm trên ROC đánh giá, lợi ích còn 19 cặp thật trên 45.000. Cách cuối cần nhãn đánh giá, chỉ có ý nghĩa mô tả. Xem `reports/digiface/positive77/confirm_score_shift.csv:2–6` và `confirm_metrics.csv:2–6` cùng thư mục.

Tại hai ngưỡng hiệu chuẩn riêng, Residual sửa 1.396 cặp cùng người và làm mất 1.364 cặp mà A0 đã nhận đúng. Có 299 người tốt lên, 406 giữ nguyên số lần đúng, 295 kém đi. Hai hệ thống cùng chấp nhận nhầm $49.184-29.823=19.361$ cặp khác người, trong khi hợp hai tập lỗi là $49.184+30.151=79.335$ cặp. **Jaccard của hai tập chấp nhận nhầm chỉ bằng 24,40%**. Số lỗi ròng rất nhỏ che khuất việc thay đổi những cặp nào bị nhầm. Cần thêm phân bố tương tự giữa các seed A0 trước khi gán độ thay đổi này cho riêng cơ chế Residual. Xem `reports/digiface/positive77/confirm_paired_errors.json:243–269`.

## 5. Ảnh tham chiếu giúp xếp hạng, nhưng có giúp huấn luyện?

### 5.1. Can thiệp vào tập tham chiếu

Đồ thị này khác đồ thị A5v2. Ảnh đầu mút chỉ nối đến 30 ảnh tham chiếu gần nhất, trọng số $\exp(s/0{,}07)$. Các bước trung gian phải đi qua ảnh tham chiếu. $H_2=P_{QR}P_{RQ}$ dùng láng giềng chung. $H_3=P_{QR}P_{RR}P_{RQ}$ thêm đúng một cạnh giữa hai ảnh tham chiếu. Nhãn chỉ dùng khi thiết kế và đo các bộ ba. Xem `studies/connectivity.py:23–56,59–75,106–143`.

Trong 23.944 bộ ba có độ chênh cosine nhỏ hơn 0,005, tính trung bình đều trên 25 nhóm, độ đúng của cosine là 51,04%, H2 là 83,16%, H3 là 83,52% và tâm có trọng số là 91,96% khi cả hai danh tính đều có ảnh tham chiếu. Tâm có trọng số thắng H3 ở 25/25 nhóm. Dải đồng thời của H3 trừ H2 là [−2,14, +2,88] đpt. Khi chỉ có người ngoài, H3 còn 53,30%, tâm có trọng số 56,82%, H3 trừ cosine đạt +2,26 [−0,25, +4,77] đpt. Đây là xếp hạng trên phần dữ liệu có điểm gần nhau. Xem `reports/digiface/connectivity/panels.csv` và `contrasts.csv:2–19`.

Trên 536 bộ ba từ 10 nhóm danh tính khác, khi thiếu ảnh của người thật, chỉ thay một người tham chiếu ngẫu nhiên bằng tám ảnh của người mạo danh làm H3 mất **41,25 đpt**. Chia H3 cho tổng trọng số đầu mút đích làm mức giảm còn 23,79 đpt. Khi đã có ảnh của người thật, cùng phép thay thế lại giúp điểm sau chuẩn hóa tăng 13,36 đpt. Ba kiểm định dấu định trước có $p$ sau hiệu chỉnh Holm bằng 0,00293 cho chiều tác động lúc thiếu ảnh người thật, mức giảm tác hại và phần tác hại còn lại. Tác động khi đã có ảnh người thật là kết quả mô tả. Việc thay ảnh cũng làm thay đổi hình học lân cận. Không thể quy riêng cho một thuộc tính của khuôn mặt. Nguồn là `reviews/intervention/disjoint/support.csv:2–101` và `primary.csv:2–4`.

Một phép kiểm ngưỡng cho thấy mức độ rủi ro. Dùng ngưỡng của trường hợp đủ ảnh cho H3 đã chia tổng trọng số đích khi đổi sang toàn người ngoài cho TAR 92,33% nhưng FAR **18,65%**. Ngưỡng hiệu chuẩn đúng điều kiện người ngoài cho TAR 5,71% và FAR 0,0904%. Xem `reviews/intervention/disjoint/rates.csv:6,22–23`. Mọi so sánh có cơ chế chỉ dùng ảnh tham chiếu khi hai đầu mút đủ hỗ trợ đều cần áp dụng cùng cơ chế cho đối chứng. Trong kiểm tra bổ sung tại cùng 9.336 chấp nhận nhầm, H3 đối xứng chỉ hơn H2 đối xứng 0,116 đpt khi đủ hỗ trợ và 0,049 đpt khi hỗ trợ một nửa. Xem `reviews/routing/README.md:47–59`.

**Giới hạn bắt chước.** Với cùng một bộ ba ảnh, nếu đổi tập tham chiếu mà teacher đổi lựa chọn, một student xác định chỉ nhìn ba ảnh gốc có thể khớp nhiều nhất một trong hai lựa chọn. Cho hai điều kiện trọng số ngang nhau, $F$ lần đổi theo cả hai chiều trên $N$ bộ ba không hòa, trần đồng thuận với teacher là $1-F/(2N)$. Mở rộng phép tính của `reviews/graph_prior.md` sang hai encoder lịch sử thu được

| Seed A0 | Số bộ ba giao chéo | Đổi theo / ngược danh tính được hỗ trợ | Trần đồng thuận H3 |
|---:|---:|---:|---:|
| 42 | 12.981 | 10.617 / 76 | 58,81% |
| 43 | 12.059 | 9.977 / 51 | 58,42% |
| 44 | 13.944 | 11.394 / 59 | 58,93% |

Các số đếm gộp lấy từ `reviews/replication/seed42.csv:4`, `reports/digiface/connectivity/crossover.csv` và `reviews/replication/seed44.csv:4`. Mỗi encoder tự chọn cặp gần hòa, các danh tính được dùng lại và môi trường huấn luyện khác nhau. Không xem đây là ba quần thể độc lập. Giới hạn áp dụng cho sự đồng thuận với H3 trên hai bối cảnh mâu thuẫn. Nhãn danh tính giữ nguyên, nên student hoàn toàn có thể phân loại đúng hơn trần này. Cũng không thể dùng trần ấy để bác bỏ A5v2 hoặc một teacher luôn nhìn tập tham chiếu cân bằng.

### 5.2. Phép thử chuyển tín hiệu sang encoder

Trong thí nghiệm một bước, teacher chỉ **chọn** các bộ ba. Dấu của loss luôn lấy từ nhãn. Từng người cho bốn bộ ba khó theo cosine, chọn hai trong số đó bằng biên thấp hơn qua hai phép lấy ảnh tham chiếu. Các nhánh dùng cùng loss $\operatorname{softplus}((s_{an}-s_{ap})/0{,}125)$, chuẩn gradient phụ bằng 10% chuẩn ArcFace trước cắt. Trạng thái encoder, đầu phân loại, BatchNorm và momentum được phục hồi ở mỗi nhánh. Các nhóm ảnh đo gồm ảnh đầu mút, tám ảnh khác của chính người huấn luyện và ảnh development của người không tham gia huấn luyện. Tám ảnh khác chỉ bị giữ ngoài phép cập nhật đang xét, có thể đã xuất hiện trong quá trình huấn luyện trước. Xem `studies/transfer_select.py:18–27,70–107`, `studies/transfer_step.py:40–91` và `studies/transfer_trial.py:123–155`.

Từ 540 hàng cập nhật với 18 nhóm ghép cặp trên mỗi snapshot, tính lại cả 81 chênh lệch biên trung bình development và khoảng bootstrap 5.000 lần, đều khớp bảng gốc trong sai số $10^{-12}$. Bảng sau dùng đơn vị **một phần triệu cosine**. Hai cột cuối tính thêm trực tiếp từ dữ liệu từng nhóm với cùng phép lấy mẫu. Các khoảng là khoảng riêng lẻ 95% có điều kiện trên snapshot, không hiệu chỉnh nhiều so sánh.

| Snapshot A0 | H3 đúng ở cả hai lượt, trên 1.152 bộ ba | H3 − A0 | H3 − tâm có trọng số | H3 − chọn đều | H3 − nối lại cạnh |
|---|---:|---:|---:|---:|---:|
| 2, lịch 77 | 0% | +799,3 [642,2, 952,7] | +5,2 [−151,3, 136,4] | −111,0 [−263,1, 6,2] | −3,2 [−136,0, 112,4] |
| 30, lịch 30 riêng | 82,29% | +38,0 [5,0, 73,8] | +13,4 [−5,3, 31,3] | +1,2 [−25,4, 28,1] | −1,9 [−25,2, 21,0] |
| 77, lịch 77 | 100% | +4,2 [−13,2, 23,8] | +2,4 [−11,4, 16,2] | −0,8 [−11,3, 9,2] | +0,2 [−10,5, 10,5] |

Nguồn là `reviews/transfer/updates.csv:2–541`, `choices.csv:2–55`, `transfer.csv:2–82` cùng thư mục và phương pháp ở `studies/transfer_trial.py:158–187`. Ba snapshot đều từ seed 43, các nhóm được dùng lại qua các mốc. Hệ số học giả định là 0,01 ở cả ba mốc, kể cả sau khi lịch thật đã kết thúc.

Hai kết quả giải thích vì sao độ đúng teacher là chỉ báo yếu. Ở epoch 2, H3 gần như luôn cho cùng dấu qua hai lượt (99,91%) nhưng không có bộ ba nào đúng ở cả hai lượt. Chọn đều trong tập khó vẫn cho biên development tăng 910,3 so với A0. Ở epoch 77, H3 đúng ở cả hai lượt trên mọi bộ ba, song chỉ trùng 49,31% lựa chọn với tâm có trọng số. Hai phép chọn độc lập, mỗi phép lấy ngẫu nhiên đều 2 trong 4, sẽ trùng 50% theo kỳ vọng. Mức gần 50% này chỉ là mốc tham khảo, không chứng minh hai quy tắc độc lập. Mặc dù hai bộ chọn khác nhau, lợi thế biên development của H3 so với tâm chỉ +2,4. Cùng mốc, H3 hơn A0 lần lượt +1.513,2 trên ảnh đầu mút, +181,1 trên ảnh khác cùng người và +4,2 trên người development. Đại lượng đo ở đây là biên trên bộ ba khó. Đánh giá TAR cần phép thử xác minh riêng.

Khi khởi động lại từ mốc 30 của lịch ngắn, 60 bước liên tiếp với hệ số học 0,001 và lựa chọn đã cố định cho kết quả tương tự. H3 đối xứng nhận đúng thêm 4/6.750 cặp so với A0 tiếp tục học, chỉ thêm 1 so với trạng thái ban đầu. Chênh lệch so với A0 là +0,059 [−0,119, +0,237] đpt, so với tâm là +0,030 [−0,089, +0,148] đpt. Ở đúng 1.117 chấp nhận nhầm, H3 đối xứng, chọn đều và tâm đều đạt 75,422% TAR. Nguồn là `reviews/transfer/short/rates.csv:2–13` và `contrasts.csv:9,31`. Đây là thí nghiệm development với một luồng cập nhật. Nó chưa đo việc huấn luyện nguyên lịch bằng một teacher độc lập.

## 6. Đối chiếu với công trình gần nhất

Các công trình dưới đây được chọn theo thông tin bổ sung mà teacher dùng, loại quan hệ được truyền và dữ liệu cần khi suy luận. Kết quả công bố trên các benchmark khác không được dùng làm số đo cho DigiFace.

| Công trình và trạng thái | Cơ chế liên quan và đối chứng cần có |
|---|---|
| Iscen và cộng sự, [Mining on Manifolds: Metric Learning without Labels](https://arxiv.org/abs/1803.11095), bản tác giả 2018 | Dùng bất đồng giữa lân cận trực tiếp và đa tạp để khai thác ví dụ khó. Đã có tiền lệ dùng đường đi để chọn mẫu. So sánh với chọn khó trực tiếp, giữ số mẫu mỗi người. |
| Park và cộng sự, [Relational Knowledge Distillation](https://arxiv.org/abs/1904.05068), bản tác giả 2019 | Truyền quan hệ khoảng cách và góc giữa mẫu. Bất kỳ đề xuất nào dùng teacher độc lập cần đối chứng truyền khoảng cách trực tiếp trên đúng các ảnh đó. |
| Kim và cộng sự, [Self-Taught Metric Learning without Labels](https://arxiv.org/abs/2205.01903), bản tác giả 2022 | Teacher trung bình trượt dự đoán quan hệ qua ngữ cảnh lân cận. Đổi từ cùng encoder sang trung bình trượt là thay nguồn đích, tự nó chưa chứng minh ích lợi riêng của khuếch tán. |
| Liao và cộng sự, [Supervised Metric Learning to Rank for Retrieval via Contextual Similarity Optimization](https://proceedings.mlr.press/v202/liao23b.html), ICML 2023 | Tối ưu tương đồng theo ngữ cảnh cùng cosine. Cần đối chứng dựa trên chồng lấn láng giềng trước khi quy lợi ích cho các bước giữa ảnh tham chiếu. |
| **Zeng và cộng sự, [Improving deep metric learning via self-distillation and online batch diffusion process](https://link.springer.com/article/10.1007/s44267-024-00051-0), Visual Intelligence 2024, mục 3.2–3.4** | Tiền lệ sát nhất về tự chưng cất qua khuếch tán trong lô. Teacher là bản đóng băng của epoch trước. Toán tử có khởi động lại $(1-\omega)(I-\omega S)^{-1}D$ làm trơn các hàng tương đồng teacher, sau đó khớp với student. Khác A5v2 ở nguồn teacher, toán tử và đích. Chỉ thêm EMA hay tăng số bước chưa tạo được đóng góp độc lập. |
| [TopoFR: A Closer Look at Topology Alignment on Face Recognition](https://proceedings.neurips.cc/paper_files/paper/2024/hash/419b6c974712adb884bfbbeea8e94d1b-Abstract.html), NeurIPS 2024 | Dùng đồng điều bền vững để căn chỉnh cấu trúc giữa đầu vào và biểu diễn. Bảo toàn tô pô đã là một hướng huấn luyện nhận dạng khuôn mặt. KL của điểm cuối không tự chứng minh cùng tính chất. |
| Huang và cộng sự, [Improving Face Recognition from Hard Samples via Distribution Distillation Loss](https://www.ecva.net/papers/eccv_2020/papers_ECCV/html/7177_ECCV_2020_paper.php), ECCV 2020 | Truyền phân phối điểm từ mẫu dễ sang mẫu khó. Nên đo riêng thay đổi phân phối và số cặp cụ thể được sửa hoặc bị mất. |
| Zhang và cộng sự, [Pose-Invariant Face Recognition via Adaptive Angular Distillation](https://cdn.aaai.org/ojs/20249/20249-13-24262-1-2-20220628.pdf), AAAI 2022 | Nhiều ảnh gần chính diện tạo tâm teacher cho nhận dạng khác tư thế. Khi có nhãn góc thật, đây là đối chứng gần cho teacher nhiều góc nhìn. Khối tên tệp DigiFace chưa phải nhãn tư thế. |
| Liu và cộng sự, [CoupleFace: Relation Matters for Face Recognition Distillation](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136720674.pdf#page=7), ECCV 2022 | Dùng đại diện danh tính và bộ nhớ đặc trưng để tìm quan hệ dễ nhầm. So sánh với lấy các lớp âm gần nhất trước khi thêm cạnh mới. |
| Huang và cộng sự, [Evaluation-Oriented Knowledge Distillation for Deep Face Recognition](https://openaccess.thecvf.com/content/CVPR2022/papers/Huang_Evaluation-Oriented_Knowledge_Distillation_for_Deep_Face_Recognition_CVPR_2022_paper.pdf#page=4), CVPR 2022 | Dùng ngưỡng theo nhiều mức FPR và quan hệ ảnh hưởng tới sai khác quyết định. Hai ứng viên gần bằng điểm vẫn có thể nằm cùng phía và rất xa ngưỡng xác minh. |
| Yu và cộng sự, [ICD-Face: Intra-class Compactness Distillation for Face Recognition](https://openaccess.thecvf.com/content/ICCV2023/papers/Yu_ICD-Face_Intra-class_Compactness_Distillation_for_Face_Recognition_ICCV_2023_paper.pdf#page=4), ICCV 2023 | Dùng bộ nhớ teacher và student để khớp phân phối tương đồng cùng lớp. Đối chứng trực tiếp cho chủ trương kéo gần các ảnh cùng người. |
| Boutros và cộng sự, [AdaDistill: Adaptive Knowledge Distillation for Deep Face Recognition](https://arxiv.org/abs/2407.01332), bản tác giả 2024 | Thay đổi độ phức tạp của đích theo tiến trình học thông qua tâm lớp từ teacher. Với cùng ngân sách ảnh, cần tách lợi ích của tâm lớp khỏi lợi ích của đường đi. |
| Mishra và Uikey, [Unified Knowledge Distillation Framework: Fine-Grained Alignment and Geometric Relationship Preservation for Deep Face Recognition](https://arxiv.org/html/2508.11376v1), [tác giả ghi nhận đã được IJCB 2025 chấp nhận](https://arxiv.org/abs/2508.11376) | Căn chỉnh từng mẫu khó và các ma trận tương đồng giữa lô hiện tại với hai hàng đợi đặc trưng. Khi mở rộng ngoài lô, đối chứng cần có cùng kích thước và độ mới của bộ nhớ. |
| **Lv và cộng sự, [Efficient Cluster-Based Knowledge Distillation for Deep Face Recognition](https://www.researchgate.net/publication/403187858_Efficient_Cluster-Based_Knowledge_Distillation_for_Deep_Face_Recognition), IEEE Transactions on Sustainable Computing 11(3), 2026, bản toàn văn, [DOI chính thức](https://doi.org/10.1109/TSUSC.2026.3677896)** | Chọn cụm âm gần, cụm dương cùng danh tính và căn chỉnh tâm. Đề xuất học nhiều vùng trong một danh tính cần vượt đối chứng nhiều tâm dùng đúng các ảnh ấy. |
| Liu và cộng sự, [AnchorFace: Boosting TAR@FAR for Practical Face Recognition](https://cdn.aaai.org/ojs/20063/20063-13-24076-1-2-20220628.pdf#page=3), AAAI 2022 | Tạo cặp từ bộ nhớ, ước lượng ngưỡng và làm trơn tiêu chí nhận đúng, nhận nhầm. Đây là đối chứng trực tiếp nếu mục tiêu chuyển sang đuôi điểm khác người. |
| [RCF-Face: Risk-Calibrated Factorization for Lightweight Face Verification Under Composite Disturbances](https://www.mdpi.com/2079-9292/15/12/2497), Electronics 2026 | Kết hợp tách yếu tố gây nhiễu với phạt đuôi điểm theo FAR. Cần chỉ rõ yếu tố nào được thay đổi và cách đo còn giữ thông tin danh tính. |
| Dai, [A two-level quantile-gap loss on sample pairs: training face recognition with one photo per identity](https://arxiv.org/html/2612.37919v1), **tiền ấn bản ngày 22/12/2026** | Tính trung bình đuôi trên của điểm khác người ở hai mức FMR trên bộ nhớ và đuôi dưới cosine với tâm lớp thật. Chưa thể coi đây là bằng chứng độc lập cho DigiFace. Ý tưởng phạt hai đuôi nói chung đã có tiền lệ rất gần. |

**Phạm vi tra cứu.** Rà soát có mục tiêu ngày 31/12/2026 UTC trên web, arXiv và các trang kỷ yếu, tập trung vào công trình đến hết năm 2026. Truy vấn tiêu biểu là `deep metric learning online batch diffusion self distillation graph random walk context neighbors`, `face recognition knowledge distillation relational graph contrastive manifold CVPR ECCV 2026`, `face verification ranking loss low FAR hard pair adaptive topology impostor tail training` và `AnchorFace face recognition FPR anchor target quantile memory`. Tiếp theo tra cứu theo tên bài để đối chiếu phương pháp và năm. Các bản chỉ đối chiếu qua arXiv được nêu là bản tác giả hoặc tiền ấn bản. Tra cứu này không phải tổng quan hệ thống có danh mục loại trừ và không xác lập quyền ưu tiên học thuật.

## 7. Quyết định nghiên cứu và phép thử có thể bác bỏ giả thuyết

**Giữ ArcFace làm mốc xác minh một ảnh mỗi bên.** Hiện chưa có cơ sở để tăng hệ số teacher cho tới khi nhìn thấy KL lớn hơn, tiếp tục mở rộng số bước hay chọn một epoch thuận lợi. Các kết quả đối chứng đã thu hẹp được hai câu hỏi đáng kiểm tra.

### 7.1. Giá trị nhân quả của teacher theo giai đoạn

`dynamic_study.py:17–74` đã triển khai kế hoạch giảm $\beta$, chưa có kết quả huấn luyện DigiFace được lưu cho kế hoạch này. Chạy thử `python -m face.dynamic_study --seeds 42 --match-lr` cho tổng $\beta$ và tổng $\mathrm{LR}\times\beta$ lần lượt là 555,025 và 13,50222 ở lịch đầy đủ, 127,525 và 5,94683 ở lịch giảm sớm, 127,525 và 3,10233 ở lịch yếu, 244,452 và 5,94683 ở lịch khớp hệ số học. Không có cách ghép nào trong số đó buộc hướng gradient, cắt chuẩn và momentum trùng nhau.

Nếu mục tiêu là **đóng góp cuối lịch của riêng teacher**, cần một can thiệp hẹp hơn. Từ cùng trạng thái A5v2 cuối epoch 30 của lịch 77, sao chép toàn bộ mô hình, optimizer, scaler, scheduler và trạng thái lấy mẫu. Cố định thứ tự lô và augment qua ba nhánh.

1. Tiếp tục $L_{\mathrm{Arc}}+\beta(L_{\mathrm{A3}}+10\bar C)$.
2. Tiếp tục $L_{\mathrm{Arc}}+\beta L_{\mathrm{A3}}$, tức đặt hệ số riêng của $\bar C$ về 0.
3. Tiếp tục $L_{\mathrm{Arc}}$.

Hiệu 1 trừ 2 đo phần teacher tăng thêm trong điều kiện vẫn có A3. Hiệu 2 trừ 3 đo A3 khi cùng có lịch sử học với teacher. Hiệu 1 trừ 3 đo cả đồ thị. Chỉ so A5v2 chạy từ đầu với A3 chạy từ đầu không trả lời được câu hỏi này. Nếu không còn checkpoint trung gian đầy đủ, phải tái huấn luyện tiền tố theo lịch 77. Snapshot cuối của lịch 30 có lịch sử hệ số học khác. Mốc 30 được gợi ý từ dữ liệu cũ, cần cố định trước khi mở một tập xác nhận mới.

Để hỏi **teacher sớm có để lại hiệu ứng kéo dài hay không**, dùng tiền tố A0 đến epoch 2 rồi phân ngẫu nhiên trong từng seed giữa A3 và A5v2 cho epoch 3–10. Từ epoch 11 áp dụng A3 cho cả hai. Có thể bổ sung hai nhánh tiếp tục hoặc bật lại teacher sau epoch 10, tạo thiết kế hai giai đoạn với cùng $\beta L_{\mathrm{A3}}$ và kiểm tra tương tác sớm × muộn. Phải định trước một tương phản chính. Không cần thực hiện cả hai thiết kế nếu ngân sách chỉ đủ trả lời một câu hỏi.

Báo cáo thêm chuẩn và góc của chênh lệch gradient theo lớp, trước và sau khi cắt, cùng độ lệch cập nhật thực sau SGD. Đo trên cùng trạng thái ngay trước phân nhánh để tách hiệu ứng cục bộ khỏi sự khác nhau của quỹ đạo. Đích cuối vẫn là TAR với ngưỡng được hiệu chuẩn riêng tại FAR 0,1% trên người độc lập, FAR thực, so sánh cùng số chấp nhận nhầm và phân bố lỗi theo danh tính. Cần ghép seed, định trước ngưỡng lợi ích thực dụng và cách xử lý nhiều phép thử. Muốn kết luận tác động muộn không đáng kể, khoảng tin cậy phải nằm trong biên tương đương đã chọn. Chỉ chứa 0 là chưa đủ.

### 7.2. Có thành phần nào của teacher nhiều ảnh có thể truyền được?

Với đầu vào cố định $x$ mà student thấy, giả sử teacher cho phân phối $Q_R$ trên **cùng tập ứng viên** khi đổi ảnh tham chiếu $R$. Gọi $\bar Q=\mathbb E[Q_R\mid x]$. Mọi student $S(x)$ thỏa

$$
\mathbb E[D_{\mathrm{KL}}(Q_R\Vert S)\mid x]
=\mathbb E[D_{\mathrm{KL}}(Q_R\Vert\bar Q)\mid x]
+D_{\mathrm{KL}}(\bar Q\Vert S).
$$

Đẳng thức có ngay khi chèn $\log\bar Q$ vào hiệu hai logarit rồi lấy kỳ vọng. Hạng thứ nhất là phần biến động theo bối cảnh mà student thiếu ảnh tham chiếu không thể học theo từng lần đổi ảnh. Hạng sau mới là sai khác với đích trung bình có thể quan sát qua nhiều phép rút. Một student dùng ma trận Gram của các vector đơn vị còn có thêm ràng buộc về tính đối xứng và hạng. Không được dùng đẳng thức này khi tập ứng viên đổi mà chưa căn chỉnh miền hỗ trợ.

Một phép sàng lọc trước khi huấn luyện dài là giữ cố định ảnh đầu mút trên **train**, tạo các lượt tham chiếu tách biệt có cân bằng số ảnh mỗi người và các lượt thay người đối chứng. So sánh biến động theo bối cảnh với chênh lệch của đích trung bình so với điểm trực tiếp, H2 và tâm có trọng số. Nếu chỉ biến động tăng còn đích trung bình không giúp dự đoán sai quyết định trên ảnh giữ riêng, dừng nhánh chưng cất. Nếu có phần ổn định, thử truyền **độ lệch có dấu quanh ngưỡng** từ teacher độc lập trên dữ liệu train. So với truyền quan hệ trực tiếp của chính teacher, chỉ dùng tâm, chọn theo ngưỡng kiểu EKD và dùng bộ nhớ cặp khó kiểu AnchorFace. Giữ nguyên ảnh, số ví dụ, độ mới bộ nhớ và cường độ gradient giữa các nhánh. Nhánh xáo trộn đích trong từng tầng độ khó giúp phát hiện lợi ích đơn thuần từ thay trọng số.

Đây là đề xuất kiểm chứng. Hai lượt mà H3 chọn bộ ba trong dữ liệu hiện tại chưa ghi phân phối xác suất từng ứng viên, nên chưa thể tính hạng biến động nói trên. Nếu lợi ích chỉ có khi nhìn thấy tập tham chiếu lúc xác minh, kết luận phù hợp là kết quả của bài toán dùng nhiều ảnh khi suy luận. Chỉ khẳng định lợi ích cho encoder một ảnh khi vượt qua cả đối chứng trực tiếp mạnh nhất và ArcFace trên nhiều seed cùng danh tính mới, sau đó kiểm tra chuyển miền sang ảnh thật.

## 8. Kiểm tra tái lập từ kho công khai

Các đoạn Python dưới đây chạy tại thư mục gốc `diffusion-researchs`, không cần dữ liệu ảnh. Môi trường kiểm tra sử dụng PyTorch 2.10.0 và NumPy 2.5.4 trên CPU. Đã chạy 105 phép thử liên quan với lệnh sau trên zsh. Không có bước huấn luyện GPU hoặc trích xuất lại embedding từ checkpoint riêng. Kho lưu số liệu tổng hợp nên phép tính lại chỉ kiểm phần sau khi hình thành các CSV.

```sh
python -B -m pytest -p no:cacheprovider -q face/tests/test_{conditional_loss,teacher_gradients,dynamic,residual,degree,positive_study,transfer*,support*}.py
```

### 8.1. Tỷ trọng theo epoch và khoảng bootstrap của phép cập nhật

```python
from csv import DictReader
from pathlib import Path
import numpy as np

D = Path("face/reports/digiface")
R = Path("face/reviews/transfer")
def rows(file):
    with file.open(encoding="utf-8") as stream:
        return list(DictReader(stream))

def col(table, name):
    return np.array([float(row[name]) for row in table])

s = rows(D / "teacher_signal.csv")
assert np.array_equal(col(s, "epoch"), np.arange(3, 78))
c = col(s, "conditional_x10")
mass = col(s, "auxiliary") - c
share = c / (mass + c)
assert np.allclose(share, col(s, "conditional_share"))
print([3 + min(i for i in range(75) if share[i:].max() < b)
       for b in (.1, .01, .001, .0001)])
for e in (10, 30):
    for term in (c, mass):
        for ramp in ([1/300, 151/300], [.5, 1.]):
            x = term * np.array([*ramp] + [1.]*73)
            print(e, "conditional" if term is c else "mass",
                  x[:e-2].sum() / x.sum())

updates = rows(R / "updates.csv")
draw = np.random.default_rng(1310).integers(18, size=(5000, 18))
def contrast(stage, method, control):
    def values(name):
        group = [u for u in updates
                 if u["stage"] == str(stage) and u["method"] == name]
        assert [int(u["episode"]) for u in group] == list(range(18))
        return col(group, "delta_development")
    d = values(method) - values(control)
    return np.r_[d.mean(), np.quantile(d[draw].mean(1), [.025, .975])]

table = rows(R / "transfer.csv")
assert len(table) == 81 and len(updates) == 540
for row in table:
    result = contrast(row["stage"], row["method"], row["control"])
    fields = ("delta_development", "dev_low", "dev_high")
    assert np.allclose(result, [float(row[k]) for k in fields],
                       atol=1e-12, rtol=0)
for e in (2, 30, 77):
    for ctrl in ("A0", "centroid", "uniform", "rewired"):
        print(e, ctrl, 1e6 * contrast(e, "h3", ctrl))
```

### 8.2. Hai cận của KL trên dữ liệu giả lập

Ở đây các điểm cùng lớp có thêm một vector ngẫu nhiên chung nhân với hệ số `strength`. Dùng ma trận chuyển từ chính kho và lũy thừa ma trận FP64. Các số in ra theo thứ tự là cường độ, trung bình $p$, KL, cận $B$, cận theo độ rộng, cận dưới và cận trên theo tỷ số điểm cuối. Hàng cuối in tổng số hàng đã kiểm với cận đường đi.

```python
import torch
from face.graph import log_affinity, teacher_transition, transition

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
torch.manual_seed(881)
y = torch.arange(16).repeat_interleave(8)
M = y[:, None] == y[None, :]
count = 0
for strength in (0., 0.5, 1., 2., 4., 8.):
    z = torch.randn(128, 512) + strength * torch.randn(16, 512)[y]
    K = log_affinity(z, 0.25)
    P, T = transition(K), teacher_transition(K, M)
    A = P*M
    p = A.sum(1)
    assert torch.allclose(A, p[:, None]*T, rtol=1e-12, atol=1e-14)
    width = (p.log().view(16, 8).amax(1)-p.log().view(16, 8).amin(1))[y]
    power = torch.linalg.matrix_power
    for t in (1, 2, 3, 4, 8):
        tm = power(T,t)
        block = power(P,t)*M
        m, q = block.sum(1), power(A,t).sum(1)
        S = block/m[:,None]
        kl = (torch.special.xlogy(tm,tm)-torch.special.xlogy(tm,S)).sum(1)
        path = m.log() - sum(power(T,k) @ p.log() for k in range(t))
        upper = (m/q).log() + ((t-1)*width)**2/8
        assert (kl >= -1e-12).all() and (kl <= path+1e-12).all()
        assert (path <= upper+1e-12).all()
        if t >= 2:
            v = (S[M]/tm[M]).reshape(128,8)
            ratio = (tm[M].reshape(128,8)*(v-1).square()).sum(1)
            low = ratio/(2*v.amax(1).square())
            high = ratio/(2*v.amin(1).square())
            assert (low <= kl+1e-12).all() and (kl <= high+1e-12).all()
        count += len(m)
        if t == 4:
            print(strength, *(float(a.mean()) for a in (p,kl,path,upper,low,high)))
print(count)
```
