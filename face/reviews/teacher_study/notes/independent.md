# Khuếch tán có dự báo được khi nào hai ảnh đăng ký giúp xác minh?

**Phản biện độc lập, 31/12/2026 UTC.** Cơ sở là mã và số tổng hợp công khai tại [7741fb8](https://github.com/dathuynh1108/diffusion-researchs/tree/7741fb8ec7dd2406cbb14daf4178d6f85c94385b/face/reviews). Mục 1 đối chiếu thí nghiệm đã công bố trong kho. Mục 2–4 trình bày suy luận và giả thuyết. Mục 5 chỉ dùng dữ liệu tổng hợp sinh từ phân phối xác định. Mục 6 đề xuất thí nghiệm mới. Chưa kiểm nghiệm cách hiệu chỉnh đề xuất trên ảnh thật.

**Kết luận.** Một thử nghiệm đáng làm là dự báo *dấu và độ lớn của lợi ích sát ngưỡng* theo điều kiện chụp, trước khi thử thay điểm xác minh. Câu hỏi về khuếch tán chỉ có ý nghĩa khi các điều kiện gần nhau dự báo được lợi ích tương tự trên người mới. Trên một trục góc quay đều, Gaussian một bước là đối chứng rất mạnh. Mô phỏng dưới đây cho thấy cả hai cách làm trơn có thể cùng thắng, cùng thua, hoặc cùng tạo ấn tượng sai nếu so tại các tỷ lệ chấp nhận sai khác nhau.

## 1. Bằng chứng nào còn thiếu?

Gọi $q$ là ảnh truy vấn, $a,b$ là hai ảnh đăng ký. Cả ba vector đã chuẩn hoá. Đặt $C=a^\top b$, $M=q^\top(a+b)/\|a+b\|$, $S=M-0{,}1C$ và

$$
R=D^2=\frac{(q^\top a-q^\top b)^2}{2(1-C)}.
$$

$R$ ở đây là bình phương hình chiếu lên hướng chênh giữa hai ảnh, khác với khoảng cách khuếch tán $D_t^2$. Khi $a=b$ không có hướng chênh, khi $a=-b$ không có hướng trung bình. Giao thức phải xử lý riêng các ca suy biến và kiểm tra độ ổn định khi $C$ gần 1. Những đại lượng trên chỉ dùng ba cosine, theo [phân tích Gram của nhóm](https://github.com/dathuynh1108/diffusion-researchs/blob/7741fb8/face/reviews/robust/GEOMETRY.md).

* **MS1MV2.** Ở cùng 12.796 chấp nhận sai toàn tập, $S+R$ hơn $M$ 79 và hơn $S$ 26 chấp nhận đúng trên 32.000 truy vấn. Khi cố định ba chấp nhận sai trên từng mẫu đăng ký, $S$ cho cùng quyết định với $M$, còn $S+R$ hơn 21 ca, khoảng 95% từ −0,019 tới +0,144 điểm phần trăm. Khi chuyển ngưỡng từ tập khác, $S+R$ hơn $M$ 92 chấp nhận đúng đồng thời tăng 513 chấp nhận sai. Ba cách tính trả lời ba câu hỏi riêng. [Báo cáo và khoảng bất định](https://github.com/dathuynh1108/diffusion-researchs/blob/7741fb8/face/reviews/robust/README.md).
* **CFP nghiêng.** Cộng lại `bonus_sum` và `count` từ [bands.csv](https://github.com/dathuynh1108/diffusion-researchs/blob/7741fb8/face/reviews/robust/profile/bands.csv) theo từng lớp, rồi lấy tổng thứ nhất chia tổng thứ hai, cho bảng bên dưới. [Mã chọn dải](https://github.com/dathuynh1108/diffusion-researchs/blob/7741fb8/face/studies/axis_profile.py#L70-L86) dùng $|S-t|\leq0{,}01$. [Luồng xuất số](https://github.com/dathuynh1108/diffusion-researchs/blob/7741fb8/face/studies/axis_profile.py#L206-L238) chỉ lấy dải ở chế độ chuyển ngưỡng giữa các nhóm thành phần. Hai mươi lần chọn lại ảnh dùng chung 447 thành phần danh tính.

| FAR mục tiêu | Số cặp cùng / khác người trong dải | Trung bình $R$ cùng / khác người | Hiệu | Thay đổi số nhận đúng khi cộng $R$ ở cùng số nhận sai mỗi lần chọn |
|---|---:|---:|---:|---:|
| $10^{-3}$ | 111 / 1.451 | 0,011749 / 0,008741 | +0,003008 | −4 |
| $10^{-4}$ | 292 / 176 | 0,009765 / 0,014089 | −0,004324 | −151 |

Cột cuối là [ROC trên toàn bộ cặp](https://github.com/dathuynh1108/diffusion-researchs/blob/7741fb8/face/reviews/robust/profile/README.md), với 199 và 19 chấp nhận sai mỗi lần, khác tập dùng tính dải. Dấu ở $10^{-3}$ đã cảnh báo giới hạn của suy luận từ trung bình gần ngưỡng đến một bước hữu hạn. Dải khá rộng, ngưỡng của các nhóm khác nhau, nhãn có lặp và hệ số tăng thẳng từ 0 lên 1. **Không thể suy ra đạo hàm thật hoặc hiệu quả trên người mới từ hai dòng này.** Chỉ 176 quan sát khác người trong dải nghiêm ngặt, kể cả các lần lặp, không đủ để chia nhỏ tuỳ ý theo nhiều trục.

* **Đồ thị danh tính.** [Đối chiếu 54 cấu hình](https://github.com/dathuynh1108/diffusion-researchs/blob/7741fb8/face/reviews/distance/README.md) đã bao gồm cách chỉ đi qua gallery tham chiếu cố định. Do đó chỉ bỏ các probe khác khỏi đồ thị chưa phải phép thử mới. [Thí nghiệm theo chuyển động](https://github.com/dathuynh1108/diffusion-researchs/blob/7741fb8/face/reviews/motion/README.md#checks-that-changed-the-interpretation) còn cho thấy trừ một dự báo học từ đích tráo ngẫu nhiên gần như lặp lại mức tăng định danh của phần dư. Cần kiểm tra trực tiếp liệu đại lượng được làm trơn có dự báo được mục tiêu độc lập.

**Kiểm tra tính khả thi từ pilot mới.** [Bảng dải của pilot](../results/v1/bands.csv) dùng hai encoder khác, danh sách người và cách chia khác thí nghiệm trong kho. Ở $10^{-4}$ với truy vấn nghiêng, tập hiệu chuẩn chỉ có 7 cặp cùng người trong dải cho CNN và 4 cho ViT. Cả tám tổ hợp của encoder, loại truy vấn và FAR đều dưới 20 cặp cùng người, mức tối thiểu đặt trước trong [kế hoạch](../PILOT_PLAN.md). Còn thiếu dữ liệu để ước lượng ngay cả dấu chung theo tiêu chí này. Chia tiếp theo góc chụp lúc này sẽ chủ yếu đo ảnh hưởng của giả định làm trơn. Bảng này được đọc sau khi mô phỏng ở mục 5 đã chạy. Xem thêm [đối chiếu điểm hai ảnh](templates.md) và [phạm vi kiểm soát lỗi](frontier.md).

## 2. Một thay đổi có thể bác bỏ được

**Câu hỏi.** Khi đã biết hai ảnh và điều kiện chụp, liệu dấu của phần thông tin thêm từ $R$ tại ngưỡng có lặp lại giữa người, phiên và camera? Nếu có, đồ thị của điều kiện chụp có dự báo dấu và biên độ tốt hơn hồi quy hoặc kernel trực tiếp cùng dữ liệu?

Một đỉnh $z$ biểu diễn điều kiện quan sát được, chẳng hạn tổ hợp góc quay hai ảnh đăng ký và ảnh truy vấn, cùng mức mờ đo độc lập. Có thể bắt đầu bằng vài ô góc quay, tách trục trái và phải. Khi hai đầu mút có vai trò tương đương, sắp thứ tự theo cùng quy tắc định trước hoặc dùng đặc trưng bất biến hoán vị. Không lấy ID, ảnh probe của người khác, nhãn đúng sai lúc thử, hoặc chính $R$ để gán ô. Giữ riêng giá trị $C$ làm biến đối chứng. Độ tin cậy detector có thể phản ánh vai trò ảnh nghiêng, nên không mặc nhiên coi đây là đo chất lượng độc lập. Góc ước lượng từ landmark cũng cần kiểm tra với góc biết trước.

Đồ thị để ước lượng một hàm vô hướng trên điều kiện chụp bằng dữ liệu phát triển. Điểm của một bộ ba thử được tính tra bảng, không phụ thuộc danh sách những người đồng thời có mặt. Cách này khác phép [thử H2](../PILOT_PLAN.md) làm trơn **vector dịch chuyển trung bình** theo góc. H2 có thể thất bại ngay cả khi lợi ích điều kiện còn dự báo được và ngược lại. Cả hai đều chưa đủ để suy ra một đa tạp chuyển động riêng của từng người.

### Triệt thay đổi tỷ lệ nhận sai ở bậc một

Cho $G$ là cặp cùng người, $I$ là cặp khác người. Trong một ô $z$, dùng ngưỡng gốc $t$ đã chọn trên dữ liệu độc lập. Đặt

$$
\mu_k(z)=\mathbb E[R \mid S=t,z,k],\qquad
\Delta(z)=\mu_G(z)-\mu_I(z),\qquad
S_\varepsilon=S+\varepsilon h(z)[R-c(z)].
$$

Giả sử có mật độ $f_k(s\mid z)$ dương và trơn gần $t$ cùng các moment có điều kiện liên tục, đủ để đổi thứ tự đạo hàm và tích phân. Với $c,h$ đã cố định, tích phân theo $S$ từ cận dưới $t-\varepsilon h(z)(R-c(z))$, rồi lấy trung bình theo $R$, cho

$$
\left.\frac{d}{d\varepsilon}\Pr(S_\varepsilon>t\mid z,k)\right|_0
=f_k(t\mid z)h(z)(\mu_k(z)-c(z)).
$$

Nếu biết đúng $c(z)=\mu_I(z)$, đạo hàm tỷ lệ chấp nhận sai trong ô bằng 0. Đạo hàm TAR bằng $f_G(t\mid z)h(z)\Delta(z)$. Chọn $h$ cùng dấu với $\Delta$ cho hướng cải thiện cục bộ, nếu biên độ khác 0. Khi tái hiệu chỉnh ngưỡng riêng từng ô để giữ FAR, đạo hàm ngưỡng là $h(z)(\mu_I(z)-c(z))$. Vì thế đạo hàm TAR sau tái hiệu chỉnh vẫn là $f_G h\Delta$ cho mọi $c$. Trong một ô, trừ $h c$ chỉ tịnh tiến điểm. Xem nền tảng về [đạo hàm phân vị](https://arxiv.org/abs/math/0104190) và [tối ưu độ nhạy ở FPR cố định](https://doi.org/10.1002/bimj.202000210).

Có bốn giới hạn quan trọng.

1. Khi dùng một ngưỡng gốc chung, mệnh đề giữ nguyên **mức sai sẵn có trong ô ở bậc một**. Các ô có thể có FAR rất khác nhau từ trước. Một ô thường gồm nhiều mẫu đăng ký, nên cũng chưa kiểm soát được rủi ro của từng mẫu.
2. Trung bình trên $|S-t|\le b$ là xấp xỉ. Nếu có nhiều điểm trùng, phân vị thực nghiệm thay đổi theo bước nhảy. Cần đếm trực tiếp cặp đổi quyết định khi tăng hệ số hữu hạn.
3. Ngay cả với tâm đúng, nếu $S\mid I,z$ chuẩn tắc và $R$ độc lập với $S$ trong ô, đạo hàm bậc hai của FAR tại 0 là $t\phi(t)h(z)^2\operatorname{Var}_I(R\mid z)$, dương khi $t>0$ và có biến thiên. $\phi$ là mật độ chuẩn. Triệt bậc một không bảo đảm FAR khi triển khai.
4. Nếu $\Delta=0$, các phân phối vẫn có thể khác nhau ở phương sai hoặc đuôi. Kết luận chỉ loại trừ lợi ích tuyến tính cục bộ theo $R$ tại ngưỡng đang xét.

### Một sai lệch khi ước lượng đồng thời hệ số và tâm

Giả sử $\widehat\mu_G,\widehat\mu_I$ là hai vector ước lượng không chệch, độc lập giữa hai lớp, và $H$ là phép làm trơn tuyến tính cố định. Đặt $\hat h=H(\widehat\mu_G-\widehat\mu_I)$ và $\hat c=H\widehat\mu_I$. Với $\Sigma_I=\operatorname{Cov}(\widehat\mu_I)$, khai triển tích cho từng ô $j$ thu được

$$
\mathbb E[\hat h_j(\mu_{I,j}-\hat c_j)]
=(H\Delta)_j[(\mathrm{Id}-H)\mu_I]_j+
(H\Sigma_I H^\top)_{jj}.
$$

Thành phần cuối không âm, có thể dương ngay khi $\Delta=0$. Một sai số làm $\widehat\mu_I$ thấp đồng thời làm hệ số cao và tâm thấp. Điều này xảy ra cả khi **test đã tách hoàn toàn khỏi fit**. Nếu hai lớp dùng chung danh tính, phải trừ thêm phần đường chéo của $H\operatorname{Cov}(\widehat\mu_G,\widehat\mu_I)H^\top$. Khi $H$ cũng được chọn bằng chính các nhãn này, công thức trên không còn đủ.

Giải pháp kiểm tra là ước lượng tâm trên các danh tính độc lập với dữ liệu dùng học hệ số, hoặc kiểm tra chéo có tách người ở cả hai vai trò. Tách mẫu loại bỏ hạng hiệp phương sai do dùng lại mẫu nếu các điều kiện độc lập thoả mãn. Sai lệch làm trơn, sai lệch dải, dịch chuyển miền và hiệu ứng bậc hai vẫn còn. Bắt buộc báo cáo lại FAR thực đo.

## 3. Giả thuyết phổ cần kiểm tra trước khi dùng diffusion maps

Dùng đồ thị vô hướng có trọng số $W$ giữa các ô của tập phát triển. Với $L=\operatorname{diag}(W\mathbf 1)-W=U\Lambda U^\top$, chọn toán tử nhiệt

$$
H_\tau=\exp(-\tau L)=U\operatorname{diag}(\exp(-\tau\lambda_\ell))U^\top .
$$

Với đồ thị hữu hạn, đây là toán tử chuyển liên tục theo thời gian. Vì $L\mathbf1=0$, nó bảo toàn hằng số. Dùng hàng thứ $i$ của $U\exp(-\tau\Lambda/2)$ làm tọa độ khuếch tán cho tích vô hướng bằng $(H_\tau)_{ij}$ khi giữ đủ phổ. Nhân $H_\tau$ với tín hiệu là một phép lọc trên đồ thị. Việc tính được các tọa độ ấy chưa chứng minh phép nhúng phục hồi khoảng cách địa trắc. Đây cũng không phải chính ma trận $P^t$ chuẩn hoá theo bậc trong cấu hình cũ.

Cho $y=\Delta+\xi$ là vector ước lượng tại từng ô, $E\xi=0$, $\operatorname{Cov}(\xi)=\Sigma$, độc lập với cách dựng $L$. Với $\theta=U^\top\Delta$, $v_\ell=(U^\top\Sigma U)_{\ell\ell}$, tổng sai số bình phương kỳ vọng là

$$
\mathbb E\|H_\tau y-\Delta\|^2=
\sum_\ell (1-e^{-\tau\lambda_\ell})^2\theta_\ell^2+
\sum_\ell e^{-2\tau\lambda_\ell}v_\ell.
$$

Lợi ích cần mất ít tín hiệu hơn phần phương sai đã giảm. Tần số cao có thể chứa hiệu ứng thật ở biên của che khuất, chuyển camera, chuyển bên hoặc đổi vai trò ảnh. Mất phần đó có thể làm đổi dấu lợi ích tại chính các ô cần quan tâm. Sai số bình phương nhỏ hơn cũng không tự bảo đảm TAR lớn hơn.

**Phép thử ít tốn kém.** Tạo hai ước lượng $y_A,y_B$ từ người và phiên không giao nhau, trên cùng định nghĩa ô, cùng ngưỡng và dải đã khoá độc lập. Với toán tử đối chứng $K$, tính

$$
Q=\|H_\tau y_A-y_B\|_w^2-\|K y_A-y_B\|_w^2.
$$

Với trọng số ô $w$ cố định, $E(y_B\mid y_A)=\Delta$ và hai mô hình được cố định trước khi xem $B$, kỳ vọng của $Q$ bằng chênh lệch rủi ro dự báo $\Delta$. Nếu dải hữu hạn, diễn giải đúng là dự báo hiệu ứng của **dải**, không mặc nhiên là giới hạn ở ngưỡng. Có thể cộng các tích $(u_\ell^\top y_A)(u_\ell^\top y_B)$ theo dải phổ cố định để ước lượng năng lượng tín hiệu tái lập, kể cả khi có trị riêng bội. Thay đổi người chụp, thiết bị hay quy trình làm kỳ vọng giữa hai bên khác nhau sẽ biến phép thử thành đánh giá chuyển miền. Dùng tập khác để chọn $\tau$ hoặc đánh giá lồng nhau. Ô không đủ dữ liệu cần gộp theo quy tắc khoá trước hoặc quay về điểm gốc và báo độ phủ.

## 4. Đa tạp thực sự cần giải thích điều gì?

- **Hình học của dữ liệu chụp.** Kiểm tra sai số dự báo góc, thứ tự và khoảng cách giữa các điều kiện kiểm soát trên người mới. Đo độ ổn định láng giềng khi thay phiên, camera, crop và encoder. So không gian con phổ qua phép chiếu $U_kU_k^\top$ trên cùng các mốc thay vì so từng vector riêng có dấu tuỳ ý. Nếu chưa có góc độc lập, chỉ gọi tên biến đo thực tế. Khi góc được dùng để tạo cạnh, phục hồi đúng góc từ đồ thị đó là kiểm tra triển khai, không chứng minh đa tạp mặt.
- **Hình học liên quan đến quyết định.** Đòi hỏi $Q$ tốt hơn phương pháp trực tiếp và lợi ích còn ở TAR khi cố định lỗi nhận sai. Độ liên tục của ảnh, khả năng sắp thứ tự và độ chính xác định danh riêng lẻ không thay thế phép kiểm này.
- **Đối chứng đúng độ phức tạp.** Với độ đo Euclid trên đường thẳng, nghiệm phương trình nhiệt là tích chập Gaussian tỷ lệ $\exp(-d^2/(4\tau))$. Trên chuỗi rời rạc hữu hạn, khác biệt đến từ bước lưới và biên. Một chiến thắng nhỏ ở biên có thể do quy ước xử lý biên. Cần so Gaussian có phản xạ biên, spline, hồi quy cộng tổng quát (GAM) có tương tác, k láng giềng, một bước làm trơn, trung bình toàn cục, không làm trơn, cùng số thử siêu tham số. Kiểm tra thêm khi ghép bậc tự do hiệu dụng $\operatorname{tr}H$ hoặc mức giảm nhiễu $\|H\|_F^2$. Đồ thị hoán vị $PHP^\top$ giữ phổ nhưng đổi vị trí tín hiệu, nên riêng thắng đối chứng này chỉ chứng minh thứ tự ô có ích.
- **Nhiễu cao chiều.** Trên embedding đơn vị, $\|x-y\|^2=2(1-x^\top y)$ nên Gaussian toàn cục có thể chỉ là viết lại mũ cosine. Thay tên kernel không tăng thông tin. Đo độ tập trung khoảng cách, chênh giữa láng giềng thứ $k$ và $k+1$, tần suất một đỉnh xuất hiện trong danh sách láng giềng, tỷ lệ cạnh cùng phiên, cùng người, cùng camera, độ liên thông và mức thay láng giềng theo nhiễu. So với dữ liệu hoán vị giữ cấu trúc phiên và số ảnh, cùng mô hình nền giữ phổ hiệp phương sai. Không lấy hình chiếu 2D, khoảng trống phổ đơn lẻ hoặc số chiều nội tại ước lượng ở một thang làm bằng chứng đủ.

## 5. Phản ví dụ bằng mô phỏng có nghiệm đối chiếu

**Không sử dụng ảnh, embedding hoặc kết quả huấn luyện.** Mô hình giả lập chỉ kiểm tra cơ chế thống kê. Điểm chuẩn hoá $S$ không bị chặn như cosine. Biến $R$ ở đây là chỉ dấu nhị phân, thay cho thành phần phụ cần ước lượng. Cả hai không mô phỏng phân phối hình học của CFP.

Có 48 ô đồng xác suất trên một chuỗi. Trong mỗi ô, $S\mid I\sim N(0,1)$, $S\mid G\sim N(4,1)$ và $S$ độc lập với $R$ khi đã biết lớp và ô. $R\mid I\sim\mathrm{Bernoulli}(0{,}3)$, $R\mid G,j\sim\mathrm{Bernoulli}(0{,}3+\Delta_j)$. Mỗi lượt ước lượng từ 12 quan sát mỗi lớp mỗi ô, cộng thêm 12 quan sát khác người độc lập cho biến thể tách tâm. Thử ba trường với $j=0,\ldots,47$.

* Biến thiên chậm dùng $\Delta_j=0{,}1\cos(2\pi(j+0{,}5)/48)$.
* Đảo dấu nhanh dùng $\Delta_j=0{,}1(-1)^j$.
* Không có tín hiệu dùng $\Delta_j=0$.

Tính $h=A(\widehat\mu_G-\widehat\mu_I)$ với $A$ như trong bảng. Hệ số hữu hạn là $\varepsilon=0{,}5$. Tham số được đặt để minh hoạ, chưa tối ưu và chưa đăng ký trước. Mỗi lượt dùng hàm phân phối chuẩn để tính tỷ lệ chấp nhận, giải ngưỡng riêng cho từng ô sao cho FAR bằng $10^{-4}$. Vì dịch điểm hằng theo ô không thay đổi ROC trong ô, ở bảng này có thể bỏ $c$. Đây là **so sánh có biết phân phối kiểm tra**, chỉ dùng tách ảnh hưởng của thứ hạng. TAR gốc là 61,06385%.

| $\Delta$TAR, điểm phần trăm so với $S$ | Chậm | Đảo dấu | Không tín hiệu |
|---|---:|---:|---:|
| Từng ô, không làm trơn | −0,06300 | +0,01470 | −0,13979 |
| Ước lượng một hệ số chung | −0,00287 | −0,00282 | −0,00285 |
| Nhiệt, $\tau=4$ | +0,05636 | −0,01470 | −0,01548 |
| Gaussian một bước, $\exp(-(i-j)^2/16)$ | +0,05634 | −0,01439 | −0,01517 |
| Nhiệt, tráo vị trí ô một lần | −0,00903 | +0,01216 | −0,01560 |
| Tỷ số hợp lý biết đúng tham số | +0,11547 | +0,23185 | 0 |

Với hai chuẩn có cùng phương sai và hai phân phối Bernoulli độc lập theo lớp, log tỷ số hợp lý trong mỗi ô bằng $4S+R[\operatorname{logit}(0{,}3+\Delta_j)-\operatorname{logit}(0{,}3)]$ cộng hằng số. Chia 4 cho hệ số tối ưu của $R$ ở hàng cuối. Các hàng còn lại là trung bình 5.000 lần lấy mẫu huấn luyện, sai số chuẩn Monte Carlo của từng ước lượng không quá 0,00059 điểm phần trăm. Không suy ra tương đương thống kê giữa nhiệt và Gaussian từ hai dòng gần nhau. Không có cơ sở ở đây để ưu tiên nhiệt. Hai phương pháp cùng làm mất tín hiệu đảo dấu thật trong thí nghiệm này.

**Nếu giữ ngưỡng gốc mà không kiểm tra lại mức sai**, ngay cả trường không tín hiệu có thể cho ấn tượng tăng TAR. Bảng dưới giữ nguyên $t=\Phi^{-1}(1-10^{-4})$ và thực sự trừ tâm $c$. FAR gốc là 100 lần trên một triệu.

| Cách học khi không có tín hiệu | $\Delta$TAR, điểm phần trăm | Số chấp nhận sai tăng thêm trên một triệu |
|---|---:|---:|
| Từng ô, cùng mẫu khác người cho hệ số và tâm | +0,32312 | +5,192 |
| Từng ô, tâm từ mẫu độc lập | −0,01129 | +1,474 |
| Nhiệt, cùng mẫu | +0,03580 | +0,534 |
| Nhiệt, tâm độc lập | −0,00115 | +0,150 |

Hạng sai lệch do dùng lại mẫu ở mục 2 bằng $0{,}3(1-0{,}3)/12=0{,}0175$ với từng ô và trung bình khoảng $0{,}001942$ sau làm trơn nhiệt. Mô phỏng giữ ngưỡng cho thấy phần dư khi ước lượng hoặc thay điểm hữu hạn. Không chuyển số tăng trên một triệu trong mô phỏng thành rủi ro ngoài thực tế.

### Mã tái lập

Đã chạy với NumPy 2.5.4 và SciPy 1.18.1. Dùng một luồng BLAS. Nghiệm của từng ô được kiểm tra sai số tuyệt đối nhỏ hơn $10^{-14}$ so với FAR mục tiêu.

```python
import numpy as np
from scipy.special import ndtr, ndtri, logit

rng = np.random.default_rng(7741)
N, n, m, eps = 48, 12, 5000, 0.5
p, alpha = 0.3, 1e-4
q = -ndtri(alpha)
j = np.arange(N)
B = np.diff(np.eye(N), axis=0)
lam, U = np.linalg.eigh(B.T @ B)
H = (U*np.exp(-4*lam)) @ U.T
K = np.exp(-(j[:, None]-j)**2/16)
K /= K.sum(1)[:, None]
r = rng.permutation(N)
filters = dict(raw=np.eye(N), pooled=np.ones_like(H)/N,
               heat=H, kernel=K, perm=H[r][:, r])
for delta in (0.1*np.cos(2*np.pi*(j+0.5)/N), 0.1*(-1.)**j, 0.*j):
    g, i, b = [rng.binomial(n, u, size=(m,N))/n for u in (p+delta,p,p)]
    for key, A in list(filters.items()) + [('opt', None)]:
        a = (logit(p+delta)-logit(p))[None,:]/4 if A is None else eps*((g-i)@A.T)
        def prob(y, s):
            w = p+delta if y else p
            return (1-w)*ndtr(4*y-s) + w*ndtr(4*y+a-s)
        s = np.full_like(a,q)
        for _ in range(7):
            f = ((1-p)*np.exp(-s*s/2)+p*np.exp(-(s-a)**2/2))/np.sqrt(2*np.pi)
            s += (prob(0,s)-alpha)/f
        assert abs(prob(0,s)-alpha).max() < 1e-14
        change = 100*(prob(1,s).mean(1)-ndtr(4-q))
        print(key,change.mean(),change.std()/np.sqrt(len(change)))
        if key in ('raw','heat') and not delta.any():
            for c in (i@A.T, b@A.T):
                print('fixed',100*(prob(1,q+a*c).mean()-ndtr(4-q)),
                      1e6*(prob(0,q+a*c).mean()-alpha))
```

## 6. Thiết kế thí nghiệm có quyền dừng

1. **Kiểm tra dữ liệu trước.** Báo số người, phiên, camera, số cặp cùng và khác người gần ngưỡng, số cặp danh tính riêng biệt, số quan sát theo từng ô. Nếu cần, bắt đầu ở FAR cao hơn để kiểm tra cơ chế. Kết quả này không chứng minh hiệu quả ở $10^{-4}$. Không coi việc đổi ảnh trên cùng người là tăng số người độc lập.
2. **Khoá cách chia theo người.** Tập phát triển định nghĩa biến và ngưỡng tham chiếu. Học $h$, tâm $c$ và đánh giá $Q$ trên các khối độc lập hoặc kiểm tra chéo lồng nhau. Khi tạo cặp khác người, cả người truy vấn và người đăng ký đều thuộc đúng khối. Khối hiệu chuẩn cuối chọn ngưỡng cho từng phương pháp. Khối thử khác người giữ ngưỡng cố định. Thử chuyển phiên và camera tách riêng. Đặt trước dải $b$, phân nhóm, ngưỡng tối thiểu số người theo độ chính xác cần đạt, tiêu chí quay về điểm gốc và số phép kiểm chính.
3. **Bắt đầu bằng cách đơn giản.** So $M$, $S$, $S+R$, feature line, ba cosine và mô hình logistic/GAM của ba cosine có thêm chất lượng, chênh góc, tương tác với vai trò từng đầu mút. Thử riêng dịch hằng $-h c$, riêng $hR$, rồi cả hai. Với hai đầu mút có chất lượng $u_a,u_b$, dùng $(q^\top a-q^\top b)(u_a-u_b)$ làm đối chứng rẻ, bất biến khi hoán vị. Cùng dữ liệu, ngân sách chọn và hiệu chuẩn. Chỉ dùng đặc trưng thực sự có lúc xác minh.
4. **Thử giá trị của cạnh.** So $Q$ với hồi quy tốt nhất đã chốt trên tập phát triển, Gaussian và các đồ thị tráo có cùng phổ. Đánh giá cùng encoder rồi lặp lại với encoder độc lập. Nếu $Q$ không cải thiện, hoặc không còn tín hiệu khi tách phiên chụp, dừng nhánh này trước khi huấn luyện lại encoder. Nếu $Q$ tốt nhưng ROC không tăng, báo khả năng dự báo tín hiệu thống kê và giới hạn về xác minh.
5. **Xác minh lợi ích thực.** So TAR tại ngân sách sai toàn tập và theo ô, báo riêng từng mẫu đăng ký nếu có đủ quan sát. Các ngưỡng ước lượng từ tập thử chỉ là chẩn đoán. Ở ngưỡng chuyển từ hiệu chuẩn, báo TAR, FAR thực, thay đổi số nhận đúng và sai, nhóm $C$ thấp, ảnh nghiêng, lỗi tập trung theo người, tỷ lệ dùng điểm gốc. Lấy mẫu lại cả danh tính ở cả hai vai trò cùng mọi ảnh và phiên, ước lượng lại các bước phù hợp với phạm vi suy luận. Định trước biên không thua kém về FAR và mức tăng TAR đáng quan tâm. Khoảng quá rộng cần kết luận chưa đủ dữ liệu.
6. **Giới hạn tuyên bố.** Nếu mô hình điều kiện đơn giản cải thiện nhưng đồ thị không vượt được Gaussian hoặc GAM, đóng góp có thể là điều kiện phát sinh lỗi và phép kiểm sai lệch, không đủ để nhận là phát hiện đa tạp. Nếu đồ thị vượt được, yêu cầu thêm một trường hợp có hình học thực sự phi tuyến, trong đó khoảng cách trực tiếp nối sai điều kiện còn đường đi hợp lệ tôn trọng thay đổi vật lý đã đo. Ưu thế trên thiết bị khác và người mới là điều kiện để tiếp tục đầu tư vào phần khuếch tán.

## 7. Tài liệu đối chiếu và phạm vi tra cứu

Tìm kiếm web theo chủ đề ngày 31/12/2026 UTC, dùng trang nhà xuất bản, kỷ yếu và bản thảo tác giả. Các cụm tìm chính gồm `diffusion maps high-dimensional noise graph Laplacian bandwidth`, `2025 2026 graph Laplacian manifold smoothing heat kernel regression`, `face verification quality score calibration covariates FMR 2025 2026`, `quantile derivative conditional expectation`, `maximizing true positive rate fixed false positive rate`. Đây là rà soát chọn lọc. Chưa thực hiện tổng quan hệ thống hoặc xác minh quyền ưu tiên học thuật. Phân biệt toán tử khuếch tán trên đồ thị với mô hình sinh khử nhiễu.

**Lý thuyết và kiểm tra giả thuyết**

* Coifman & Lafon, [Diffusion maps](https://www.sciencedirect.com/science/article/pii/S1063520306000546), *Applied and Computational Harmonic Analysis*, 2006. Xây dựng tọa độ phổ và khoảng cách từ toán tử Markov. Không cho kết luận trực tiếp về xác minh với gallery thiếu người.
* Ding & Wu, [Impact of Signal-to-Noise Ratio and Bandwidth on Graph Laplacian Spectrum From High-Dimensional Noisy Point Cloud](https://doi.org/10.1109/TIT.2022.3216561), *IEEE Transactions on Information Theory* 69, 2023, [bản tác giả](https://arxiv.org/abs/2011.10725). Các chế độ tín hiệu, nhiễu và băng thông làm thay đổi phổ trong mô hình được phân tích. Phân phối của embedding nhận diện chưa được kiểm chứng theo mô hình đó.
* Green, Balakrishnan & Tibshirani, [Minimax Optimal Regression over Sobolev Spaces via Laplacian Regularization on Neighborhood Graphs](https://proceedings.mlr.press/v130/green21a.html), *AISTATS*, 2021. Kết quả về hồi quy và kiểm định cần điều kiện trơn và số chiều. Không thể áp nguyên tốc độ hội tụ cho cặp phụ thuộc ở đuôi hiếm.
* He và cộng sự, [Scalable Bayesian inference for heat kernel Gaussian processes on manifolds](https://doi.org/10.1093/jrsssb/qkaf057), *JRSS Series B*, công bố trực tuyến 2025, số báo 2026. Đây là tiền lệ dùng kernel nhiệt cho hồi quy trên đa tạp, đặc biệt khi khoảng cách trong không gian bao quanh tạo lối tắt. Việc chỉ dùng kernel nhiệt khó tạo tính mới.
* Ding, Shen & Wu, [Generalized Robust Adaptive-Bandwidth Multi-View Manifold Learning in High Dimensions with Noise](https://arxiv.org/abs/2602.10530), bản thảo arXiv, 2026. Băng thông theo nguồn quan sát được phân tích dưới giả thiết đa tạp chung. Hai ảnh bất kỳ của cùng người chưa cung cấp cấu trúc tương ứng đa nguồn mà lý thuyết đòi hỏi.
* Ageev & Aizenbud, [Spectral Stability and Convergence of the Unnormalized Graph Laplacian on Noisy Point Clouds](https://arxiv.org/abs/2611.23573), bản thảo arXiv, 2026. Các điều kiện so nhiễu bị chặn với băng thông và ổn định không gian con áp dụng cho Laplacian chưa chuẩn hoá trong mô hình của bài. Không suy rộng thành bảo đảm cho đồ thị kNN cosine của kho.

**Điểm xác minh và hiệu chuẩn**

* Tasche, [Conditional Expectation as Quantile Derivative](https://arxiv.org/abs/math/0104190), bản thảo arXiv, 2001. Meisner và cộng sự, [Combining biomarkers by maximizing the true positive rate for a fixed false positive rate](https://doi.org/10.1002/bimj.202000210), *Biometrical Journal*, 2021. Hai tiền lệ thống kê cho việc xét phân vị và tối ưu một điểm ROC. Không nhận đạo hàm phân vị là đóng góp mới.
* McCurrie và cộng sự, [Modeling Score Distributions and Continuous Covariates: A Bayesian Approach](https://doi.org/10.1109/IJCB48548.2020.9304938), *IJCB*, 2020, [bản tác giả](https://arxiv.org/abs/2009.09583). Mô hình phân phối điểm hai lớp theo biến liên tục là đối chứng trực tiếp cho hướng điều kiện.
* Salvador và cộng sự, [FairCal: Fairness Calibration for Face Verification](https://openreview.net/pdf/ddb357dbb2226fb417398315a7b416c8f611f59b.pdf), *ICLR*, 2022. Tiền lệ hiệu chuẩn theo cụm từ đặc trưng có sẵn. Terhörst và cộng sự, [QMagFace: Simple and Accurate Quality-Aware Face Recognition](https://openaccess.thecvf.com/content/WACV2023/papers/Terhorst_QMagFace_Simple_and_Accurate_Quality-Aware_Face_Recognition_WACV_2023_paper.pdf), *WACV*, 2023. Việc dùng chất lượng để đổi điểm đã có tiền lệ, cần tôn trọng cách đo gắn với encoder khi so.
* Minaglia và cộng sự, [Deriving score-based Likelihood Ratios from facial images of different quality: A practical approach](https://doi.org/10.1016/j.forsciint.2025.112613), *Forensic Science International*, 2025. Nghiên cứu phân phối theo mức chất lượng cho bối cảnh pháp y. Phạm vi dân số và nhiệm vụ khác với so sánh template hai ảnh.
* Phuangpan & Visutsak, [Quality-Aware Score Adaptation with a Fixed Operating Threshold for 1:1 Face Verification Under Low-Resolution Conditions: A SurvFace Protocol-Based Empirical Study](https://www.mdpi.com/2411-5134/11/6/141), *Inventions*, 2026. Hồi quy trên đặc trưng đối xứng, gồm chênh lệch chất lượng, là đối chứng gần cần vượt qua. Lee & Park, [Decision-Threshold Transferability and Robustness in Masked Face Verification](https://www.mdpi.com/1424-8220/26/22/7234), *Sensors*, 2026. Sự thay đổi khi chuyển ngưỡng giữa bộ dữ liệu minh hoạ lý do phải kiểm tra cả hai lớp riêng.
* Wu và cộng sự, [Goldilocks Test Sets for Face Verification](https://openaccess.thecvf.com/content/CVPR2026/papers/Wu_Goldilocks_Test_Sets_for_Face_Verification_CVPR_2026_paper.pdf), *CVPR*, 2026. Các cặp khác biệt thuộc tính, cặp dễ nhầm và giới hạn lặp ảnh gợi ý cách tạo phép thử căng thẳng riêng. Chúng không thay thế ước lượng FAR trên quần thể mục tiêu.
