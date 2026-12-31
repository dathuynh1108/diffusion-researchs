# Rủi ro sau khi cố định hai danh sách hiệu chuẩn

**Kết quả đề xuất cho quy tắc chỉ nhận ô cao nhất.** Với hai danh sách độc lập, một phía đăng ký và một phía truy vấn, có thể chặn tất cả moment nguyên của FMR có điều kiện theo danh sách. Chặn đạt dấu bằng đồng thời trong mô hình điểm cộng. Khi đặt FMR mục tiêu $10^{-4}$ và chấp nhận xác suất 5% rút phải danh sách vượt mục tiêu, thiết kế cân bằng cần ít nhất **199 người mỗi phía** để có thể bảo đảm trên mọi luật đang xét, và **291 người mỗi phía là đủ** theo chặn chứng minh dưới đây. Khoảng 199–290 còn bỏ ngỏ. Quy tắc luôn chỉ nhận một ô, kể cả khi tăng số người. Chưa biết chi phí về TAR trên ảnh thật.

Mục 4.1 mở rộng sang nhiều ô cho quy tắc mỗi đăng ký chỉ giữ một cực đại và chứng minh chặn moment chặt trong lớp mô hình đã nêu.

Đây là dẫn xuất trong đợt rà soát, chưa qua phản biện hoặc xác nhận tính mới. Không dùng ảnh, vector hay bộ nhớ tạm. Các kiểm tra số chỉ dùng ma trận trừu tượng và tích phân một chiều.

## 1. Đại lượng và giả thiết

Gọi $C=(E_1,\ldots,E_n,Q_1,\ldots,Q_m)$ là dữ liệu hiệu chuẩn. Mỗi $E_i$ có thể gồm hai ảnh của một người, mỗi $Q_j$ là một ảnh của một người khác. Hai dãy i.i.d. theo từng phía và độc lập với nhau. Dưới giả thuyết khác người, cặp mới $(E,Q)$ là hai lần rút độc lập theo đúng luật hai phía. Mô hình siêu quần thể này giả thiết danh tính độc lập không trùng. Mọi tham số của hàm điểm $s(e,q)$, kể cả đồ thị hoặc bộ chuẩn hóa phụ, đã cố định trên nguồn riêng. Không tính lại hàm điểm dựa trên ô nào được chỉ định là ô kiểm tra.

Chèn $E,Q$ vào danh sách tương ứng. Chấp nhận khi $s(E,Q)$ **lớn hơn nghiêm ngặt** mọi điểm khác trong ma trận $(n+1)\times(m+1)$. Điều kiện bao gồm cả hàng và cột mới. Gọi $R(C)=\Pr(\text{nhận nhầm}\mid C)$, lấy trung bình trên cặp mới. Mục tiêu là

$$
 \Pr_C\{R(C)>\alpha\}\le\delta .
$$

Đây là bảo đảm cho phần lớn danh sách lấy ngẫu nhiên. Không suy ra bảo đảm cho mọi danh sách cụ thể, mọi mẫu đăng ký cố định, truy vấn lặp có chủ đích hay người ngoài phân phối. Giới hạn từng mẫu trong [phụ lục về trần hàng và cột](frontier.md) trả lời một câu hỏi khác.

## 2. Chặn moment và chứng minh

Với mọi số nguyên $p\ge 1$,

$$
 \boxed{\quad\mathbb E_C[R(C)^p]\le B_p(n,m)
 =\frac{1}{\binom{n+p}{p}\binom{m+p}{p}}.\quad}
$$

**Tạo $p$ giao dịch.** Cho $p$ cặp thử mới độc lập, dùng chung $C$. Khi giữ $C$, xác suất tất cả được nhận là $R(C)^p$. Xếp tất cả đầu vào thành ma trận lớn $(n+p)\times(m+p)$. Mỗi giao dịch chỉ đối chiếu với khối hiệu chuẩn và hàng, cột của **chính nó**. Các ô chéo giữa hai giao dịch thử khác nhau không nằm trong đối chứng của giao dịch nào.

**Đếm cách đặt nhãn.** Sau khi sinh hai dãy lớn, hoán vị đều và độc lập hai phía. Có $(n+p)!/n!$ cách chọn và gán nhãn $1,\ldots,p$ cho các hàng thử, tương tự $(m+p)!/m!$ cho các cột. Hàng và cột cùng nhãn là cặp thử. Một cách đặt nhãn thắng khi mọi giao dịch đều được nhận. Cố định toàn bộ ma trận điểm, quét ô theo điểm giảm dần với thứ tự phụ cố định nếu hòa.

1. Bỏ qua ô có ít nhất một đầu thuộc cặp đã hoàn tất. Cặp chỉ hoàn tất **sau khi đi qua ô ghép đúng nhãn của nó**, kể cả khi hai đầu đã xuất hiện riêng ở các ô chéo. Dừng sau khi đủ $p$ cặp.
2. Trước lúc dừng, ở một ô chưa bỏ qua, mỗi đầu chưa từng phát hiện phải là đầu thử. Giả sử hàng mới là hiệu chuẩn. Nếu cột cũng hiệu chuẩn, điểm hiện tại lớn hơn hoặc bằng điểm của một cặp chưa hoàn tất, trái điều kiện thắng. Nếu cột là cột thử chưa hoàn tất, điểm hiện tại là đối chứng trực tiếp của cặp mang nhãn cột đó và không thấp hơn điểm mà cặp sẽ gặp sau, cũng mâu thuẫn. Nếu cột thuộc cặp hoàn tất, ô đã bị bỏ qua. Đổi vai trò hai phía cho cột mới.
3. Bỏ hàng và cột của cặp hoàn tất là hợp lệ vì cả hai đều là đầu thử, không thuộc đối chứng của giao dịch còn lại. Một điểm cao giữa hàng hiệu chuẩn và cột đã hoàn tất có thể còn xuất hiện sau đó. Bỏ ô này ngăn nhận nhầm hàng hiệu chuẩn là hàng thử. Chỉ bỏ một ô đơn lẻ hoặc loại cả hàng ngay từ lần phát hiện đầu tiên đều không đủ cho lập luận.
4. Ghi thứ tự nhãn khi phát hiện lần đầu từng hàng thử và từng cột thử. Từ hai hoán vị này, quét lại cùng ma trận, gán nhãn tiếp theo của mỗi phía mỗi khi gặp đầu mới. Hai đầu cùng nhãn thì hoàn tất cặp. Mọi cách đặt thắng được khôi phục duy nhất. Không bắt buộc mọi cặp hoán vị đều sinh một cách đặt thắng.

Số cách thắng có nhãn không vượt $(p!)^2$. Chia cho số cách đặt ở trên rồi lấy trung bình theo ma trận cho kết quả. Đặc biệt, nếu không hòa ở cực đại, $\mathbb E R=B_1$ vì có đúng một ô thắng cho $p=1$.

**Tính chặt.** Xét $s(e,q)=f(e)+g(q)$ với $f(E),g(Q)$ liên tục. Cặp mới thắng đúng khi cả hai thành phần riêng vượt cực đại hiệu chuẩn tương ứng. Do đó $R(C)=UV$ với $U\sim\mathrm{Beta}(1,n)$, $V\sim\mathrm{Beta}(1,m)$ độc lập. Mọi moment đều bằng $B_p$. Đây là ví dụ cực trị cho các moment, **không chứng minh** tích Beta có xác suất vượt ngưỡng lớn nhất cho từng $\alpha$. Xem [kiểm tra phản ví dụ](critique.md).

**Vì sao cần giả thiết mạnh hơn hoán đổi hữu hạn?** Lấy ngẫu nhiên không hoàn lại từ hai quần thể cố định gồm đúng $n+1$ và $m+1$ phần tử khác nhau, điểm có cực đại duy nhất. Sau khi biết $C$, mỗi phía chỉ còn một lựa chọn, nên $R(C)$ là 0 hoặc 1. Moment bậc hai bằng $B_1>B_2$ khi $n,m>0$. Tính hoán đổi cho một giao dịch đủ cho trung bình, nhưng chưa cho phép nhân bản $p$ giao dịch độc lập có điều kiện rồi hoán đổi cả ma trận lớn.

## 3. Cỡ mẫu và cái giá của độ tin cậy

* Markov cho $\Pr(R>\alpha)\le\inf_{p\ge1}B_p/\alpha^p$. Tỷ số hai chặn liên tiếp là $(p+1)^2/[\alpha(n+p+1)(m+p+1)]$, thuận tiện để tìm $p$.
* Khi $\alpha>B_1$, bất đẳng thức một phía Cantelli cho chặn $v/[v+(\alpha-B_1)^2]$, với $v=B_2-B_1^2$. Nếu điểm có hòa, thêm khóa liên tục độc lập cho mỗi đầu vào và xếp từ điển theo điểm, khóa hàng, khóa cột. Mọi lần thắng nghiêm ngặt vẫn thắng. Áp dụng Cantelli cho quy tắc phụ không hòa có kỳ vọng đúng $B_1$, rồi dùng quan hệ bao hàm. Không thay trực tiếp kỳ vọng chưa biết bằng $B_1$ trong phép tính phương sai.
* Ví dụ cộng điểm cho điều kiện cần khi yêu cầu đồng đều trên mọi hàm điểm và luật thỏa giả thiết. Phải có
$$
 \int_\alpha^1 n(1-u)^{n-1}(1-\alpha/u)^m\,du\le\delta .
$$

Bảng ghi **số người hiệu chuẩn mỗi phía**, chưa cộng giao dịch. Hai cột đủ cuối dùng hai chặn riêng, có thể lấy số nhỏ hơn. Tất cả dòng giữ $k=1$.

| $\alpha$ | $\delta$ | Cần theo ví dụ cộng | Đủ bằng Markov với $p=1$ | Đủ bằng Markov tối ưu $p$ | Đủ bằng Cantelli |
|---|---|---|---|---|---|
| $10^{-3}$ | 0,05 | 63 | 141 | 93 | 91 |
| $10^{-4}$ | 0,05 | 199 | 447 | 298 | 291 |
| $10^{-4}$ | 0,01 | 287 | 999 | 390 | 426 |
| $10^{-5}$ | 0,05 | 632 | 1.414 | 945 | 924 |
| $10^{-6}$ | 0,05 | 1.999 | 4.472 | 2.990 | 2.923 |

Ví dụ $n=m=102$ có FMR biên $1/10.609$ khi không hòa. Trong mô hình cộng, xác suất rút phải danh sách làm FMR vượt $10^{-4}$ là 26,80%. Đây là ví dụ toán học, không phải ước lượng cho CFP. Tăng lên 291 người mỗi phía trong khi giữ $k=1$ cho FMR biên $1/85.264\approx1,17\times10^{-5}$. Không được tăng lên 8 ô rồi dùng lại bảo đảm của một ô. Điều kiện nhận hẹp hơn khi thêm đối chứng nên TAR có thể giảm.

Nếu cần bảo vệ riêng một đăng ký cố định, có thể xét hạng truy vấn so với $m$ truy vấn đối chứng của chính đăng ký ấy. Khi điểm liên tục và chỉ nhận cực đại, xác suất FMR có điều kiện vượt $\alpha$ là $(1-\alpha)^m$, cần 29.956 truy vấn độc lập cho $\alpha=10^{-4},\delta=0,05$. Đó là bài toán một phía theo [Tong, Feng và Li, 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC5804623/). Không dùng con số 291 để tuyên bố kết quả tương đương cho từng đăng ký.

## 4. Mở rộng cho $k>1$ bằng tô màu và đếm theo nhãn

Cho $R_k(C)$ là FMR khi hạng bảo thủ $1+\#\{\text{đối chứng có điểm}\ge s_{\text{thử}}\}$ không quá $k$, với $1\le k\le (n+1)(m+1)$. Hàm điểm và $k$ phải được cố định độc lập với danh sách. Dưới cùng giả thiết,

$$
 \boxed{\quad\mathbb E R_k(C)^p\le k^p B_p(n,m).\quad}
$$

**Bước đếm vị trí của cặp mang nhãn 1.** Xét tất cả các ô $e$ có thể mang nhãn 1 trong ít nhất một cách đặt thắng của $p$ cặp. Chọn riêng cho mỗi ô một cách đặt làm chứng. Gọi $I_e,J_e$ là các hàng và cột của $p-1$ giao dịch khác trong cách đặt đó. Khi loại $I_e,J_e$, ô $e$ còn lại trong ma trận và có hạng tối đa $k$. Sắp các ô ứng viên theo điểm giảm dần, phá hòa tùy ý. Trong các ứng viên đứng trước $e$, nhiều nhất $k-1$ ô không bị loại bởi $I_e,J_e$. Tô màu lần lượt cho $e$ bằng một trong $k$ màu chưa dùng ở các ô đứng trước còn lại ấy.

Cùng một màu, mọi ô sớm hơn đều bị loại bởi hàng hoặc cột của nhân chứng cho ô muộn hơn. [Định lý 1.1 của Alon, JCTA 1985](https://doi.org/10.1016/0097-3165(85)90048-2) áp dụng với hai tập nền là hàng và cột, mỗi tập có một đầu được chọn và $p-1$ đầu bị loại. Số ứng viên mỗi màu không vượt $p^2$. Trường hợp $p=1$ hiển nhiên. Có thể kiểm tra trực tiếp bằng cách gán số thực phân biệt $x_i$ cho các hàng, $y_j$ cho các cột rồi dùng các đa thức

$$
 P_e(x,y)=\prod_{i\in I_e}(x-x_i)\prod_{j\in J_e}(y-y_j).
$$

Đánh giá các đa thức tại ô cùng màu theo thứ tự vừa xét cho ma trận tam giác, đường chéo khác 0. Vì thế chúng độc lập tuyến tính trong không gian các đa thức có bậc theo mỗi biến nhỏ hơn $p$, số chiều $p^2$. Có tối đa $kp^2$ lựa chọn cho **nhãn 1**, không cần nhãn này nhận điểm cao nhất.

**Bước đệ quy.** Sau khi ấn định nhãn 1, loại hàng và cột của nhãn đó. Chúng vốn không nằm trong đối chứng của bất kỳ nhãn thử nào khác. Mọi cách đặt thắng ban đầu để lại một cách đặt thắng của $p-1$ nhãn trên ma trận nhỏ hơn. Vì thế số cách thắng có nhãn không vượt $\prod_{j=1}^p kj^2=k^p(p!)^2$. Chia cho số cách đặt nhãn như mục 2 thu được bất đẳng thức. Thủ tục yêu cầu thêm điều kiện từ chối sau khi xét hạng vẫn thừa hưởng chặn qua bao hàm. Thủ tục chọn bù những ô dưới hạng $k$ không thừa hưởng chặn chỉ từ giới hạn tổng.

**Hệ quả định lượng.** Dùng lại Markov ở mục 3 với $\alpha/k$ thay cho $\alpha$. Nếu không hòa, moment bậc nhất đúng bằng $kB_1$, cận trên phương sai là $k^2(B_2-B_1^2)$. Cantelli cũng quy về mục 3 với $\alpha/k$. Khi hòa, dùng phép trội bằng khóa phụ như trên. Ví dụ muốn $k=10,\alpha=10^{-4},\delta=0,05$, 924 người hiệu chuẩn mỗi phía là đủ theo Cantelli. Cột **điều kiện cần** trong bảng không tự động thay $\alpha$ bằng $\alpha/k$ vì ví dụ cộng chỉ đạt dấu bằng cho $k=1$.

Chặn này không chặt ở mọi $k$. Khi $k=(n+1)(m+1)$, mọi giao dịch đều được nhận, moment thật là 1. Nếu chọn $k$ tỷ lệ với kích thước ma trận để FMR biên gần sát mục tiêu, chặn trên không bảo đảm xác suất vượt mục tiêu nhỏ. Cần thiết kế riêng phần dự phòng và đánh giá mất mát TAR.

Riêng trường hợp hai hạng đầu và moment bậc hai, [phép đếm chi tiết hơn trong mục 5 của phụ lục kiểm tra tính mới](novelty.md) cho chặn $3B_2$ thay vì $4B_2$. Với $\alpha=10^{-4},\delta=0,05$, Cantelli khi đó cần 377 người mỗi phía để đạt điều kiện đủ.

### 4.1. Kết quả chặt hơn khi mỗi đăng ký được giữ tối đa một ô

Đặt mẫu đăng ký theo hàng. Xét quy tắc [chọn tiếp cho đủ hạn mức, `refill`](../analysis/caps.py) với $1\le k\le n+1$. Đầu tiên lấy cực đại của từng hàng. Giao dịch chỉ thắng nếu điểm của nó là cực đại **duy nhất** trong hàng đăng ký của mình và có ít hơn $k$ hàng khác có cực đại lớn hơn hoặc bằng điểm đó. Trong thứ hạng này, một hàng có nhiều ô hòa ở cực đại vẫn chiếm một vị trí. Nếu bỏ hẳn các hàng hòa rồi chọn bù, chứng minh không còn áp dụng. Mã trong tệp liên kết dùng đăng ký theo cột, tương ứng hoán vị hai trục.

Gọi $\widetilde R_k(C)$ là FMR của quy tắc này. Với mọi $p\ge1$ nguyên,

$$
 \boxed{\quad \mathbb E[\widetilde R_k(C)^p]\le
 \binom{k+p-1}{p}B_p(n,m).\quad}
$$

**Chứng minh.** Xét lại ô $e$ có thể mang nhãn 1 trong một cách đặt thắng. Bỏ $p-1$ hàng và $p-1$ cột của các giao dịch khác trong cách đặt làm chứng. Mọi điểm lớn hơn hoặc bằng $e$, ngoài chính nó, nằm trong tối đa $k-1$ hàng **khác** hàng của $e$. Xóa thêm các hàng ấy. Như vậy có tối đa $p+k-2$ hàng và $p-1$ cột phủ mọi ô đứng trước $e$ mà không phủ $e$. Đa thức như mục 4, với tập hàng đã mở rộng, tạo ma trận đánh giá tam giác trên **tất cả** ô ứng viên, không cần tô màu. Theo giới hạn bậc, số ô có thể mang nhãn 1 không vượt $(p+k-1)p$.

Để đệ quy, chỉ bỏ hai đầu của nhãn 1. Các hàng bổ sung dùng để chứng minh giới hạn số chiều phải **giữ lại** trong bài toán tiếp theo. Số cách đặt thắng có nhãn do đó tối đa

$$
 \prod_{j=1}^p j(k+j-1)=(p!)^2\binom{k+p-1}{p}.
$$

Chia cho số cách đặt cho kết quả. Hệ số này không vượt $k^p$, vì đếm các dãy không giảm độ dài $p$ trên $k$ ký hiệu thay vì mọi dãy. So sánh hai cận trên không chứng minh ưu thế FMR hay TAR của một chính sách trên một phân phối cụ thể.

**Tính chặt.** Với $s(e,q)=f(e)+g(q)$ và hai thành phần liên tục, truy vấn mới phải cao hơn mọi truy vấn cũ theo $g$. Đăng ký mới chỉ cần thuộc $k$ đăng ký đứng đầu theo $f$ vì hiệu ứng cực đại truy vấn chung cho mọi hàng. Khi $k\le n$, FMR có điều kiện là tích hai biến độc lập có luật $\mathrm{Beta}(1,m)$ và $\mathrm{Beta}(k,n-k+1)$. Nếu $k=n+1$ thì biến thứ hai bằng 1. Tính moment cho đúng vế phải với mọi $p$.

**Ví dụ cỡ mẫu đủ.** Vẫn yêu cầu xác suất danh sách vượt FMR mục tiêu tối đa 5%. Với $k=10$, tính trực tiếp Markov tại $p=4$ cho 229 người mỗi phía khi $\alpha=10^{-3}$, 730 người mỗi phía khi $\alpha=10^{-4}$. Tại 730, chặn là 0,0496903. Đó là bảo đảm cho toàn quần thể giao dịch dưới giả thiết độc lập, chưa bảo vệ từng mẫu đăng ký sau khi cố định mọi đối chứng. Không dùng số này để so trực tiếp với 291 ở $k=1$, vì các quy tắc có công suất khác nhau. Cận cho trường hợp trần lớn hơn một ô trong từng hàng hoặc tối ưu hai phía đồng thời cần xét riêng.

~~~python
from math import comb

def refill_bound(n, k, alpha, p):
    return comb(k+p-1, p) / (comb(n+p, p)**2 * alpha**p)

for alpha, n in [(1e-3, 229), (1e-4, 730)]:
    assert refill_bound(n, 10, alpha, 4) <= .05 < refill_bound(n-1, 10, alpha, 4)
    print(n, refill_bound(n, 10, alpha, 4))
~~~

### 4.2. Biến thể có trần $r$ trên mỗi hàng

Giả sử không hòa, $1\le r\le\min(k,m+1)$ và $k\le(n+1)r$. Giữ $r$ điểm lớn nhất mỗi hàng, sau đó lấy $k$ điểm lớn nhất còn lại. Với ô $e$ có thể thắng sau khi loại đầu thử khác, giả sử có $t$ điểm cao hơn trong chính hàng, $0\le t\le r-1$. Xóa $t$ cột này. Số hàng khác có điểm cao hơn $e$ tối đa $k-1-t$, vì mỗi hàng như vậy đóng góp ít nhất một điểm cao hơn, ngoài $t$ điểm đã tính. Xóa các hàng đó.

Đa thức tương ứng có bậc theo hai biến lần lượt tối đa $p+k-2-t$ và $p-1+t$. Tính số đơn thức trong hợp các hình chữ nhật chỉ số bậc khi $t$ chạy từ 0 đến $r-1$ cho

$$
 D_p(k,r)=p(p+k-1)+\sum_{t=1}^{r-1}(p+k-1-t).
$$

Vì tất cả đa thức đều nằm trong không gian sinh bởi hợp này nên số lựa chọn của nhãn 1 không vượt $D_p(k,r)$. Ở bước chỉ còn một nhãn thì dùng cận đúng $k$. Với $R_{k,r}$ là FMR có điều kiện của quy tắc này,

$$
 \mathbb E R_{k,r}^p\le \frac{B_p}{(p!)^2}\, k\prod_{j=2}^{p}D_j(k,r).
$$

Khi $r=1$, khôi phục đúng mục 4.1. Với xếp hạng toàn cục không áp trần, có thể dùng $D_p(k,k)=p^2+2p(k-1)+(k-1)(k-2)/2$ làm chặn dù $k>m+1$, vì xét dư giá trị $t$ chỉ tăng số chiều. Khi đó còn có thể kết hợp với phép tô màu. Chia $k=t_1+\cdots+t_d$ thành các phần nguyên dương. Tô cho mỗi ô màu $a$ sao cho có tối đa $t_a-1$ ô đứng trước cùng màu còn lại sau khi bỏ các đầu của giao dịch thử khác. Luôn có một màu như vậy vì tổng chỉ có tối đa $k-1$ ô đứng trước còn lại. Trong từng màu dùng chặn đơn thức với $k$ thay bằng $t_a$. Như vậy ở bước còn $j$ nhãn, có thể lấy chặn nhỏ nhất của $\sum_a D_j(t_a,t_a)$ trên mọi cách chia, gồm cách chia thành $k$ phần 1 cho $kj^2$. Chẳng hạn $j=3,k=2$ cho 15 thay vì 18. Phép chia màu này nói riêng về hạng toàn cục, không gán cho thuật toán chọn bù theo hàng một cách tự động.

## 5. Tái tạo và kiểm tra độc lập

[Độ nhạy khi đổi vai trò người hiệu chuẩn](roster.md) trên một tập hữu hạn chỉ minh họa vấn đề. Phép kiểm bên dưới không lấy số từ tập đó. Các đoạn mã dùng thư viện chuẩn Python 3.10 trở lên. Tích phân theo biến $\log u$ dùng Simpson 2.048 và 8.192 khoảng, cho cùng điểm giao nguyên. Đây là kiểm tra số chứ không phải chứng nhận bằng số học khoảng. Chẳng hạn xác suất cho 198 và 199 người mỗi phía là 0,05072944 và 0,04982617.

<details>
<summary>Tính bảng cỡ mẫu và xác suất cho 102 người</summary>

~~~python
from math import log, exp, sqrt, log1p, comb
def product_tail(t,n,m,K=2048):
    a=0.5*log(t)
    h=-2*a/K
    return h/3*sum((4 if j%2 else 2)*n*exp(log(u)+(n-1)*log1p(-u)+m*log1p(-t/u))
                   for j in range(1,K) for u in [exp(2*a+j*h)])
def p_bound(t,n,m):
    p=1
    while (p+1)**2 < t*(n+p+1)*(m+p+1): p+=1
    return min(1.0,1/(float(comb(n+p,p)*comb(m+p,p))*t**p)),p
def cantellib(t,n,m):
    a=1/((n+1)*(m+1))
    var=1/(comb(n+2,2)*comb(m+2,2))-a*a
    return 1 if t<=a else var/(var+(t-a)**2)
def least(t,d,measure):
    n=1
    while measure(t,n,n)>d:n*=2
    l=n//2
    while n-l>1:
        k=(n+l)//2
        if measure(t,k,k)<=d:n=k
        else:l=k
    return n

for t,d in [(1e-3,.05),(1e-4,.05),(1e-4,.01),(1e-5,.05),(1e-6,.05)]:
    n=least(t,d,product_tail)
    assert product_tail(t,n,n,8192) <= d < product_tail(t,n-1,n-1,8192)
    print(t,d,n,least(t,d,lambda x,y,z:1/x/(y+1)/(z+1)),
          least(t,d,lambda x,y,z:p_bound(x,y,z)[0]),least(t,d,cantellib))
print(product_tail(1e-4,102,102,8192))
~~~

</details>

**Kiểm tra tổ hợp.** Với mỗi cách đặt thử không đánh nhãn, lập các ràng buộc điểm ghép phải lớn hơn mọi đối chứng tương ứng. Một họ cách đặt có thể thắng đồng thời trên một ma trận khi và chỉ khi hợp các bất đẳng thức này là đồ thị có hướng không chu trình. Vì thế có thể xét mọi ma trận thứ hạng qua các họ tương thích mà không duyệt $30!$ hoán vị. Có thể cố định một cách đặt thắng ban đầu nhờ đổi tên hàng và cột. Mọi họ thắng có hòa theo nghĩa thắng nghiêm ngặt cũng thắng dưới một thứ tự toàn phần tinh chỉnh.

| $n,m,p$ | Kích thước ma trận | Cách đặt không nhãn có thể xét | Nhiều nhất đồng thời thắng, không nhãn | Nhiều nhất có nhãn |
|---|---|---|---|---|
| 1, 1, 2 | 3 × 3 | 18 | 2 | 4 |
| 2, 2, 2 | 4 × 4 | 72 | 2 | 4 |
| 1, 1, 3 | 4 × 4 | 96 | 6 | 36 |
| 2, 2, 3 | 5 × 5 | 600 | 6 | 36 |
| 2, 3, 3 | 5 × 6 | 1.200 | 6 | 36 |

<details>
<summary>Liệt kê chính xác họ ràng buộc tương thích</summary>

~~~python
from itertools import combinations, permutations
from math import factorial
def constraints(n,m,p):
    rows,cols=range(n+p),range(m+p)
    cell=lambda i,j: i*(m+p)+j
    for I in combinations(rows,p):
        for J in permutations(cols,p):
            U=set(rows)-set(I)
            V=set(cols)-set(J)
            req=[0]*((n+p)*(m+p))
            for i,j in zip(I,J):
                req[cell(i,j)]=sum(1<<cell(a,b) for a in U|{i} for b in V|{j} if (a,b)!=(i,j))
            yield req
def compatible(A,B):
    g=[a|b for a,b in zip(A,B)]
    todo=sum(1<<i for i,a in enumerate(g) if a)
    while todo:
        old=todo
        u=todo
        while u:
            v=u&-u
            u-=v
            if not (g[v.bit_length()-1]&todo):todo^=v
        if old==todo:return None
    return g
def check(n,m,p):
    con=list(constraints(n,m,p))
    counts=[0]*(len(con)+1)
    def visit(A,rest,s):
        counts[s]+=1
        poss=[(B,M) for B in rest if (M:=compatible(A,B)) is not None]
        for j,(B,M) in enumerate(poss):
            visit(M,[b for b,_ in poss[j+1:]],s+1)
    # Permuting row and column names puts any single winning placement first.
    visit(con[0],con[1:],1)
    while not counts[-1]: counts.pop()
    print(n,m,p,len(con),counts, flush=True)
    assert len(counts)-1==factorial(p)
for n,m,p in [(1,1,2),(1,1,3),(2,2,2),(2,2,3),(2,3,3)]:
    check(n,m,p)
~~~

</details>

## 6. Đối chiếu tính mới

Đã tra cứu web, toàn văn arXiv và nguồn gốc các bài đến 31/12/2026 UTC theo các cụm `calibration-conditional FAR embedding verification`, `U-statistics bipartite exchangeable networks`, `conditional maxima moments conformal calibration`, `training-conditional coverage` và `conformal bipartite matching`. Chưa thấy trong phạm vi này một định lý trùng chính xác phép đếm. Tiền lệ toán học trực tiếp là định lý hệ cặp tập hợp của Alon ở mục 4. Đây không phải chứng nhận ưu tiên công bố.

* [Khazem, COVE, bản thảo 26/10/2026, mục 8](https://arxiv.org/html/2610.35277v1#S8) tách FAR trung bình với kiểm soát sau khi cố định tập hiệu chuẩn. Ghi chú này xử lý riêng hai phía bất đối xứng dưới giả thiết lấy mẫu độc lập, mạnh hơn hoán đổi hữu hạn.
* [Bian và Barber](https://arxiv.org/abs/2205.03647) chỉ ra các giới hạn của độ phủ có điều kiện theo tập huấn luyện. [Liang và Barber](https://arxiv.org/abs/2311.04295) đưa ra điều kiện ổn định để khôi phục bảo đảm trong các trường hợp khác. Ở đây điểm cố định trên từng cặp là giả thiết thiết yếu cho cách quét cùng một ma trận.
* [Le Minh và cộng sự](https://arxiv.org/abs/2308.14518) phân rã thống kê U trên mạng hai phía. [LeMinh, bản thảo cập nhật 29/12/2026](https://arxiv.org/abs/2611.11388) xét suy luận tiệm cận qua các chế độ suy biến. Các kết quả này liên quan cấu trúc phụ thuộc, khác mục tiêu moment hữu hạn của FMR sau khi cố định danh sách.
* [Eisenberg, Lindenbaum và Goldberger, bản thảo 21/12/2026](https://arxiv.org/abs/2612.34712) biểu diễn tập dự đoán hoán vị qua ghép hoàn hảo trên đồ thị hai phía và xét độ phủ toàn phép gán. Trong phép đếm ở đây, ghép cặp là công cụ chứng minh cho nhiều giao dịch 1:1, không phải kết quả dự đoán.

Điểm đáng nghiên cứu tiếp là cận đuôi sát hơn cho trường hợp một ô và cận moment nhiều ô cho hạng toàn cục sát hơn khi $p>1$. Cần kiểm tra chi phí TAR trong cùng chế độ tin cậy trước khi đưa ra khuyến nghị thực nghiệm.
