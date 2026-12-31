# Mô hình đường tròn đạt cận dưới tiệm cận

**Kết quả.** Với điểm bằng âm khoảng cách cung ngắn giữa hai điểm độc lập đều trên đường tròn chu vi 1, quy tắc hạng nhất đạt **cận dưới moment theo nghĩa tiệm cận**, ở cả giao thức đối xứng và giao thức hai vai trò trong [ghi chú về rủi ro](../RISK.md). Khi cho phép $k$ hạng đầu với $k$ cố định, rủi ro có điều kiện nhân với số cạnh hiệu chuẩn hội tụ đến luật Gamma có tham số hình dạng $k$, tốc độ 1. Quy tắc bù vị trí theo cực đại cột cũng có giới hạn này trong mô hình đường tròn.

Đây là dẫn xuất trên mô hình toán. [Lao và Mayer, *U-max-Statistics*, bản arXiv 2007](https://arxiv.org/abs/0704.1379) trình bày khuôn khổ cực trị của thống kê trên các bộ điểm. Dưới đây phép đếm trực tiếp tách luật của cạnh cực trị khỏi xác suất nhận nhầm sau khi cố định danh sách. Các kết luận không đòi hỏi dữ liệu khuôn mặt.

## 1. Cạnh gần thứ $k$ và số cạnh ngắn

Trong thiết kế đối xứng, $m$ điểm hiệu chuẩn tạo $N=\binom m2$ cạnh. Trong thiết kế chữ nhật, $n$ điểm truy vấn và $m$ điểm hồ sơ độc lập tạo $N=nm$ cạnh liên vai. Mọi điểm là các lần rút độc lập. Trong thiết kế chữ nhật, cả hai kích thước cùng tiến tới vô hạn, không cần giả thiết về tỷ lệ của chúng. Gọi $Z_k$ là khoảng cách nhỏ thứ $k$ trên các cạnh hiệu chuẩn.

Với $t>0$ cố định, đếm số cạnh $H_t$ có độ dài không quá $z=t/(2N)$. Mỗi cạnh đạt điều kiện với xác suất $2z=t/N$ khi $N$ đủ lớn. Đối với moment giai thừa bậc $r$ cố định, xét các bộ có thứ tự gồm $r$ cạnh khác nhau.

* Bộ không chung đầu mút có $(1+o(1))N^r$ cách chọn. Các biến cố độc lập nên tổng đóng góp tiến tới $t^r$.
* Với bộ còn lại, lấy một cây khung trong mỗi thành phần liên thông của đồ thị các cạnh đã chọn. Cho trước điểm gốc rồi sinh lần lượt từng con, xác suất mỗi cạnh cây ngắn là $2z$. Vì vậy thành phần $v$ đỉnh có xác suất thỏa mọi cạnh không quá $(2z)^{v-1}$.
* Trong thiết kế đối xứng, tính cả cách chọn đỉnh, mỗi thành phần có đóng góp bậc $O(m^{2-v})$. Trong thiết kế chữ nhật, với $a$ đỉnh hàng và $b$ đỉnh cột, bậc này là $O(n^{1-b}m^{1-a})$. Một cạnh đơn cho bậc hằng. Thành phần có ít nhất ba đỉnh cho $o(1)$. Mỗi bộ có chung đầu mút chứa ít nhất một thành phần như vậy. Chỉ có hữu hạn kiểu đồ thị ở $r$ cố định.

Do đó $H_t\Rightarrow\mathrm{Poisson}(t)$ theo phương pháp moment giai thừa. Hệ quả là

$$
\Pr(2NZ_k>t)=\Pr(H_t<k)\longrightarrow
e^{-t}\sum_{j=0}^{k-1}t^j/j!,
\qquad 2NZ_k\Rightarrow G_k\sim\mathrm{Gamma}(k,1).
$$

Lập luận ở $r=2$ cũng cho xác suất có hai cạnh ngắn chung đầu mút tiến về 0. Chọn $t$ cố định đủ lớn để $\Pr(H_t<k)$ nhỏ tùy ý, sau đó cho kích thước danh sách tăng. Suy ra $k$ cạnh đầu rời đầu mút với xác suất tiến tới 1.

## 2. Đi từ cực trị sang xác suất có điều kiện

Ký hiệu $R_k$ là xác suất một giao dịch khác người mới có hạng toàn cục không quá $k$, điều kiện trên danh sách hiệu chuẩn. Mỗi giao dịch thêm hai điểm mới độc lập. Khoảng cách $s$ giữa chúng có mật độ 2 trên $[0,1/2]$. Nếu chỉ so với các cạnh hiệu chuẩn, xác suất nhận là $2Z_k$. Khi $s<Z_k$, chỉ các cạnh mới nối hai đầu tới danh sách mới có thể loại giao dịch.

Biết $s$, từng đầu thử riêng lẻ vẫn đều trên đường tròn do bất biến quay. Xác suất một cạnh nối tới điểm đối chứng cố định ngắn hơn $s$ là $2s$. Có $L=2m$ cạnh nối ở thiết kế đối xứng, $L=n+m$ ở thiết kế chữ nhật. Dùng chặn hợp cho mọi danh sách,

$$
0\le 2Z_k-R_k\le\int_0^{Z_k} 2L(2s)\,ds=2LZ_k^2.
$$

Vì $L/N\to0$ và $NZ_k$ bị chặn theo xác suất, $NR_k\Rightarrow G_k$. Đây là bước cần thêm bên cạnh định luật cực trị. Các cạnh nối có thể thay đổi từng quyết định ở cỡ mẫu hữu hạn.

**Giới hạn theo cột và bù vị trí.** Trong [quy tắc `refill`](../analysis/caps.py#L13-L27), giữ một cực đại mỗi cột rồi lấy $k$ cực đại tốt nhất. Gọi $W_k$ là khoảng cách nhỏ thứ $k$ sau khi chỉ giữ khoảng cách nhỏ nhất của từng cột hiệu chuẩn. Từ mục 1, $W_k=Z_k$ với xác suất tiến tới 1. Một giao dịch được chọn phải có $s<W_k$, vì thêm một hàng chỉ có thể làm khoảng cách nhỏ nhất các cột cũ giảm xuống. Nếu $s<W_k$ và mọi cạnh nối tới hai điểm mới đều dài hơn $s$, giao dịch chắc chắn được chọn. Vì vậy bất đẳng thức trên vẫn đúng khi thay $Z_k,R_k$ bằng $W_k,R_{k,\mathrm{refill}}$. Giới hạn Gamma giữ nguyên. Quy tắc giao hạng toàn cục với điều kiện đứng đầu cột cũng thỏa bất đẳng thức ban đầu với $Z_k$.

## 3. Hội tụ moment và độ chặt

Để chuyển từ hội tụ phân phối sang hội tụ mọi moment cố định, cần khống chế đuôi. Với hạng nhất đối xứng, các khoảng trống quanh đường tròn, bắt đầu tại một điểm mẫu, có luật Dirichlet$(1,\ldots,1)$. Vì $Z_1$ là khoảng trống nhỏ nhất,

$$
\Pr(2NZ_1>t)=(1-t/(m-1))_+^{m-1}\le e^{-t}.
$$

Với hình chữ nhật, có chặn đều $C\exp(-c\sqrt t)$ cho $\Pr(2NZ_1>t)$. Thật vậy, xét $1\le t\le nm$. Nếu $\sqrt t\le\min(n,m)$, chia mỗi phía thành $b=\lfloor\sqrt t\rfloor$ nhóm cân bằng rồi chỉ dùng $b$ khối ghép cùng chỉ số. Trong mỗi khối số cạnh ngắn có kỳ vọng $\lambda\ge t/(4b^2)\ge1/4$. Các chỉ báo độc lập từng đôi, ngay cả khi hai cạnh chung một đầu vì xác suất cho trước đầu chung luôn bằng $2z$. Phương sai không quá $\lambda$. Bất đẳng thức moment hai cho xác suất có ít nhất một cạnh ngắn từ $\lambda/(1+\lambda)\ge1/5$. Các khối độc lập nên xác suất không có cạnh ngắn không quá $(4/5)^b$. Nếu $\sqrt t>\min(n,m)$, chỉ cần một điểm ở phía nhỏ so với toàn bộ phía lớn, được chặn $\exp[-t/\min(n,m)]\le e^{-\sqrt t}$. Với $t>nm$, xác suất bằng 0.

Với $k$ cố định, chia danh sách thành $k$ khối rời cân bằng, ghép hai phía cùng chỉ số nếu có hai vai trò. Mỗi khối có số cạnh cùng bậc với $N$. Cực đại của $k$ khoảng cách nhỏ nhất theo khối chặn trên $Z_k$ và cả $W_k$, do các cạnh này nằm ở các cột khác nhau. Dùng chặn hợp cho $k$ khối, các biến đã nhân với $N$ có moment mọi bậc bị chặn đều khi kích thước đủ lớn. Suy ra tính khả tích đều cho từng lũy thừa cố định và

$$
N^p\,\mathbb E[R_k^p]\longrightarrow
\mathbb E[G_k^p]=\frac{\Gamma(k+p)}{\Gamma(k)}.
$$

Kết luận cũng áp dụng cho quy tắc theo cột vừa xét. Với $k=1$, giới hạn bằng $p!$. Cả hai cận dưới ở [mục 3 của RISK.md](../RISK.md) đều có đúng hệ số này,

$$
\frac{N^p}{\binom{m+2p}{2p}(2p-1)!!}\to p!
\quad\text{và}\quad
\frac{N^p}{\binom{n+p}{p}\binom{m+p}{p}p!}\to p!.
$$

Vậy tỷ số giữa moment quan sát theo luật đường tròn và cận dưới tương ứng tiến về 1. Kết quả này không khẳng định dấu bằng ở kích thước hữu hạn hoặc một cận dưới phổ quát mới cho $k>1$. Với $k$ cố định, hệ số biến thiên tiệm cận trong mô hình là $1/\sqrt{k}$. Để tăng $k$ cùng kích thước mẫu cần một lập luận khác.

## 4. Kiểm tra phép tích phân trong mô phỏng

Ở hạng nhất đối xứng, đặt $u=\min_i g_i$ với $g_i$ là các khoảng trống. Khi hai điểm mới cách nhau $s<u$, chúng phải cùng nằm trong một khoảng và cách hai mép hơn $s$ mới có thể thắng. Độ dài khả dụng theo mỗi chiều là $(g_i-3s)_+$. Tích phân cho [công thức đã dùng](../analysis/moments.py#L58-L84),

$$
R_1=2u-3mu^2+\frac13\sum_i(3u-g_i)_+^2,\qquad
2u-3mu^2\le R_1\le2u.
$$

Với $a=10^{-4}$, $m=204$, đặt $u_\pm=(1\pm\sqrt{1-3ma})/(3m)$, $S(v)=(1-mv)_+^{m-1}$. Xác suất vượt $a$ nằm trong $[S(u_-)-S(u_+),S(a/2)]$, tức 12,07% đến 12,48%. [Mô phỏng](../results/theory/circle.csv) cho 12,11%. Với $m=462$, khoảng lý thuyết thu hẹp còn 0,00139% đến 0,00210%. Mô phỏng chỉ thấy hai lượt vượt trong 40.000 lần rút, tần suất 0,005%. Sai số lấy mẫu tương đối ở đuôi này lớn, không nên dùng hai lượt để ước lượng chính xác xác suất thật.
