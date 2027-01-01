# Phép chiếu phổ từ các cặp ảnh cùng người

Đặt $X$ gồm các vector huấn luyện theo hàng, $T=X^\top X$, $W=(P+P^\top)/2$, $A=X^\top W X$ và $B=aT+(1-a)\operatorname{tr}(T)I/d$. Tối đa hóa $\operatorname{tr}(U^\top A U)$ với $U^\top B U=I_k$ lấy $k$ trị riêng **lớn nhất theo giá trị đại số** của cặp $(A,B)$ khi $B\succ0$. Đại lượng được tối ưu là tổng tích vô hướng có trọng số trước chuẩn hóa từng ảnh. TAR ở FMR thấp cần đo riêng.

## Khi nào thu lại phương pháp đã biết?

**Có đường chéo.** Giả sử $X$ đã trừ trung bình chung và mỗi người có $m>1$ ảnh. Đặt $H$ là ma trận khối với mỗi khối bằng $\mathbf1\mathbf1^\top/m$. Khi $P=H$, $A=S_B$ là tán xạ giữa người. Với $a>0$, mẫu số tỷ lệ với $T+\lambda I$, trong đó $\lambda=(1-a)\operatorname{tr}(T)/(ad)$. Đây là [Fisher có điều chuẩn, Zhang, Dai và Jordan, 2009](https://people.eecs.berkeley.edu/~jordan/papers/zhang-dai-jordan-ecml09.pdf#page=3). Với $c$ người, chỉ có tối đa $c-1$ hướng mang tín hiệu giữa lớp. Nếu bỏ bước trừ tâm, tử số còn chứa hướng trung bình chung.

**Bỏ đường chéo.** Khi $P=(mH-I)/(m-1)$, ta có $A=(mS_B-T)/(m-1)$. Với $a>0$, thay $T=B/a-\lambda I$ cho thấy tử số tương đương $S_B+(\lambda/m)I$ vì $\operatorname{tr}(U^\top B U)=k$. Nếu $a=1$, hai cách cho cùng thứ tự hướng trên miền có phương sai dương. Nếu $0<a<1$, bỏ đường chéo có thể đổi cả không gian con.

Tiền lệ sát nhất là [CorrCA, Parra và cộng sự, 2019](https://doi.org/10.51628/001c.7125). Đặt người ở trục mẫu, ảnh ở trục lần đo. Khi trung bình qua người ở mỗi lần đo bằng 0, ta thu đúng tử số ngoài đường chéo và mẫu số co với $\gamma=1-a$ theo [công thức (2)–(5)](https://arxiv.org/pdf/1801.08881#page=5) và [công thức (63)](https://arxiv.org/pdf/1801.08881#page=33). [CCA cho khuôn mặt khác góc, Li và cộng sự, 2015](https://arxiv.org/abs/1507.08076) học hai phép chiếu riêng theo góc.

**Đồ thị tổng quát.** Đặt $D=\operatorname{diag}(W\mathbf1)$. Nếu $D=I$, $a=1$ và $X$ đã trừ tâm, cực đại trên tương đương cực tiểu năng lượng Laplace với $D-W$. Đây là trường hợp tuyến tính của [SFA trên đồ thị, Escalante-B. và Wiskott, JMLR 2013](https://jmlr.org/papers/volume14/escalante13a/escalante13a.pdf#page=31), thuộc khung [graph embedding của Yan và cộng sự, TPAMI 29(1)](https://www.microsoft.com/en-us/research/publication/graph-embedding-extensions-general-framework-dimensionality-reduction/). Chỉ chuẩn hóa hàng của $P$ chưa bảo đảm $D=I$ sau đối xứng hóa.

## Phần cần kiểm chứng

$r_{\rm eff}=\operatorname{tr}(T)^2/\operatorname{tr}(T^2)$ là [participation ratio, Gao và cộng sự, bản thảo 2017, mục II.II](https://ganguli-gang.stanford.edu/pdf/17.theory.measurement.pdf#page=24). Các nguồn trên chưa cho cơ sở tối ưu cho quy tắc $a=\max(0,1-k/r_{\rm eff})$. Khi $k\ge r_{\rm eff}$, quy tắc cho $a=0$. Khi $k=d$, phép chiếu chỉ còn xoay và đổi tỷ lệ chung, nên cosine giữ nguyên với mọi đồ thị. Ở cùng $k<d$, cần so ba cách nối cạnh trên cùng $B$, rồi giữ đồ thị cố định để so quy tắc chọn $a$ với hệ số co cố định. Hai phép so tách hiệu quả của đồ thị khỏi hiệu quả của điều chuẩn.
