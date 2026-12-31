# Khoảng cách khuếch tán trong xác minh khuôn mặt khi tập tham chiếu thay đổi

**Kết luận cho luận án.** Nên giữ khuếch tán làm công cụ kiểm tra cơ chế. Việc thay cosine bằng khoảng cách khuếch tán chưa có cơ sở thực nghiệm. Ở cùng số chấp nhận sai, cùng quy tắc sử dụng ảnh tham chiếu và cùng các cặp ảnh, **không một khoảng cách nào trong 54 cấu hình DigiFace và 36 cấu hình MS1MV2 vượt H2 đối xứng ngay cả khi xét riêng từng mức phủ 100% hoặc 50%**. H2 cộng các đường từ ảnh thứ nhất qua một ảnh tham chiếu chung đến ảnh thứ hai. Muốn quy cải thiện cho hình học nhiều bước, cần chứng minh lợi ích vượt đối chứng này.

Một hướng hẹp hơn có thể kiểm chứng được là phân tách ba nguyên nhân làm thay đổi quyết định khi danh sách tham chiếu thay đổi. Đó là thay đổi thang đo do chuẩn hóa toàn đồ thị, thay đổi phân bố lân cận ở từng ảnh, và thay đổi đường đi giữa các ảnh tham chiếu. Phần dưới đưa ra một phản ví dụ tách riêng nguyên nhân thứ nhất và một phép kiểm cho hai nguyên nhân còn lại.

Phạm vi là kho [diffusion-researchs tại 7741fb8](https://github.com/dathuynh1108/diffusion-researchs/tree/7741fb8ec7dd2406cbb14daf4178d6f85c94385b). Mọi đường dẫn bắt đầu từ gốc kho. Các phép tính mới sử dụng bảng đếm công khai hoặc vectơ nhân tạo. Không có ảnh riêng, embedding gốc hoặc checkpoint để tái trích xuất đặc trưng.

## 1. Thí nghiệm đang đo đại lượng gì?

Trong E3–E5, mô hình ArcFace A0 đã huấn luyện trên DigiFace, seed 43, epoch 77 được giữ nguyên. Mỗi nhóm có 80 người cung cấp 12 ảnh truy vấn mỗi người, tức 960 nút $Q$. Tập tham chiếu $R$ có 80 người, mỗi người 8 ảnh riêng. Ở mức phủ 100%, mọi người trong $Q$ có ảnh trong $R$. Ở mức 50%, chỉ 40 người có mặt, 40 vị trí còn lại do người ngoài nhóm thay thế. Điều kiện 50% bổ sung đổi 40 người được đại diện, giữ nguyên nhóm thay thế. Nhãn dùng để tổ chức can thiệp, hiệu chuẩn và đánh giá. Trọng số cạnh chỉ dùng cosine của các vectơ. Xem `face/reviews/distance/PLAN.md:3–19`, `face/studies/distance_study.py:20–53,135–189`.

Tỷ lệ chấp nhận sai (FAR) mục tiêu trên tập hiệu chuẩn là 0,1%. Tỷ lệ chấp nhận đúng (TAR) được tính trên các cặp cùng người. DigiFace dùng 12 trong 25 nhóm phần 4 để hiệu chuẩn ở mức phủ 100%, rồi đánh giá trên 10 nhóm phần 5. Thí điểm MS1MV2 dùng 1.600 nhãn hiệu chuẩn và 1.600 nhãn đánh giá khác nhau, lấy từ kho **huấn luyện** MS1MV2. Bộ mã hóa vẫn là A0. Ngưỡng được ước lượng lại trên miền này. Có 64.000 ảnh khác nhau theo điểm ảnh đã giải mã, điều này chưa loại trừ ảnh gần trùng hoặc một người mang nhiều nhãn. Xem `face/studies/connectivity_rates.py:9–38,72–88`, `face/studies/distance_study.py:69–95`, `face/studies/distance_real.py:26–45,61–101`, `face/reviews/distance/real/metadata.json:2–32`.

Ba quy tắc đọc kết quả quyết định cách diễn giải.

1. **Điểm thô** áp dụng phương pháp cho mọi cặp. **Có điều kiện** chỉ dùng điểm tham chiếu nếu cả hai ảnh đều có cosine với ảnh tham chiếu gần thứ hai đạt ngưỡng. Trường hợp còn lại giữ quyết định cosine. Ngưỡng chọn ảnh là 0,52547 trên DigiFace và 0,73792 trên MS1MV2. Nó được chọn để khoảng 1% ảnh vượt ngưỡng khi so với tập người ngoài. Đây là tỷ lệ trên từng ảnh, khác FAR của quyết định trên cặp. Các ngưỡng điểm được hiệu chuẩn trước khi ghép hai nhánh. Xem `face/studies/routing.py:19–29,63–69`, `face/studies/distance_study.py:156–185`, `face/reviews/distance/grid/metadata.json:2–10`, `face/reviews/distance/real/metadata.json:2–5`.
2. **Ngưỡng cố định** cho biết một quyết định đã hiệu chuẩn chịu được thay đổi tập tham chiếu đến đâu. **ROC khớp số chấp nhận sai** dùng nhãn đánh giá để tìm điểm cắt riêng từng nhóm. Với quy tắc có điều kiện, chỉ khớp trong phần thực sự dùng tham chiếu. Mã loại cả nhóm đồng hạng ở biên. Cosine giữ ngưỡng cũ, phương pháp khác được hạ ngưỡng tới sát điểm âm kế tiếp. Ngay cả với cùng một thứ tự, điều này có thể tăng số chấp nhận đúng so với cosine. Chẳng hạn điểm âm 0,9 và 0,4, điểm dương 0,5, ngưỡng 0,6. Chuyển sang quy tắc điểm lớn hơn 0,4 thu thêm một dương và vẫn chấp nhận nhầm đúng một mẫu âm. Cần chạy thêm đối chứng cosine với cùng thủ tục tối ưu ROC trước khi diễn giải các chênh lệch nhỏ với cosine. So sánh trực tiếp H2, H3, trọng tâm và khoảng cách đã dùng cùng thủ tục. Xem `face/studies/distance_study.py:98–132`.
3. Mỗi điều kiện gộp 105.600 cặp cùng người và 9.100.800 cặp khác người **có thứ tự** trên 10 nhóm. Với điểm đối xứng, hai hướng lặp lại cùng quyết định. Các cặp chung ảnh, danh tính và đồ thị còn phụ thuộc nhau. Các mức phủ dùng lại người. Đơn vị kiểm tra độ bền phù hợp ở đây là nhóm ghép cặp. Các cực trị sau khi thử nhiều $t$ chỉ mang ý nghĩa mô tả. Lưới ban đầu chỉ gồm $t=1,2,3$. Các mốc 4, 8, 16 và trên DigiFace thêm 32, 64, 128 dùng lại các nhóm trước đó. Xem `face/studies/distance_study.py:192–210`, `face/studies/distance_mechanism.py:18–59`, `face/studies/distance_horizon.py:8–13`.

## 2. Ba đối tượng hay bị đồng nhất

Gọi $W$ là ma trận từ truy vấn đến tham chiếu, giữ 30 cosine lớn nhất mỗi hàng rồi đổi thành $\exp(s/0{,}07)$. Ma trận $G$ giữa các tham chiếu lấy hợp hai danh sách láng giềng theo từng cặp, không có vòng tự nối. Với $q=K\mathbf1$ và $F=\mathrm{diag}(q^{-\alpha})$,

$$
K=\begin{pmatrix}0&W\\ W^\top&G\end{pmatrix},\quad
K_\alpha=FKF,\quad d=K_\alpha\mathbf1,\quad
V=\mathbf1^\top d,\quad D=\mathrm{diag}(d),\quad
P=D^{-1}K_\alpha,\quad \Pi=D/V .
$$

Ba lựa chọn $\alpha=0,1/2,1$ cùng bắt đầu từ bậc thô $q$. Mã tính lại bậc $d$ sau hiệu chỉnh. Bậc thô của một tham chiếu gồm cả trọng số từ **mọi** ảnh truy vấn. Vì thế loại cạnh trực tiếp giữa các truy vấn vẫn cho phép ảnh thứ ba thay đổi điểm của hai ảnh cố định. Xem `face/studies/connectivity.py:7–9,59–75`, `face/studies/diffusion_distance.py:22–45,49–72`.

### 2.1. Xác suất đến đích và nhân chia sẻ láng giềng

Đặt $S=D^{-1/2}K_\alpha D^{-1/2}=\begin{pmatrix}0&X\\X^\top&T\end{pmatrix}$. Theo cân bằng chi tiết, điểm đối xứng $\sqrt{P^m_{ij}P^m_{ji}}$ bằng $(S^m)_{ij}$. Trên khối truy vấn,

$$
H_2^{\mathrm{sym}}=XX^\top,\qquad H_3^{\mathrm{sym}}=XTX^\top.
$$

H2 đã chứa thông tin về bậc của ảnh tham chiếu, nhưng chưa đi qua cạnh nào giữa hai tham chiếu. H3 thêm đúng một phép truyền qua $T$. Khi giữ nguyên $X$, đối chứng này cô lập phần tăng thêm do cạnh giữa hai tham chiếu rõ hơn so với chỉ đối chiếu H3 với cosine. H2 là ma trận Gram. H3 có thể có trị riêng âm nên không mặc nhiên biểu diễn được bằng tích vô hướng của một bộ embedding. Xem `face/studies/path_audit.py:43–65,79–87`, `face/studies/routing_depth.py:18–28`, `face/studies/distance_study.py:27–38`.

### 2.2. Khoảng cách giữa hai phân bố và ánh xạ khuếch tán

Khoảng cách so sánh mọi đích của hai bước đi. Mã dùng **âm bình phương** khoảng cách để điểm lớn tương ứng với giống nhau hơn. Với $\pi_x=d_x/V$,

$$
M_t=P^t\Pi^{-1}(P^t)^\top=P^{2t}\Pi^{-1},\qquad
-D_t^2(a,b)=2M_t(a,b)-M_t(a,a)-M_t(b,b).
$$

Đẳng thức đầu theo $\Pi P=P^\top\Pi$. Mỗi số hạng đường chéo là $1+\chi^2(P^t_{a,:}\Vert\pi)$ hoặc đại lượng tương ứng của $b$. Đây là độ tập trung **so với phân bố dừng**, nên một ứng viên có độ chồng lấp cao vẫn có thể bị phạt. Với neo $a$ và hai ứng viên $p,n$, ngay cả khi $M_t(a,p)>M_t(a,n)$, xếp hạng vẫn đảo nếu

$$
M_t(p,p)-M_t(n,n)>2[M_t(a,p)-M_t(a,n)].
$$

Đây là điều kiện trên từng bộ ba. Tỷ lệ đúng của hai thành phần riêng lẻ không cho phép đếm chính xác số lần bất đẳng thức xảy ra. Xem `face/studies/diffusion_distance.py:8–19,32–45`, `face/studies/distance_swap.py:63–91`.

Với $S=U\Lambda U^\top$, tọa độ khuếch tán đầy đủ là $\Phi_t(i)_j=\lambda_j^t U_{ij}/\sqrt{\pi_i}$. Khi đó $D_t^2(a,b)=\|\Phi_t(a)-\Phi_t(b)\|^2$. Vì thế tính lại cùng phép đo bằng phân rã trị riêng, giữ đủ chiều, sẽ trả về cùng khoảng cách. Nếu cắt phổ, cần nói rõ đang loại những thành phần nào và kiểm tra phần sai số bỏ đi. Với $u_j=U_{aj}/\sqrt{\pi_a}-U_{bj}/\sqrt{\pi_b}$ và tập chỉ số giữ lại $J$,

$$
0\le D_t^2-D_{t,J}^2
=\sum_{j\notin J}\lambda_j^{2t}u_j^2
\le \max_{j\notin J}|\lambda_j|^{2t}\sum_{j\notin J}u_j^2.
$$

Trên **một đồ thị cố định**, $D_{t+1}\le D_t$ do $|\lambda_j|\le1$. Thứ hạng giữa các cặp có thể thay đổi vì hệ số suy giảm khác nhau. Cần xét cả trị riêng gần $-1$ khi không có bước đứng yên. Chỉ đồ thị liên thông, phi chu kỳ mới bảo đảm mọi hàng hội tụ về cùng phân bố dừng. Công thức rời rạc trên không chứng minh rằng đồ thị hai quần thể có đường đi tương ứng với góc quay đầu hoặc rằng $\alpha=1$ loại bỏ ảnh hưởng của người vắng mặt. Các điều kiện giới hạn liên tục được trình bày trong [Coifman và Lafon, *Diffusion Maps*, Applied and Computational Harmonic Analysis, 2006, §§2–3](https://www.math.ucdavis.edu/~strohmer/courses/270/diffusion_maps.pdf).

### 2.3. Có hay không có ảnh truy vấn khác

Đặt $z_i=X_{i,:}/\sqrt{d_i}$, $\Delta z=z_a-z_b$. Từ hai khối của $S^2$ suy ra

$$
D_1^2=V\|\Delta z\|^2,\qquad
D_2^2=V\|\Delta z X^\top\|^2+V\|\Delta z T\|^2 .
$$

Số hạng thứ nhất ở bước hai tương ứng với quay lại tập truy vấn, số hạng thứ hai tương ứng với đi tiếp giữa các tham chiếu. Cả hai đều không âm. Bỏ riêng số hạng thứ nhất trên cùng $X,T,V$ mới đo đúng phần đóng góp của việc quay lại. Điểm `ref2` trong kho đồng thời thay đổi mức chuẩn hóa bậc, xác suất vào tập tham chiếu và trọng số dừng.

Cụ thể, chuỗi chỉ trên tham chiếu dùng $q^*=G\mathbf1$, $E=\operatorname{rowNorm}(W\operatorname{diag}((q^*)^{-\alpha}))$ và $S_R,\Pi_R$ được lập từ $G$ riêng. Khi đó

$$
D_{t,R}^2(a,b)=\|(E_a-E_b)\Pi_R^{-1/2} S_R^{t-1}\|^2 .
$$

Bước đầu chỉ đưa ảnh vào tập tham chiếu. Mọi ảnh truy vấn khác có thể được loại bỏ mà điểm của cặp xét vẫn giữ nguyên. Thay đổi tập tham chiếu vẫn có thể thay đổi điểm. Xem `face/studies/distance_static.py:19–51`, `face/studies/distance_mechanism.py:43–59`.

## 3. Phản ví dụ về hiệu chuẩn khi mọi đường đi cục bộ giữ nguyên

Đặt $C$ là hợp các thành phần liên thông chứa hai ảnh cần so sánh. Khi thay một khối nằm ngoài $C$ mà giữ nguyên mọi cạnh trong $C$ và không thêm liên kết sang $C$, mọi hàng $P^t$ xuất phát từ hai ảnh đều giữ nguyên. Tuy nhiên,

$$
D_t^2(a,b)=V\sum_{x\in C}\frac{(P^t_{ax}-P^t_{bx})^2}{d_x}.
$$

Chính **tổng bậc toàn đồ thị** $V$ vẫn có thể đổi. Một khối tách biệt có 31 tham chiếu, mọi cosine ngoài đường chéo cùng bằng $\rho>0$ và $k=30$ đóng góp $31(30\exp(\rho/0{,}07))^{1-2\alpha}$ vào $V$. Khi $\rho$ tăng, phần đóng góp tăng với $\alpha=0$, giữ nguyên với $\alpha=1/2$ và giảm với $\alpha=1$. Kết quả ở $1/2$ dựa vào khối đều bậc trong ví dụ. Không thể suy rộng thành bảo đảm cho khối bất kỳ.

Bảng dưới lấy kết quả trực tiếp từ `full_scores`. Hai truy vấn và 31 tham chiếu gần được giữ nguyên, chỉ thay 31 tham chiếu xa trực giao với toàn bộ khối gần. Cosine lân cận thứ hai của cả hai truy vấn luôn là 0,790676. Để minh họa việc đổi quyết định, cột cuối dùng các giá trị ngưỡng trong `face/reviews/distance/grid/metadata.json:2,10,15,20`, chuyển dấu về điều kiện $D_2^2\le c$.

| Hiệu chỉnh | $D_2^2$ khi $\rho=0,10$ | Khi $\rho=0,80$ | Khi $\rho=0,95$ | H3 đối xứng ở cả ba lần | Quyết định từ 0,10 sang 0,95 |
|---|---:|---:|---:|---:|---|
| $\alpha=0$ | 1,148 | 27,336 | 224,378 | 0,097212 | Chấp nhận → từ chối với $c=67,069$ |
| $\alpha=1/2$ | 1,128 | 1,128 | 1,128 | 0,076125 | Giữ chấp nhận với $c=117,886$ |
| $\alpha=1$ | 146,184 | 0,174 | 0,168 | 0,036011 | Từ chối → chấp nhận với $c=74,745$ |

Đây là cấu hình nhân tạo được chọn để minh họa sự đảo quyết định. Kích thước đồ thị khác thí nghiệm chính. Ví dụ chứng minh khả năng xảy ra về mặt đại số, chưa đo tỷ trọng của cơ chế đó trong lỗi thực tế. Với đồ thị không liên thông, phân bố dừng không duy nhất. Kết luận nói riêng về lựa chọn $\pi=d/V$ của mã.

<details>
<summary>Mã kiểm chứng trên CPU từ gốc kho</summary>

```python
import numpy as np
from face.studies.connectivity import edges
from face.studies.diffusion_distance import full_scores

e = np.eye(64)
local = (e[0] + e[1:32]) / np.sqrt(2)
c = np.arange(1., 32.) ** 10
q = np.array([c, c[::-1]]) @ local
q /= np.linalg.norm(q, axis=1, keepdims=True)
for rho in (0.1, 0.8, 0.95):
    remote = np.sqrt(rho) * e[32] + np.sqrt(1 - rho) * e[33:]
    r = np.vstack([local, remote])
    w, g, _ = edges(q, r)
    assert not w[:, 31:].any() and not g[:31, 31:].any()
    s = full_scores(w, g)
    print(rho, np.partition(q @ r.T, -2, axis=1)[:, -2])
    for tag in ("0", "05", "1"):
        print(tag, -s["dd2_a" + tag][0, 1], s["sym_a" + tag][0, 1])
```

</details>

**Giới hạn của cách sửa bằng một hệ số.** Chia $D_t^2$ cho $V$ loại bỏ đúng thay đổi trong phản ví dụ. Đại lượng mới sẽ nhạy với việc nhân đồng loạt trọng số cạnh đã hiệu chỉnh với một hằng số. Mọi cách nhân điểm với cùng một số dương trong một nhóm đều giữ nguyên thứ tự và các đồng hạng. Khi giữ nguyên điều kiện chọn ảnh, ROC khớp số chấp nhận sai riêng từng nhóm vì thế không thể tăng. Nếu trộn nhiều nhóm để dùng một ngưỡng chung, kết quả có thể đổi. Chuẩn hóa thể tích chỉ có thể giải thích một phần vấn đề hiệu chuẩn.

## 4. Tính lại từ bảng đếm theo nhóm

Đã cộng lại 5.320 dòng của DigiFace và 2.160 dòng của MS1MV2. Các tổng về số chấp nhận, mẫu số, số ảnh qua điều kiện, số bộ ba, số lần thắng và đồng hạng đều trùng bảng tổng hợp. Các phương pháp trùng tên giữa nhiều lưới được kiểm tra đồng nhất trước khi loại bản lặp. Họ khoảng cách chỉ gồm các tên bắt đầu bằng `dd` hoặc `ref`. Cả 54 cấu hình DigiFace và 36 cấu hình MS1MV2 đều thực sử dụng đủ số chấp nhận sai ở hai mức phủ dưới đây.

Dữ liệu gốc của phép cộng lại nằm ở `face/reviews/distance/grid/panels.csv:2–3241`, `face/reviews/distance/mechanism/panels.csv:2–1281`, `face/reviews/distance/horizon/panels.csv:2–801` và `face/reviews/distance/real/panels.csv:2–2161`.

### 4.1. Chênh lệch với đối chứng có cùng điều kiện sử dụng ảnh tham chiếu

Mỗi ô là số chấp nhận đúng có thứ tự sau khi khớp ROC. Mỗi cột có 105.600 cặp cùng người. H2 và H3 dưới đây đều đối xứng với $\alpha=0$.

| Điểm | DigiFace 100% | DigiFace 50% | MS1MV2 100% | MS1MV2 50% |
|---|---:|---:|---:|---:|
| Số chấp nhận sai chung | 9.336 | 9.336 | 10.192 | 10.192 |
| Cosine | 93.440 | 93.440 | 8.298 | 8.298 |
| Trọng tâm tham chiếu có trọng số | 96.654 | 94.790 | 8.206 | 8.238 |
| H2 | 97.364 | 95.392 | 8.372 | 8.338 |
| H3 | 97.486 | 95.444 | 8.292 | 8.308 |
| $D_2$, $\alpha=1$ | 79.966 | 84.482 | 8.034 | 8.190 |
| $D_{2,R}$, $\alpha=1$ | 81.630 | 87.834 | 8.064 | 8.206 |
| Khoảng cách tốt nhất từng cột | 96.550 | 95.052 | 8.156 | 8.230 |
| Chênh lệch tốt nhất so với H2 | −814 | −340 | −216 | −108 |

Bốn cực đại đến từ bốn cấu hình khác nhau, lần lượt là `dd64_a0`, `dd32_a0`, `ref8_a05` và `ref4_a1`. Cả khi được chọn hậu nghiệm riêng từng cột, khoảng cách vẫn kém H2. Trên DigiFace, 13/54 khoảng cách có điều kiện vượt cosine đồng thời ở cả hai mức phủ, nhưng 0/54 vượt trọng tâm ở cả hai. Trên MS1MV2, 13/36 khoảng cách **thô** vượt trọng tâm thô ở cả hai mức phủ, trong khi 0/36 vượt cosine dù chỉ ở một trong hai mức phủ. Đối chứng yếu có thể tạo ấn tượng sai về hiệu quả.

Nguồn kiểm chéo là `face/reviews/distance/grid/summary.csv:2–6,18,27,110–114,126,135`, `face/reviews/distance/horizon/summary.csv:4–5,24–25` và `face/reviews/distance/real/summary.csv:2–6,18,27,45,56–60,72,81,107`.

**Mức đóng góp của cạnh giữa hai tham chiếu.** Trên DigiFace, H3 thêm 122 và 52 lượt chấp nhận đúng so với H2, tương ứng 0,116 và 0,049 điểm phần trăm. Bỏ lần lượt từng nhóm trong 10 nhóm cho khoảng biến thiên 0,088–0,128 và 0,036–0,057 điểm phần trăm. Trên MS1MV2, chênh lệch đổi dấu thành −80 và −30 lượt, với khoảng biến thiên −0,086 đến −0,040 và −0,032 đến −0,015 điểm phần trăm. Đây là phân tích độ nhạy khi bỏ một nhóm, không phải khoảng tin cậy. Ở **ngưỡng cố định** trên DigiFace, H3 có thêm 308 và 182 chấp nhận đúng nhưng cũng thêm 1.444 và 568 chấp nhận sai so với H2. Với phiên bản độc lập với lô truy vấn, H3 so với H2 trên DigiFace tăng 272 và 154 lượt ở cùng số chấp nhận sai. Khi toàn bộ người trong tập tham chiếu là người ngoài, H3 tĩnh mất ròng 164 lượt đúng so với cosine ở ngưỡng cố định. Xem `face/reviews/routing/depth/rates.csv:2–7,8–13,14–19`.

**Vai trò của lô truy vấn.** Với $\alpha=1$, thay $D_2$ bằng $D_{2,R}$ làm tăng 1.664 và 3.352 lượt đúng trên DigiFace ở ROC có điều kiện, cùng chiều trong cả 10 nhóm ở mỗi mức phủ. Khoảng cách chỉ dùng tham chiếu vẫn kém cosine 11.810 và 5.606 lượt. Ở mức phủ 50%, FAR thô khi áp ngưỡng cố định giảm từ 26,736% xuống 14,110%. Vì hai biến thể thay nhiều yếu tố cùng lúc, đây là bằng chứng về sự khác nhau giữa hai cấu hình, chưa định lượng riêng ảnh hưởng của đường quay lại.

### 4.2. Hiệu chuẩn và xếp hạng đều có thể hỏng

Trên DigiFace, $D_{32}$ với $\alpha=0$ thô cho TAR/FAR 94,326%/0,092% khi phủ đủ. Khi giảm còn một nửa, TAR vẫn 93,705% nhưng FAR đạt **14,976%**. Khi đưa số chấp nhận sai về 9.336, TAR ở mức phủ một nửa chỉ còn 57,881%, kém cosine 30,604 điểm phần trăm. Cấu hình chỉ dùng tham chiếu tốt nhất ở mức phủ một nửa, $D_{16,R}$ với $\alpha=0$, cũng chỉ đạt 59,121%. Điều chỉnh một hệ số toàn nhóm không thể khắc phục phần kém này. Xem `face/reviews/distance/horizon/summary.csv:2–4,22–24` và `face/reviews/distance/mechanism/summary.csv:13,45`.

Khi bật điều kiện, $D_{32}$ hơn trọng tâm 262 lượt đúng ở mức phủ một nửa nhưng kém 130 lượt ở nửa bổ sung và kém 146 lượt ở mức phủ đủ. Cùng 40 vị trí người ngoài, chỉ việc đổi 40 người được đại diện đã làm đổi dấu kết luận. Xem `face/reviews/distance/horizon/summary.csv:3–4,23–24,43–44`.

**Giới hạn của thí điểm ảnh thật.** Ở mức phủ đủ và một nửa, chỉ 1.380 và 674 trong 105.600 cặp cùng người có thể dùng điểm tham chiếu. Kể cả khi mọi thay đổi đều có lợi, mức tăng TAR so với cosine không thể vượt 1,307 và 0,638 điểm phần trăm. H2 thu thêm 74 và 40 lượt đúng khi khớp ROC, nhưng mất 40 và 32 lượt ở ngưỡng cố định, đồng thời bớt 1.684 và 752 lượt sai. Trung vị cosine cùng người giảm từ 0,639 xuống 0,429 khi chuyển miền. Phân vị 99,9% khác người tăng từ 0,414 lên 0,662. Trừ trung bình vectơ trên tập hiệu chuẩn rồi chuẩn hóa lại làm TAR giảm từ 7,86% xuống 5,85%, FAR tăng từ 0,112% lên 0,124%. Chưa đủ dữ liệu để gán nguyên nhân cho tư thế, chất lượng ảnh hay bản thân hình học đa tạp. Xem `face/reviews/distance/real/summary.csv:2–4,56–58` và `face/reviews/distance/real/shift.csv:2–4`.

## 5. Can thiệp vào người có ảnh tham chiếu

### 5.1. Thay một người và giữ nguyên ba ảnh cần xếp hạng

Với từng cặp có thứ tự cùng người $(a,p)$, chọn ảnh khác người $n$ có cosine với neo gần nhất theo chênh lệch tuyệt đối, yêu cầu khoảng cách giữa hai cosine nhỏ hơn 0,005. Một bộ ba được rút cho mỗi danh tính neo đủ điều kiện, có 542 danh tính trên DigiFace và 800 trên MS1MV2. Giữ 78 người không liên quan và dành hai vị trí để thay riêng người đúng và người sai. Đối chứng giả thay bằng người ngoài. Đối chứng giả thứ hai chọn người ngoài có cosine lớn nhất với neo gần nhất với giá trị của người sai. Đơn vị thay là **một người với tám ảnh**, không phải một ảnh. Xem `face/studies/connectivity.py:23–55`, `face/studies/support_swap.py:26–66,127–140` và `face/studies/distance_swap.py:95–125`.

Bảng là trung bình tỷ lệ xếp hạng đúng của 10 nhóm, hòa được nửa điểm. Hai cột đầu và hai cột cuối là phần trăm. Cột giữa là hiệu **đối chứng giả trừ trường hợp chỉ có người sai**, tính bằng điểm phần trăm khi người đúng vắng mặt. Độ lớn biểu thị mức lệ thuộc, dấu biểu thị chiều.

| Điểm thô | DigiFace chỉ có người sai | DigiFace chỉ có người đúng | Hiệu DigiFace | MS1MV2 chỉ có người sai | MS1MV2 chỉ có người đúng |
|---|---:|---:|---:|---:|---:|
| Cosine | 51,50 | 51,50 | 0,00 | 51,38 | 51,38 |
| Trọng tâm | 33,05 | 82,41 | +24,09 | 60,13 | 49,38 |
| H2 đối xứng | 13,39 | 91,61 | +38,76 | 45,69 | 66,81 |
| H3 đối xứng | 11,02 | 96,15 | +45,35 | 38,06 | 66,50 |
| $D_2$, $\alpha=0$ | 73,99 | 43,10 | −21,49 | 65,25 | 42,63 |
| $D_2$, $\alpha=1$ | 90,69 | 35,65 | −35,82 | 63,63 | 42,25 |
| Chỉ $-M_2(b,b)$, $\alpha=1$ | 98,72 | 3,68 | −47,68 | 64,25 | 29,00 |
| Chỉ $M_2(a,b)$, $\alpha=1$ | 25,12 | 81,35 | +33,96 | 49,50 | 67,88 |
| $M_2$ chuẩn hóa đường chéo, $\alpha=1$ | 48,73 | 65,74 | +8,52 | 57,13 | 56,75 |

Nguồn là `face/reviews/distance/swap.csv:2–271` và `face/reviews/distance/real/swap.csv:2–271`. Mỗi nhóm chiếm 27 dòng. Các hàng `dd2_a1`, `cross_a1`, `negative_norm_a1`, `angular_a1` bắt đầu lần lượt tại dòng 24, 26, 27, 28 rồi lặp sau mỗi 27 dòng.

Chỉ dùng độ tập trung của ứng viên, bỏ hoàn toàn neo khỏi hàm chấm điểm sau khi tính ma trận, đã đủ tạo chênh lệch 95,04 điểm phần trăm giữa hai trạng thái DigiFace. Thành phần chồng lấp cho chiều ngược lại. Đổi sang đối chứng giả có ghép theo cực đại cosine vẫn cho hiệu −35,34 điểm với $D_2$, $\alpha=1$ và +46,45 điểm với H3 đối xứng. Chênh lệch không biến mất khi ghép theo đặc trưng này. Ghép một cực đại chưa cân bằng toàn bộ phân bố lân cận.

Một kiểm tra bổ sung là lấy **hiệu của hai hiệu**. Với $A$ là tỷ lệ đúng, xét

$$
[A(\text{cả hai})-A(\text{đúng và người ngoài})]
-[A(\text{chỉ sai})-A(\text{hai người ngoài})].
$$

Hai trạng thái đối chứng dùng cùng người ngoài thay cho người sai. Kết quả H3 đối xứng là +47,56 điểm trên DigiFace và +1,94 điểm trên MS1MV2. Với H2, các số tương ứng là +44,12 và +1,44 điểm. Tác động của việc thêm người sai phụ thuộc rất mạnh vào việc người đúng đã có mặt trên DigiFace. Cường độ tương tác ấy không lặp lại trên miền ảnh thật. Đây là tương tác trên xác suất xếp hạng đúng có điều kiện gần hòa. Hiệu ứng trần ở mức đúng gần 100% cũng có thể đóng góp.

Bảy quy tắc vượt trọng tâm có điều kiện ở cả hai mức phủ trên DigiFace là H2 đối xứng, ba H3 đối xứng, H3 có hướng với $\alpha=1/2$ và hai điểm chồng lấp với $\alpha=0,1/2$. Cả bảy đều có hiệu đối chứng giả thô lớn hơn trọng tâm khi vắng người đúng. Phép thử này áp dụng điểm thô cho bộ ba. Không được suy ra cùng mức tổn hại cho quyết định có điều kiện. Xem `face/reviews/distance/README.md:68–88`.

### 5.2. Thay 40 người và đo thay đổi trên đúng các cặp xác minh

Giữ mọi cặp trong 40 người đầu, gồm 52.800 cặp cùng người và 2.246.400 cặp khác người. Điểm vẫn tính trên đồ thị của cả 80 người truy vấn. Bắt đầu với tập tham chiếu có 40 người đầu và 40 người ngoài. Can thiệp đổi nhóm 40 người đầu thành 40 người truy vấn còn lại. Đối chứng chỉ đổi nhóm người ngoài. Lần này không lọc gần hòa và không khớp lại điểm cắt. Xem `face/studies/distance_decisions.py:54–86,108–134`.

- **DigiFace, H3 đối xứng thô.** Mất 48.004 chấp nhận đúng, thu lại 4. Tổng số quyết định cùng người đổi là 90,924%, so với 0,227% khi chỉ thay người ngoài. Với điều kiện chọn ảnh, tỷ lệ còn 3,864% và 0,091%.
- **DigiFace, $D_2$ thô với $\alpha=1$.** Sau khi rút hỗ trợ, FAR tăng từ 0,238% lên 95,321%. Có 2.136.136 chấp nhận sai mới và 174 chấp nhận sai bị loại. Tỷ lệ quyết định khác người đổi là 95,099%, đối chứng 0,141%. Khi có điều kiện chọn ảnh, FAR chỉ còn 0,101% sau can thiệp, nhưng 21,773% quyết định cùng người vẫn đổi. Trong số này có 11.296 chấp nhận đúng được thêm lại và 200 bị mất. Tỷ lệ đổi lớn không tự động đồng nghĩa với thiệt hại ròng.
- **MS1MV2, cùng $D_2$ thô.** FAR đổi từ 0,262% sang 1,024%. Tỷ lệ quyết định khác người đổi là 1,090%, đối chứng 0,319%. Hướng tăng FAR lặp lại, còn mức tăng cực đoan trên DigiFace thì không.

Các số được tính từ `face/reviews/distance/decisions/summary.csv:8–9,14–15,22–23,28–29,42–43,56–57`. Phép thay 40 người đồng thời đổi hỗ trợ cho những truy vấn ngoài tập cặp đang chấm. Đối chứng chỉ kiểm soát một cách thay người ngoài. Điều kiện chọn ảnh cũng được tính lại. Vì thế tác động gồm cả thay đổi bậc, lộ trình và việc chuyển về cosine.

### 5.3. Ảnh lặp và tiêu chí ổn định

Khi mỗi ảnh trong bốn ảnh riêng biệt được nhân đôi, cosine lớn thứ hai trở thành cosine lớn nhất ban đầu. Trên tập chỉ có người ngoài, số ảnh truy vấn qua điều kiện tăng từ 51 lên 173 trên 9.600, còn bản sao nhân tạo có cosine 0,999 cho 165. Khử trùng tuyệt đối trả lại kết quả bốn ảnh. Tại mức phủ 50%, H3 đối xứng có điều kiện đạt TAR 88,63% với bốn ảnh, 88,32% khi nhân đôi, 90,37% với tám ảnh riêng biệt. Khi chỉ thay điều kiện chọn ảnh hoặc chỉ thay điểm bởi phiên bản nhân đôi, TAR lần lượt là 88,90% và 88,65%. Hiệu gộp khác tổng các hiệu riêng do tập các cặp áp dụng điểm cũng đổi. Xem `face/studies/distance_redundancy.py:23–55,89–114`, `face/reviews/distance/redundancy/rates.csv:15,25,30,40,45,55,60,70,75,85,90,100,105`.

Một phép thử khác dùng seed 5704 để chọn bộ ba rồi bỏ luân phiên từng khối hai ảnh của mọi người. Với $D_2$, $\alpha=0$, khi phủ đủ, 334 bộ ba giữ nguyên thứ tự có 17 lỗi. Chọn cùng số lượng bằng độ lớn chênh điểm cho 138 lỗi. Tuy nhiên trọng tâm chỉ sai 11 trên toàn bộ 542 bộ ba. Khi chỉ người sai được đại diện, H3 đối xứng sai **184 trong 218** bộ ba có thứ tự ổn định. Bỏ ảnh mà giữ nguyên danh tính không phát hiện được mọi sai lệch đến từ sự hiện diện của chính danh tính ấy. Bộ ba và cách đổi người ngoài trong phép thử này khác phép thay một người. Xem `face/studies/distance_stability.py:15–35,75–89,107–125` và `face/reviews/distance/stability/summary.csv:3–4,24`.

## 6. Khoảng trống so với các công trình gần nhất

| Câu hỏi | Bằng chứng đã công bố hoặc bản thảo được kiểm tra | Hệ quả cho thiết kế |
|---|---|---|
| Ánh xạ khuếch tán cho khuôn mặt có mới không? | [Barkan và cộng sự, *Fast High Dimensional Vector Multiplication Face Recognition*, ICCV 2013, mục 6–7](https://openaccess.thecvf.com/content_iccv_2013/papers/Barkan_Fast_High_Dimensional_2013_ICCV_paper.pdf) đã dùng ánh xạ khuếch tán, biến thể làm trắng và mở rộng sang ảnh mới trên LFW. [García-Heredia và cộng sự, *Deep Diffusion Maps*, bản thảo arXiv 2025](https://arxiv.org/abs/2505.06087) đề xuất học ánh xạ bằng mạng nơ-ron trong bài toán tổng quát. | Việc chuyển từ hàng xác suất sang tọa độ phổ hoặc huấn luyện mạng để xấp xỉ tọa độ đã có tiền lệ. Phải chỉ ra thuộc tính riêng của quyết định xác minh cần bảo vệ. |
| So sánh hai ảnh qua tập khuôn mặt ngoài có mới không? | [Kafai, An và Bhanu, *Reference Face Graph for Face Recognition*, IEEE TIFS 2014, mục IV–V](https://escholarship.org/uc/item/0gk9c89m) dùng đồ thị tham chiếu, độ trung tâm và so sánh mô tả gián tiếp để xác minh. [Radenović và cộng sự, *Revisiting Oxford and Paris*, CVPR 2018, hình 6–7](https://openaccess.thecvf.com/content_cvpr_2018/papers/Radenovic_Revisiting_Oxford_and_CVPR_2018_paper.pdf) quan sát suy giảm khi khuếch tán từ truy vấn có ít ảnh liên quan trong truy hồi ảnh. | Cần kiểm soát việc ảnh đúng hiện diện, giữ ảnh truy vấn và số vị trí cố định. Kết quả truy hồi ảnh chỉ gợi ý cơ chế, không thay cho FAR xác minh. |
| Mật độ hoặc hiệu chuẩn cục bộ có thể giải thích cải thiện không? | [Linghu và cộng sự, *Score Normalization for Demographic Fairness in Face Recognition*, IJCB 2024](https://publications.idiap.ch/downloads/papers/2024/Linghu_IJCB_2024.pdf) xét chuẩn hóa từ nhóm đối chiếu. [Al-Refai và cộng sự, *FALCON*, WACV 2025](https://openaccess.thecvf.com/content/WACV2025/papers/Al-Refai_FALCON_Fair_Face_Recognition_via_Local_Optimal_Feature_Normalization_WACV_2025_paper.pdf) nội suy ngưỡng theo miền embedding. [Su và cộng sự, *LocalScore*, bản thảo arXiv 2026](https://arxiv.org/abs/2602.01012) dùng mật độ từ lân cận thứ $k$. [Brown và Russell, *Adaptive Calibration for Fair and Performant Facial Recognition*, bản thảo arXiv 2026, v2](https://arxiv.org/abs/2606.04469) hiệu chuẩn theo vị trí trong không gian đặc trưng. | Cần đối chứng chỉ có cosine, mật độ, chất lượng và hiệu chuẩn theo vùng trước khi thêm một cạnh. Tách nhóm đối chiếu dùng để ước lượng phân bố khác người khỏi tập có thể chứa người đúng. |
| Dấu hiệu có người đúng trong danh sách đã được khai thác chưa? | [Bhatta và cộng sự, *Are you In or Out (of gallery)?*, ICCV Workshops 2025](https://openaccess.thecvf.com/content/ICCV2025W/CV4BIOM/papers/Bhatta_Are_you_In_or_Out_of_gallery_Wisdom_from_the_ICCVW_2025_paper.pdf) dùng thứ hạng các ảnh khác cùng danh tính đứng đầu. [Pangelinan và cộng sự, *Rank-1 Identity Consensus Predicts Gallery Enrollment in 1:N Face Matching More Accurately than Score Thresholding*, bản thảo arXiv 2026](https://arxiv.org/abs/2607.12903) dùng đồng thuận nhiều bộ so khớp. | Hai công trình giải bài toán 1:N. Ở bài toán 1:1 đang xét, nhãn đúng của cặp cố định dù người đó có mặt trong tập phụ hay không. Cần tách quyền truy cập nhãn danh tính và số bộ mã hóa khi so sánh. |
| Bộ ba khó có đại diện được rủi ro vận hành không? | [Wu và cộng sự, *Goldilocks Test Sets for Face Verification*, CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/papers/Wu_Goldilocks_Test_Sets_for_Face_Verification_CVPR_2026_paper.pdf) giới hạn tần suất ảnh khó, kiểm soát thành phần nhân khẩu và mức trùng danh tính giữa các phần đánh giá. | Cần báo cáo cả quần thể ban đầu và tập khó, số lần một ảnh hay danh tính xuất hiện, cùng cách kiểm soát lặp. |

Tra cứu đến 31/12/2026 qua các trang công bố của CVF, bản tác giả lưu tại đại học, Idiap và arXiv. Các cụm tra cứu chính gồm “diffusion maps face verification”, “reference face graph”, “diffusion few relevant images”, “face recognition score normalization cohort”, “LocalScore”, “gallery enrollment rank consensus” và “Deep Diffusion Maps”. Ưu tiên bài gốc, loại các mô hình sinh ảnh bằng khử nhiễu khỏi nhóm đối chứng toán tử Markov. Nhãn *bản thảo* cho biết phiên bản đã kiểm tra. Tra cứu có mục tiêu này chưa đủ để xác lập quyền ưu tiên nghiên cứu.

## 7. Một phép thử đủ sức bác bỏ giả thuyết hình học

**Giả thuyết.** Sau khi đã biết cosine, chất lượng ảnh, mức hỗ trợ của hai đầu, mức tập trung và độ chia sẻ lân cận ban đầu, các cạnh giữa ảnh tham chiếu còn mang thông tin giúp phân biệt cùng người với khác người khi độ phủ thay đổi.

Phép thử nên bắt đầu với bộ mã hóa mạnh đã huấn luyện trên ảnh thật và tập đánh giá độc lập có kiểm tra trùng người, tách phiên chụp. Một bộ mã hóa thứ hai dùng để kiểm tra lặp. Khóa trước cách chọn lân cận, ngưỡng, mức phủ, số ảnh riêng biệt và tỷ lệ người ngoài. Mỗi người đánh giá chỉ thuộc một nhóm độc lập. Không sử dụng lại kết quả lưới để chọn cấu hình trên tập xác nhận.

1. **Tách thang đo.** Giữ $t=2$, $\alpha=0$ đã được chỉ định trước trong kế hoạch. So sánh $-D_2^2$ và $-D_2^2/V$, với ngưỡng riêng học trên cùng tập hiệu chuẩn. Lưu $V$ theo nhóm và kiểm tra ROC từng nhóm phải giống nhau. Nếu FAR ở ngưỡng cố định vẫn trôi, thể tích chưa đủ giải thích hiện tượng.
2. **Tách quay lại và cạnh giữa tham chiếu.** Trên cùng đồ thị đầy đủ, ghi hai số hạng ở mục 2.3, so sánh từng số hạng và tổng. Với xác minh từng cặp độc lập, dùng riêng chuỗi tham chiếu. So sánh $D_{1,R}$, $D_{2,R}$, H2 tĩnh, H3 tĩnh và trọng tâm trên cùng $W,G$. Một so sánh về độ dài đường đi chỉ có ý nghĩa khi giữ cùng quyền truy cập lô truy vấn.
3. **Phá có kiểm soát cấu trúc cạnh.** Ở $\alpha=0$, giữ $W$ và tổng trọng số từng hàng $G$. Trên một chu trình bốn nút có đủ bốn cạnh dương, cộng $\epsilon$ vào hai cạnh đối diện, trừ $\epsilon$ vào hai cạnh còn lại, cập nhật đối xứng và chọn $\epsilon$ nhỏ hơn trọng số nhỏ nhất bị trừ. Lặp trên nhiều chu trình theo hạt giống cố định. Khi đó $d,V,X$ giữ nguyên, H2 và $D_1$ phải bất biến. Chỉ phần có $T$ của $D_2$ có thể thay đổi. Đối chứng này chỉ phá cách phân bổ **trọng số trên cạnh có sẵn**. Cần báo cáo tỷ lệ cạnh được chạm và độ thay đổi của $T$ để tránh kết luận từ một can thiệp quá yếu. Với $\alpha\ne0$, giữ bậc thô chưa đủ giữ bậc đã hiệu chỉnh.
4. **Kiểm tra giá trị tăng thêm.** So sánh hai bộ hiệu chuẩn có cùng độ phức tạp, cùng dữ liệu và cùng điều kiện quay về cosine. Bộ cơ sở có cosine, chỉ báo chất lượng có sẵn, hai mức hỗ trợ, hai chuẩn tự thân và độ chồng lấp lúc vào tập tham chiếu. Bộ mở rộng thêm thành phần qua $T$. Đối chứng thay thành phần đó bằng kết quả trên đồ thị đã xáo trọng số. Kiểm tra riêng trường hợp một bên có hỗ trợ và trường hợp cả hai đều vắng mặt. Chọn ngưỡng cho **toàn quy trình** trên người khác với tập đánh giá, rồi khóa ngưỡng. Báo cáo đồng thời TAR, FAR thực, số quyết định được cứu và bị làm hỏng khi thay người. Đánh giá độ bất định theo nhóm ghép cặp và lặp cả bước hiệu chuẩn nếu cần suy rộng ra tập hiệu chuẩn mới.

**Tiêu chí dừng.** Nếu lợi ích so với H2 và đối chứng mật độ biến mất khi khóa ngưỡng, không lặp trên bộ mã hóa thứ hai, hoặc đồ thị xáo trọng số đạt tương đương trong biên thực tiễn định trước, thì dữ liệu không ủng hộ việc lấy truyền qua cạnh làm đóng góp chính. Nếu hiệu quả chỉ đến từ việc nhận biết khi nào nên dùng ảnh phụ, câu hỏi nghiên cứu phù hợp là độ tin cậy của xác minh có tham chiếu. Chưa nên dùng điểm này làm mục tiêu cho mô hình một ảnh. Một cặp ảnh cho hai điểm khác nhau khi tập phụ thay đổi không thể được tái tạo đồng thời bởi một hàm tất định chỉ nhận cặp ảnh ấy.

## 8. Kiểm chứng độc lập và giới hạn tái lập

- Tại gốc kho, `python -B -m pytest -q -p no:cacheprovider face/tests/test_diffusion_distance.py face/tests/test_distance_*.py` chạy thành công **66 kiểm thử** trên CPU với Python 3.12 và NumPy 2.5.4.
- Bốn đồ thị nhân tạo từ các vectơ Gaussian chuẩn hóa, bộ sinh NumPy seed 628, mỗi đồ thị 17 truy vấn và 53 tham chiếu trong 32 chiều, $k=30$. Tính phổ bằng `numpy.linalg.eigh` và đối chiếu hai cách lập đồ thị, ba giá trị $\alpha$ và chín giá trị $t$. Sai số tuyệt đối lớn nhất trên 216 ma trận là $1{,}71\times10^{-13}$. Đã kiểm tra riêng phân rã hai số hạng của $D_2^2$ với sai số dưới $10^{-10}$ và tính không tăng theo thời gian trên các ma trận này.
- Kiểm tra thêm 100 phép đổi trọng số trên chu trình bốn nút của đồ thị nhân tạo đầu tiên. Mỗi lần lấy ngẫu nhiên bốn chỉ số tham chiếu khác nhau tới khi đủ bốn cạnh dương, dùng tiếp cùng bộ sinh và chọn $\epsilon$ bằng 20% cạnh nhỏ nhất. Chênh lệch tuyệt đối lớn nhất của $D_1^2$ là $1{,}42\times 10^{-14}$ với $\alpha=0$, nhưng là 0,00885 với $\alpha=1/2$ và 0,01761 với $\alpha=1$. Với $\alpha=0$, chênh lệch lớn nhất của $D_2^2$ là 0,00704. Đây chỉ là kiểm tra cơ chế can thiệp, không đo thay đổi độ chính xác trên khuôn mặt.
- Các tệp tổng hợp đủ để kiểm tra đếm, đối chiếu nhóm và tính lại chênh lệch. Chúng thiếu ma trận cạnh, điểm từng cặp và danh tính gốc để đo trực tiếp phân bố của $V$, bất đẳng thức đảo hạng từng bộ ba, hay hiệu quả của phép xáo cạnh đề xuất. Không có kết quả huấn luyện mới.

<details>
<summary>Tính lại số cấu hình và chênh lệch cực đại so với H2 từ bảng đếm</summary>

```python
from pathlib import Path
import pandas as pd

base = Path("face/reviews/distance")
keys = ["panel", "pool", "method"]
metrics = ["gate_matched_true_accepts", "gate_matched_false_accepts"]
for folders, budget in [(("grid", "mechanism", "horizon"), 9336),
                        (("real",), 10192)]:
    p = pd.concat(pd.read_csv(base / f / "panels.csv") for f in folders)
    assert (p.groupby(keys)[metrics].nunique() == 1).all().all()
    counts = p.drop_duplicates(keys).groupby(["pool", "method"])[metrics].sum()
    for pool in ("covered", "half"):
        block = counts.loc[pool]
        selected = block.loc[block.index.str.startswith(("dd", "ref"))]
        assert (selected[metrics[1]] == budget).all()
        assert block.loc["h2_sym", metrics[1]] == budget
        delta = selected[metrics[0]] - block.loc["h2_sym", metrics[0]]
        print(pool, len(selected), delta.idxmax(), delta.max())
```

</details>
