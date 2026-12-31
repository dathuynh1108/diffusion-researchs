# Đầu tuyến tính chung có thể bỏ sót một phép căn chỉnh hữu ích

**Kết luận phản biện.** Cần tách ba câu hỏi về ảnh bổ sung. Liệu ảnh nghiêng của đúng người có chỉ ra hướng dịch chuyển tốt? Có học được hướng đó cho người mới? Phần học được có thay đổi được cosine khi cả hai ảnh đi qua cùng một đầu tuyến tính? Câu thứ ba có thể nhận câu trả lời âm ngay cả khi hai câu trước đều đúng. Đối chứng quan trọng là áp dụng từng ma trận đã học lên một phía, cả hai phía hoặc giữ nguyên hai phía. Đối chứng này có ý nghĩa riêng ngoài [kế hoạch MPS](../MPS_PLAN.md).

## 1. Các thí nghiệm thay đổi nhiều điều kiện cùng lúc

| Phép thử | Hướng cập nhật và đối thủ | Điều kiện sử dụng thông tin |
|---|---|---|
| [teacher_probe.py](../analysis/teacher_probe.py#L18-L44) | Đổi riêng từng ảnh mốc, mỗi ảnh so với 30 probe khác người từ 15 danh tính, lấy trung bình hai điểm đúng trừ đối thủ cao nhất | 29 lô, 464 người đầu. Nhánh `oracle` sử dụng chính probe để tính hướng, chỉ là mốc kiểm tra |
| [witness.py](../analysis/witness.py#L19-L97) | Đổi từng mốc F, mỗi lần so với 15 probe khác người. Trung bình hai vector đích chưa chuẩn hoá riêng, sau đó chuẩn hoá RMS toàn lô. Phép chiếu trừ thành phần song song A3 trên **toàn lô** rồi chuẩn hoá lại | 128 người cân bằng dấu chọn từ các vị trí sau 100 người fit, dùng một ảnh mỗi phía cho 2P. Chưa có ràng buộc tất cả mốc phải do một hàm chung sinh ra |
| [transfer.py](../analysis/transfer.py#L12-L53) | Ridge chỉ đổi mốc F, dùng hai P đầu sau tráo, không ép cân bằng hai phía. `avg_nearest` lấy mốc tốt nhất trong 169 mốc khác người cho **mỗi probe** tại mỗi lượt | Học trên 100 người, hiệu chỉnh 204, chấm 170. Trường hợp `extra` dùng trực tiếp 2F hoặc 2P bổ sung của mỗi người đăng ký |
| [Kế hoạch MPS](../MPS_PLAN.md) | Huấn luyện ma trận chung và phân loại, tâm đích từng người được chuẩn hoá. Cả mốc và probe qua cùng ma trận khi chấm | Nhãn và lô MPS có cùng nguồn CFP với các chẩn đoán trước. Có tách người khi fit, vẫn là kiểm chứng thăm dò đã xem dữ liệu |

Chuyển từ mốc cố định tìm probe khó nhất sang probe cố định tìm mốc khó nhất làm thay đổi thống kê cực trị. Việc chuẩn hoá tâm còn bỏ hệ số $\|\tfrac12(a+b)\|=\sqrt{(1+a^\top b)/2}$ vốn làm giảm ảnh hưởng của cặp ít đồng thuận trong `witness`. Không thể quy hết khác biệt giữa các cột cho khả năng khái quát của teacher.

* [Hướng cục bộ](../results/v2/witness.csv) 2P hơn 2F lần lượt 0,08340 và 0,07310 về độ dốc biên trên CNN và ViT. So trực tiếp với A3 trước khi chiếu, 2P chỉ hơn 0,00067 trên CNN và kém 0,00997 trên ViT. Sau chiếu, mỗi hướng được đưa về cùng RMS, nên khoảng cách giữa chúng không đo cỡ cập nhật còn lại.
* [Khi cho thêm ảnh thật](../results/v2/transfer.csv), 1F+2P so với 3F tăng trung bình điểm cùng người 0,04387 và 0,04817. Biên trung bình tăng 0,03273 và 0,04156. Tuy vậy, tại cùng 45 chấp nhận sai, số nhận đúng giảm 2 và 9 trên 2.720. Ở ngưỡng chuyển từ hiệu chuẩn, CNN tăng 6 nhận đúng và 28 nhận sai, ViT giảm 8 nhận đúng và tăng 22 nhận sai. Ưu thế trung bình chưa giải quyết được đuôi sai.
* Đã đối chiếu 16 hiệu ứng trung tâm trong [transfer_ci.csv](../results/v2/transfer_ci.csv) với hiệu của hai dòng tương ứng trong [transfer.csv](../results/v2/transfer.csv), và kiểm tra `genuine − nearest = slope` trong [teacher_extra.csv](../results/v2/teacher_extra.csv). Các phép tính khớp. [Bootstrap](../analysis/transfer_ci.py#L14-L35) giữ đầu ridge đã fit, đo `profile − baseline` cho nhánh tuyến tính và `add_profile − add_front` cho nhánh thêm ảnh. Không có khoảng ghép riêng cho `profile − front` của ridge. Không dùng khoảng của cặp thứ nhất thay cho cặp này. Cực trị ROC có thể lệch ít FA trong mẫu bootstrap vì bản sao của cùng điểm không được tách khi vượt ngân sách.

## 2. Phản ví dụ với thông tin truyền được hoàn hảo

Với hai vector đơn vị $x,p$, điểm chung $s_W=\cos(Wx,Wp)$ chỉ phụ thuộc ma trận $W^\top W$. Đặt $W=I+\eta B$, $H=(B+B^\top)/2$, $K=(B-B^\top)/2$. Tại $\eta=0$,

$$
s'_W=2p^\top Hx-(x^\top p)(x^\top Hx+p^\top Hp).
$$

Phần phản đối xứng $K$ biến mất. Nếu chỉ đổi $x$, đạo hàm bằng $p^\top Bx-(x^\top p)x^\top Hx$ và còn hạng $p^\top Kx$. Với trọng số hiện hành $W_0$ khác đơn vị, thay đổi của ma trận đo là $W_0^\top B+B^\top W_0$. Chiếu trực giao với gradient A3 theo embedding không kiểm tra điều kiện này.

**Ví dụ tổng hợp, không dùng ảnh.** Trong 512 chiều, đặt $J$ gồm 256 khối quay 90° trên đường chéo, $J^\top=-J$, $J^2=-I$. Giả sử $p=Qx$ với $Q=\cos\theta I+\sin\theta J$, $\theta=60^\circ$ trong không gian vector. Cho tập học gồm các vector cơ sở trực chuẩn. Hướng tăng trung bình cosine giữa $Wx$ và đích $p$ cố định tại $W=I$ là

$$
B=\frac1{512}\sum_i[p_i-(x_i^\top p_i)x_i]x_i^\top=\frac{\sin\theta}{512}J.
$$

Với mọi $\eta$, $(I+\eta B)^\top(I+\eta B)$ là bội dương của $I$. Do đó mọi điểm chung đều bất biến. Chọn $\eta=512/\cos\theta$ chỉ để đạt nghiệm minh hoạ $W=Q/\cos\theta$. Trên 170 vector đơn vị Gaussian mới, cosine đúng trung bình bằng 0,5 khi giữ nguyên, 1 khi chỉ đổi mốc, −0,5 khi chỉ đổi probe, 0,5 khi đổi cả hai. Sai số lớn nhất giữa hai ma trận điểm chung trước và sau là $9{,}99\cdot10^{-16}$. Đây là phản ví dụ cho suy luận logic. Chưa có bằng chứng chuyển góc CFP tuân theo phép quay này.

## 3. Hạn chế riêng của ridge với 100 người

Do [cùng ma trận thiết kế và phép trừ trung bình](../analysis/transfer.py#L12-L28), trước bước chuẩn hoá đầu ra ta có chính xác $W_P-W_F=W_{\text{difference}}$ cho **ma trận dự báo độ dịch**, cả intercept cũng có đẳng thức tương tự. Đích của hiệu chỉ còn $p_i-f_i$ lặp lại tám lần mỗi người. Sau khi trừ trung bình, hạng của hiệu không vượt 99 dù có 800 ảnh đầu vào. Giới hạn này áp dụng cho hiệu hai đầu ridge, không cho toàn bộ đầu và không cho mô hình MPS. Tám ảnh mỗi người giúp đo tốt hơn một đích, không tạo tám đích độc lập.

Trong mô phỏng trên, cho mỗi người fit 10 ảnh F và 4 ảnh P nhiễu độc lập $\mathcal N(0,0{,}15^2 I/512)$ trước chuẩn hoá. Giữ nguyên hàm `fit_heads`. Cosine trung bình trên cùng 170 cặp thử sạch tăng từ 0,5 lên 0,557 với 100 người fit và 0,757 với 512 người fit. Hạng của hiệu lần lượt là 99 và 511. Thay số người cũng đổi tỷ lệ dữ liệu so với hình phạt ridge cố định. Đây là một lần sinh ví dụ, không phải đường học hay dự báo hiệu quả trên ảnh.

<details>
<summary>Mã tái lập hai kiểm tra tổng hợp từ thư mục gốc của báo cáo</summary>

```python
import numpy as np
from analysis.transfer import fit_heads
from analysis.cfp import unit
rng = np.random.default_rng(7741)
d = 512
theta = np.pi / 3
J = np.kron(np.eye(d//2), [[0., -1.], [1., 0.]])
Q = np.cos(theta)*np.eye(d)+np.sin(theta)*J
F = np.eye(d)
P = F@Q.T
B = (P-F*np.sum(F*P,axis=1,keepdims=True)).T@F/d
W = np.eye(d)+(d/np.cos(theta))*B
x=unit(rng.normal(size=(170,d)))
p=x@Q.T
print("symmetric norm", np.linalg.norm(B+B.T))
print("same score diff", np.max(np.abs(unit(x@W.T)@unit(p@W.T).T-x@p.T)))
print("x-only diff", np.max(np.abs(unit(x@W.T)-p)))
for f in (0,1):
    for g in (0,1):
        a=unit(x@W.T) if f else x
        b=unit(p@W.T) if g else p
        print(f,g,(a*b).sum(1).mean())
for N in (100, 512):
    h0 = unit(rng.normal(size=(N,d)))
    for sigma in (0.0,0.15,0.5):
        a = unit(h0[:,None]+sigma*rng.normal(size=(N,10,d))/np.sqrt(d))
        b = unit((h0@Q.T)[:,None]+sigma*rng.normal(size=(N,4,d))/np.sqrt(d))
        h = fit_heads(np.concatenate((a,b),axis=1))
        mu,R,c = h["profile"]
        change = h["profile"][1]-h["front"][1]
        err=max(np.abs(h["profile"][k]-h["front"][k]-h["difference"][k]).max() for k in (1,2))
        print("N",N,"noise",sigma,"score",(unit(x+(x-mu)@R+c)*p).sum(1).mean(),"rank",np.linalg.matrix_rank(change,tol=1.e-12),"err",err)

```

</details>

## 4. Thử nghiệm ưu tiên

Trong mã đã đọc, [adapter.py](../analysis/adapter.py) dùng hệ số phụ cố định 0,05, rẽ từ cuối epoch 2 và sao chép trạng thái cuối epoch 6 cho nhánh tắt KL. [direction.py](../analysis/direction.py) có thêm kiểm tra một phía trên **nhánh hậu kiểm khác**. Nhánh này đưa chuẩn gradient phụ vào riêng ma trận ở mức 25% chuẩn gradient nền của ma trận trước khi cắt. Nhánh `joint` trong phép thử hướng cũng chỉ lấy phần gradient phụ đối với ma trận, còn `joint` trong lịch hệ số cố định có cập nhật bổ sung ở đầu phân loại. Không quy biến thiên giữa hai lịch cho riêng việc chấm một hay hai phía. Hiệu phản đối xứng của hai ma trận cuối chỉ mang tính mô tả. Chênh lệch Gram thực đo còn phụ thuộc $W_0$ và hạng bậc hai $B^\top B$.

**Kiểm tra trên số tổng hợp CFP sau khi có kết quả.** Trong [lịch hệ số cố định](../results/mps/scores.csv), hiệu 2P−2F về tổng nhận đúng và tổng nhận sai qua ba seed đều bằng 0 với probe nghiêng ở cả hai encoder. [Khi đã tăng cường độ gradient](../results/direction/scores.csv), tại 45 nhận sai mỗi seed, tổng thay đổi số nhận đúng theo thứ tự đổi cả hai, chỉ đăng ký, chỉ truy vấn là $(0,+5,0)$ trên CNN và $(+6,0,0)$ trên ViT. Riêng CNN chỉ đổi đăng ký, khi chuyển ngưỡng hiệu chuẩn thì 2P lại kém 2F 7 ca đúng và có cùng 167 ca sai cộng ba seed. Ba seed dùng cùng người. Không có ưu thế một phía nhất quán như trong phản ví dụ. Cơ chế triệt phần quay là giới hạn đại số, chưa giải thích được thất bại trên CFP.

1. Chấm cùng ma trận đã học cho bốn cấu hình $(I,I),(W,I),(I,W),(W,W)$ với cùng người, ảnh và tập hiệu chuẩn, ngưỡng lấy riêng từng cấu hình. Đo hai tương phản 2P−2F, 2P−A3 cho probe P và F. Nếu có hiệu ứng một phía, phân rã cực $W=OU$, $O$ trực giao và $U=(W^\top W)^{1/2}$. Chấm riêng $O$ và $U$ một phía, kiểm tra $(U,U)$ khớp $(W,W)$ đến sai số số học. Cần báo riêng chi phí biết vai trò ảnh khi dùng ánh xạ bất đối xứng. Chẩn đoán này chỉ cần ma trận còn trong bộ nhớ.
2. Khi ưu thế một phía lặp lại, so đối chứng căn chỉnh trực giao có phạt lệch khỏi đơn vị, học trên tâm F và P ghép người. [Schönemann, *Psychometrika*, 1966](https://web.stanford.edu/class/cs273/refs/procrustes.pdf) là tiền lệ Procrustes. [Stanishev và cộng sự, bản thảo arXiv 2025](https://arxiv.org/abs/2505.16412) đã nghiên cứu chuẩn hoá tư thế trong không gian đặc trưng. Chính phép đổi góc một phía có rủi ro trùng ý tưởng.
3. Nếu vẫn không cải thiện nhận đúng ở cùng ngân sách lỗi và ngưỡng chuyển ổn định, ưu tiên phép thử 3F so với 1F+2P trên phiên mới, đồng thời đo rủi ro có điều kiện theo độ đồng thuận của các ảnh đăng ký. Chỉ theo nhánh khuếch tán nếu cần ước lượng một hiệu ứng góc chụp lặp lại và có đủ người độc lập sát ngưỡng để kiểm tra.

## 5. Phản biện độc lập cho quy tắc chỉ nhận cặp đứng đầu

Phần này đối chiếu [các cận rủi ro](../RISK.md) cho [quy tắc hình chữ nhật](frontier.md) và trường hợp đối xứng của [COVE, Khazem, bản thảo 2026](https://arxiv.org/abs/2610.35277). Hai đối chiếu gần về phương pháp là [Vovk, ACML 2012](https://proceedings.mlr.press/v25/vovk12.html) cho tính hợp lệ có điều kiện của dự báo conformal và [Lao & Mayer, U-max-Statistics](https://arxiv.org/abs/0704.1379) cho cực đại của kernel trên các bộ quan sát. Trong trường hợp điểm là tổng hai hiệu ứng độc lập, phần vượt cực đại mỗi phía tuân theo luật Beta của thống kê thứ tự một phía. Chưa tìm thấy trong các nguồn đã xem phát biểu cận hai phía sau cho xác suất thắng khi dùng lại cùng danh sách hiệu chuẩn. Điều này chưa xác lập quyền ưu tiên.

Ký hiệu $C$ trong mục này là **danh sách hiệu chuẩn**. Xét điểm cố định của từng cặp, nhận khi ô thử đứng đầu nghiêm ngặt trong ma trận hoặc đồ thị bổ sung cả hai đầu thử. Gọi $R(C)$ là FMR có điều kiện trên danh sách, tính theo một giao dịch mới gồm hai đầu độc lập. Các chủ sở hữu i.i.d. trong từng vai trò, hai phía độc lập. Trường hợp đối xứng có một quần thể và điểm không phụ thuộc thứ tự. Kích thước $n,m$ dưới đây **chưa gồm giao dịch**. Với $p$ nguyên dương và không hoà, đặt

| Mô hình | $M_p$ | Cận dưới $L_p$ | Số ghép không nhãn có thể có trong mẫu gộp |
|---|---|---|---|
| Hình chữ nhật, $n$ và $m$ đối chứng | $1/[\binom{n+p}{p}\binom{m+p}{p}]$ | $M_p/p!$ | $p!/M_p$ |
| Đối xứng, $m$ đối chứng | $1/\binom{m+2p}{2p}$ | $M_p/(2p-1)!!$ | $(2p-1)!!/M_p$ |

**Kết quả kiểm tra.** Với luật chỉ nhận cặp đứng đầu, $L_p\le\mathbb E[R(C)^p]\le M_p$.

* **Chuyển thành bài toán đếm.** Sinh $p$ cặp thử độc lập chia sẻ cùng $C$. Từng cặp chỉ so với $C$ và các cạnh nối chính nó với $C$. Xác suất tất cả cùng thắng là moment cần tìm. Khi gộp các đỉnh, mọi phép chọn và ghép lại các đỉnh thử đều đồng xác suất.
* **Cận trên.** Duyệt cạnh giảm dần, bỏ qua cạnh chạm cặp thử đã xử lý xong. Trước khi xử lý hết các cặp thắng, mọi đầu mút mới gặp trên cạnh còn xét phải là đỉnh thử. Cạnh hai đỉnh hiệu chuẩn sẽ đánh bại mọi cặp chưa xong. Cạnh hiệu chuẩn nối một đỉnh thử chưa xong sẽ đánh bại cặp của chính đỉnh đó. Với hình chữ nhật, ghi thứ tự nhãn của các đầu mút mới ở hai phía. Có nhiều nhất $(p!)^2$ mã ứng với các cách đặt cặp **có nhãn**. Với đồ thị đối xứng, ghi thứ tự của $2p$ nhãn đầu mút, quy ước thứ tự nội tại cố định nếu hai đầu cùng mới. Có nhiều nhất $(2p)!$ mã. Từ một mã, đọc nhãn theo đúng thứ tự duyệt và đánh dấu hoàn tất khi gặp cạnh ghép. Mỗi mã hợp lệ khôi phục duy nhất vị trí. Chia cho số cách gán nhãn cho cùng một ghép, lần lượt $p!$ và $2^p p!$, rồi chia số ghép có thể có, thu được $M_p$.
* **Cận dưới bổ sung.** Luôn có ít nhất một ghép thắng. Chọn cạnh có điểm lớn nhất, xoá hai đầu của nó rồi lặp đến đủ $p$ cạnh. Phần còn lại là $C$. Khi một cạnh được chọn, mọi đỉnh của $C$ vẫn còn, nên cạnh đó thắng trong phép thử riêng của nó. Đảo số ghép có thể có cho $L_p$. Lập luận này cần không hoà. Nó không cho thấy cận dưới đạt được khi lấy kỳ vọng dưới mọi mô hình i.i.d.

**Kiểm tra hữu hạn với $p=2$.** Đã liệt kê bằng Python các thứ tự cạnh phân biệt. Với ma trận $3\times3$ có 18 ghép, trong $9!$ thứ tự có 259.200 trường hợp đúng một ghép thắng và 103.680 trường hợp hai ghép thắng. Với đồ thị đầy đủ 5 đỉnh có 15 ghép, trong $10!$ thứ tự lần lượt có 1.641.600, 1.555.200 và 432.000 trường hợp một, hai hoặc ba ghép thắng. Khoảng đếm đạt đủ hai đầu trong các kích thước này. Tần suất thứ tự không phải tần suất xuất hiện trong dữ liệu mặt.

**Hệ quả cho việc dùng lại một danh sách.** Đặt $\mu=M_1$ và $X=R/\mu$. Không hoà cho $\mathbb E X=1$. Khi cả hai cỡ tăng trong hình chữ nhật, hoặc $m$ tăng trong trường hợp đối xứng, $L_2/\mu^2\to2$. Do đó hệ số biến thiên của $R$ có giới hạn dưới tiệm cận bằng 1. Hơn nữa $\mathbb E X^3\le M_3/\mu^3$ bị chặn bởi 36 và 90 tương ứng. Với $a>0$, tách $X\le a$ và dùng Hölder trên phần còn lại cho

$$
\Pr(X>a)\ge\frac{(L_2/\mu^2-a)_+^3}{(M_3/\mu^3)^2}.
$$

Với $1<a<2$, vế phải vẫn dương tiệm cận. Vì thế rủi ro tương đối $R/\mu$ không thể hội tụ về 1 theo xác suất chỉ nhờ tăng cỡ danh sách nếu vẫn luôn giữ $k=1$. FMR tuyệt đối vẫn giảm. Kết luận này không áp dụng tự động cho $k$ tăng theo kích thước.

**Cận trên xác suất cho một danh sách rút ngẫu nhiên.** Khi $\alpha>\mu$, đặt $v=M_2-\mu^2$. Bất đẳng thức Cantelli cho $\Pr(R>\alpha)\le v/[v+(\alpha-\mu)^2]$. Nếu có hòa nhưng chỉ nhận thắng nghiêm ngặt, cấp thêm biến đều độc lập cho từng đỉnh, so thứ tự từ điển theo điểm rồi theo tổng hai biến phụ. Quy tắc phá hoà này bao hàm mọi lần thắng nghiêm ngặt. Áp dụng cận cho nó rồi lấy trung bình theo khoá phụ vẫn cho cận trên của quy tắc gốc. Với $\alpha=10^{-4}$ và $k=1$ cố định, $n=m=291$ cho cận 0,049862. Đối xứng $m=462$ cho 0,049561. Đây là cỡ **đủ** cho cận này. Khi đó FMR biên danh nghĩa lần lượt khoảng 11,73 và 9,31 phần triệu, thấp hơn nhiều so với 100 phần triệu. Cần đo chi phí TAR khi siết luật nhận.

**Ba phản ví dụ giới hạn phạm vi.**

1. **Thiếu độc lập giữa các lần rút.** Với đúng $m+2$ người cố định được hoán vị đều, sau khi biết $m$ người hiệu chuẩn thì cặp còn lại xác định. Điểm không hoà cho $R\in\{0,1\}$, nên $\mathbb E R^2=1/\binom{m+2}2>1/\binom{m+4}4$ khi $m>0$. Hoán đổi hữu hạn của một giao dịch chỉ đủ cho bước kỳ vọng. Tương tự nếu hai kho có đúng $n+1,m+1$ người.
2. **Không thể coi luật đạt đẳng thức moment là cận đuôi.** Trường hợp đối xứng với $m=1$, điểm bằng âm độ dài cung ngắn giữa hai điểm đều trên đường tròn. Bất biến quay cho $R=1/3$ với mọi đối chứng. Khi đó $\Pr(R>1/4)=1$, còn luật đạt đẳng thức từ điểm cộng có $R=U^2$ với $U$ đều và chỉ cho $1/2$. Với hình chữ nhật $n=m=1$, đặt $s(x,y)=(x+y)\bmod1$ cho các biến đều độc lập. Gọi $t$ là điểm hiệu chuẩn. Khi điểm thử là $s>t$, một điểm chéo $u$ phân bố đều và điểm chéo kia là $(s+t-u)\bmod1$. Xác suất cả hai thấp hơn $s$ là $s-t+(s+t-1)_+$. Tích phân từ $t$ đến 1 cho $R(t)=[(1-t)^2+t^2-(2t-1)_+^2]/2$. Tại $\alpha=0{,}26$, xác suất vượt là 0,40, lớn hơn $1-\alpha+\alpha\log\alpha\approx0{,}38976$ của tích hai biến đều.
3. **Đúng cỡ của pilot.** Với $n=m=102$ và điểm là tổng hai biến đều độc lập, $R$ bằng tích hai phần vượt cực đại. Tại $\alpha=10^{-4}$, tích phân $\int_\alpha^1 102(1-u)^{101}(1-\alpha/u)^{102}\,du$ cho 0,267985. Mặc dù FMR biên là $1/10609$, không thể đảm bảo 95% danh sách đạt mục tiêu cho mọi cơ chế. Đây là ví dụ toán học, không phải ước lượng trên CFP.

### Mở rộng cận dưới khi lấy $k$ vị trí đầu

Giữ điểm không hoà và $1\le k$ không vượt số cạnh trong một phép thử riêng. Khi ghép $p$ cặp, xét mọi chuỗi hạng $1\le r_1\le\cdots\le r_p\le k$. Mỗi bước chọn cạnh có hạng $r_i$ trong đồ thị còn lại rồi xoá hai đầu. Mỗi cạnh được chọn đều lọt tốp $k$ khi so riêng với $C$, vì bỏ thêm các đỉnh khác chỉ có thể cải thiện hạng. Sau bước $i$, còn nhiều nhất $r_i-1$ cạnh tốt hơn cạnh vừa chọn. Do $r_{i+1}\ge r_i$, điểm các cạnh đã chọn phải giảm nghiêm ngặt. Vì vậy, từ ghép không nhãn thu được có thể sắp theo điểm để khôi phục duy nhất thứ tự đã chọn, rồi tính lại từng $r_i$. Số ghép thắng tối thiểu theo lập luận này là $\binom{k+p-1}p$. Do đó

$$
\mathbb E R_k(C)^p\ge \binom{k+p-1}p L_p,\qquad
\liminf\frac{\mathbb E R_k^2}{(\mathbb E R_k)^2}\ge 1+\frac1k\quad\text{với }k\text{ cố định}.
$$

Ở đây $L_p$ là cận cho $k=1$ trong bảng, $\mathbb E R_k=k M_1$. Cận trên $k^p M_p$ có thể kiểm tra độc lập bằng lập luận đa thức sau.

* Gán các tọa độ vô hướng phân biệt cho từng đỉnh. Với mỗi cạnh $e$ có thể là cặp thử **mang nhãn 1** trong một ghép thắng, cố định một chứng nhân là tập các đỉnh của $p-1$ cặp thử còn lại. Trong hình chữ nhật, gọi $A,B$ là hai tập tọa độ chứng nhân, mỗi tập $p-1$ phần tử. Đa thức $P_e(x,y)=\prod_{u\in A}(x-u)\prod_{v\in B}(y-v)$ khác 0 tại $e$ và khác 0 trên tối đa $k-1$ cạnh có điểm cao hơn. Không gian đa thức có bậc riêng từng biến tối đa $p-1$ có số chiều $d=p^2$.
* Với đồ thị đối xứng, dùng $A=B$ là tập tọa độ của tất cả $2p-2$ đỉnh chứng nhân. Đa thức đối xứng có bậc riêng từng biến không vượt $2p-2$ nằm trong không gian chiều $d=(2p-1)(2p)/2$. Đếm các cạnh không định hướng.
* Duyệt các cạnh có thể làm cặp 1 theo thứ tự điểm giảm, tô một trong $k$ màu chưa dùng trên các cạnh trước đó có $P_e$ khác 0. Trong mỗi màu, ma trận đánh giá các $P_e$ trên các cạnh của màu này là tam giác với đường chéo khác 0. Vì vậy mỗi màu có tối đa $d$ cạnh. Có tối đa $kd$ lựa chọn cho nhãn 1. Xóa hai đầu rồi tiếp tục cùng lập luận với nhãn 2 và các nhãn sau. Nhân các cận với $p,p-1,\ldots,1$ cho tối đa $k^p(p!)^2$ ghép có nhãn của hình chữ nhật và $k^p(2p)!/2^p$ ghép có nhãn của trường hợp đối xứng. Chia cho số ghép có nhãn rồi lấy kỳ vọng được cận trên. Ghép với cận dưới cho phép dùng lại lập luận Hölder cho mọi $1<a<1+1/k$ với $k$ cố định.

Kiểm tra mở rộng $p=2$ trên toàn bộ các thứ tự cạnh ở trên, đếm cạnh có hạng không vượt $k$ trong từng phép thử. Với $3\times3$, số ghép thắng nhỏ nhất và lớn nhất lần lượt là $(1,2),(4,6),(10,11),(18,18)$ cho $k=1,2,3,4$. Với đồ thị 5 đỉnh, các khoảng là $(1,3),(6,8),(15,15)$ cho $k=1,2,3$. Các cận tổng quát có thể lỏng khi $k>1$.

### Nếu chỉ cho phép một ô mỗi hàng rồi chọn tiếp cho đủ k

Xét $n$ hàng và $m$ cột đối chứng trong hình chữ nhật, $k\le n+1$. Lấy cực đại mỗi hàng rồi giữ $k$ cực đại hàng tốt nhất. Cận dưới $\binom{k+p-1}p L_p$ vẫn đúng. Mỗi bước chọn cực đại hàng có hạng $r_i$ trong số các cực đại hàng, xoá hai đầu rồi lặp như trên. Xoá cột chỉ có thể hạ cực đại các hàng còn lại. Thứ tự điểm của chuỗi vẫn giảm nghiêm ngặt. Khi xét từng cạnh đã chọn cùng $C$, cực đại hàng của nó được giữ nguyên và số hàng tốt hơn không tăng.

Với cận trên, một ô có thể được chọn làm cặp thử 1 sẽ là cực đại duy nhất của bảng sau khi bỏ $p-1$ hàng và cột của các cặp khác, rồi bỏ tối đa $k-1$ hàng có cực đại tốt hơn. Đa thức như trên có bậc riêng không quá $p+k-2,p-1$ và không cần tô màu, nên có tối đa $p(p+k-1)$ lựa chọn cho cặp 1. Đệ quy cho $\mathbb E R_k^p\le \binom{k+p-1}p M_p$. Điểm cộng đạt cận này. Với $k\le n$, $R_k=UV$ với hai biến độc lập $U\sim\mathrm{Beta}(1,m)$, $V\sim\mathrm{Beta}(k,n-k+1)$. Ở biên $k=n+1$ thì $V=1$ tất định. Khi $k,m\to\infty$, $(n+1)V/k$ hội tụ về 1 theo xác suất vì phương sai không vượt $1/k$, còn $(m+1)U$ hội tụ theo phân phối về luật mũ trung bình 1. Như vậy $R_k/\mathbb E R_k$ vẫn có thể dao động lớn dù tăng $k$ nếu mỗi hàng chỉ được giữ một ô.

### Cận dưới đạt được tiệm cận với cosine trên đường tròn

Đây là một mô hình toán đối chứng. Sinh mỗi đơn vị độc lập và đều trên đường tròn chu vi 1, dùng điểm cosine của hai vector hướng. Viết $q=2d$ với $d$ là độ dài cung ngắn, nên $q$ đều trên $[0,1]$ và điểm $\cos(\pi q)$ giảm theo $q$. Gọi $N$ là số cạnh **chỉ giữa các đối chứng**, bằng $nm$ hoặc $\binom m2$. Gọi $L$ là số cạnh nối một đầu mới với một đối chứng, bằng $n+m$ hoặc $2m$. Tất cả kích thước danh sách đều tăng, $k,p$ cố định.

1. **Đuôi điểm của đối chứng.** Đếm cạnh có $q\le t/N$ với $t>0$ cố định. Mỗi cạnh độc lập với toàn bộ các cạnh không chạm nó. Hai cạnh khác nhau chung đầu cũng độc lập từng đôi vì khi giữ đầu chung, xác suất lọt dải vẫn là $t/N$ cho mỗi cạnh. Theo [Định lý 1 của Arratia, Goldstein & Gordon, *Annals of Probability*, 1989](https://dornsife.usc.edu/larry-goldstein/wp-content/uploads/sites/221/2023/06/AGG-1.pdf), lấy lân cận phụ thuộc là những cạnh chung đầu và chính cạnh đang xét, $b_3=0$ còn $b_1+b_2=O(NL(t/N)^2)=o(1)$. Số cạnh trong dải hội tụ về Poisson trung bình $t$. Với $q_{(k)}$ nhỏ thứ $k$ trong các cạnh đối chứng, sự kiện $Nq_{(k)}>t$ tương đương có dưới $k$ cạnh trong dải. Do đó $Nq_{(k)}$ hội tụ theo phân phối về Gamma hình dạng $k$, tốc độ 1.
2. **Thêm hai đầu mới.** Với từng $C$, quy tắc chỉ so với các cạnh đối chứng có rủi ro $q_{(k)}$. Để mất một lần nhận khi xét thêm các cạnh chéo, cạnh thử và ít nhất một trong $L$ cạnh chéo đều phải có $q\le q_{(k)}$. Cho trước $C$, xác suất đồng thời này với mỗi cạnh chéo bằng $q_{(k)}^2$ theo bất biến quay và độc lập của hai đầu mới. Do đó $0\le q_{(k)}-R_k(C)\le Lq_{(k)}^2$. Vì $L/N\to0$ và $Nq_{(k)}$ bị chặn theo xác suất, $NR_k$ có cùng giới hạn Gamma.
3. **Tối đa một ô mỗi hàng.** Trong hình chữ nhật, thay $q_{(k)}$ bằng phần tử nhỏ thứ $k$ trong các cực tiểu hàng. Lập luận ở bước 2 vẫn đúng. Hai ngưỡng trùng nhau với xác suất tiến tới 1. Thật vậy, xác suất có hai cạnh chung hàng cùng lọt dải $t/N$ bị chặn bởi $O(Lt^2/N)$. Xác suất không đủ $k$ cạnh trong dải tiến tới $\Pr(\mathrm{Pois}(t)<k)$, có thể làm nhỏ tuỳ ý bằng cách chọn $t$ đủ lớn trước khi tăng cỡ.
4. **Hội tụ moment.** Cận trên ở bậc $p+1$ cho $\sup_N\mathbb E[(NR_k)^{p+1}]<\infty$ nên các luỹ thừa bậc $p$ khả tích đều. Suy ra

$$
\lim N^p\mathbb E R_k^p = k(k+1)\cdots(k+p-1)
=\lim N^p\binom{k+p-1}p L_p.
$$

Đây là tính chặt tiệm cận của cận dưới cho cả hai giao thức, kể cả biến thể một cực đại mỗi hàng. Chứng minh không giả định mọi cạnh độc lập đồng thời và không khẳng định đã đạt cận dưới ở cỡ hữu hạn.

### Một điều kiện đủ kiểm tra được qua mức tập trung lỗi

Có thể thay bất biến quay bằng giả thiết yếu hơn. Giả sử không hoà và phân phối biên $F_0$ của điểm khác người liên tục. Đặt $q=1-F_0(s)$, nên $q$ đều. Với $n$ hàng đăng ký $E$ và $m$ cột truy vấn $Q$, đặt

$$
\kappa_E(u)=\frac{\mathbb E[\Pr(q\le u\mid E)^2]}{u^2}
=1+\frac{\operatorname{Var}[\Pr(q\le u\mid E)]}{u^2},
$$

và tương tự cho $\kappa_Q$. Hai cạnh chung hàng cùng lọt dải với xác suất $u^2\kappa_E(u)$ nhờ độc lập khi đã biết hàng. Nếu với mọi $t>0$ cố định, $\kappa_E(t/N)=o(n)$ và $\kappa_Q(t/N)=o(m)$, thì $b_2$ trong phép xấp xỉ Poisson có cấp $O(t^2[\kappa_E/n+\kappa_Q/m])=o(1)$. Xác suất có đụng hàng trong dải cũng tiến về 0. Thay chặn từng $C$ ở bước 2 bằng chặn kỳ vọng

$$
N\,\mathbb E\left[(q_{(k)}-R_k)\mathbf 1\{q_{(k)}\le t/N\}\right]
\le t^2(\kappa_E(t/N)/n+\kappa_Q(t/N)/m).
$$

Bất đẳng thức theo sau từ chặn hợp cho $m$ cạnh chung hàng và $n$ cạnh chung cột với cặp mới. Dùng Markov rồi cho $t\to\infty$ vì xác suất ngưỡng vượt $t/N$ có giới hạn $\Pr(\mathrm{Pois}(t)<k)$. Do đó kết luận Gamma và hội tụ moment vẫn đúng, kể cả khi thay $q_{(k)}$ bằng ngưỡng cực tiểu hàng đã nêu. Trường hợp đối xứng chỉ cần $\kappa(t/N)=o(m)$ vì có $2m$ cạnh chéo và $N=\binom m2$.

Đại lượng $\kappa_E$ có thể nghiên cứu bằng tần suất hai cặp hiếm cùng chạm một hồ sơ ở ngưỡng độc lập, với hai người truy vấn khác nhau. Điểm tổng hợp trên vòng tròn có $\kappa_E=\kappa_Q=1$. Dữ liệu có nhiều cặp hiếm tập trung vào một người có thể vi phạm điều kiện. Phép kiểm này là hướng nối rủi ro với hình học và chất lượng ảnh. Một bảng chỉ có vài chục lỗi, hoặc việc không quan sát được cặp lỗi chung chủ, chưa đủ xác nhận tốc độ tiệm cận.

<details>
<summary>Mã liệt kê hai kích thước nhỏ cho tất cả k của quy tắc hạng toàn cục, p = 2</summary>

```python
import itertools as it, numpy as np
def count_winners(sym):
    verts=list(range(5 if sym else 3))
    edges=list(it.combinations(verts,2)) if sym else list(it.product(verts, repeat=2))
    trials=[]
    for x,y in it.combinations(edges,2):
        if sym:
            if len(set(x+y))!=4: continue
            c=next(iter(set(verts)-set(x+y)))
            def negatives(e):
                return [edges.index(tuple(sorted((a,c)))) for a in e]
        else:
            if any(i==j for i,j in zip(x,y)): continue
            a,b=(next(iter(set(verts)-set(i))) for i in zip(x,y))
            def negatives(e):
                return [edges.index((a,b)), edges.index((a,e[1])), edges.index((e[0],b))]
        trials.append([(edges.index(z),negatives(z)) for z in (x,y)])
    seq=it.permutations(range(len(edges)))
    freq=np.zeros((3 if sym else 4,len(trials)+1),np.int64)
    while batch:=list(it.islice(seq,10000)):
        matrix=np.asarray(batch,dtype=np.int8).T.copy()
        wins=np.zeros((len(freq),len(batch)),np.int8)
        for ta,tb in trials:
            def judge(i,rivals):
                return (matrix[i]<=matrix[rivals]).sum(0)[None,:] < np.arange(1,len(freq)+1)[:,None]
            wins += judge(*ta)&judge(*tb)
        for idx,w in enumerate(wins):freq[idx]+=np.bincount(w,minlength=freq.shape[1])
    print(sym,len(trials),freq.sum(),freq)
for sym in (0,1):
    count_winners(sym)
```

</details>
