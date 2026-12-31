# Cùng một giá trị KL, hai hướng cập nhật có thể cho quyết định ngược nhau

**Câu hỏi có thể kiểm định.** Khi giữ nguyên ArcFace, A3, trạng thái tối ưu và lô ảnh, phần KL riêng của teacher có làm điểm cặp thật sát ngưỡng tăng nhanh hơn ngưỡng cần thiết để duy trì tỷ lệ khớp nhầm hay không? Câu hỏi này tách giá trị thông tin của hướng cập nhật khỏi độ lớn của loss. Phần thực nghiệm gồm phân tích lại các kết quả MPS ở mục 3 và phản ví dụ số ở mục 4. Phép can thiệp đối xứng và đo độ dốc tại ngưỡng trên khuôn mặt là đề xuất nghiên cứu.

## 1. Đối chứng cùng KL

Tại một trạng thái $\theta_0$, xét từng hàng cùng danh tính và từng độ sâu của [A5v2](teacher.md). Gọi $S=S_{\theta_0}$ là phân phối điểm cuối của student sau khi điều kiện hóa, $T$ là đích teacher, $h=T-S$. Cố định $S,T,h$ ở nhánh đích. Giữ các phần tử cùng miền hỗ trợ có $S_j>0$. Với cấu hình mặc định, bỏ phần tử tự quay ở bước 1 vì hai phía có xác suất tự quay bằng 0. Từ bước 2 trở đi vẫn giữ phần tử đường chéo. Giả sử không có chặn log tại các phần tử dương.

Xét đích thay thế $Q(a)=S+ah$. Hệ số $a$ **chung cho cả lô và mọi độ sâu** để giữ nguyên phương của gradient tổng. Dùng $0<a_+\le1$ và $0<a_-<\min_{h_j>0}S_j/h_j$ trên toàn bộ hàng. Hai đích $Q(a_+)$ và $Q(-a_-)$ hợp lệ. Đặt $K(a)=\overline{D_{\mathrm{KL}}(Q(a)\Vert S)}$ với đúng trọng số độ sâu của A5v2. Ta có

$$
K'(0)=0,\qquad K''(a)=\overline{\sum_j h_j^2/(S_j+ah_j)}>0
$$

nếu có ít nhất một hàng khác biệt với trọng số dương. Chọn $b=\min(1,0{,}99\min_{h_j>0}S_j/h_j)$, $\kappa=\min(K(1),K(-b))$, rồi chia đôi trên mỗi phía để $K(a_+)=K(-a_-)=\kappa$. Nếu $\kappa$ quá nhỏ để phân biệt với sai số số học, báo lô không đủ độ phân giải và tỷ lệ lô bị ảnh hưởng. Không nâng sàn xác suất chỉ để giữ lô. Nếu $\kappa<K(1)$, nhánh dương bị thu nhỏ nên cần ghi riêng kết quả A5v2 gốc.

Với đích được dừng gradient và $J_{\log S}$ là Jacobian theo tham số của log xác suất student, tại $\theta_0$,

$$
\nabla_\theta\overline{D_{\mathrm{KL}}(Q(a)\Vert S_\theta)}
=-a\ \overline{J_{\log S}^{\top}h}.
$$

Hạng chứa $S$ triệt tiêu vì tổng xác suất mỗi hàng luôn bằng 1. **Hai giá trị KL giống nhau có thể cho hai gradient ngược hướng.** Nếu Jacobian triệt tiêu $h$, cả hai gradient đều bằng 0. Nếu cần kiểm soát thêm chuẩn gradient trước cắt, thực hiện phép kiểm riêng với $a=\pm\min(a_+,a_-)$. Hai KL lúc đó có thể khác. Kiểm tra đối chiếu bằng cách cộng hoặc trừ đúng bội của gradient KL gốc. Chỉ tại trạng thái đang xét, hai cách phải trùng nhau.

Đích phản chiếu là một can thiệp vào phân phối điểm cuối. Nó có thể không đến từ lũy thừa của cùng một ma trận chuyển. Đây là đối chứng về dấu của tín hiệu, không chứng minh ích lợi của đường đi. Để quy cho đường đi, cần thêm đích một bước, tâm hoặc láng giềng chung cùng nguồn ảnh và đối chứng tráo liên kết giữ bậc, tổng trọng số và số ảnh. Khi bỏ $t=1$, giữ hệ số $1/4$ của ba bước còn lại hoặc công bố riêng phép chuẩn hóa lại.

## 2. Đo tác động sau optimizer và sau hiệu chỉnh ngưỡng

**Bước cập nhật.** Từ cùng snapshot, ký hiệu $g_0=\nabla(L_{\mathrm{Arc}}+\beta L_{\mathrm{A3}})$, $g_C$ là gradient của KL có điều kiện khi $a=1$. Với SGD momentum thường, cùng bộ đệm đầu bước, không weight decay và không Nesterov như [kế hoạch MPS](../MPS_PLAN.md), độ lệch tham số sau đúng một bước là

$$
d_a=\theta'_a-\theta'_0=-\eta\left[
\operatorname{clip}_5(g_0+10\beta a g_C)-\operatorname{clip}_5(g_0)\right].
$$

Momentum chung triệt tiêu trong hiệu của một bước. Sau nhiều bước, các bộ đệm bắt đầu khác nhau. Cắt chuẩn toàn cục có thể làm $d_{a_+}$ và $d_{-a_-}$ không còn đối nhau. Khi $g_0$ vượt ngưỡng 5, đạo hàm lý tưởng của phép cắt là $5(I-uu^\top)/\|g_0\|$, $u=g_0/\|g_0\|$, bỏ qua hằng số ổn định số. Phần song song $g_0$ biến mất ở bậc nhất. Cần đo $d_a$ thực từ optimizer cả trên đầu phân loại và riêng phần sinh embedding.

**Ngưỡng.** Dùng hai nhóm người tách biệt, $C$ để hiệu chuẩn và $V$ để đọc kết quả trên development, đều khác nhóm học. Tại $\theta'_0$, với điểm cosine $s_j$ của **hai ảnh cùng qua mô hình**, lấy $\dot s_j=\nabla s_j^\top d_a$. Thay chỉ báo nhận bằng $H_b(r)=\sigma(r/b)$ chỉ trong phép chẩn đoán. Cố định $b>0$ trước khi đánh giá. Đặt $\tau$ sao cho $\operatorname{mean}_{C-}H_b(s_j-\tau)=\alpha$ trên cặp khác người. Vi phân ẩn với $w_j=H'_b(s_j-\tau)$ cho

$$
\dot\tau=\frac{\sum_{C-} w_j\dot s_j}{\sum_{C-}w_j},\qquad
\dot{\mathrm{TAR}}_{V}=\operatorname{mean}_{V+}\left[w_j(\dot s_j-\dot\tau)\right],\qquad
\dot{\mathrm{FMR}}_{V}=\operatorname{mean}_{V-}\left[w_j(\dot s_j-\dot\tau)\right].
$$

Đọc ba đại lượng cùng nhau. Tăng điểm thật sát ngưỡng vẫn có thể bất lợi nếu ngưỡng tăng nhanh hơn. Một phép cộng hằng cho mọi điểm sẽ cho cả hai đạo hàm bằng 0 sau hiệu chuẩn, là phép thử đơn vị trực tiếp. Tỷ lệ khớp nhầm trên $V$ không bị ép bằng $\alpha$. Báo số người và số cặp thực sự có trọng số đáng kể quanh biên, kèm $(\sum w)^2/\sum w^2$ để mô tả độ tập trung. Cặp chung người vẫn phụ thuộc nhau. Nếu mẫu số quá nhỏ hoặc một người chi phối, không kết luận theo dấu đạo hàm.

**Kiểm tra hữu hạn.** Tính lại điểm, ngưỡng và quyết định ở $\theta'_a$ với quy tắc cứng trong [benchmark.py, hàm cutoff và rates](../analysis/benchmark.py#L20-L43). Gọi $Y(s,\tau)$ là TAR hoặc FMR trên $V$. Dùng đẳng thức sau để tách tác động đổi điểm khi giữ ngưỡng gốc và tác động nâng hoặc hạ ngưỡng trên điểm mới.

$$
Y(s_a,\tau_a)-Y(s_0,\tau_0)
=[Y(s_a,\tau_0)-Y(s_0,\tau_0)]
+[Y(s_a,\tau_a)-Y(s_a,\tau_0)].
$$

Thứ tự tách đã cố định vì hai hạng có thể phụ thuộc thứ tự. Phép tách này đúng cả khi có đồng điểm và không cần làm trơn. Đạo hàm ở trên chỉ dự báo cục bộ cho đại lượng trơn. Không lấy đạo hàm của chỉ báo cứng trên mẫu hữu hạn. Nếu cần kiểm sai số, đối chiếu đạo hàm với sai phân trung tâm theo $d_a$ và giải lại ngưỡng trơn ở cả hai phía.

## 3. Những gì phép thử MPS đã cho biết

Ở [adapter.py, hàm fork và train](../analysis/adapter.py), nhánh `switch` sao chép sâu mô hình cùng trạng thái SGD của A5v2 sau epoch 6 rồi chuyển sang A3. Hai nhánh dùng cùng các lô đã sinh trước. Phép kiểm độc lập trên [nhật ký](../results/mps/train.csv) xác nhận các giá trị ArcFace, đồ thị, tổng và chuẩn trước cắt của A5v2 và `switch` giống nhau đến hết epoch 6. Đây là tiền tố được dùng chung theo thiết kế. [Kiểm tra CPU và MPS](../results/mps/parity.csv) bao phủ một bước từ khởi tạo, chưa kiểm tra độ lặp lại toàn lịch hoặc bước có momentum sau khi khôi phục.

Đặt $W_0,W_E,W_{EL}$ lần lượt là ma trận **cuối epoch 12** của A3, `switch` và A5v2. $E=W_E-W_0$ đo hậu quả cuối lịch của việc thêm KL ở epoch 3–6 rồi đều học A3. $L=W_{EL}-W_E$ đo hậu quả của việc giữ KL ở epoch 7–12 sau cùng lịch sử đã học KL sớm. Từ [shifts.csv](../results/mps/shifts.csv), biết đủ ba độ dài để tính

$$
\cos_F(E,L)=\frac{\|E+L\|_F^2-\|E\|_F^2-\|L\|_F^2}
{2\|E\|_F\|L\|_F}.
$$

| Encoder | $\cos_F(E,L)$ theo seed 42, 43, 44 | $\|E+L\|_F/\|W_0-I\|_F$ |
|---|---|---:|
| CNN | 0,9461 · 0,9417 · 0,9347 | 0,00269–0,00322% |
| ViT | 0,9864 · 0,9814 · 0,9814 | 0,0389–0,0503% |

**Hai chênh lệch trên ma trận cuối gần cùng hướng, tổng của chúng rất nhỏ so với thay đổi từ khởi tạo.** Đây là phép đo trong hệ tọa độ tham số đang dùng. Nó không đo cosine gradient tại từng bước, không loại trừ triệt tiêu trong từng giai đoạn và không bất biến với phép quay chung của embedding. Để ước lượng tương tác sớm × muộn còn thiếu nhánh học A3 đến hết epoch 6 rồi mới bật KL.

[Tổng số nhận đúng và nhận nhầm](../results/mps/scores.csv) của cả ba nhánh giống nhau ở 24 tổ hợp gồm hai encoder, ba seed, hai kiểu probe và hai cách đặt ngưỡng. Các tổ hợp dùng lại người và ảnh. Cột `fixed/lost` lấy mô hình đóng băng làm mốc, nên không thể suy ra các cặp thay đổi giữa A5v2 và `switch` từ hai cột này. Phép xác minh có 2.720 cặp thật và 459.680 cặp khác người từ 170 người. Một cặp thật tương ứng 0,0368 đpt TAR. Ở FMR $10^{-4}$, ngân sách tối đa là 66 lần nhận nhầm trên 204 người hiệu chuẩn và 45 nếu chọn theo ROC của tập đánh giá. Kết quả chưa đủ cho kết luận tương đương và không thay thế lịch huấn luyện DigiFace 77 epoch.

### Ba lưu ý khi lặp lại

- [teacher_probe.py](../analysis/teacher_probe.py#L57-L103) so các hướng đã chuẩn hóa RMS trên embedding mốc tự do. Trên [bốn điều kiện CFP](../results/v2/teacher_extra.csv), độ dốc A5v2 thấp hơn A3 từ 0,00254 đến 0,00775 đơn vị biên trên một đơn vị RMS. Chênh lệch giữa hai hướng đã chuẩn hóa không bằng tác động tăng thêm của gradient KL ở hệ số gốc. Nhánh `cross_later` chia cho 3 thay vì 4 sau khi bỏ một bước, làm trọng số mỗi độ sâu còn lại tăng 33,3%.
- [witness.py](../analysis/witness.py#L19-L44) kéo về trung bình hai ảnh chưa chuẩn hóa theo người. [Đầu thích nghi](../analysis/adapter.py) chuẩn hóa từng tâm rồi áp dụng cùng ma trận cho cả hai ảnh khi chấm. Nhánh `joint` dùng ArcFace trên ảnh P và tác động trực tiếp đến đầu phân loại. Hệ số 0,05 không ghép chuẩn gradient. Đối chiếu riêng với phép ghép độ lệch cập nhật của ma trận trước khi quy tác dụng cho thông tin góc nhìn.
- Cần thêm lần chạy lặp A3 hoàn toàn giống nhau ở cùng thiết bị để đo sai số nền, cùng phép tính FP64 trên CPU tại snapshot chung. Ghi tổng số bước bị cắt và phân bố chuẩn của gradient KL riêng. Không trừ hai giá trị loss đồ thị trên hai quỹ đạo đã tách để ước lượng KL.

## 4. Phản ví dụ số đã kiểm

Lấy student ba logit $\log S+w v$ với $S=(0{,}7,0{,}2,0{,}1)$ và $v=(-1,0{,}3,1)$. Teacher thay đổi theo $h=(-0{,}04,0{,}01,0{,}03)$. Trên bài toán giả lập, điểm cặp thật là $0{,}4+w$. Trong số các cặp khác người, tỷ lệ $2\cdot10^{-4}$ có điểm $0{,}4+2w$, phần còn lại có điểm 0. Dùng $b=0{,}01$, $\alpha=10^{-4}$ và bước SGD chỉ gồm thành phần KL, $\eta=0{,}01$, $10\beta=0{,}5$. Kết quả sau một bước tính bằng **điểm phần trăm của TAR trơn**.

| $a$ | KL tại $w=0$ | Đạo hàm KL theo $w$ | Δ TAR giữ ngưỡng | Δ TAR hiệu chuẩn lại |
|---:|---:|---:|---:|---:|
| +1 | 0,00551856 | −0,073000 | +0,9124 | −0,9124 |
| −0,931017 | 0,00551856 | +0,067964 | −0,8495 | +0,8495 |

Điểm thật tăng ít hơn điểm của các cặp khác người sát ngưỡng. Chọn ngưỡng cố định đảo kết luận về dấu so với hiệu chuẩn lại. Ví dụ này được dựng để kiểm tính khả dĩ về toán học. Nó không ước lượng hiệu ứng trên khuôn mặt hay trên chỉ báo cứng.

<details>
<summary>Mã Python tái lập phản ví dụ và kiểm đạo hàm bằng sai phân</summary>

```python
from math import exp, log

s = (0.7, 0.2, 0.1)
h = (-0.04, 0.01, 0.03)
v = (-1, 0.3, 1)

def bisect(f, lo, hi):
    assert f(lo) <= 0 <= f(hi)
    for _ in range(80):
        mid = (lo + hi) / 2
        if f(mid) < 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2

def loss(a, w):
    den = sum(p * exp(w * u) for p, u in zip(s, v))
    return sum((p+a*d) * log((p+a*d)*den / (p*exp(w*u)))
               for p, d, u in zip(s, h, v))

def sig(x):
    return 1 / (1 + exp(-x / 0.01))

def threshold(w):
    def err(t):
        return 1e-4 - 2e-4*sig(0.4+2*w-t) - (1-2e-4)*sig(-t)
    return bisect(err, -1, 1)

mirror = bisect(lambda a: loss(-a, 0) - loss(1, 0), 0, 2)
base = sig(0.4-threshold(0))
for a in (1, -mirror):
    g = -a * sum(d*u for d, u in zip(h, v))
    assert abs((loss(a, 1e-6)-loss(a, -1e-6))/2e-6-g) < 1e-9
    w = -0.01 * 0.5 * g
    fixed = sig(0.4+w-threshold(0)) - base
    recal = sig(0.4+w-threshold(w)) - base
    print(a, loss(a, 0), g, w, 100*fixed, 100*recal)
```

</details>

<details>
<summary>Mã đối chiếu ba nhánh từ CSV, chạy tại thư mục face/reviews/teacher_study</summary>

```python
import csv
def read(name):
    with open("results/mps/"+name+".csv") as f:
        return list(csv.DictReader(f))
w = read("shifts")
s = read("scores")
logs=read("train")
for m in ("cnn","vit"):
    for seed in ("42","43","44"):
        def group(data):
            return {r["arm"]:r for r in data if r["encoder"]==m and r["seed"]==seed}
        r = group(w)
        early = float(r["switch"]["fro_A3"])
        late = float(r["switch"]["fro_A5v2"])
        both = float(r["A5v2"]["fro_A3"])
        base = float(r["A3"]["fro_identity"])
        align = (both**2-early**2-late**2)/(2*early*late)
        print(m,seed,early,late,both,base,both/base,align)
        for v in ("profile","frontal"):
            for rule in ("transfer","roc"):
                t=group([x for x in s if x["rule"]==rule and x["role"]==v])
                for key in ("tp","fa"):
                    assert len({t[a][key] for a in ("A3","A5v2","switch")}) == 1
        for e in range(1,7):
            b=group([x for x in logs if x["epoch"]==str(e)])
            assert all(b["A5v2"][k] == b["switch"][k] for k in ("arc","graph","total","preclip"))
```

</details>

## 5. Đóng góp khả dĩ và tiêu chí bác bỏ

Việc so hướng gradient có tiền lệ ở [Ren và cộng sự, ICML 2018](https://proceedings.mlr.press/v80/ren18a) và [Du và cộng sự, bản tác giả cập nhật 2020](https://arxiv.org/abs/1812.02224). [DTO-KD, ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/e546ce4230c15bc422a500bb47b341ea-Abstract-Conference.html) nghiên cứu cân bằng gradient trong chưng cất. [Li và cộng sự, 2022](https://arxiv.org/abs/2205.02795) đã dùng teacher âm trong sinh đối thoại. Vi phân ngưỡng có tiền lệ ở [Kumar và cộng sự, ICML 2021](https://research.google/pubs/implicit-rate-constrained-optimization-of-non-decomposable-objectives/). Đối với khuôn mặt, [EKD, CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/papers/Huang_Evaluation-Oriented_Knowledge_Distillation_for_Deep_Face_Recognition_CVPR_2022_paper.pdf#page=4) đưa sai khác quyết định vào chưng cất, còn [AnchorFace, AAAI 2022](https://cdn.aaai.org/ojs/20063/20063-13-24076-1-2-20220628.pdf#page=3) đã tối ưu quanh mức FAR đích.

Đóng góp đáng kiểm tra là **đo trên cùng một trạng thái xem hướng do teacher chọn có cải thiện xác minh sau hiệu chuẩn tốt hơn hướng đối chứng cùng KL, cùng chuẩn và cùng thông tin ảnh hay không**. Giữ A3 làm đối chứng không thêm KL. Dùng phản chiếu để kiểm dấu và so với tráo có kiểm soát để kiểm giá trị thông tin. Vượt hướng phản chiếu một mình là bằng chứng yếu vì gradient trái dấu được dựng sẵn. Cần cho thấy hướng thật vượt A3 và đối chứng đơn giản ở ngưỡng mục tiêu, kết quả bền vững sau optimizer, lặp lại trên người độc lập và không đẩy FMR sang nhóm khác. Nếu chỉ tăng biên trung bình hoặc chỉ thắng khi cố định ngưỡng cũ, giả thuyết về lợi ích ở FMR mục tiêu chưa được ủng hộ.

Dùng development cho mọi chẩn đoán, khóa tiêu chí và độ rộng làm trơn trước khi kiểm tra trên tập mới. Nếu dùng các độ dốc để chọn teacher, phải có một tập xác nhận khác. Đơn vị bất định là người và lần huấn luyện ghép seed, không phải số cặp hay số checkpoint. Đây là can thiệp lên thuật toán học trong điều kiện thí nghiệm, chưa xác lập quan hệ nhân quả của tư thế trong ảnh thật hoặc quyền ưu tiên cho một phương pháp mới.
