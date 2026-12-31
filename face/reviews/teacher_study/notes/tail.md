# Những lượt xác minh nào thay đổi khi bổ sung hai ảnh nghiêng?

**Kết quả chính.** Khi thay hai ảnh chính diện bổ sung bằng hai ảnh nghiêng trên CFP, gần như toàn bộ mức tăng biên cosine trung bình đến từ các lượt mà cả hai cách đều nhận đúng. Ở cùng 45 lượt chấp nhận sai, CNN sửa 3 nhưng mất 5 lượt đúng, ViT sửa 2 nhưng mất 11. Trong tất cả các lượt bị mất, **đúng người vẫn đứng hạng nhất** trong 170 hồ sơ sau thay đổi. Biên so với đối thủ gần nhất tăng trên trung bình chưa bảo đảm nhiều lượt vượt ngưỡng xác minh nghiêm ngặt.

Đây là phân tích hậu kiểm trên cùng tập người đã được xem ở các thí nghiệm trước. Phần [độ rộng đuôi điểm và giả thuyết hình học](pose_transfer.md) khảo sát sự thay đổi phân vị. Phần dưới đây phân tích từng quyết định ghép cặp, rồi đối chiếu với hai cách học phép biến đổi chung.

## 1. Phân rã mức tăng biên theo quyết định

Giữ cùng một ảnh chính diện làm mốc. **3F** thêm hai ảnh chính diện và **FPP** thêm hai ảnh nghiêng của chính người đăng ký. Mỗi cách chuẩn hóa tổng ba vector. Từng truy vấn là một ảnh nghiêng khác ảnh đăng ký. Có bốn mốc mỗi người và bốn vị trí truy vấn trên mỗi mốc. Hai nửa ảnh nghiêng luân phiên làm ảnh bổ sung và truy vấn. Trên 170 người, tổng cộng có 2.720 lượt cùng người và 459.680 cặp khác người. Mỗi người được dùng nhiều lần ở cả hai vai trò. Đây là giao thức riêng, khác bộ cặp CFP-FP chuẩn. Xem [mã tạo cặp](../analysis/transfer.py), dòng 31–53.

Với lượt $i$, gọi $g_i$ là cosine đúng người, $h_i$ là cosine lớn nhất của 169 hồ sơ khác trong cùng lượt và $m_i=g_i-h_i$. Ký hiệu 0 cho 3F và 1 cho FPP. Mỗi phương pháp có ngưỡng riêng $t_a$. Đặt $B_{ai}=1[g_{ai}>t_a]$. Gọi $N_{bc}$ là số lượt có $(B_{0i},B_{1i})=(b,c)$. Khi đó

$$
\Delta\overline m=\sum_{b,c\in\{0,1\}}\frac{1}{2720}
 \sum_{i:(B_{0i},B_{1i})=(b,c)}(m_{1i}-m_{0i}),
\qquad
\Delta TAR=\frac{N_{01}-N_{10}}{2720}.
$$

Cột đóng góp dưới đây chia cho **toàn bộ** 2.720 lượt. Bốn hàng đầu cộng thành chênh lệch biên. Các nhóm được xác định bằng kết quả của cả hai cách, nên chỉ dùng để mô tả số học.

| Kết quả ở 45 lượt chấp nhận sai | CNN, số lượt | CNN, đóng góp biên | ViT, số lượt | ViT, đóng góp biên |
|---|---:|---:|---:|---:|
| Cả hai nhận đúng | 2.665 | +0,0325865 | 2.678 | +0,0416443 |
| Cả hai từ chối | 47 | +0,0000998 | 29 | −0,0000085 |
| FPP sửa được | 3 | +0,0001085 | 2 | +0,0000486 |
| FPP làm mất | 5 | −0,0000693 | 11 | −0,0001241 |
| **Tổng** | **2.720** | **+0,0327256** | **2.720** | **+0,0415603** |

Nguồn [`tail.csv`](../results/v3/tail.csv), dòng 10 và 22, cách tính tại [`tail.py`](../analysis/tail.py), dòng 32–85. Chênh lệch biên của nhóm luôn được nhận chiếm 99,58% mức tăng ròng trên CNN và 100,20% trên ViT. Tỷ trọng thứ hai vượt 100% vì các nhóm còn lại góp âm ròng. Ngoài nhóm luôn được nhận, phần thay đổi cộng lại chỉ +0,0001391 và −0,0000840.

- **CNN.** Trong 5 lượt mất, 1 lượt tăng cosine thật và 1 lượt tăng biên với đối thủ gần nhất. Hai số đếm không cho biết đó có phải cùng một lượt. Có 2 người tăng số lần nhận đúng ròng và 3 người giảm.
- **ViT.** Trong 11 lượt mất, không lượt nào tăng cosine thật. Tuy vậy, 4 lượt có biên tăng vì đối thủ gần nhất giảm điểm nhiều hơn. Có 1 người tăng số lần nhận đúng ròng và 4 người giảm.
- Ở cả hai bộ mã hóa, mọi lượt mất đều có $h_{1i}<g_{1i}\leq t_1$. Quyết định 1:1 phụ thuộc vào $g_{1i}>t_1$, trong khi đúng hạng 1 chỉ cần $g_{1i}>h_{1i}$. Thay đổi đối thủ gần nhất trong danh sách có thể làm biên đổi mà quyết định 1:1 không đổi.

Ở mức rộng hơn, 459 lượt chấp nhận sai, cả hai bộ mã hóa hòa số nhận đúng giữa 3F và FPP. Tuy nhiên CNN vẫn sửa 4 và mất 4, ViT sửa 6 và mất 6. Hai cách có cùng tổng nhưng quyết định trên từng cặp khác nhau.

## 2. Thay điểm và thay ngưỡng theo cả hai thứ tự

Gọi $T(s,t)$ là số lượt nhận đúng hoặc sai khi áp ngưỡng $t$ cho điểm $s$. Có thể thay điểm trước rồi thay ngưỡng, hoặc ngược lại. Hai đường cùng đi từ $T(s_0,t_0)$ đến $T(s_1,t_1)$. Hai ô chéo đo độ nhạy với thang điểm, không phải phương án vận hành. Mỗi ô ghi **số nhận đúng / số nhận sai** ở mục tiêu FMR $10^{-4}$.

| Giao thức | 3F, ngưỡng 3F | FPP, ngưỡng 3F | 3F, ngưỡng FPP | FPP, ngưỡng FPP |
|---|---:|---:|---:|---:|
| CNN, ROC đánh giá | 2.670 / 45 | 2.680 / 101 | 2.652 / 10 | 2.668 / 45 |
| ViT, ROC đánh giá | 2.689 / 45 | 2.688 / 121 | 2.678 / 10 | 2.680 / 45 |
| CNN, chuyển ngưỡng | 2.672 / 64 | 2.682 / 119 | 2.669 / 36 | 2.678 / 92 |
| ViT, chuyển ngưỡng | 2.689 / 36 | 2.686 / 107 | 2.680 / 13 | 2.681 / 58 |

Nguồn [`tail.csv`](../results/v3/tail.csv), dòng 10, 12, 22, 24.

**CNN ở ROC.** Giữ ngưỡng 3F, thay điểm làm tăng 10 lượt đúng và 56 lượt sai. Đưa số sai về 45 bằng ngưỡng FPP làm giảm 12 lượt đúng. Nếu đổi ngưỡng trước thì mất 18 lượt đúng, sau đó thay điểm lấy lại 16. Cả hai đường đều cho −2. **ViT ở ROC.** Giữ ngưỡng 3F, FPP đã giảm 1 lượt đúng dù tăng 76 lượt sai. Nâng ngưỡng tiếp mất 8 lượt đúng. Nếu đổi ngưỡng trước thì mất 11 và khi thay điểm lấy lại 2. Trật tự thay đổi ảnh hưởng phép quy phần, do đó chưa thể gán một tỷ lệ nhân quả duy nhất cho ngưỡng.

**Lỗi chuyển sang cặp khác.** Tại 45 lượt sai, CNN thay 27 lượt, ViT thay 29, tức 60,0% và 64,4% ngân sách. Trên mỗi bộ mã hóa, 45 lượt sai của 3F chỉ thuộc 17 cặp danh tính có hướng, còn 45 lượt sai của FPP thuộc 15 cặp. Một cặp danh tính có thể gây nhiều lỗi ở các lần chọn ảnh. Các con số này chưa xác định có bao nhiêu cặp danh tính hoàn toàn mới. Khi chuyển ngưỡng từ 204 người khác, CNN có 59 lượt sai mới và 31 lượt biến mất, ViT có 42 lượt mới và 20 lượt biến mất.

**Bất định.** Tại 45 lượt sai, ΔTAR của FPP so với 3F là −0,074 [−0,846 đến 0,588] điểm phần trăm trên CNN và −0,331 [−0,809 đến 0,257] trên ViT. Khi chuyển ngưỡng, các con số tương ứng là +0,221 [−0,846 đến 0,735] và −0,294 [−0,699 đến 0,257], đồng thời tăng 28 và 22 lượt sai. Cả bốn khoảng 95% đều chứa 0. Điểm ước lượng trên mẫu là bằng chứng về cách các quyết định đổi chỗ, chưa thiết lập FPP có hại hay có lợi trên quần thể.

### Cách tính khoảng và đơn vị lấy mẫu

[Ước lượng ghép cặp](../analysis/transfer_ci.py) dùng 2.000 lần lấy mẫu lại theo danh tính, seed 17304. Với n người và số lần xuất hiện $w_i$ của từng người trong một lần lấy mẫu, mỗi lượt thật nhận trọng số $w_i$. Lượt khác người nhận trọng số $w_iw_j$ với $i\ne j$. Điều kiện này loại cả trường hợp một danh tính được bốc hai lần rồi bị coi là hai người khác nhau. Mẫu số lần lượt là $16n$ và $16(n^2-\sum_i w_i^2)$. Xem [hàm tính ngưỡng và tỷ lệ](../analysis/intervals.py), dòng 11–52.

- Hai phương pháp dùng cùng bộ trọng số. Trên ROC, ngưỡng từng phương pháp được tính lại ngay trên mẫu đánh giá. Khi chuyển ngưỡng, lấy mẫu độc lập từ 204 người hiệu chỉnh và 170 người đánh giá, mỗi lần đều tính lại ngưỡng trên nhóm đầu. Do đó khoảng chuyển ngưỡng bao gồm biến động do chọn lại nhóm hiệu chỉnh.
- Với mục tiêu $1/D$, ngưỡng bằng điểm khác người thứ $\lfloor N_-/D\rfloor+1$ theo thứ tự giảm dần sau nhân trọng số. Chỉ nhận nếu điểm **lớn hơn** ngưỡng. Điểm đồng hạng hoặc lặp do lấy mẫu có thể làm số lỗi dưới ngân sách. Vì thế khoảng chênh FMR của ROC có độ rộng dương ngay cả khi chênh tại mẫu gốc bằng 0.
- Các khoảng lấy phân vị 2,5% và 97,5% của chênh lệch, riêng từng phép so. Giữ cố định 100 người dùng để học và các ảnh của từng người. Không bao gồm biến động khi huấn luyện lại, chọn cách xử lý, chọn ngưỡng mục tiêu, thay ảnh cùng người hay chuyển miền. Số cặp danh tính gây lỗi ít nên chưa thể dựa vào độ phủ danh nghĩa để bảo đảm FMR hiếm.

Khi chuyển ngưỡng, ΔFMR là +60,9 [−116,1 đến +334,7] phần triệu trên CNN và +47,9 [−81,0 đến +260,4] trên ViT. Đây là khoảng của **chênh lệch**, khác với kiểm định từng FMR có dưới 100 phần triệu hay không. Xem [bảng khoảng](../results/v2/transfer_ci.csv), dòng 6–9 và 14–17. Các kết luận về chọn ngưỡng và xác nhận rủi ro được tách riêng trong [kiểm tra thống kê](statistics.md).

## 3. Tín hiệu từ ảnh nghiêng khi phải học qua người khác

**Hồi quy ridge.** Thí nghiệm này học từ 100 người rồi chỉ biến đổi một ảnh đăng ký chính diện cho từng lượt. Khi đánh giá, không có thêm hai ảnh của người mới. Ở 45 lượt sai, so với giữ nguyên ảnh đăng ký, dùng đích nghiêng trên CNN giảm biên 0,006105 và mất ròng 7 lượt thật (sửa 2, mất 9). Trên ViT biên tăng 0,010678 nhưng mất ròng 2 lượt thật (sửa 1, mất 3). Cả 3 lượt bị mất trên ViT vẫn đúng hạng nhất.

Đối chứng trực tiếp cho việc **chọn đích nghiêng** là đổi đích học sang hai ảnh chính diện, giữ nguyên thuật toán, số ảnh và tập người. Ở 45 lượt sai, đổi từ đích chính diện sang đích nghiêng cho −4 lượt đúng trên CNN (3 sửa, 7 mất), hòa trên ViT (1 sửa, 1 mất). Khoảng trong `transfer_ci.csv` của nhánh này chỉ so với nền chưa biến đổi. Không áp dụng khoảng đó cho so sánh hai đích. Xem [hàm học](../analysis/transfer.py), dòng 11–40 và [bảng phân rã](../results/v3/tail.csv), dòng 2–3, 14–15.

**Cùng một ma trận trên hai phía.** [Kế hoạch MPS](../MPS_PLAN.md) chọn so sánh chính giữa đích nghiêng `profile` và đích chính diện `front` ở ngưỡng chuyển. Trong [mã huấn luyện](../analysis/adapter.py), hai epoch đầu dùng ArcFace. Từ epoch 3, hai nhánh thêm vào A3 một hạng kéo cosine với hệ số 0,05. Dùng ma trận đã học cho cả đăng ký và truy vấn. Với truy vấn nghiêng, chênh số nhận đúng lẫn số nhận sai giữa hai đích bằng **0 ở cả sáu tổ hợp bộ mã hóa và seed**, theo cả hai quy tắc ngưỡng. Tổng bằng nhau chưa đủ kết luận từng quyết định giống nhau vì `fixed` và `lost` của [bảng MPS](../results/mps/scores.csv) đều so với nền đóng băng. So với nền đó ở ngưỡng chuyển, số lượt thật của đích nghiêng thay đổi (−6, −6, 0) trên CNN và (−4, −3, −2) trên ViT theo thứ tự seed 42–44.

Tỷ số $\|W_{\mathrm{profile}}-W_{\mathrm{A3}}\|_F/\|W_{\mathrm{profile}}-I\|_F$ chỉ khoảng 0,0574–0,0600% ở sáu tổ hợp. Thay `profile` bằng `joint`, tức thêm ArcFace trên hai ảnh nghiêng, tỷ số đạt 3,48–3,82% ([độ dịch ma trận](../results/mps/shifts.csv)). Cùng hệ số loss tạo ra độ lệch tham số rất khác nhau. Các tỷ số này mô tả vị trí cuối lịch, chưa đo được chất lượng hướng cập nhật hay độ biến thiên từng bước.

## 4. Thử tăng độ lớn gradient theo từng bước

[Phép thử hậu kiểm](../analysis/direction.py), dòng 16–36, giữ gradient nền $g=\nabla_W(L_{\mathrm{ArcFace}}+0{,}05L_{\mathrm{A3}})$. Chỉ trên ma trận $W$, thay $g$ bằng

$$
g'=g+0{,}25\|g\|_F\,d/\max(\|d\|_F,10^{-12}),
\qquad d=\nabla_W L_{\text{thêm}}.
$$

Độ dài thành phần cộng thêm bằng 25% chuẩn gradient nền **trước** khi cắt chuẩn. Chuẩn phụ nhỏ nhất quan sát được ngoài A3 là 0,000962. Có 36–49 trên 60 bước mỗi nhánh bị cắt chuẩn chung cùng đầu phân loại ([nhật ký](../results/direction/steps.csv)). Momentum và góc giữa hai gradient vẫn thay đổi bước cập nhật thực. Ở nhánh `joint` chỉ đưa gradient phụ của ArcFace trên ảnh nghiêng vào $W$, khác thí nghiệm hệ số cố định cập nhật trực tiếp cả đầu phân loại. Nhánh `KL` dùng hiệu A5v2 trừ A3, nhánh `reverse` đổi dấu hiệu đó tại trạng thái hiện thời. Hai quỹ đạo có thể khác trạng thái ngay sau bước đầu.

Bảng dưới ghi chênh số nhận đúng (ΔTA) và số nhận sai (ΔFA) của đích nghiêng qua seed 42, 43, 44, khi áp dụng $W$ ở **cả hai phía**. Các chênh được tính từ tổng cùng seed và cùng quy tắc ngưỡng trong [bảng kết quả](../results/direction/scores.csv).

| Phép so | ΔTA so với đích chính diện | ΔFA tương ứng | ΔTA so với A3 | ΔFA tương ứng |
|---|---:|---:|---:|---:|
| CNN, chuyển ngưỡng | +2, +1, +1 | −1, 0, +4 | +1, −1, −5 | −2, +1, −2 |
| ViT, chuyển ngưỡng | +2, −1, +1 | −4, +2, 0 | +2, 0, +1 | −2, −3, −7 |
| CNN, ROC | +1, +1, −2 | 0, 0, 0 | −3, −1, −2 | 0, 0, 0 |
| ViT, ROC | +1, +2, +3 | 0, 0, 0 | +1, +2, +3 | 0, 0, 0 |

**Điểm đáng kiểm tra lại là ViT.** Ở ROC, đích nghiêng hơn đích chính diện 1–3 lượt nhận đúng dù cosine thật trung bình thấp hơn 0,000714 khi lấy trung bình ba seed. So với A3, đích nghiêng cũng ít hơn 2–7 lượt sai ở ngưỡng chuyển mà không giảm số nhận đúng. Tuy nhiên, so với bộ mã hóa đóng băng, lợi thế ở ROC chỉ còn (0, +1, +1). Ở ngưỡng chuyển có ít hơn (2, 3, 1) lượt nhận đúng và ít hơn (15, 7, 3) lượt nhận sai. Chưa xác lập cải thiện đồng thời trên cả hai tiêu chí so với nền. Cả ba seed dùng lại 170 người.

Cần phân biệt hai phía vì $\cos(Wx,Wy)$ chỉ phụ thuộc $W^\top W$ khi hai ảnh sau ánh xạ khác 0. Một phép quay trực giao chung không đổi điểm. Với $\cos(Wx,y)$ hoặc $\cos(x,Wy)$, ngay cả phép quay cũng có thể đổi quyết định. Trên ViT ở ROC, lợi thế (+1, +2, +3) so với đích chính diện trở thành (0, 0, 0) khi chỉ biến đổi đăng ký và (0, −1, +1) khi chỉ biến đổi truy vấn. Các cấu hình một phía có ích để kiểm tra cơ chế và cần được báo riêng.

## 5. Quyết định nghiên cứu và kiểm tra lại

Ưu tiên kiểm tra **thông tin thật của hai ảnh bổ sung** trên hai phiên chụp tách biệt trước khi kết luận về khả năng truyền thông tin qua mô hình. Đăng ký trước một phương pháp, một bộ mã hóa chính, hai cách chọn ảnh cùng chi phí và một FMR mục tiêu. Chốt ngưỡng mỗi phương pháp trên người hiệu chỉnh. Trên người đánh giá mới, báo cả ΔTAR, FMR tuyệt đối, chênh FMR và số người mất lượt đúng. Đặt trước mức tăng tối thiểu và điều kiện chấp nhận rủi ro. Dùng ROC cùng ngân sách để giải thích kết quả. Nếu mục tiêu là học từ người khác, cần so với đích chính diện cùng lượng dữ liệu và với nền đóng băng để tách tác dụng của việc chọn góc khỏi tác dụng của việc huấn luyện. Không chọn nhánh theo kết quả cao nhất của bảng hậu kiểm.

**Phạm vi đối chiếu.** Phân tích này đọc mã và CSV tổng hợp. Đã đối chiếu 24 dòng `tail.csv` với 72 dòng [bảng gốc](../results/v2/transfer.csv) và 16 ước lượng điểm có khoảng. Các tổng sửa trừ mất, lỗi mới trừ lỗi cũ, ngưỡng và bốn phần đóng góp khớp. Các cột chéo cùng số lượt còn đứng hạng nhất được kiểm tra thuật toán trên dữ liệu mô phỏng. Bảng gốc không chứa điểm từng lượt để xác minh độc lập các ô này. Trong 252 dòng `direction/scores.csv`, tổng và chênh so với A3 khớp, đồng thời các ngưỡng, TA và FA của A3 hai phía khớp với lần chạy MPS hệ số cố định.

- [Kiểm thử phân rã](../tests/test_tail.py) bao gồm điểm trùng, đảo dấu giữa biên và quyết định, cặp người lặp và so sánh với đường tính gốc. Một phép đối chiếu riêng với cách nhân bản danh tính trực tiếp cho cùng ngưỡng, TAR và FMR trong 288 trường hợp mô phỏng 16 lượt mỗi người.
- [Kiểm thử chuyển nhánh](../tests/test_branch.py) chạy dữ liệu mô phỏng 100 người trên CPU. Lịch giữ nguyên bộ tối ưu qua 2 epoch A0, 4 epoch A5v2 và 6 epoch A3 khớp chính xác toàn bộ nhật ký 12 epoch và ma trận cuối của nhánh `switch`. Tệp [mã băm kế hoạch](../results/mps_plan.sha256) khớp văn bản hiện tại. Mã băm riêng lẻ không xác minh được thời điểm đăng ký kế hoạch.
- [Đối chiếu CPU và MPS](../results/direction/parity.csv) sau hai epoch khởi động, seed 42, cho sai khác tuyệt đối lớn nhất trên ma trận $1{,}20\times10^{-7}$ sau làm tròn lên. Kiểm tra này chỉ xét một bước cho `KL`, `profile` và `joint`. Đối chiếu riêng trên dữ liệu mô phỏng, tính lại gradient và cập nhật trên CPU cho cả bảy nhánh, sai khác tuyệt đối lớn nhất trên ma trận dưới $6\times10^{-8}$ ở bước đầu tiên sau khởi động.

Chạy kiểm thử mô phỏng từ thư mục chứa `analysis` và `tests` với thư mục gốc kho nghiên cứu trên `PYTHONPATH`.

```sh
PYTHONPATH=../../.. python -B -m pytest -p no:cacheprovider -q tests/test_tail.py tests/test_branch.py
```
