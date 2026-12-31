# Khi nào hai ảnh đăng ký giúp xác minh và khi nào chúng làm tăng chấp nhận sai?

**Kết quả chắc nhất là mức tăng nhỏ trên MS1MV2 khi dùng một ngưỡng chung cho mỗi phương pháp.** Với 12.796 lượt chấp nhận sai, công thức đầy đủ nhận đúng thêm 79 trong 32.000 lượt. Riêng nhóm có hai ảnh đăng ký ít giống nhau nhất tăng 102 lượt đúng và 2.426 lượt sai. Trong nhóm này, ngưỡng của công thức mới buộc mọi trường hợp đã được phương pháp cũ chấp nhận phải tiếp tục được chấp nhận. Với ảnh nghiêng CFP, mức thưởng cho việc khớp mạnh một ảnh đăng ký lại làm giảm khả năng xác minh ở mức FAR thấp.

Câu hỏi có giá trị nghiên cứu là **có thể dự đoán trước khi nào mức chênh giữa hai điểm khớp sẽ giúp phân biệt người thật với người khác ngay sát ngưỡng quyết định hay không?** Cần tách riêng tác động của cách chọn ảnh, hiệu chuẩn theo hồ sơ và xếp hạng các truy vấn trong cùng một hồ sơ. Kết quả hiện có chưa xác lập một đa tạp tư thế riêng cho từng người.

Phạm vi là [kho mã tại 7741fb8](https://github.com/dathuynh1108/diffusion-researchs/tree/7741fb8ec7dd2406cbb14daf4178d6f85c94385b/face). Đường dẫn dưới đây tính từ `face/`. TA và FA lần lượt là số lượt chấp nhận đúng và sai. TAR và FAR là tỷ lệ trên các phép so sánh cùng nhãn và khác nhãn. Đơn vị đpt là điểm phần trăm.

## 1. Hai ảnh được chọn thế nào và công thức nhìn thấy gì?

Trên MS1MV2, mỗi nhãn có 16 ảnh. Trong tám ảnh đầu, chọn hai ảnh có trị tuyệt đối của độ lệch mũi nhỏ nhất và lớn nhất trong các phát hiện SCRFD đạt 0,5. Hai độ lớn phải khác nhau. Đây là chỉ báo hình học trên ảnh. Tám ảnh sau tạo tám truy vấn riêng, kể cả khi phát hiện thất bại. Phương án `random` lấy hai ảnh hợp lệ đầu tiên theo thứ tự có sẵn. Đợt kiểm tra mới có 4.000 nhãn, 64.000 ảnh, không trùng RGB chính xác với 192.000 ảnh trước. Điều này chưa loại trừ ảnh gần trùng xuyên nhãn, cùng người dưới nhãn khác hoặc giao với dữ liệu tiền huấn luyện. Xem `studies/axis_model.py:25–44`, `studies/local_model.py:28–47`, `studies/axis_panel.py:24–43` và `reviews/robust/audit/metadata.json:8–41`.

Với hai vectơ đơn vị đăng ký $a,b$ và truy vấn đơn vị $q$, đặt $x=q^\top a$, $y=q^\top b$, $C=a^\top b$. Khi $-1<C<1$,

$$
M=\frac{x+y}{\sqrt{2+2C}}, \qquad D=\frac{x-y}{\sqrt{2(1-C)}},\qquad
S=M-0{,}1C,\qquad F=S+D^2 .
$$

Mã dùng $q$ chiếu lên hai hướng trực giao $\operatorname{unit}(a+b)$ và $\operatorname{unit}(a-b)$. $M$ là cosine với tâm đã chuẩn hóa. Trung bình trực tiếp hai cosine là $RM$ với $R=\sqrt{(1+C)/2}$. $D^2$ chỉ giữ mức chênh, bỏ dấu cho biết ảnh nào khớp hơn. Hệ số trong $F$ được làm tròn từ hồi quy logistic trên 2.000 nhãn đầu. Khi chia cho hệ số của $M$, các hệ số của $D^2$ và $C$ là 0,91069 và −0,10325. Mô hình khớp tất cả các cặp, không tối ưu riêng vùng FAR $10^{-4}$. Quy tắc đã qua thăm dò trước hai đợt kiểm tra sau. Xem `reviews/local/AXIS_PLAN.md:3–12`, `reviews/local/axis/metadata.json:51–72`, `studies/axis_model.py:88–126` và `studies/axis_audit.py:44–63`.

**Giới hạn thông tin.** Ba số $x,y,C$ xác định ma trận Gram của bộ ba. Hai bộ ba có cùng Gram liên hệ qua một phép đẳng cự trên không gian sinh bởi các vectơ. Do đó mọi điểm bất biến với phép quay và phản xạ chung đều biểu diễn được từ ba số này. Khi còn bất biến với việc đổi $a,b$, bộ $M,C,D^2$ cũng đủ vì có thể khôi phục tổng và trị tuyệt đối của hiệu hai cosine. Nếu ánh sáng và tư thế tạo ra cùng bộ ba, công thức không tách được chúng. Muốn kiểm tra tính riêng của đáp ứng theo tư thế, cần thêm phép đo tư thế, hướng chung học trên người khác hoặc ảnh ở phiên độc lập.

## 2. Kết quả nào đã lặp lại?

Quy tắc ROC sắp xếp các cặp khác nhãn, đặt ngưỡng ở điểm đầu tiên bị loại và chỉ nhận khi điểm lớn hơn ngưỡng. Số FA là $\lfloor 10^{-4}\times4\,000\times3\,999\times8\rfloor=12\,796$. Hai so sánh chính đã được ghi ở `reviews/robust/PLAN.md:5–15` trước khi công bố bảng mới. Lấy mẫu lại theo nhãn giữ cả hồ sơ và tám truy vấn, dùng trọng số tích cho hai đầu của lượt khác nhãn. Có 4.000 lần lấy mẫu, khoảng hai phía 97,5% cho từng so sánh chính theo Bonferroni. Xem `studies/axis_intervals.py:67–87,102–153` và `studies/axis_audit.py:142–191`.

| So sánh trên MobileFaceNet | Sửa được / mất đi | TA tăng ròng | Chênh TAR, đpt | Khoảng bootstrap, đpt |
|---|---:|---:|---:|---:|
| $S$ so với $M$ | 80 / 27 | +53 | +0,166 | [0,088, 0,247] ở 97,5% |
| $F$ so với $S$ | 47 / 21 | +26 | +0,081 | [0,025, 0,159] ở 97,5% |
| $F$ so với $M$ | 112 / 33 | +79 | +0,247 | [0,172, 0,347] ở 95% |

Đợt trước có 3.999 nhãn hợp lệ. Chênh $F-S$ chỉ +14 TA, khoảng 95% [−0,013, +0,103] đpt. Đợt mới củng cố bằng chứng cho số hạng bình phương trong giao thức gộp của một nguồn. Với bộ mã hóa A0 yếu hơn, $F$ giảm từ 852 xuống 809 TA so với $M$ ở đợt mới. Trên MPIIFaceGaze, MobileFaceNet đúng 414/414 ở cả bốn phương pháp với 57/5.796 FA, chỉ 15 người. Kết quả này ít sức phân biệt ở FAR thấp. Xem `reviews/local/axis/paired.csv:2–4`, `reviews/robust/audit/paired.csv:2–7`, `reviews/robust/audit/decisions.csv:2–19,26–31` và `reviews/robust/days/README.md:7–20`.

Cùng ảnh và cùng 12.796 FA, trung bình hai cosine đạt 31.039 TA, $M$ đạt 31.220, chuẩn hóa Z đạt 31.227, PSDA đạt 31.249, đường thẳng đặc trưng gần nhất đạt 31.267, $S$ đạt 31.273, Z kết hợp hiệu chỉnh theo $C$ đạt 31.275 và $F$ đạt 31.299. Các hiệu số $F$ so với đường thẳng (+32) và PSDA (+50) được chọn phân tích sau khi đã biết số đếm. Xem `reviews/robust/prior/decisions.csv:2–6`, `reviews/robust/prior/README.md:21–31` và `studies/axis_prior.py:50–107`.

## 3. Vì sao nhóm có hai ảnh ít giống nhau nhất không mất lượt đúng nào?

Từ `reviews/robust/audit/decisions.csv:4,8,12`, ba ngưỡng ROC là $\tau_M=0{,}283379$, $\tau_S=0{,}240386$ và $\tau_F=0{,}247486$. Viết lại điều kiện chấp nhận,

$$
F>\tau_F \iff M>\tau_F+0{,}1C-D^2.
$$

Nếu $C\le(\tau_M-\tau_F)/0{,}1=0{,}358923$, mọi trường hợp đã vượt $\tau_M$ đều vượt ngưỡng mới, dù $D^2=0$. Giá trị $C$ lớn nhất trong nhóm 20% thấp nhất chỉ là **0,351021**. Ngưỡng hiệu dụng giảm ít nhất 0,000790 trên toàn nhóm. Tương tự, mốc cho $S$ là 0,429923. Bởi vậy số lượt mất bằng 0 ở nhóm này là hệ quả toán học của ngưỡng quan sát được. Số lượt tăng cụ thể phụ thuộc dữ liệu. Quan hệ bao hàm áp dụng cả với người khác. Xem `reviews/robust/audit/risk.csv:7–11,17–21,27–31`.

| Chính sách | TA toàn bộ | FA toàn bộ | TA nhóm thấp nhất | FA nhóm thấp nhất |
|---|---:|---:|---:|---:|
| ROC gộp, $M$ | 31.220 | 12.796 | 6.051 | 2.223 |
| ROC gộp, $S$ | 31.273 | 12.796 | 6.129 | 4.553 |
| ROC gộp, $M+D^2$ | 31.261 | 12.796 | 6.093 | 2.342 |
| ROC gộp, $F$ | 31.299 | 12.796 | 6.153 | 4.649 |
| ROC giữ số FA của $M$ từng nhóm, $F$ | 31.266 | 12.796 | 6.097 | 2.223 |
| Chuyển ngưỡng gộp, $M$ | 31.207 | 12.198 | 6.543 | 2.303 |
| Chuyển ngưỡng gộp, $M+D^2$ | 31.258 | 12.300 | 6.587 | 2.425 |
| Chuyển ngưỡng gộp, $F$ | 31.299 | 12.711 | 6.649 | 4.896 |
| Chuyển năm ngưỡng, $F$ | 31.262 | 12.332 | 6.591 | 2.366 |

Nguồn tính lại là `reviews/robust/budget/groups.csv:2–81`. Năm nhóm ROC chia theo $C$ của **hồ sơ được đối chiếu**, mỗi nhóm 800 hồ sơ. Khi chuyển cả ranh giới nhóm và ngưỡng từ 2.000 nhãn hiệu chuẩn, nhóm đầu có 863 hồ sơ. Không so trực tiếp số đếm của nhóm giữa hai cách chia. Ba điểm cần phân biệt như sau.

- **Ngưỡng chung.** FAR nhóm đầu tăng từ 86,86 lên 181,65 trên một triệu so sánh khác nhãn, trong khi bốn nhóm khác gộp lại mất 23 TA. Riêng $S$ đã nâng số FA từ 2.223 lên 4.553. Vì từng phương pháp được đặt ngưỡng riêng, các chênh lệch giữa các nhánh không phải đóng góp nhân quả cộng được.
- **Ngưỡng theo nhóm.** Khi giữ số FA quan sát của $M$ trong từng nhóm, $S$, $M+D^2$, $F$ lần lượt tăng 20, 38, 46 TA. Đây là kiểm tra hậu nghiệm. Mã giữ ngưỡng chung của $M$ nhưng chọn điểm âm bị loại đầu tiên riêng từng nhóm cho đối chứng. Ngay cả một phép đổi thang đơn điệu cũng có thể thu thêm lượt đúng trong khoảng trống giữa hai điểm âm. Muốn đo riêng thay đổi thứ tự, cần đặt lại cả ngưỡng $M$ cùng thủ tục. Khi chuyển năm ngưỡng, $F$ tăng 55 TA với **134 FA thêm**. Nhóm 2 và 3 còn 109,32 và 101,58 FA trên một triệu. Giữ phân bổ lỗi của $M$ khác với áp trần 100 cho từng nhóm. Xem `studies/axis_budget.py:62–90,134–173` và `reviews/robust/budget/intervals.csv:2–19`. Các khoảng trong tệp này chỉ áp dụng cho ROC theo nhóm.
- **Ngưỡng riêng từng hồ sơ.** $S$ cộng một hằng số trong mỗi cột nên thứ tự truy vấn giữ nguyên. Khi cho phép ba FA mỗi hồ sơ, $M$ và $S$ cùng 31.253 TA, $F$ đạt 31.274. Tăng 21 TA tương ứng +0,066 đpt, khoảng 95% [−0,019, +0,144]. Tổng FA là 12.000. Đây là phép chẩn đoán dùng nhãn đánh giá. Xem `reviews/robust/audit/conditional.csv:2–4` và `reviews/robust/audit/within.json:2–17`.

**Sai hồ sơ khi đăng ký** là vấn đề riêng. Khi cố ý thay ngẫu nhiên một ảnh bằng ảnh nhãn khác trên đợt trước, $F$ nhận 29.305/31.992 truy vấn chủ hồ sơ và 29.410/31.992 truy vấn của người bị gán nhầm. Có 2.034/3.999 hồ sơ nhận cả tám truy vấn của cả hai người, so với 467 ở $M$. Khi vai trò chủ hồ sơ bị ẩn và quy trình hoán đổi đối xứng, chỉ quan sát hai ảnh thiếu căn cứ để xác định ai là chủ. Thử nghiệm không ước lượng tần suất lỗi ngoài thực tế. Xem `studies/axis_mix.py:21–75` và `reviews/robust/mix/summary.csv:2–13`, `reviews/robust/mix/joint.csv:2–10`.

## 4. Điều gì xảy ra với truy vấn nghiêng trên CFP?

Giao thức riêng này rút lại ảnh 20 lần trên cùng 447 thành phần danh tính suy ra từ nhãn cặp. Mỗi lượt dành riêng hai truy vấn, một chính diện và một nghiêng, trước khi chọn ảnh đăng ký. Với từng vai trò và từng lần rút, ngưỡng ROC cho phép 19 FA trên 199.362 lượt khác nhãn, tương ứng FAR quan sát 0,00953%. Đây không phải điểm trên giao thức cặp CFP-FP chuẩn. Các lần rút dùng lại người và ảnh. Xem `studies/local_cfp.py:21–30,82–109,168–204` và `studies/axis_cfp.py:15–27,50–68`.

**Tách tác động của điểm và ngưỡng trên truy vấn nghiêng.** Cộng 20 lần từ `reviews/robust/profile/draws.csv:2–81` theo `studies/axis_profile.py:21–65` cho kết quả sau.

| FA cho phép mỗi lần | $M$, TA / FA | $S$, TA / FA | $F$ giữ ngưỡng của $S$, TA / FA | $F$ đặt lại ngưỡng, TA / FA |
|---|---:|---:|---:|---:|
| 199 | 8.484 / 3.980 | 8.501 / 3.980 | 8.559 / 5.768 | 8.497 / 3.980 |
| 19 | 7.928 / 380 | 7.925 / 380 | 8.057 / 720 | 7.774 / 380 |

Ở mức nghiêm ngặt, cộng $D^2$ làm tăng 132 TA và 340 FA tại ngưỡng cũ. Khôi phục số FA buộc ngưỡng tăng trung bình 0,01781, làm mất 283 TA so với giữ ngưỡng cũ. So với $S$, kết quả cuối là sửa 45, mất 196, giảm ròng 151 TA. Cả 107 FA mới thay thế 107 FA cũ đều khớp tốt hơn với ảnh đăng ký nghiêng. Trong số 45 lượt đúng được sửa, chỉ 21 khớp tốt hơn với ảnh nghiêng. 107 lượt sai mới gồm 75 cặp thành phần có thứ tự. Loại lần lượt từng thành phần và tính lại hai ngưỡng, chênh lệch vẫn từ −155 đến −136 TA. Xem `reviews/robust/profile/events.csv:10–17`, `reviews/robust/profile/concentration.csv:30–35` và `reviews/robust/profile/deletion.csv:10–17`.

Các lượt mới vượt ngưỡng tất nhiên thiên về $D^2$ lớn. Để giảm thiên lệch chọn này, chỉ xét dải $\lvert S-\tau_S\rvert\le0{,}01$, với ngưỡng học trên 215 thành phần rồi đo trên 232 thành phần còn lại và đảo vai. So sánh khác nhãn nằm trong cùng nửa đánh giá. Bảng tính từ tổng `bonus_sum` và `profile_closer` chia cho tổng `count` theo từng loại trong `reviews/robust/profile/bands.csv:2–81`. Xem `studies/axis_profile.py:68–87,206–238`.

| FAR mục tiêu | Số lượt cùng / khác nhãn | Trung bình $D^2$ cùng / khác nhãn | Khớp ảnh nghiêng hơn, cùng nhãn | Khớp ảnh nghiêng hơn, khác nhãn |
|---|---:|---:|---:|---:|
| $10^{-3}$ | 111 / 1.451 | 0,01175 / 0,00874 | 55/111 (49,5%) | 1.081/1.451 (74,5%) |
| $10^{-4}$ | 292 / 176 | 0,00977 / 0,01409 | 160/292 (54,8%) | 139/176 (79,0%) |

Trên toàn bộ cặp, trung bình $D^2$ của người cùng nhãn cao hơn, 0,01480 so với 0,00430. **Thứ tự đảo chiều gần ngưỡng nghiêm ngặt.** Dấu của $x-y$ khi biết vai trò hai ảnh cũng mang thông tin mô tả ngay trước khi xét thay đổi quyết định. Dữ liệu gộp chưa cho biết phần thông tin nào còn lại sau khi khớp đồng thời $M,C,\lvert D\rvert$, chất lượng và góc nhìn. Chỉ bốn hoặc năm FA đặt mỗi ngưỡng hiệu chuẩn chéo. Khi chuyển ngưỡng, $S$ đạt 7.929 TA / 234 FA và $F$ đạt 7.776 TA / 239 FA trên 8.940 lượt cùng nhãn và 1.992.040 lượt khác nhãn.

### Chọn ảnh và chấm điểm là hai can thiệp khác nhau

| Hai ảnh đăng ký, quy tắc | TA chính diện | TA nghiêng |
|---|---:|---:|
| Một chính diện, một nghiêng, $M$ | 8.854 | **7.928** |
| Cùng hai ảnh, $F$ | 8.877 | 7.774 |
| Cùng hai ảnh, ưu tiên 60% ảnh cùng vai trò với truy vấn | 8.861 | 7.748 |
| Hai chính diện, $M$ | **8.905** | 7.899 |
| Hai nghiêng, $M$ | 8.255 | 7.560 |

Cùng 8.940 lượt mỗi cột và 19 FA mỗi lần, trung bình hai ảnh chính diện vượt $F$ dùng một ảnh mỗi loại ở cả hai cột, thêm 28 và 125 TA. Ghép theo số lần rút, cách này thắng / hòa / thua $F$ lần lượt 14/4/2 và 14/1/5. Dùng $M$ với một ảnh mỗi loại vẫn hơn hai chính diện 29 TA khi truy vấn nghiêng. Cần giữ nguyên ảnh để so công thức, rồi kiểm tra riêng chính sách chọn ảnh khi ngân sách lưu trữ bằng nhau. Ngay cả khi biết vai trò truy vấn, ưu tiên ảnh cùng vai trò theo tỷ lệ 60/40 vẫn mất 180 TA nghiêng so với $M$. Xem `reviews/local/cfp/summary.csv:16–25,64–73`, `reviews/local/axis_cfp/summary.csv:9–15,23–29` và `studies/local_cfp.py:52–79,194–204`.

Giảm trọng số bình phương xuống 0,5 còn mất 91 TA so với $S$. Dùng phương sai $(x-y)^2/4$ còn mất 52 TA. Trên mặt phẳng hai hướng, $\cos\theta+\beta\sin^2\theta$ có cực đại tại $\cos\theta=1/(2\beta)$ khi $\beta>1/2$. Việc mất TA vẫn xảy ra ở $\beta=1/2$, nên tính chất cực đại lệch tâm này chỉ là một rủi ro hình học. Góc $\theta$ nằm trong không gian đặc trưng, không phải góc quay đầu. Xem `reviews/robust/shape/summary.csv:12–16` và `reviews/robust/shape/README.md:9–20,43–50`.

## 5. Tại sao trung bình sát ngưỡng có ý nghĩa?

Xét điểm $S_\beta=S+\beta Z$, $Z=D^2$ hoặc một hiệu chỉnh bất kỳ cố định trước. Gọi $G$ và $I$ là phân bố cùng và khác người, $t_\beta$ thỏa $P_I(S_\beta>t_\beta)=\alpha$, $t=t_0$. Giả sử mật độ đủ trơn để lấy đạo hàm dưới tích phân, kỳ vọng hữu hạn và $f_I(t)>0$. Với mỗi lớp $k$, đặt $\mu_k(t)=E_k[Z\mid S=t]$. Đạo hàm của xác suất vượt ngưỡng tại $\beta=0$ là

$$
\left.\frac{dP_k(S+\beta Z>t_\beta)}{d\beta}\right|_0
=\int (z-t'_0) f_k(t,z)\,dz
=f_k(t)\big[\mu_k(t)-t'_0\big].
$$

Vế trái bằng 0 với lớp $I$, nên $t'_0=\mu_I(t)$. Đây là trường hợp của đạo hàm phân vị trong [Tasche, *Conditional Expectation as Quantile Derivative*, bản thảo 2001](https://arxiv.org/abs/math/0104190). Thay vào lớp $G$ thu được

$$
\boxed{\mathrm{TAR}'(0)=f_G(t)\left[\mu_G(t)-\mu_I(t)\right].}
$$

Đẳng thức giải thích vì sao cùng một số hạng có thể giúp ở FAR này và hại ở FAR khác. Dải hữu hạn trên CFP cho chênh trung bình −0,00432 ở $10^{-4}$ và +0,00301 ở $10^{-3}$. Đây chỉ là chỉ báo cục bộ. Ở mức thứ hai, dù chênh dải dương, dùng $\beta=1$ vẫn mất 4 TA. Đạo hàm áp dụng cho phân bố trơn tại một điểm, trong khi ROC thực nghiệm là hàm bậc thang và thay đổi từ 0 tới 1 có thể lớn. Cần kiểm tra riêng các bước nhỏ đã định trước, độ rộng dải, sai số do lấy mẫu theo người và mức thay đổi cuối cùng.

Với nhóm điều kiện $u$ quan sát được khi so khớp, có thể thử $Z=w(u)\{D^2-E_I[D^2\mid S=t,u]\}$. Nếu ước lượng đúng, đạo hàm FAR từng nhóm tại ngưỡng cố định $t$ bằng 0. Điều này chỉ giữ FAR từng nhóm ở mức xuất phát đến bậc một. Dịch miền, sai số ước lượng và bước hữu hạn đều có thể phá vỡ tính chất đó. Nếu dùng ngưỡng riêng $t_u$, phải tính kỳ vọng tại chính $t_u$. Một hướng kiểm chứng là so cách làm trơn trên đồ thị các điều kiện với hồi quy trơn cùng đầu vào và cùng dữ liệu. Lợi ích của đồ thị cần được đo riêng.

## 6. Công trình gần nhất và đối chứng cần vượt

Tra cứu web và toàn văn arXiv đến 31/12/2026 theo các cụm `template aggregation face set pose quality fusion`, `target adaptive pooling`, `client specific score calibration`, `softmax template fusion`, `face verification quality-aware score fixed threshold`, `face recognizability 2025 2026` và `quantile derivatives conditional expectation`. Kiểm tra phương pháp từ bài gốc, trang hội nghị hoặc trang tác giả. Đây là rà soát có chủ đích. Một công thức không trùng khít trong các nguồn dưới đây chưa đủ để khẳng định tính mới.

| Công trình và tình trạng | Hàm ý cho thiết kế hai ảnh |
|---|---|
| Li & Lu, [*Face Recognition Using the Nearest Feature Line Method*](https://www.dsp.utoronto.ca/juwei/Publication/IEEE_NN.pdf), IEEE TNN 1999 | Âm bình phương khoảng cách đến đường thẳng qua hai ảnh bằng $2RM+D^2-R^2-1$. Vì $R^2=(1+C)/2$, số hạng bình phương và hiệu chỉnh âm theo $C$ đã có tiền lệ hình học. |
| Tistarelli & Poh, [*Customizing Biometric Authentication Systems via Discriminative Score Calibration*](https://projet.liris.cnrs.fr/imagine/pub/proceedings/CVPR2012/data/papers/339_P3A-28.pdf#page=1), CVPR 2012 | Học hiệu chuẩn theo người từ thống kê điểm. Với hai ảnh, so sánh giữ lại từng ảnh đều cho $C$. Z đơn thuần trong kho chỉ là một đối chứng hẹp. |
| Masi và cộng sự, [*Do We Really Need to Collect Millions of Faces for Effective Face Recognition?*](https://talhassner.github.io/home/projects/augmented_faces/Masietal_ECCV2016.pdf#page=9), ECCV 2016, công thức 2–3 | Gộp mềm các điểm cặp theo hàm mũ. Bài gốc lấy trung bình 21 mức từ 0 đến 20. Với hai điểm, phần hiệu chỉnh bậc hai liên hệ trực tiếp với $D^2$ như khai triển dưới đây. |
| Hassner và cộng sự, [*Pooling Faces: Template based Face Recognition with Pooled Face Images*](https://openaccess.thecvf.com/content_cvpr_2016_workshops/w4/papers/Hassner_Pooling_Faces_Template_CVPR_2016_paper.pdf), CVPR Workshops 2016. Masi và cộng sự, [*Pose-Aware Face Recognition in the Wild*](https://www.cv-foundation.org/openaccess/content_cvpr_2016/papers/Masi_Pose-Aware_Face_Recognition_CVPR_2016_paper.pdf), CVPR 2016 | Phân nhóm theo tư thế và chất lượng, hoặc kết hợp mô hình chuyên về từng góc. Chọn ảnh theo độ lệch mũi tự nó khó tạo đóng góp mới. |
| [*Template adaptation for face verification and identification*](https://doi.org/10.1016/j.imavis.2018.09.002), Image and Vision Computing 2018. Sankaran và cộng sự, [*TADPool: Target Adaptive Pooling for Set Based Face Recognition*](https://researchconnect.buffalo.edu/en/publications/tadpool-target-adaptive-pooling-for-set-based-face-recognition/), FG 2021 | SVM riêng từng hồ sơ với tập âm độc lập và gộp đặc trưng phụ thuộc mẫu đối diện là hai họ đối chứng đã có. Cần tính riêng chi phí tập âm và chi phí theo truy vấn. |
| McCurrie và cộng sự, [*Modeling Score Distributions and Continuous Covariates: A Bayesian Approach*](https://arxiv.org/abs/2009.09583), [IJCB 2020](https://www.wjscheirer.com/projects/unconstrained-face/) | Mô hình hóa phân bố cùng và khác người có điều kiện theo biến liên tục. Đối chứng tự nhiên cho phân nhóm cứng là hồi quy trơn theo điều kiện. |
| Brümmer và cộng sự, [*Probabilistic Spherical Discriminant Analysis: An Alternative to PLDA for length-normalized embeddings*](https://www.fit.vut.cz/research/group/speech/public/publi/2022/brummer_interspeech2022_probabilistic.pdf), Interspeech 2022 | Bài gốc về tiếng nói. Phiên bản trong kho dùng hướng tiềm ẩn đều và độ tập trung chung, chỉ cần $M,C$. Có thể kiểm tra thiếu hụt do giả định hai ảnh tin cậy như nhau. |
| Terhörst và cộng sự, [*QMagFace: Simple and Accurate Quality-Aware Face Recognition*](https://openaccess.thecvf.com/content/WACV2023/papers/Terhorst_QMagFace_Simple_and_Accurate_Quality-Aware_Face_Recognition_WACV_2023_paper.pdf#page=4), WACV 2023 | Chất lượng của MagFace gắn với độ dài vectơ trước chuẩn hóa. Kho kiểm tra độ dài xấp xỉ 1 khi lưu (`studies/motion_data.py:250–259`). Dùng lại chuẩn của các vectơ này không tái lập QMagFace. |
| [*FaceCoresetNet: Differentiable Coresets for Face Set Recognition*](https://ojs.aaai.org/index.php/AAAI/article/download/28276/28543), AAAI 2024. [*ProxyFusion: Face Feature Aggregation Through Sparse Experts*](https://papers.neurips.cc/paper_files/paper/2024/hash/81f554467f27759e88de14ba2fbafb47-Abstract-Conference.html), NeurIPS 2024 | Học chọn tập nhỏ cân bằng chất lượng và đa dạng, hoặc học gộp trên đặc trưng có sẵn. Phân biệt bài toán chọn hai ảnh từ tám ứng viên với chấm đúng hai ảnh cố định. |
| Atzori và cộng sự, [*ViT-FIQA: Assessing Face Image Quality using Vision Transformers*](https://openaccess.thecvf.com/content/ICCV2025W/CV4BIOM/papers/Atzori_ViT-FIQA_Assessing_Face_Image_Quality_using_Vision_Transformers_ICCVW_2025_paper.pdf), ICCV Workshops 2025 | Một ước lượng độ hữu ích theo ảnh độc lập với độ tin cậy phát hiện. Cần ảnh gốc hoặc kết quả đo chất lượng riêng. |
| Tu và cộng sự, [*TransFIRA: Transfer Learning for Face Image Recognizability Assessment*](https://transfira.github.io/), FG 2026, [bản thảo 2025](https://arxiv.org/abs/2510.06353). [*TransFIRA+: Transfer Learning for Biometric Recognizability Assessment*](https://arxiv.org/abs/2611.23442), bản thảo tháng 11/2026 | Dự đoán khả năng nhận diện gắn với bộ mã hóa để lọc và gán trọng số. Nếu loại một hoặc cả hai ảnh, cần báo tỷ lệ hồ sơ không sử dụng được và TAR trên tất cả lượt. |
| Phuangpan & Visutsak, [*Quality-Aware Score Adaptation with a Fixed Operating Threshold for 1:1 Face Verification Under Low-Resolution Conditions: A SurvFace Protocol-Based Empirical Study*](https://www.mdpi.com/2411-5134/11/6/141), Inventions, tháng 12/2026 | Hồi quy logistic đối xứng trên đặc trưng cặp có chênh chất lượng, với ngưỡng khóa riêng trên tập phát triển. Bài toán hai ảnh đăng ký và một truy vấn cần thêm đối chứng cho quan hệ giữa từng đầu mút và truy vấn. |

**Tiền lệ gộp mềm.** Đặt $\bar s=(x+y)/2=RM$, $\delta=(x-y)/2$. Với hai điểm cosine, phép gộp của Masi tại hệ số $\lambda$ là

$$
\frac{xe^{\lambda x}+ye^{\lambda y}}{e^{\lambda x}+e^{\lambda y}}
=\bar s+\delta\tanh(\lambda\delta)
=\bar s+\lambda\frac{1-C}{2}D^2+O(\delta^4).
$$

Khai triển cuối đúng khi $\delta$ nhỏ và $\lambda$ cố định. Công thức $F$ dùng tâm chuẩn hóa và hệ số khác. Tuy nhiên, việc thưởng cho mức chênh hai điểm đã có tiền lệ. Một đối chứng đặc biệt gọn là thay $D^2$ trong $F$ bằng $\delta\tanh(\lambda\delta)$ rồi học hệ số và hiệu chỉnh theo $C$ trên cùng tập phát triển. Đối chứng này khác bản gốc của Masi, cần báo riêng.

## 7. Thử nghiệm có thể bác bỏ giả thuyết

**Giả thuyết.** Sau khi đã điều chỉnh theo ba cosine và độ tin cậy của từng ảnh, mối liên hệ giữa ảnh được khớp mạnh hơn với tư thế, chất lượng của truy vấn vẫn dự báo được khi nào nên giảm trọng số của chênh lệch hai điểm gần ngưỡng. Cách kiểm tra khả thi gồm các bước sau.

1. **Đối chứng chỉ có ba cosine.** Học hồi quy logistic có điều chuẩn với các hàm spline của $M,C,D^2$ và tương tác đôi. Cho phép mức thưởng thay đổi theo $C$ và $M$. Chọn độ phức tạp trên nhãn phát triển tách biệt. So với $M,S,M+D^2,F$, đường thẳng, PSDA và gộp mềm. Vì $F$ là trường hợp con, chỉ vượt $M$ là tiêu chí quá yếu.
2. **Đối chứng chất lượng và tư thế.** Giữ cố định ảnh và bộ mã hóa. Thêm chất lượng truy vấn, trung bình và chênh lệch tuyệt đối chất lượng hai ảnh, độ gần góc của từng ảnh với truy vấn, dấu hiệu đo thất bại. Sau đó thử riêng tương tác $H=(x-y)(h_a-h_b)$ với $h$ lần lượt là chất lượng từng ảnh hoặc âm khoảng cách góc tới truy vấn. Đổi trật tự hai ảnh làm cả hai hiệu đổi dấu nên $H$ bất biến. Tráo ngẫu nhiên liên kết giữa điểm và siêu dữ liệu hai ảnh trong từng hồ sơ là đối chứng âm. Có 8.293/8.940 lượt cùng nhãn nghiêng có đủ ba phép phát hiện hợp lệ (`reviews/local/cfp/coverage.csv:2–41`). Loại âm thầm phần còn lại có thể đổi độ khó.
3. **Đối chứng cơ chế.** So hồi quy trơn dùng toàn bộ cặp với phương pháp dự báo dấu ở vùng ngưỡng trên đúng các biến đầu vào. Nếu dùng khuếch tán, cần thêm mô hình không có cạnh, hồi quy trơn và đồ thị tráo cạnh. Xem [phân tích hiệu chỉnh theo điều kiện](independent.md). Lợi ích biến mất sau khi bổ sung tương tác $H$ sẽ ủng hộ giải thích bằng chất lượng và vai trò ảnh.
4. **Khóa phép thử.** Dùng ba tập danh tính tách biệt cho học, hiệu chuẩn và đánh giá. Chọn trước FAR, mức tăng TAR có ý nghĩa và biên tăng FAR chấp nhận được cho toàn bộ và nhóm rủi ro. Dùng ngưỡng chuyển cho câu hỏi vận hành, so ROC cùng FA để chẩn đoán, rồi đo lại với cùng thủ tục đặt ngưỡng từng hồ sơ. Báo khoảng ghép cặp theo người, chi phí đo thêm, độ phủ và độ nhạy khi chọn ảnh. Cần một nguồn độc lập, một bộ mã hóa mạnh thứ hai và đánh giá riêng ảnh nghiêng. CFP hiện tại đã tham gia hình thành giả thuyết. Nếu chỉ tăng khi chuyển lỗi giữa nhóm hoặc khi chọn lại ngưỡng trên tập đánh giá, chưa đủ bằng chứng cho cải thiện trong từng hồ sơ.

**Phạm vi xác minh.** Đã cộng lại 30 dòng quyết định, 60 dòng rủi ro, 80 dòng theo nhóm, 80 dòng theo lượt và 80 dòng theo dải của CFP. Đã đối chiếu TAR và FAR của 1.920 dòng ở `reviews/local/cfp/draws.csv` và 1.120 dòng ở `reviews/local/axis_cfp/draws.csv` với 96 và 56 dòng tổng hợp. Từ gốc kho, `python -B -m pytest -q -p no:cacheprovider face/tests/test_axis*.py` đạt **62/62**. Không có ảnh riêng, ma trận điểm, bộ nhớ đệm đặc trưng hay trọng số để tái trích xuất và chạy lại bootstrap. Các khoảng được đọc từ tệp công bố. Phần đạo hàm, khai triển và đối chứng đề xuất là phân tích bổ sung, chưa phải kết quả huấn luyện.
