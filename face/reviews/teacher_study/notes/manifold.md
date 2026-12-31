# Phụ lục. Hình học góc nhìn còn cho biết gì sau khi đã biết khuôn mặt trung bình?

**Kết luận cho hướng luận án.** Có tín hiệu góc nhìn lặp lại trong không gian biểu diễn khuôn mặt. Phân tích lại các bảng Pointing’04 cho thấy phần thay đổi chung ở hai phía trái và phải phân biệt cùng người với khác người rõ hơn phần đổi dấu theo chiều quay. Hiệu ứng này xuất hiện cả sau khi đưa vector về không gian tiếp tuyến. Trong khi đó, thí nghiệm cá nhân hóa trên hai ảnh chỉ ước lượng được một tổ hợp của hai thành phần. Với hai góc đối xứng, thí nghiệm này mất hẳn khả năng ước lượng hệ số riêng theo độ lớn góc quay.

Câu hỏi đáng kiểm tra là **phần thay đổi đối xứng còn giúp phân biệt các danh tính dễ nhầm ở phiên chụp mới đến đâu, sau khi đã kiểm soát ảnh chính diện, chất lượng, độ phủ góc và phép biến đổi dùng chung?** Có thể kiểm tra bước đầu bằng bộ mã hóa cố định. Việc dùng diffusion hoặc huấn luyện teacher chỉ hợp lý khi có giá trị tăng thêm so với các đối chứng trực tiếp.

Mọi đường dẫn mã và bảng số liệu dưới đây tính từ thư mục `face/` tại phiên bản `7741fb8`. MBF là MobileFaceNet cố định. A0 trong các thử nghiệm hình học là `A0_frozen`, tách khỏi ba lần huấn luyện A0 ghép cặp với A6 và A7. TA và FA lần lượt là số cặp cùng người được nhận đúng và số cặp khác người bị nhận nhầm. TAR và FAR dùng mẫu số tương ứng. Các phép tính mới từ bảng tổng hợp và ví dụ toán học được phân biệt với kết quả chạy đã lưu.

## 1. Hai đại lượng hình học dễ bị đánh đồng

### Thành phần theo bán kính có sẵn trong hiệu hai bước

Thử nghiệm `studies/motion_sides.py:15–49` chọn ba ảnh trái, gần chính diện và phải, ký hiệu $L,F,R$. Hai nhóm A và B có ảnh riêng. Với các embedding đơn vị và hai bước khác 0, đặt

$$
u=\frac{F-L}{\|F-L\|},\qquad v=\frac{R-F}{\|R-F\|},\qquad b=\frac{u-v}{2}.
$$

Mã kiểm tra đúng đẳng thức giữa hai **cosine trung bình** khi ghép cùng nửa và ghép chéo nửa đường quay. Hiệu này bằng $2b_A^\top b_B$. Từ $1-F^\top L=\|F-L\|^2/2$, suy ra thêm

$$
F^\top b=\frac{\|F-L\|+\|F-R\|}{4}>0.
$$

Vì vậy, $b$ luôn chứa một phần theo chính vector chính diện. Hai phiên có ảnh chính diện tương tự nhau có thể cho hiệu dương qua thành phần này. Nếu viết $b_s=\rho_s F_s+r_s$ với $r_s\perp F_s$, ngoài $\rho_A\rho_B F_A^\top F_B$ còn có hai tích chéo và $r_A^\top r_B$. Chỉ trừ tích hai thành phần theo bán kính đầu tiên vẫn để lại hai tích chéo. Phải chiếu từng vector trước khi so sánh.

Trên 737 nhãn MS1MV2 có đủ bộ ba ở ngưỡng độ lệch 0,10, MBF đo được cosine trung bình 0,07860 khi ghép cùng nửa và −0,03044 khi ghép chéo. Chênh lệch là 0,10904. Độ chính xác khôi phục thứ tự tương ứng là 67,50% và 43,42% (`reviews/motion/sides.csv:26–29`). **Đẳng thức trên áp dụng cho cosine.** Tỷ lệ dự đoán đúng qua dấu còn phụ thuộc phân phối từng điểm. Từ các bảng hiện có chưa thể quy bao nhiêu trong 24,08 điểm phần trăm cho phần theo bán kính.

### Phản ví dụ cho giả thuyết càng khôi phục đúng thứ tự càng xác minh tốt

Cho $J$ là cùng một phép quay 90° trên mỗi cặp tọa độ trong không gian chẵn chiều, $J^\top J=I$ và $J^\top=-J$. Cho $c_i$ là tâm đơn vị của người $i$ và đặt

$$
z_i(t)=\cos(t)c_i+\sin(t)Jc_i.
$$

Đây là một cung tròn lớn trên mặt cầu, có độ cong trắc địa bằng 0. Tham số $t$ là góc trong không gian biểu diễn. Với hai ảnh tại $-\theta,+\theta$, $0<\theta<\pi/2$, trung bình chuẩn hóa $m_i=c_i$ và hiệu chuẩn hóa $d_i=Jc_i$. Nếu quan sát lại chính quy luật ấy, có thể xác định thứ tự hoàn hảo bằng tích vô hướng hai hiệu cùng người. Đồng thời,

$$
d_i^\top d_j=c_i^\top c_j=m_i^\top m_j,\qquad
M+\lambda D=(1+\lambda)M.
$$

Với $\lambda>-1$, thứ hạng và ROC giữ nguyên. Cũng trên ví dụ này, $b_i=\sin(\theta/2)c_i$ và hiệu cosine giữa hai cách ghép là $1-\cos\theta$. Phản ví dụ giải thích vì sao hoàn toàn có thể đo được hình học mà điểm xác minh vẫn dư thừa. Nó không tái tạo mọi quan sát trên MS1MV2, đặc biệt cosine chéo âm.

## 2. Tín hiệu nào còn lại trên tiếp diện?

`studies/pose_turn.py:48–60,104–130` đã lấy log map trên mặt cầu đơn vị tại ảnh chính diện của từng chuỗi Pointing’04, vận chuyển song song đến cùng một cực và chuẩn hóa. Gọi hai hướng **đi ra từ chính diện** đó là $t_+,t_-$. Chúng khác quy ước đi liên tục $L\to F\to R$ ở trên. Phân rã theo phép hoán đổi trái và phải

$$
E=\frac{t_++t_-}{2},\qquad O=\frac{t_+-t_-}{2}.
$$

$E$ giữ nguyên khi đổi bên. $O$ đổi dấu. Vì $t_\pm$ có chuẩn 1, $E^\top O=0$ và $\|E\|^2+\|O\|^2=1$. Trong phản ví dụ trên, $E=0$. Trên dữ liệu, gọi $S$ và $C$ là trung bình tích vô hướng khi ghép hai chuỗi cùng dấu và trái dấu góc quay. Mã lấy đủ cả hai dấu, cả hai thứ tự chuỗi và cùng tập người. Khai triển cho từng cặp rồi lấy trung bình cho phép khôi phục chính xác

$$
\overline{E_A^\top E_B}=\frac{S+C}{2},\qquad
\overline{O_A^\top O_B}=\frac{S-C}{2}.
$$

**Tính mới từ `reviews/manifold/turn/directions.csv:14–25,38–49`.** Mỗi cột dưới đây lấy giá trị cùng người trừ trung bình khác người. Chẳng hạn, ở ±45° trên MBF, phần chẵn là 0,52001 cùng người và 0,07275 khác người. Phần lẻ tương ứng là 0,13616 và 0,01212. Bảng giữ nguyên độ lớn $E,O$ sau phân rã.

| Góc danh định | MBF, Δ chẵn | MBF, Δ lẻ | A0, Δ chẵn | A0, Δ lẻ |
|---|---:|---:|---:|---:|
| ±15° | 0,18905 | 0,16800 | 0,10277 | 0,08705 |
| ±30° | 0,36472 | 0,13720 | 0,15421 | 0,08936 |
| ±45° | 0,44726 | 0,12404 | 0,21667 | 0,08567 |
| ±60° | 0,46066 | 0,12592 | 0,24885 | 0,06362 |
| ±75° | 0,44763 | 0,13128 | 0,22639 | 0,07470 |
| ±90° | 0,45686 | 0,13054 | 0,20514 | 0,06953 |

Cả 12 ô so sánh đều cho Δ chẵn lớn hơn Δ lẻ. Hai đại lượng phụ thuộc nhau, vì hiệu của chúng chính là chênh lệch $C$ giữa cùng và khác người. Đây là cách đọc lại kết quả hiện có. Độ lớn và độ ổn định hướng cùng đóng góp vào tích vô hướng. Không thể suy ra $E$ có **hướng** ổn định hơn nếu chưa tách chuẩn khỏi hướng.

Cả hai bộ mã hóa dùng cùng 15 người. Mỗi người có hai chuỗi, ảnh chính diện của mỗi chuỗi được dùng cho cả hai bên. Cực chung là trung bình chuẩn hóa ảnh chính diện của **cả hai chuỗi**. Phân tích này đã loại thành phần pháp tuyến của từng bước tại $F$, nhưng vẫn có thể chịu ảnh hưởng của ảnh neo, quy trình căn chỉnh, điều kiện ghi hình, phép vận chuyển và quan hệ dùng chung phụ thuộc $F$. Các bảng tổng hợp không cho phép tính khoảng tin cậy ghép cặp theo người cho phân rã mới. Cũng chưa có cơ sở xem $E$ là độ cong nội tại hoặc một đặc trưng giải phẫu.

## 3. Các đối chứng giải thích vì sao lợi ích biến mất

### Khôi phục thứ tự khi biết danh tính và xác minh khi chưa biết danh tính

Trên tập lặp MS1MV2, mỗi nhãn có hai nhóm tám ảnh. Mỗi nhóm chọn cực tiểu và cực đại của độ lệch mũi theo chiều ngang chia cho khoảng cách hai mắt. Chỉ 156/1.999 nhãn có đủ cả hai phía vượt mức ±0,20 trong cả hai nhóm (`studies/motion_templates.py:44–70,87–101`, `reviews/motion/replica/panel.json:52–58`). Thứ tự cần dự đoán là thứ tự của đại lượng đại diện này. Các ảnh trong nhóm có thể được chụp rời rạc.

| Dự đoán thứ tự nhóm B, mỗi nhãn một lần | MBF đúng trên 1.999 | A0 đúng trên 1.999 |
|---|---:|---:|
| Hướng của chính người đó trong A | 1.326 | 1.180 |
| Mô hình chung học trên 500 nhãn | 1.201 | 1.552 |
| Mô hình chung học trên 2.000 nhãn, bậc 1 | 1.289 | 1.756 |
| Kết hợp mô hình 500 nhãn và hướng từ A | 1.388 | 1.563 |

Mô hình chung dùng nhân $(1+m^\top n)^k d^\top e$ trên trung điểm chuẩn hóa và hướng. Với MBF, tham chiếu riêng hơn mô hình 500 nhãn 6,25 điểm phần trăm, khoảng ghép cặp 95% từ +3,45 đến +9,25. So với mô hình 2.000 nhãn, lợi thế còn 1,85 điểm, khoảng từ −0,90 đến +4,85. Phép kết hợp đã chọn hệ số trên tập hiệu chỉnh vượt mô hình 2.000 nhãn 99 lượt đúng, bằng 4,95 điểm. Đây là so sánh thăm dò khác với phép kiểm tra chính. Chưa có cặp dự đoán thô cho so sánh này. Thử nghiệm cần bổ sung là ghép cùng **mô hình 2.000 nhãn** với và không có tham chiếu riêng, trên tập mới và cùng quyền truy cập thông tin tĩnh của A. Trên A0, mô hình chung 2.000 nhãn đã hơn phép kết hợp 193 lượt.

Nguồn gồm `studies/motion_order.py:28–74,95–121`, `reviews/motion/REPLICATION.md:5–20`, `reviews/motion/replica/order.csv:2–10,47–55` và `comparisons.csv:2–7` cùng thư mục.

Khi xác minh, điểm $M$ so sánh trung bình chuẩn hóa của hai nhóm, $D$ so sánh hai hiệu chuẩn hóa. Ở **cùng số FA trên tập đánh giá**, các kết quả MBF như sau.

| Số FA trên 3.994.002 cặp khác người | TA của $M$ | TA của $M+0{,}1D$ | TA của $M+0{,}1\lvert D\rvert$ | Số FA cũ bị thay bằng FA mới khi cộng $0{,}1D$ | TA khi lấy trung bình cả tám ảnh mỗi bên |
|---:|---:|---:|---:|---:|---:|
| 3.994 | 1.993 | 1.993 | 1.993 | 380 | 1.999 |
| 399 | 1.985 | 1.985 | 1.985 | 47 | 1.999 |

Không một cặp cùng người nào đổi quyết định khi cộng $0{,}1D$ ở cả hai mức. Trái lại, lần lượt 9,51% và 11,78% tập FA ban đầu bị thay thế. Ở mức nghiêm ngặt, chỉ còn 14 lỗi cùng người có thể sửa. Khi dùng ngưỡng chuyển từ 500 nhãn khác, phép cộng này đổi TA từ 1.985 thành 1.984 và FA từ 362 thành 361. Ngưỡng mục tiêu 0,01% được hiệu chỉnh với ngân sách chỉ $\lfloor 500\times499\times10^{-4}\rfloor=24$ FA. Hàng trung bình tám ảnh có chi phí mã hóa cao hơn. Xem `studies/motion_study.py:22–33,73–90`, `studies/motion_replica.py:16–44` và `reviews/motion/replica/verification.csv:2–25`.

Hai đối chứng giúp tránh suy diễn từ khả năng nhận dạng bằng hiệu ảnh.

- Trừ dự đoán ridge khỏi hướng làm rank-1 MBF tăng từ 19,90% lên 34,35%. Khi hoán đổi đích huấn luyện, kết quả vẫn là 34,14%. Bản thân dự đoán ridge nhận dạng đạt 98,40% dù sai số bình phương dự đoán hướng là 1,1753, cao hơn dự đoán 0 có sai số 1. Khi khai triển $(d_A-p_A)^\top(d_B-p_B)$, hạng $p_A^\top p_B$ có thể đưa danh tính tĩnh trở lại. Xem `reviews/motion/null_control/summary.csv:2–12` và `studies/motion_templates.py:104–121`.
- Trên CFP, độ tin cậy thấp hơn của bộ phát hiện chọn đúng ảnh nghiêng trong 16.338/17.198 cặp có phép đo. Hai ảnh chính diện xếp ngẫu nhiên vẫn cho rank-1 bằng hiệu ảnh 9,26% trên 447 ứng viên (`reviews/motion/placebo/README.md:9–27`). Dữ liệu này không cô lập tác động của góc quay.

### Vì sao hồi quy hai ảnh không kiểm tra được toàn bộ giả thuyết

Trong `studies/local_model.py:13–18,84–112,169–198`, đặc trưng là $h(p)=(p,|p|)$ sau khi cắt và đổi thang. Với hai ảnh, đặt $\Delta h=h_2-h_1$, $\Delta z=z_2-z_1$. Độ dốc riêng thêm vào ma trận chung $B_0$ có dạng tích ngoài

$$
\Delta B_i=\frac{\Delta h^\top(\Delta z-\Delta h B_0)}
{\|\Delta h\|^2+4\lambda}.
$$

Hạng tối đa bằng 1. Khi hai góc đối xứng, $\Delta |p|=0$, hàng thứ hai của $\Delta B_i$ bằng 0. Khi hai góc cùng dấu, hai cột thiết kế sau khi định tâm trùng nhau hoặc đối nhau. Ridge cho nghiệm duy nhất trong bài toán có phạt, nhưng dữ liệu chỉ cung cấp một hướng độc lập. **Không thể ước lượng tách biệt hai đáp ứng riêng từ hai ảnh và một hệ số chặn tự do.** Điều này cũng giải thích vì sao mô hình trực tiếp với $B_0=0$ chỉ là tổ hợp hai ảnh theo trọng số phụ thuộc góc. Sai số tái tạo tối đa dưới $2{,}9\times10^{-15}$ trong `reviews/local/scores/audit.csv:2–5`.

Trên tập 3.999 nhãn có một ảnh kiểm tra lệch mạnh nhất, chỉ 1.364 ảnh nằm trong khoảng độ lệch của cặp đăng ký. Tại 1.598 FA, MBF nhận đúng 3.869 bằng trung bình hai cực, 3.870 với hiệu chỉnh chung và 3.856 với hiệu chỉnh chung cộng riêng. Phần thay đổi so với trung bình là sửa 2, làm sai 15, chênh TAR −0,325 điểm phần trăm với khoảng 95% từ −0,550 đến −0,100. Ngoài khoảng mất ròng 10/2.635, trong khoảng mất 3/1.364. Phân nhóm theo khoảng chỉ áp dụng cho cặp cùng người. Không có FAR riêng cho hai nhóm trong phép tách này (`reviews/local/scores/verification.csv:8,28,32`, `slices.csv:30–33` và `intervals.csv:3`).

**Năm góc giúp nhận diện hệ số, song chưa giải quyết mục tiêu.** Với Pointing’04, năm góc đăng ký làm hai cột thiết kế độc lập. Nghiệm bình phương tối thiểu vẫn tương đương trọng số ảnh phụ thuộc góc (`studies/local_turn.py:21–33,54–74`). Bên trong khoảng, MBF đạt biên cosine 0,63570 khi dùng mô hình cá nhân, 0,63724 khi nội suy hai ảnh kề. Trên A0, hai phương pháp nhận đúng 94 và 96 trên 120 cặp ở 16 FA. Bên ngoài khoảng, A0 nhận đúng 49 khi ngoại suy, 63 khi chặn ở biên và 62 khi lấy trung bình. Vì vậy, tăng số góc đơn thuần cũng chưa phải đóng góp (`reviews/local/turn/summary.csv:14–21,122–141`).

**Khác phiên và khác nguồn.** Trên MPIIFaceGaze, 15 người có 207 ngày muộn được chấm. Thứ tự đúng trung bình theo người đạt 56,81% với tham chiếu riêng, 49,69% với từng người khác. Độ lệch mũi đồng ý với thứ tự góc ước lượng chỉ 326/424 ngày đủ điều kiện (`reviews/motion/days/results.json:9–23,136–143`). Hiệu chỉnh riêng làm giảm cosine cùng người ở 11/15 người với MBF và 12/15 với A0 (`reviews/local/days/README.md:3–20`). Trên Pointing’04, ngay cả tham chiếu người khác cũng cho 81,67% đúng cùng nửa và 25,95% ghép chéo khi bằng độ lớn góc. Mô hình MS1MV2 dự đoán thứ tự toàn khoảng đạt 80% với MBF. Trong `studies/motion_transfer.py:21–45`, sáu góc truy vấn được lặp lại cho sáu góc tham chiếu. Cột mô hình chung không dùng góc tham chiếu nên 36 ô chỉ chứa sáu đánh giá khác nhau cho cột này (`reviews/motion/transfer.csv:2–73`).

## 4. Từ đường đi có trật tự đến quyết định xác minh

### Hạn chế các cung không hợp lý chủ yếu làm giảm điểm của người dễ nhầm

FEI có 10 vị trí theo thứ tự quay, thiếu số đo góc vật lý chính xác. Từ 45 góc giữa mọi cặp vị trí, cộng chín góc kề rồi so với $2/10$ lần tổng 45 góc. Hệ số này là xác suất một cặp bất kỳ đứng liền nhau trong hoán vị đều. Trên MBF và A0, đường có thứ tự ngắn hơn kỳ vọng 31,26% và 28,08%. Cả 200 người trên mỗi mô hình có đường ngắn hơn kỳ vọng (`studies/pose_path.py:41–72`, `reviews/manifold/paths/geometry.json:2–10` và `paths_local/geometry.json:2–10`).

Với bốn ảnh đăng ký 1, 4, 7, 10, đường nối ba cung đúng thứ tự có biên trung bình cao nhất trong 12 đường phân biệt đến phép đảo. So với cho phép dùng cả sáu cung từ bốn ảnh, có thể tách trực tiếp thay đổi biên thành hai số hạng.

| Ba cung theo thứ tự trừ cả sáu cung | Δ cosine cùng người | Δ cosine đối thủ mạnh nhất | Δ biên |
|---|---:|---:|---:|
| MBF | −0,000171 | −0,003593 | +0,003422 |
| A0 | −0,000473 | −0,003923 | +0,003451 |

Lấy cực đại trên ít cung hơn làm điểm cả hai phía cùng giảm. Lợi ích ở đây đến từ việc giảm điểm đối thủ nhiều hơn. So với trung bình chuẩn hóa, rank-1 chỉ tăng 0 và 1 lượt trên 1.200 truy vấn. Cả hai cách đều nhận đúng đủ 1.200 cặp cùng người ở ngưỡng xác minh tương ứng. Xếp hạng dùng 200 ứng viên, còn FAR được đánh giá trong từng nhóm 40 người (`studies/pose_path.py:75–90,106–150`, `reviews/manifold/paths/summary.csv:2–6` và `paths_local/summary.csv:2–6`). Phép kiểm tra hợp lý tiếp theo là đo hiệu ứng hạn chế cung trên **đuôi điểm khác người** và tại các ca thật sự đổi quyết định.

### Đường đi qua đúng người vẫn có thể bị từ chối

Trong FEI, H2 dùng một ảnh tham chiếu chung. H3 cần hai ảnh tham chiếu khác nhau vì đồ thị không có khuyên. Gọi $A$ là ma trận trọng số chuẩn hóa nối đầu mút với tham chiếu, $B$ nối các tham chiếu. Hai điểm là các phần tử tương ứng của $AA^\top$ và $ABA^\top$. Bậc tham chiếu chịu ảnh hưởng của cả lô đầu mút (`studies/pose_bridge.py:15–40`). Cùng 400 cặp thật và 15.600 cặp khác người, ngưỡng cho mỗi cấu hình được chọn trên bốn nhóm còn lại ở mục tiêu FAR 1%.

| A0 theo cặp ảnh tham chiếu | H2, TA / FA | H3, TA / FA | Tỷ phần điểm H3 qua hai tham chiếu đúng người, trung bình |
|---|---:|---:|---:|
| Gần chính diện, 5 và 6 | 369 / 162 | 355 / 157 | 96,01% |
| Trung gian, 3 và 8 | 380 / 156 | 344 / 160 | 89,64% |
| Gần nghiêng, 2 và 9 | 386 / 154 | 333 / 157 | 86,06% |
| Cùng phía truy vấn | 383 / 158 | 380 / 160 | 96,04% |
| Khác phía truy vấn | 363 / 156 | 346 / 157 | 92,06% |

Hai hàng cuối dùng thêm thông tin phía của truy vấn. Tại cặp 2 và 9, **cả 400 cặp thật đều có ít nhất một đường đi qua hai ảnh đúng người**. Trong 400 cặp thật, 379 cặp có trên 50% điểm H3 đi qua hai tham chiếu đúng người. Như vậy ít nhất $67-(400-379)=46$ trong 67 cặp bị từ chối vẫn có đa số trọng số nội danh tính. Tương tự, ít nhất $386-333-21=32$ cặp H2 nhận nhưng H3 loại dù H3 có đa số trọng số nội danh tính. Đây là các cận dưới suy ra trực tiếp từ số lượt theo nhóm. Tỷ phần cao không đảm bảo tổng điểm đủ lớn so với đuôi khác người (`reviews/manifold/bridge/summary.csv:12–21`).

Thứ tự hai ảnh trung gian cũng dễ gây ngộ nhận. Khi hai chiều đều tồn tại và cạnh giữa $o,i$ đối xứng, tỷ lệ đóng góp của hai thứ tự nối $a,b$ thỏa

$$
\log\frac{p_{o,i}}{p_{i,o}}=
\frac{(a-b)^\top(o-i)}{\tau}.
$$

Trọng số cạnh giữa và các hệ số bậc triệt tiêu trong **tỷ lệ này**. Mã kiểm tra đẳng thức tại `studies/pose_bridge.py:43–59`. A0 vẫn thích đi qua ảnh ngoài trước trong 380/400 trường hợp khi cả hai ảnh nằm **khác phía** truy vấn. Đây là phép kiểm tra yếu cho giả thuyết đường đi theo chuyển động vật lý. Cạnh giữa vẫn tham gia điểm H3 đầy đủ.

MBF đã nhận đúng 400/400 bằng cosine. Khi giữ ngưỡng H3 đã hiệu chỉnh với ảnh gần chính diện và đổi tham chiếu sang gần nghiêng, FA tăng từ 162 lên 481. Với khoảng cách khuếch tán hai bước, cùng thay đổi làm TA giảm từ 400 xuống 368 và FA giảm từ 157 xuống 94. Hiệu chỉnh lại cho ảnh gần nghiêng cũng chỉ khôi phục 372 TA với 193 FA (`reviews/manifold/fei_graph/summary.csv:11–16,55–58`). Tác động lên phân phối điểm phụ thuộc phương pháp. Muốn quy cho hình học góc nhìn phải giữ cố định hoặc đo riêng ảnh hưởng của lô truy vấn, mật độ và phép chuẩn hóa.

### Chuyển sang CFP

- **Giao thức cặp chính diện–nghiêng.** Cộng số đếm trên ba lần chạy ghép cặp, tại ngưỡng tối ưu accuracy, A6 nhận đúng ít hơn A0 ở cả ba seed. Tổng TA giảm từ 6.177 xuống 5.802, FA giảm từ 3.422 xuống 2.892. Mức tăng accuracy 0,738 điểm phần trăm chính là $(530-375)/21.000$. FAR trung bình tương ứng của A0 và A6 là 32,59% và 27,54%. Ở mức FAR trung bình 1%, TAR là 7,895% và 7,781%. Có 7.000 cặp được chấm ba lần, tạo thành 21.000 lượt phụ thuộc nhau (`studies/pose_pairs.py:9–30,74–92`, `reviews/manifold/study/pairs.csv:5–15`, `reviews/manifold/repeats/arms.csv:5–7`).
- **Đăng ký bốn ảnh tự xây dựng.** Thay hai trong bốn ảnh chính diện bằng hai ảnh nghiêng làm TAR truy vấn nghiêng của MBF tăng từ 97,86% lên 98,58% với trung bình chuẩn hóa. Thay quy tắc tính điểm bằng cung nối hai nhóm trên cùng bốn ảnh đạt 98,46%. Với A0, đổi ảnh đăng ký tăng 5,27 điểm trên truy vấn nghiêng nhưng mất 15,02 điểm trên truy vấn chính diện. Hai mươi lần rút lại dùng chung 447 nhóm ảnh dựng từ nhãn cặp (`reviews/manifold/README.md:39–45`, `reviews/manifold/repeats/summary.csv:2–3,14–15,27,39,47`).
- **Đăng ký hai ảnh tự xây dựng.** Khi so điểm đầy đủ với điểm đã có hệ số điều chỉnh theo độ tương đồng giữa hai ảnh, thêm bình phương hình chiếu trên trục hiệu chỉ sửa 45 và làm sai 196 lượt truy vấn nghiêng ở 19 FA mỗi lần rút (`reviews/local/axis_cfp/summary.csv:23–29`). Đây là trục trực giao với trung bình của hai ảnh. Nó khác đại lượng $b$ dùng ba ảnh tại mục 1.

## 5. Đóng góp khả thi và phép thử có thể bác bỏ nó

**Giả thuyết hẹp.** Khi đã biết ảnh chính diện và một phép biến đổi góc nhìn học trên người khác, hướng của phần chẵn ở phiên A còn dự báo phần chẵn ở phiên B và giảm lỗi xác minh ngoài mẫu so với chỉ dùng độ lớn. Phần chẵn có thể mạnh vì cả hai góc nghiêng đều làm mất cùng một vùng thông tin, vì điều kiện chụp hoặc vì một đáp ứng cá nhân ổn định. Phải so trực tiếp các giải thích này.

1. **Phân tích lại bằng dữ liệu sẵn có.** Nếu có lại embedding riêng, dùng đúng bộ ba MS1MV2 trên hai nhóm độc lập ảnh, rồi lặp trên Pointing’04. Báo riêng phần theo bán kính, phần tiếp tuyến, $\|E\|$, $\|O\|$, tích vô hướng và cosine đã chuẩn hóa từng thành phần. Khi chuẩn gần 0, công bố số trường hợp hướng không xác định. So với phép hoán đổi người có độ lệch, chất lượng và khoảng cách hai đầu tương tự. Giữ ổn định cách vận chuyển bằng một cực cố định từ tập huấn luyện. Thử nhiều cực đã định trước để phát hiện phụ thuộc hệ tọa độ. Không suy diễn phiên chụp từ một phép chia ngẫu nhiên.
2. **Đối chứng ảnh chính diện và quy luật chung.** Dùng hai ảnh chính diện độc lập trong một phiên để mỗi bước có một ảnh neo riêng, hoặc so với cặp bước có cùng tư thế. Giữ nguyên số ảnh ở tất cả nhánh. So sánh mô hình dự đoán $E_B$ từ tâm tĩnh, chất lượng và tư thế với chính mô hình đó khi thêm $E_A$, rồi khi chỉ thêm $\|E_A\|$. Bắt buộc có đối chứng giữ chuẩn và thay hướng với người phù hợp. Chấm sai số dự đoán trực tiếp trên B trước khi đánh giá nhận dạng bằng phần dư.
3. **Lặp qua phiên và thiết bị.** Với dữ liệu có quyền sử dụng, có thể thử [Multi-PIE, Gross và cộng sự, 2010](https://pmc.ncbi.nlm.nih.gov/articles/PMC2873597/), có [337 người, 15 góc nhìn và tối đa bốn phiên](https://www.cs.cmu.edu/afs/cs/project/PIE/MultiPie/Multi-Pie/Home.html). Chọn rõ tập con có đủ phiên, ánh sáng và biểu cảm tương đương. Do camera thay đổi theo góc trong thiết kế này, cần lặp trên thiết bị khác hoặc một camera với đầu người quay. Tách người để huấn luyện, hiệu chỉnh và đánh giá. Kiểm tra thêm một góc giữa chưa dùng để ước lượng đáp ứng. Không dùng tập 15 người để kết luận FAR thấp.
4. **Đo đúng lợi ích cho người dùng.** Chọn trước bài toán nhiều ảnh ở cả hai phía hay một ảnh truy vấn. Với một ảnh truy vấn, chỉ ước lượng đáp ứng cá nhân ở phía đăng ký. Xếp cùng bảng trung bình chuẩn hóa, trung bình có trọng số theo chất lượng, nội suy hai góc kề, biến đổi chung phụ thuộc embedding, biến thể giữ chuẩn và biến thể đầy đủ. Giữ nguyên ảnh, thông tin góc và chi phí. Báo TA, FA, sửa đúng, làm sai, tỷ lệ thay thế FA, hiệu ứng riêng từng phía và ngoài khoảng. Dùng ngưỡng cố định từ tập hiệu chỉnh khác người, kèm ROC ở cùng ngân sách FA. Lấy mẫu lại theo người, giữ các phiên cùng nhau và ước lượng lại ngưỡng trên từng mẫu hiệu chỉnh. Chỉ báo FAR thấp khi đủ số trường hợp phân biệt được các phương pháp ở mức đó.
5. **Điều kiện để đưa diffusion vào.** Với đồ thị có các góc lân cận, so sánh ba cung hợp lý với những đồ thị cùng số cạnh đã tráo quan hệ góc, H2 và phép nội suy trực tiếp. Tách đồ thị tham chiếu cố định khỏi đồ thị có cả lô truy vấn. Đo giá trị tăng thêm sau khi mô hình đối chứng đã thấy các cosine đầu mút, độ phủ, chất lượng và bậc đỉnh. Nếu chỉ giảm điểm đối thủ tương tự cách bỏ cung không hợp lý, ưu tiên quy tắc đơn giản hơn. Nếu có lợi ích xác minh qua phiên độc lập và vượt cả đối chứng giữ chuẩn, mới kiểm tra khả năng truyền tín hiệu đó cho bộ mã hóa một ảnh. Khi đó teacher có thể xem nhiều ảnh có góc biết trước, còn student chỉ xem dữ liệu cho phép lúc suy luận. Đánh giá riêng chênh lệch student so với huấn luyện cùng ảnh, cùng nhãn, cùng lấy mẫu và bỏ nhánh teacher.

**Điểm dừng.** Nếu chỉ khôi phục thứ tự tốt hơn, giới hạn kết luận ở hình học biểu diễn. Nếu cải thiện dự báo qua phiên nhưng không giảm lỗi so với quy tắc dùng cùng ảnh và cùng FAR, đóng góp phù hợp là xác định điều kiện khiến thông tin tư thế trở nên dư thừa. Cả hai kết quả đều không đủ để tuyên bố teacher mới cải thiện xác minh.

## 6. Công trình gần nhất và giới hạn của nhận định về tính mới

Tra cứu có mục tiêu ngày 31/12/2026 UTC trên web và tìm kiếm tài liệu arXiv, với các cụm `face recognition view manifold identity`, `view-symmetric representations yaw`, `equivariant mapping face recognition pose`, `face recognition tangent space parallel transport`, `2026 multi-frame tilt-angle face recognition` và `2026 face verification hard negatives`. Đối chiếu bài gốc, chương trình hội nghị hoặc trang nhà xuất bản. Đây là tổng quan chọn lọc. Chưa thể xác nhận quyền ưu tiên của giả thuyết đề xuất.

| Công trình và tình trạng | Ý nghĩa với thiết kế |
|---|---|
| Gao và Tian, [Multi-view face recognition based on tensor subspace analysis and view manifold modeling](https://nlpr.ia.ac.cn/2009papers/kz/gk5.pdf), *Neurocomputing*, 2009. Zhu và cộng sự, [Multi-View Perceptron](https://proceedings.neurips.cc/paper_files/paper/2014/hash/39945d578f616735572174bf5e8f155d-Abstract.html), NIPS 2014. | Tách biểu diễn danh tính và góc nhìn, kể cả mô hình phi tuyến của góc nhìn, đã có tiền lệ. |
| Hassner và cộng sự, [Pooling Faces](https://arxiv.org/abs/1607.01450), CVPR Workshop on Biometrics 2016. [Learning from Less](https://www.mdpi.com/1424-8220/26/21/6937), *Sensors*, 2026. | Chia nhóm theo chất lượng và tư thế khi đăng ký, hoặc cân bằng góc khi huấn luyện, có thể đem lại lợi ích riêng. Phải kiểm soát thay đổi mẫu trước khi quy cho hình học. |
| Cao và cộng sự, [Pose-Robust Face Recognition via Deep Residual Equivariant Mapping](https://openaccess.thecvf.com/content_cvpr_2018/papers/Cao_Pose-Robust_Face_Recognition_CVPR_2018_paper.pdf#page=3), CVPR 2018. Stanishev và cộng sự, [Pose-Invariant Face Recognition via Feature-Space Pose Frontalization](https://arxiv.org/pdf/2505.16412), [ICIP 2025, bài 1607](https://cmsworkshops.com/ICIP2025/view_paper.php?PaperNum=1607). | Phép biến đổi chung dùng chính đặc trưng khuôn mặt vẫn có thể cho hiệu chỉnh khác nhau giữa các cá nhân. Một vector dịch chuyển hằng là đối chứng yếu. |
| Xun Zhu và cộng sự, [View-symmetric representations of faces in human and artificial neural networks](https://doi.org/10.1016/j.neuropsychologia.2024.109061), *Neuropsychologia*, số tháng 1/2025. Leroy và cộng sự, [Attributes Shape the Embedding Space of Face Recognition Models](https://proceedings.mlr.press/v267/leroy25a.html), ICML 2025. | Đáp ứng đối xứng theo yaw mạnh hơn ở cùng danh tính đã được quan sát. Cấu trúc hình học còn liên quan đến thuộc tính ảnh. Cần đo giá trị có điều kiện qua phiên độc lập. |
| [Test-Time Augmentation for Pose-invariant Face Recognition](https://ieeexplore.ieee.org/abstract/document/11099389), IEEE FG 2025. Song và cộng sự, [An angle-guided bidirectional feature transformation network for multi-frame tilt-angle face recognition](https://doi.org/10.1016/j.eswa.2026.132190), *Expert Systems with Applications*, 2026. | Đã có phương pháp tạo góc khớp ở lúc suy luận và biến đổi đặc trưng nhiều khung theo góc. Mô hình đa ảnh cần công khai số ảnh và khâu sinh ảnh. Đối chiếu bài Song ở mức tóm tắt của nhà xuất bản. |
| [RCF-Face](https://www.mdpi.com/2079-9292/15/12/2497), *Electronics*, 2026. Wu và cộng sự, [Goldilocks Test Sets for Face Verification](https://openaccess.thecvf.com/content/CVPR2026/papers/Wu_Goldilocks_Test_Sets_for_Face_Verification_CVPR_2026_paper.pdf#page=1), CVPR 2026. | Tách nhiễu và kiểm soát đuôi khác người trong huấn luyện cũng như xây dựng tập đánh giá có người giống nhau đều có tiền lệ. Tập ca khó phải tách khỏi ước lượng FAR trên phân phối tự nhiên. |
| Leung và cộng sự, [Beyond Invariance](https://arxiv.org/abs/2612.45388), bản thảo arXiv ngày 28/12/2026. | Đối chiếu khái niệm bất biến và đẳng biến trong thị giác đa góc. Bài nghiên cứu tác vụ hình học tổng quát, chưa cho bằng chứng về xác minh khuôn mặt. |

Hai trạng thái xuất bản trong `reviews/manifold/literature.md:13–17` cần cập nhật khi lập thư mục tài liệu. Stanishev và cộng sự có tên trong chương trình ICIP 2025. Leroy và cộng sự đã có bài trong kỷ yếu ICML 2025.

## 7. Phạm vi kiểm tra độc lập

- Đã cộng lại 170 dòng theo fold của hai thí nghiệm đường FEI thành 34 dòng tổng hợp, 100 dòng đường đi H2/H3 thành 20 dòng, 630 dòng hiệu chỉnh đồ thị thành 126 dòng và 960 dòng rút lại CFP thành 48 dòng. Đã tính lại độ dài từ các góc trung bình, kiểm tra 12 trung bình theo seed, 90 tỷ lệ thứ tự, 72 tổ hợp chuyển góc, 264 dòng quyết định xác minh và 326 dòng đối chứng phần dư. Đã đối chiếu 1.120 dòng rút lại ở thử nghiệm trục CFP với 56 dòng tổng hợp. Không thấy sai khác trong các phép đối chiếu nêu trên.
- Từ gốc kho, chạy `python -B -m pytest -q -p no:cacheprovider face/tests/test_{pose,motion,local}_*.py` với `OMP_NUM_THREADS=1` và `OPENBLAS_NUM_THREADS=1`. Kết quả 170 kiểm thử đạt. Trên dữ liệu tổng hợp NumPy, seed 8723, 100 tâm 512 chiều, cặp góc đối xứng từ 0,15 đến 0,85 radian, sai số tuyệt đối lớn nhất giữa hai ma trận $D$ và $M$ là $4{,}45\times10^{-16}$ khi làm tròn lên. Chuẩn lớn nhất của $E$ dưới $1{,}04\times10^{-15}$. Cũng đã đối chiếu công thức khôi phục $E,O$ với phép tính trực tiếp trên dữ liệu mô phỏng qua `pose_turn.analyze` ở sáu góc, sai số dưới $10^{-12}$.
- Các kiểm tra này dùng mã, bảng tổng hợp và tensor mô phỏng. Kho không kèm dữ liệu ảnh, embedding hay trọng số riêng. Không chạy lại trích xuất, huấn luyện GPU hoặc thí nghiệm trên phiên chụp mới.
