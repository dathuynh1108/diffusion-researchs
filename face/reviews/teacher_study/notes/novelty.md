# Khi nào nhiều bước khuếch tán có giá trị riêng?

**Câu hỏi có thể bảo vệ được** là liệu cấu trúc liên kết giữa các điều kiện chụp có giúp ước lượng rủi ro xác minh cho một điều kiện ít dữ liệu, sau khi đã giữ cố định thông tin một bước, số ảnh đăng ký và mức độ làm trơn. Cần phân biệt câu hỏi này với hai quan sát dễ có hơn là ảnh cùng người có xu hướng đồng thuận và có thể dùng gradient của ảnh nghiêng để điều chỉnh một embedding chính diện.

## 1. Ba giới hạn đối với tính mới của teacher

**Chiếu lên tiếp diện có thể giữ lại nhiễu của chính ảnh mốc.** Với ảnh chính diện đơn vị $x$, hai ảnh nghiêng $a,b$ và $P_x=I-xx^\top$, hệ số co trong `analysis/pose_policy.py:26–53` có dạng chính xác

$$
p=a^\top b-(a^\top x)(b^\top x),\qquad
\lambda=\frac{[4p]_+}{2+2a^\top b-(a^\top x+b^\top x)^2}.
$$

Đặt $\lambda=0$ khi mẫu số bằng 0. Hệ số được xác định bởi ba cosine đăng ký. Dưới giả thuyết không có hiệu ứng tư thế, giả sử $a,b,x$ độc lập khi biết người $i$, cùng kỳ vọng $\mu_i$. Khi đó $\mathbb E[p\mid x,i]=\|P_x\mu_i\|^2$, có thể dương đơn thuần vì mốc $x$ nhiễu. Hệ số vẫn có thể hữu ích để giảm nhiễu, nhưng giá trị dương chưa nhận diện được thay đổi do tư thế.

Một phép kiểm dùng thêm hai ảnh chính diện độc lập $f_1,f_2$ chỉ trên tập nghiên cứu. Đặt $r_s=P_x(a_s-f_1)$, $r'_t=P_x(b_t-f_2)$ với $s,t\in\{-1,+1\}$ là phía quay mặt. Giả sử các ảnh dùng để tính hai phần dư độc lập có điều kiện theo người và mốc, lấy từ các phiên khác nhau, với kỳ vọng ảnh thẳng $\mu_F$ và kỳ vọng ảnh nghiêng $\mu_F+\delta_e+s\delta_o$. Khi cân bằng hai phía, gọi $C_{=}$ và $C_{\ne}$ là kỳ vọng tích vô hướng $r_s^\top r'_t$ khi cùng và khác phía. Khi đó

$$
\frac{C_{=}+C_{\ne}}{2}=\|P_x\delta_e\|^2,\qquad
\frac{C_{=}-C_{\ne}}{2}=\|P_x\delta_o\|^2.
$$

Các kỳ vọng trên lấy tại cùng $x,i$. Như vậy đồng thuận giữa ảnh trái và phải có thể **phạt** một thành phần đổi dấu lặp lại tốt. Cần trừ thêm xu thế chung học từ người khác trước khi quy phần còn lại cho từng người. Phiên chụp hoặc camera trùng có thể vi phạm giả định độc lập. Phép kiểm này bổ sung cho đối chứng đổi mốc và thay bằng ảnh chính diện trong `analysis/side.py:108–136`.

**Hai thí nghiệm đang truyền hai đích khác nhau.** `analysis/witness.py:27–42,60–65,77–88` dùng trung bình chưa chuẩn hóa của hai ảnh nghiêng chọn cân bằng trái/phải rồi khớp chuẩn RMS toàn lô. Mỗi người ngầm được nhân với $\|(a+b)/2\|=\sqrt{(1+a^\top b)/2}$. `analysis/adapter.py:42–46` chuẩn hóa riêng tâm từng người và lấy hai vị trí đầu của nhóm ảnh nghiêng. Cần khóa cùng ảnh, cùng nhãn và cùng trạng thái, đổi riêng việc chuẩn hóa tâm rồi mới quy sự suy giảm cho việc chuyển sang tham số chung. Với Jacobian $J=\partial z/\partial\theta$, hai hướng embedding $d,g$ trực giao vẫn có thể cho $d^\top JJ^\top g\ne0$. Để kiểm tra trực giao sau ánh xạ sang tham số theo SGD, hệ số trừ $g$ khỏi $d$ là $d^\top JJ^\top g/(g^\top JJ^\top g)$ khi mẫu số dương. Momentum và cắt chuẩn cần được kiểm tra bằng bước cập nhật thật.

**Đảo chiều teacher cần một đối chứng đại số.** Nếu $S=\mathrm{softmax}(z)$ và giữ cố định đích $Q_\pm=S_0\pm\eta(T-S_0)$ tại $S=S_0$, thì $\nabla_z\mathrm{KL}(Q_\pm\Vert S)=\mp\eta(T-S_0)$. Với cùng $\eta$, đây chính là cặp gradient đối dấu của KL teacher thông thường ở bước đầu. Một điều kiện đủ là $0\le\eta\le1$ và $\eta\le\min_{T_j>S_{0j}}S_{0j}/(T_j-S_{0j})$ để cả hai là xác suất. Nếu khớp riêng KL bằng hai hệ số khác nhau thì độ lớn gradient có thể khác. Giá trị khoa học của đối chứng nằm ở phép đo hậu quả trên người chưa thấy khi thay hướng với cùng độ lớn.

## 2. Hai trường hợp không thể nhận diện đóng góp của đường dài

Với đúng hai ảnh đăng ký nối bằng cạnh trọng số $w$ và Laplacian tổ hợp $L$, đặt $B$ là phép đổi hai vị trí. Khi đó

$$
e^{-tL}=\tfrac{1+e^{-2wt}}2 I+\tfrac{1-e^{-2wt}}2 B .
$$

Mọi thời gian chỉ là một lần trộn với ảnh kia. Nếu thêm probe làm nút thứ ba và mọi cạnh chỉ lấy từ cosine, toàn bộ điểm vẫn là hàm của ba cosine. Cấu trúc áp đặt có thể tiết kiệm mẫu, nhưng không cung cấp biến quan sát mới khi đã biết ba cosine ấy.

Với đồ thị điều kiện là tích Descartes của lưới góc và lưới chất lượng, $L=L_\theta\otimes I+I\otimes L_u$ cho $e^{-tL}=e^{-tL_\theta}\otimes e^{-tL_u}$. Có thể tính đúng cùng ước lượng bằng hai phép làm trơn một chiều liên tiếp, kể cả khi bảng đầu vào có tương tác. Thắng Gaussian cùng phương sai chưa chứng minh có lợi nhờ cạnh liên kết các điều kiện. Đẳng thức áp dụng cho Laplacian tổ hợp có cấu trúc tổng Kronecker. Xem [Oh và cộng sự, *Combinatorial Bayesian Optimization using the Graph Cartesian Product*, NeurIPS 2019, `3](https://proceedings.neurips.cc/paper/2019/file/2cb6b10338a7fc4117a80da24b582060-Paper.pdf).

## 3. Phép kiểm sáu nút giữ nguyên thông tin một bước

Dùng cùng hai ảnh đăng ký mỗi người, không cần tạo đồ thị ảnh của những người khác khi xác minh. Đồ thị chỉ nối **điều kiện chụp probe**. Sáu nút theo thứ tự $v_A,v_B,m_A,m_B,s_A,s_B$ biểu thị hai camera A/B ở ba khoảng yaw cùng phía, chẳng hạn 70°, 50°, 30°. Các mức chỉ minh họa. Cần dữ liệu có camera và góc được kiểm chứng. CFP hiện tại chưa được xác nhận đủ thiết kế này.

1. Ở mỗi camera nối $v$ với $m$, $m$ với $s$. Nối thêm $m_A$ với $m_B$. Mọi cạnh vô hướng có trọng số 1. Đồ thị đối chứng chỉ đổi hai cạnh cuối thành $m_A$–$s_B$ và $m_B$–$s_A$. Hai đồ thị cùng phổ, cùng bậc từng nút, giữ nguyên các cạnh kề hai nút đích $v$ và khoảng yaw của từng cạnh.
2. Giấu nhãn ở hai điều kiện $v$ khi học hiệu chỉnh. Ở mỗi ô điểm cơ sở $b$ đã khóa trước, ước lượng tần suất $f_y(b,j)$ theo từng điều kiện $j$ và loại cặp $y$ cùng hoặc khác người. Lấy số người và số quan sát cân bằng ở hai nút nguồn trong từng loại cặp. Dùng cùng hệ số làm trơn đếm và cùng mốc gộp cho hai đích bị giấu. Áp $H=e^{-L}$ riêng cho hai bảng rồi lấy log tỷ số của hai tần suất đã làm trơn. Chia người giữa học, hiệu chuẩn và thử. Chỉ chọn một ngưỡng chung bằng tập hiệu chuẩn riêng. Nếu muốn đánh giá chuyển sang điều kiện hoàn toàn chưa thấy, loại cả $v$ khỏi tập hiệu chuẩn.
3. Với $t=1$, hàng của $H$ tại $v_A$ là $(0{,}494407,0{,}031164,0{,}235324,0{,}081413,0{,}126528,0{,}031164)$. Đổi cạnh chỉ hoán vị hai hệ số cuối. Bình phương chuẩn hàng cùng bằng 0,324396. Trên từng bảng trước khi lấy log, **hiệu giữa đồ thị gốc và đối chứng** tại $v_A$ bằng $0{,}095364[f_y(b,s_A)-f_y(b,s_B)]$. Tại $v_B$ hiệu đảo dấu. Mọi bộ lọc $aI+bL$ đều cho cùng kết quả giữa hai đồ thị ở hai nút đích. Tác động mới bắt đầu ở số hạng $t^2L^2/2$ khi khai triển theo thời gian. Các số trên được kiểm tra bằng phân rã đối xứng FP64, sai lệch cực đại khi hoán vị là $3{,}06\times10^{-16}$. Cùng chuẩn hàng chỉ bảo đảm cùng phương sai cho nhiễu độc lập đồng phương sai.
4. **Đối chứng mạnh nhất** là mô hình trực tiếp trộn dữ liệu hai camera theo góc với trọng số học từ tập phát triển. Trên sáu nút này, chỉ một hệ số nhân chênh lệch nguồn đã mô phỏng đúng phần thay đổi do đổi cạnh. Cần so thêm làm trơn một bước, Gaussian khớp mức làm trơn, hồi quy có tương tác góc × camera và hiệu chuẩn chỉ từ chất lượng. Giữ cùng thông tin và ngân sách chọn tham số. Chấm theo người mới và phiên khác. Báo TAR, FMR thực từng camera, số lỗi mới và lỗi được sửa. Hiệu chuẩn đơn điệu riêng từng camera chỉ có thể phân bổ lại lỗi giữa các camera nếu giữ thứ tự trong camera.
5. **Cách bác bỏ.** Nếu xáo cạnh không làm giảm chất lượng dự báo trong biên thực tiễn đã đặt hoặc mô hình trộn trực tiếp đạt tương đương với đủ độ chính xác thống kê, dừng tuyên bố về giá trị riêng của nhiều bước. Nếu đồ thị gốc tốt hơn, cần lặp ở cặp camera hoặc mức yaw khác với trọng số đã khóa. Phép thử sáu nút xác định đường nào truyền tín hiệu. Lợi ích chuyển sang cấu hình khác là cơ sở để tiếp tục nghiên cứu quy tắc trên đồ thị.

## 4. Những tiền lệ thu hẹp tuyên bố mới

- **Học liên góc và chiếu gradient.** [Stanishev và cộng sự, *Pose-Invariant Face Recognition via Feature-Space Pose Frontalization*, ICIP 2025](https://cmsworkshops.com/ICIP2025/view_paper.php?PaperNum=1607) đã học [phần dư giữa đặc trưng nghiêng và chính diện](https://arxiv.org/abs/2505.16412). [Hayder và cộng sự, *DTO-KD*, ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/e546ce4230c15bc422a500bb47b341ea-Abstract-Conference.html) đã dùng phép chiếu để xử lý xung đột và sự lấn át giữa gradient nhiệm vụ và chưng cất. [*Anti-Shortcut Distillation via Temporal Negative Knowledge Transfer*, BMVC 2026](https://www.bmva.org/bmvc/2026/proceedings/papers/paper_01170.html) đã dùng đặc trưng teacher giai đoạn sớm làm ví dụ âm. Hai bài sau là tiền lệ phương pháp chung, không xác nhận hiệu quả liên góc trong xác minh.
- **Hiệu chuẩn theo nhóm thưa.** [Kei và cộng sự, *Hierarchical Calibration via Graph Regularization*, bản thảo arXiv ngày 10/12/2026](https://arxiv.org/abs/2612.17083) đã chia sẻ thông tin giữa nhóm ít dữ liệu qua đồ thị, dùng hàm hiệu chuẩn từng nút và xây dựng cận hữu hạn mẫu. Bài nghiên cứu dữ liệu tin tức và quảng cáo. [Brown và Russell, *Adaptive Calibration for Fair and Performant Facial Recognition*, bản thảo arXiv 2026](https://arxiv.org/abs/2606.04469) đã hiệu chuẩn có điều kiện theo vị trí trong không gian đặc trưng khuôn mặt. [*Decision-Threshold Transferability and Robustness in Masked Face Verification*, Sensors 2026](https://pmc.ncbi.nlm.nih.gov/articles/PMC13808054/pdf/) kiểm tra cả chuyển ngưỡng, độ nhạy chia người và hiệu chuẩn cùng điều kiện.
- **Phạm vi mới có thể khảo sát** là phép đổi cạnh bảo toàn thông tin một bước trên cùng các giao dịch, kết hợp đánh giá phân bổ lỗi ở ngưỡng chung sang điều kiện chụp chưa dùng để học. Các đẳng thức trên là hệ quả đại số. Chưa xác lập tính tiên phong hoặc đo được lợi ích trên ảnh thật.

Tra cứu có mục tiêu ngày 31/12/2026 UTC qua kỷ yếu ICIP, ICLR, BMVC, NeurIPS, kho PMC và arXiv với các cụm “cross-pose face recognition distillation”, “knowledge distillation gradient projection”, “negative teacher”, “graph regularized calibration sparse groups”, “face verification threshold transferability” và “Cartesian product diffusion kernel”. Các đường dẫn mã lấy gốc ở thư mục báo cáo này.

## 5. Bổ đề độc lập cho rủi ro xác minh khi nhận hai hạng đầu

Kết quả sau bổ sung cho [phân tích về tập hiệu chuẩn](risk_limits.md). **$k=2$ là số hạng được nhận, $p=2$ là bậc moment**. Hai con số này có vai trò khác nhau. Kết quả không khẳng định công thức tổng quát cho $k,p$ bất kỳ.

Giả sử hàm điểm từng cặp được cố định độc lập với dữ liệu hiệu chuẩn và thử. Thiết kế chữ nhật dùng hai dãy i.i.d. độc lập gồm $m,n$ người mỗi phía. Thiết kế đối xứng dùng $m$ người i.i.d. cùng luật, điểm đối xứng và chỉ đếm cặp không thứ tự khác người. Mỗi giao dịch thêm hai người mới độc lập theo đúng luật tương ứng. Quy tắc nhận dựa trên hạng $1+\#\{\text{điểm đối chứng}\ge\text{điểm thử}\}$ trong tập tăng cường, kể cả cạnh đi tới hai đầu thử. Đặt $R_k(C)$ là xác suất nhận nhầm trên giao dịch mới khi biết tập hiệu chuẩn $C$.

Đặt $B_p=[\binom{m+p}{p}\binom{n+p}{p}]^{-1}$ cho hình chữ nhật và $B_p=\binom{m+2p}{2p}^{-1}$ cho trường hợp đối xứng. Khi đó

$$
\boxed{\mathbb E_C[R_2(C)^2]\le 3B_2.}
$$

**Đưa về bài toán đếm.** Rút hai giao dịch độc lập cùng dùng $C$. Mỗi giao dịch bỏ cả hai đầu của giao dịch kia khi chấm. Trên đồ thị lớn, gọi mỗi cặp người có thể chấm là một cạnh. Hai cạnh *tương thích* nếu không chung đầu. Mỗi cạnh chọn hai cạnh tương thích có điểm cao nhất. Một bộ hai giao dịch cùng được nhận khi và chỉ khi hai cạnh **chọn nhau** trong trường hợp không hòa. Phá hòa theo thứ tự cố định chỉ có thể tăng số bộ hợp lệ so với quy tắc bảo thủ. Có $2\binom{m+2}{2}\binom{n+2}{2}$ bộ hai cạnh khả dĩ ở hình chữ nhật và $3\binom{m+4}{4}$ bộ ở trường hợp đối xứng. Tính trao đổi sau khi rút độc lập giúp các cách đặt hai giao dịch đồng xác suất. Chỉ cần chặn số bộ chọn nhau lần lượt bởi 6 và 9.

**Quy tắc rút gọn.** Hai cạnh đứng đầu đóng góp tối đa 4 bộ có ít nhất một cạnh trong nhóm này, giảm còn 3 nếu chúng tương thích vì bộ chung bị đếm hai lần. Khi bỏ hai cạnh đầu, mỗi cạnh còn lại có số lượt chọn bằng số cạnh đầu mà nó chạm, tức 0, 1 hoặc 2. Có thể bỏ cạnh hết lượt để lấy chặn trên. Khi xét tiếp cạnh sớm nhất, mọi cạnh tương thích với nó và còn lượt đều dùng một lượt chọn nó. Sau khi đã tính các bộ chứa cạnh này, trừ các lượt ấy rồi bỏ nó. Nếu những cạnh còn lại mỗi cạnh chỉ có một lượt và chia được thành các nhóm sao cho hai cạnh tương thích đúng khi khác nhóm, chỉ có tối đa một bộ chọn nhau. Mọi cạnh ngoài nhóm của cạnh sớm nhất đều chọn cạnh ấy.

### 5.1. Ma trận chữ nhật

- **Hai ô đầu khác hàng và khác cột.** Ngoài các ô hết lượt, có hai ô chéo $X,Y$ còn hai lượt và các ô thường còn một lượt. Nếu ô sớm nhất còn lại là $X$, tính tối đa hai bộ. $Y$ còn một lượt. Các ô thường sống sót thuộc hàng hoặc cột của $X$. Chia chúng thành nhóm hàng, nhóm cột và nhóm riêng $Y$. Ba nhóm thỏa quy tắc một lượt, thêm tối đa một bộ. Nếu ô sớm nhất là ô thường $E$, giả sử nằm trên hàng đầu và ngoài hai cột đầu, tính tối đa một bộ. Ngoài hàng $E$ chỉ còn ô chéo khác hàng và tối đa một ô thường ở cột $E$ trên hàng đầu kia, mỗi ô một lượt. Mọi bộ còn lại dùng ít nhất một trong hai ô này. Vậy tổng không quá $3+3=6$.
- **Hai ô đầu chung hàng.** Gọi $A$ là các ô khác trên hàng này, $B,C$ là các ô còn lại trên hai cột đầu. Các ô $A$ có hai lượt, $B,C$ có một lượt. Chỉ ô sớm nhất $A_*$ trong $A$ có thể được chọn do mọi ô $B,C$ đều tương thích với toàn bộ $A$. Nếu $A_*$ đứng trước, có tối đa hai bộ. Nếu một ô $B_0$ đứng trước, có tối đa một bộ dùng nó. Lúc này $A_*$ còn một lượt, mọi ô $C$ hết lượt trừ tối đa một ô cùng hàng $B_0$. Nhóm $B$ còn lại, $A_*$ và ô $C$ đó thỏa quy tắc một lượt, thêm tối đa một bộ. Tổng không quá $4+2=6$. Trường hợp chung cột tương tự.

Hệ số 3 là tối ưu đồng đều cho hình chữ nhật. Với $x,y$ độc lập đều trên $[0,1]$ và $s_\varepsilon=x+\varepsilon y$, khi $\varepsilon\downarrow0$ thứ tự hữu hạn hầu chắc chắn trở thành ưu tiên hàng rồi cột. Nhận hai hạng đầu đòi hỏi hàng mới cao nhất và cột mới thuộc hai cột cao nhất. Rủi ro giới hạn là tích độc lập $\mathrm{Beta}(1,m)\,\mathrm{Beta}(2,n)$. Moment bậc hai bằng $3B_2$. Có thể chuyển giới hạn qua kỳ vọng vì biến chỉ báo bị chặn.

### 5.2. Ma trận đối xứng

- **Hai cạnh đầu rời nhau $ab,cd$.** Bốn cạnh nối chéo giữa hai nhóm còn hai lượt. Các cạnh thường nối một đầu trong $a,b,c,d$ với một đầu ngoài còn một lượt. Nếu cạnh tiếp theo là $ac$, tính tối đa hai bộ. $bd$ còn một lượt nên đóng góp tối đa một bộ nữa. Bỏ $bd$, phần còn lại gồm $ad,bc$ và các cạnh thường $ax,cx$ với $x$ ở ngoài. Đây là trường hợp hai ô chéo ở mục 5.1, với hai hàng $a,c$, hai cột riêng $d,b$ và các cột ngoài $x$, nên thêm tối đa ba bộ. Nếu cạnh tiếp theo là $ax$, tính tối đa một bộ. Ngoài các cạnh chung $a$, chỉ còn $bx,cx,dx,bc,bd$ mỗi cạnh tối đa một lượt. Thêm tối đa năm bộ. Tổng cả hai trường hợp không quá $3+6=9$.
- **Hai cạnh đầu chung đầu $ab,ac$.** Còn $A_i=ai$ và $Z=bc$ có hai lượt, $B_i=bi,C_i=ci$ có một lượt, với $i$ ở ngoài. Chỉ hai $A$ sớm nhất có thể được chọn vì mỗi $B,C$ loại đúng một chỉ số $i$ và $Z$ không loại chỉ số nào. Do đó tối đa bốn bộ dùng $A$. Nếu có nhiều nhất một bộ $B$–$C$, đã đủ. Nếu có hai bộ $B_i$–$C_\ell$ và $B_j$–$C_s$ với $B_i$ trước $B_j$, bắt buộc $s=i$ để $C_s$ bỏ qua $B_i$. Do $C_\ell$ chọn $B_i$, cạnh $B_i$ trước mọi $A$ trừ có thể $A_\ell$. Nhưng $C_s$ chọn $B_j$ nên $B_j$ trước $A_\ell$. Vậy $B_i$ trước mọi $A$. Mọi $C$ khác $C_s$ đều có lựa chọn sớm hơn $A$, còn $C_s$ đã chọn $B_j$. Đổi vai trò cho thấy không $B$ nào chọn $A$. Có tối đa hai bộ $B$–$C$ vì chỉ hai $B$ đầu có thể được chọn, và tối đa hai bộ $A$–$Z$. Tổng không quá $4+5=9$. Chưa khẳng định hệ số 3 tối ưu ở trường hợp đối xứng.

**Kiểm tra và diễn giải.** Duyệt đủ 362.880 thứ tự điểm trên ma trận $3\times3$ cho cực đại 6 bộ. Duyệt đủ 3.628.800 thứ tự của 10 cạnh trên 5 người cho cực đại 8 bộ. Các kiểm tra hữu hạn này bổ trợ lập luận đếm. Khi không hòa, $\mathbb E R_2=2B_1$. Nếu hòa, áp dụng bản không hòa trợ giúp bằng khóa ngẫu nhiên độc lập từng người và sắp các khóa của cặp đối xứng trước khi so sánh. Quy tắc gốc chỉ nhận ít hơn hoặc bằng. Do đó với xác suất ít nhất $1-\delta$ khi rút $C$,

$$
 R_2(C)\le 2B_1+\sqrt{\frac{1-\delta}{\delta}(3B_2-4B_1^2)} .
$$

Với $\delta=0{,}05$ và mục tiêu $10^{-4}$, chặn Cantelli này đủ từ 377 người **mỗi phía** khi cân bằng hoặc 603 người **tổng cộng** khi đối xứng. Đây là kết quả cho $k=2$, không phải đầu ra của `analysis/moments.py:10–21` vốn dùng $k=1$. Chặn áp dụng cho phần lớn lần rút tập hiệu chuẩn. Khi đã biết một tập cụ thể, nó không cho biết tập ấy có thuộc phần ngoại lệ hay không. Nó cũng không bảo đảm cho từng người đăng ký cố định.

[Khazem, *Identities, Not Pairs*, bản thảo arXiv 2026, §8](https://arxiv.org/html/2610.35277v1) phân biệt bảo đảm biên của COVE và rủi ro sau khi cố định tập hiệu chuẩn. [Bian và Barber, *Training-conditional coverage for distribution-free predictive inference*, bản tác giả sửa năm 2023](https://arxiv.org/abs/2205.03647) nghiên cứu bảo đảm theo lần lấy mẫu. [Lao và Mayer, *U-max-statistics*, Journal of Multivariate Analysis 2008](https://doi.org/10.1016/j.jmva.2008.02.001) nghiên cứu giới hạn của cực đại trên các bộ quan sát phụ thuộc. Tra cứu này chưa xác nhận tính mới của bổ đề đếm.
