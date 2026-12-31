# Khi cố định danh sách đối chứng, tỷ lệ khớp nhầm còn được bảo đảm đến đâu?

**Ghi chú nghiên cứu.** Đây là ứng viên đóng góp lý thuyết mạnh nhất của đợt rà soát. Các mệnh đề dưới đây được suy ra và tự kiểm trong quá trình nghiên cứu. Chưa có phản biện học thuật bên ngoài hoặc xác nhận quyền ưu tiên. Cần phân biệt một kết quả toán dưới giả thiết rõ ràng với hiệu quả thực nghiệm trên khuôn mặt.

## 1. Câu hỏi đã được đặt ra trong tài liệu

[Khazem, *Identities, Not Pairs*, arXiv, tháng 10/2026, đặc biệt mục 8](https://arxiv.org/html/2610.35277v1#S8) nêu rõ COVE kiểm soát FAR trung bình qua các lần lấy danh sách. Kiểm soát sau khi danh sách đã cố định còn mở. Cặp kiểm tra được xếp cùng các cặp liên quan đến hai đầu mới. Ngưỡng được tính hoàn toàn trên tập hiệu chỉnh có giới hạn khác. [Vovk, ACML 2012](https://proceedings.mlr.press/v25/vovk12.html) nghiên cứu bảo đảm có điều kiện cho inductive conformal. [Lao và Mayer](https://arxiv.org/abs/0704.1379) nghiên cứu cực trị thống kê U. [SymmPI](https://doi.org/10.1093/jrsssb/qkaf022) cho khung bất biến nhóm rộng hơn. Không nên coi việc đổi tên một phép xếp hạng hay thay ma trận vuông thành hình chữ nhật là đóng góp.

Vấn đề này xuất hiện trong chính pilot. Với cùng 204 người hiệu chỉnh, chỉ thay cách gán 102 người làm truy vấn và 102 người làm hồ sơ, số lỗi của quy tắc hạng 1 trên CNN, điểm $M$, thay đổi từ 17 đến 82 trên cùng 344.760 phép so khác người. Hai cách chia cùng có 42 lỗi chỉ chung 19 lỗi. [Kiểm tra danh sách](notes/roster.md) còn cho thấy 95,67% mức giảm số FA gộp mô tả ở $10^{-4}$ khi chuyển từ ngưỡng cũ sang hạng toàn ma trận là do siết thêm **một bậc** ngay trên tập hiệu chỉnh. Phần còn lại mới do so với các điểm liên quan đến hai đầu mới. Không thể dùng so sánh thiếu đối chứng này để tuyên bố một thuật toán mới rất hiệu quả.

## 2. Hai giao thức và một đại lượng chưa quan sát trực tiếp

Xét thế giới cặp khác người. Điểm càng lớn càng khớp. Hàm điểm đã cố định trước khi rút danh sách, có thể điều kiện hóa trên một tập học khác độc lập. Ảnh và metadata đi cùng một người tạo thành một đơn vị. Cần các đơn vị độc lập cùng phân phối trong từng vai trò, hai phía độc lập ở giao thức chữ nhật. Danh tính của người mới không trùng người hiệu chỉnh, có thể mô hình hóa bằng luật danh tính không nguyên tử. Hoán đổi hữu hạn của một bảng có sẵn thôi chưa đủ để nói về các lần thử mới độc lập.

* **Đối xứng.** Rút $m$ đơn vị hiệu chỉnh. Thêm hai đơn vị mới. Chấp nhận khi điểm của cặp mới lớn hơn nghiêm ngặt **mọi** cặp không thứ tự khác trong $m+2$ đơn vị. Phải xét cả $2m$ điểm nối hai đầu mới tới danh sách. Hàm điểm đối xứng.
* **Hai vai trò.** Rút $n$ truy vấn đối chứng và $m$ hồ sơ đối chứng từ hai tập người rời nhau. Thêm một truy vấn và một hồ sơ mới. Chấp nhận khi ô giao của chúng thắng nghiêm ngặt toàn bộ $(n+1)(m+1)$ ô. Một hồ sơ có thể là hai ảnh và một truy vấn là một ảnh. Hai vai trò không cần cùng phân phối.

Gọi $\mathcal C$ là toàn bộ danh sách đối chứng. Sau khi cố định danh sách, đặt

$$
R(\mathcal C)=\Pr(\text{nhận nhầm một cặp mới}\mid\mathcal C).
$$

Mục tiêu là $\Pr_{\mathcal C}\{R(\mathcal C)>\alpha\}\le\delta$. Đây là bảo đảm cho phần lớn các danh sách rút đúng quy trình. Còn xác suất có điều kiện trên **một hồ sơ cá nhân cụ thể**, gán thay đổi tùy phiên, hoặc sau dịch chuyển thiết bị là những mục tiêu khác.

## 3. Cận hai phía cho mọi moment nguyên khi chỉ nhận hạng cao nhất

Giả sử các điểm cạnh có thứ hạng duy nhất hầu chắc chắn. Với $p$ nguyên dương, đặt

$$
B_p^{\mathrm{sym}}=\binom{m+2p}{2p}^{-1},\qquad
B_p^{\mathrm{rect}}=\left[\binom{n+p}{p}\binom{m+p}{p}\right]^{-1}.
$$

Khi đó

$$
\boxed{\frac{B_p^{\mathrm{sym}}}{(2p-1)!!}\le
\mathbb E R_{\mathrm{sym}}^p\le B_p^{\mathrm{sym}}},\qquad
\boxed{\frac{B_p^{\mathrm{rect}}}{p!}\le
\mathbb E R_{\mathrm{rect}}^p\le B_p^{\mathrm{rect}}}.
$$

Ở đây $(2p-1)!!$ là số cách ghép $2p$ đầu mút thành $p$ cặp không thứ tự. Các cận trên đạt được đồng thời cho mọi $p$ với điểm cộng tách hai đầu liên tục. Nếu có hòa, cận trên vẫn đúng cho quy tắc thắng nghiêm ngặt. Cận dưới có thể sai khi hòa.

### Chứng minh

1. **Nhân bản cặp thử, giữ nguyên danh sách.** Cho $\mathcal C$, rút $p$ cặp khác người độc lập, xác suất cả $p$ đều được nhận là $R(\mathcal C)^p$. Mỗi cặp chỉ đấu với danh sách và chính hai đầu của nó. Trong phép đếm, tuyệt đối không buộc nó thắng những cặp thử khác.
2. **Ẩn vai trò.** Gộp các đơn vị rồi quên cặp nào là cặp thử. Trong bảng đối xứng có $\binom{m+2p}{2p}(2p-1)!!$ cách chọn và ghép cặp thử có khả năng ngang nhau. Trong trường hợp chữ nhật có $\binom{n+p}{p}\binom{m+p}{p}p!$ cách. Đếm số cách mà cả $p$ cặp thắng trong một bảng điểm cố định.
3. **Ít nhất một cách.** Chọn cạnh lớn nhất, bỏ hai đầu của nó rồi lặp đến $p$ cạnh. Các đơn vị còn lại là đối chứng. Mỗi cạnh đã thắng mọi đối thủ còn có mặt lúc chọn, bao gồm toàn bộ danh sách cuối cùng và mọi cạnh từ hai đầu của nó đến danh sách ấy.
4. **Không quá số phép ghép.** Quét cạnh từ cao xuống thấp. Bỏ qua cạnh chạm một đầu của một cặp thử đã đi qua cạnh ghép thật của nó. Trước khi đủ $p$ cặp, mọi đỉnh mới thấy trên cạnh không bị bỏ qua phải thuộc một cặp thử. Nếu gặp hai đỉnh đối chứng thì cạnh này thắng mọi cặp thử chưa hoàn thành. Nếu chỉ một đầu là đối chứng thì đầu kia thuộc một cặp chưa hoàn thành, và cạnh đang xét sẽ thắng chính cặp đó. Cả hai đều mâu thuẫn với giả sử tất cả cùng thắng.
5. **Giải mã duy nhất.** Đánh số đỉnh theo thứ tự xuất hiện lần đầu, phá hòa giữa hai đầu vừa thấy cùng lúc bằng chỉ số cố định. Chỉ cần biết phép ghép trên các số thứ tự này là có thể quét lại từ đầu, biết lúc nào gặp cặp thật, lúc nào bỏ các đầu đã hoàn thành và lúc nào dừng. Bảng chữ nhật dùng hai dãy số thứ tự riêng và một hoán vị nối hai dãy. Do giải mã là duy nhất, số cách thắng tối đa là $(2p-1)!!$ hoặc $p!$. Chia cho số cách ở bước 2 rồi lấy kỳ vọng cho kết quả.

### Vì sao cận trên chặt?

Với $s(x,y)=f(x)+f(y)$ và biến $f$ liên tục, cặp mới thắng khi và chỉ khi **cả hai đầu đều cao hơn mọi đối chứng**. Xác suất còn lại trên cực đại của $m$ người là $U\sim\mathrm{Beta}(1,m)$. Vậy $R=U^2$. Khi có hai vai trò, thay bằng $s(x,y)=f(x)+g(y)$ được $R=UV$ với $U,V$ độc lập, tham số lần lượt $(1,n)$ và $(1,m)$. Tích phân trực tiếp cho đúng $B_p$.

Mô hình cộng là đối chứng rủi ro, có thể không có giá trị nhận diện. Cận moment không cho phép thay đuôi mọi phân phối bằng đuôi của $U^2$ hoặc $UV$. Chẳng hạn với một đối chứng và điểm là âm khoảng cách cung ngắn trên đường tròn đều, bất biến quay cho $R=1/3$ hầu chắc chắn. Tại $\alpha=1/4$, xác suất vượt là 1, còn với $U^2$ là 1/2. [Phản biện và kiểm tra tổ hợp](notes/critique.md) trình bày cả trường hợp chữ nhật.

## 4. Hệ quả. Rủi ro tương đối có thể không ổn định dù tập hiệu chỉnh rất lớn

Với $p=1$ cả hai cận trùng nhau. Đặt $\mu=B_1$. Khi $p=2$, tỷ số $\mathbb E R^2/\mu^2$ có cận dưới tiến tới 2 ở cả hai giao thức nếu mọi kích thước đều tăng. Cận trên tiến tới 6 ở giao thức đối xứng và 4 ở hai vai trò. Hệ số biến thiên của $R$ vì thế có giới hạn dưới tiệm cận ít nhất 1. Đặc biệt, chặn moment bậc bốn cho biết $\mathbb E[(R/\mu)^4]$ bị chặn đều, suy ra các bình phương khả tích đều. Nếu $R/\mu$ hội tụ về 1 theo xác suất thì moment bậc hai phải về 1, trái cận dưới.

**Ý nghĩa.** Ở đúng chế độ chỉ nhận hạng cao nhất, độ bất ổn tương đối không tự mất đi khi tăng số người và đồng thời siết điểm vận hành theo đúng độ phân giải của hạng 1. FMR tuyệt đối vẫn tiến về 0. Không suy diễn kết quả cho chế độ giữ $\alpha$ cố định và tăng số hạng được phép nhận theo kích thước mẫu. Kết luận cũng không đòi giả thuyết về một nhóm người đặc biệt dễ bị nhận nhầm.

## 5. Chuyển thành bảo đảm có xác suất cao

Đặt $v=B_2-\mu^2$. Theo Cantelli và Markov, với xác suất ít nhất $1-\delta$ theo lần rút danh sách,

$$
R(\mathcal C)\le\min\left\{1,\ \mu+\sqrt{v(1-\delta)/\delta},\
      \min_{1\le p\le16}(B_p/\delta)^{1/p}\right\}.
$$

Việc chọn cận nhỏ nhất dùng các hằng số lý thuyết trước khi thấy quan sát. Điểm hòa có thể xử lý bằng thứ tự phụ liên tục theo từng đơn vị, ví dụ tổng hai khóa ngẫu nhiên độc lập ở hai đầu, rồi xếp từ điển. Xác suất thắng nghiêm ngặt bị chặn bởi xác suất của quy tắc phá hòa cho mọi bộ khóa đã gán cho đối chứng. Dùng cận của quy tắc phá hòa có moment 1 chính xác. Không trực tiếp trừ $\mu^2$ khỏi moment 2 của một quy tắc có kỳ vọng chưa biết.

| Thiết kế, luôn chỉ nhận hạng 1 | FMR trung bình dưới 100 phần triệu từ | Số người cần ít nhất trong mô hình cộng để xác suất vượt 100 phần triệu ≤5% | Số người đủ theo cận trên cho mọi hàm điểm hợp lệ |
|---|---:|---:|---:|
| Đối xứng, tổng số đối chứng | 140 | 299 | **462** |
| Hai vai trò, mỗi bên bằng nhau | 99 mỗi bên để đạt đúng 100 | 199 mỗi bên | **291 mỗi bên** |

Các mốc 299 và 199 là điều kiện cần để có bảo đảm phổ quát với quy tắc này, chưa phải điều kiện đủ. Mốc 462 và 291 là điều kiện đủ, chưa chứng minh tối thiểu. Ví dụ $m=204$ trong mô hình cộng đối xứng, xác suất vượt là $0{,}99^{204}=12{,}87\%$. Với 102 mỗi phía theo pilot, FMR trung bình là 94,26 phần triệu, nhưng trong mô hình cộng xác suất vượt 100 phần triệu xấp xỉ **26,80%**. Xem [công thức hình chữ nhật và trường hợp nhiều hạng](notes/risk_limits.md).

**Chi phí.** Với 462 người, FMR trung bình ở hạng 1 chỉ 9,31 phần triệu. Với 291 mỗi bên, khoảng 11,73 phần triệu. Phần bảo thủ có thể làm mất nhiều lượt đúng. Bài toán thuật toán tiếp theo là tăng TAR ở cùng chứng nhận, đặc biệt khi $k>1$, chứ không thuần túy tăng số người rồi giữ hạng 1.

## 6. Kiểm tra bằng tính toán và người thật

* [Mô hình cộng](results/theory/moments.csv) dùng 200.000 lần rút cho mỗi cấu hình. Với mô hình chữ nhật 102×102, tần suất vượt 100 phần triệu là 26,7995%. Đây là dữ liệu tổng hợp. [Kiểm thử đối xứng](tests/test_moment_sym.py) xác minh các trường hợp nhỏ và mô hình đạt cận.
* [Điểm âm khoảng cách tròn](results/theory/circle.csv) dùng 40.000 danh sách mỗi kích thước. Với các khoảng trống $g_i$ trên đường tròn chu vi 1, đặt $h_i=\min(g_i/3,\min_j g_j)$. Cặp thử cách nhau $s$ phải ở cùng khoảng, tránh mỗi đầu hơn $s$ và $s$ nhỏ hơn mọi khoảng hiệu chỉnh. Tích phân hai chiều đi có độ dài khả dụng $(g_i-3s)_+$ cho $R=\sum_i(2g_i h_i-3h_i^2)$. Với 204 người, phân vị 95% mô phỏng bằng 140,77 phần triệu so cận 503,62. Điều này cho thấy cận có thể lỏng.
* [Pilot CFP đối xứng](results/theory/sym_pilot.csv) dùng một ảnh nghiêng mỗi đối chứng, bốn vòng, mỗi vòng 170 ảnh nghiêng so với 170 ảnh nghiêng khác slot. Tại 145, 204 và 304 đối chứng, CNN nhận 490, 487, 464 trên 680 lượt thật, có 9, 6, 3 lỗi trong 114.920 lượt khác người. ViT nhận 532, 530, 528 với 14, 6, 5 lỗi. Bổ sung các cạnh tới hai đầu mới không loại thêm trường hợp nào so với cực đại đối chứng ở các lần rút này. Không có bằng chứng tăng lợi ích thực dụng từ bước thêm cạnh tại đây. Slot lặp, cùng người, nguồn ảnh và phân phối ảnh nghiêng không tạo ra kiểm chứng độc lập cho bảo đảm 95%.

## 7. Phạm vi của một bài báo khả thi

Một bài lý thuyết có thể phát biểu chung cho các **đơn vị so sánh** là ảnh hoặc template, cho hai lớp đối xứng và bất đối xứng. Hướng này bám trực tiếp vào xác minh khuôn mặt nếu thí nghiệm đánh đổi TAR, FMR và độ bất ổn trên các lần rút người mới. Để có đóng góp mạnh hơn nên giải quyết hạng $k>1$ hữu ích, xây dựng cận sắc hơn ở xác suất đuôi và đo lợi ích so với ngưỡng cực đại, ngưỡng phân vị cùng bậc, COVE và giới hạn theo hồ sơ. Phải kiểm tra kỹ tài liệu về thống kê thứ tự, tolerance regions, conformal và cực trị phụ thuộc trước khi khẳng định tính mới.

Các phương pháp tính lại graph trên toàn batch khi thêm một người có thể làm đổi thứ tự các cạnh cũ và phá phép giải mã. Phiên bản thích hợp là học hàm kernel, bản đồ khuếch tán hoặc encoder **trên tập độc lập rồi khóa**, mở rộng điểm mới bằng hàm cố định. Nếu cần đánh giá từng hồ sơ, xem [các giới hạn theo hàng và cột](notes/frontier.md). Nếu chọn hàm tốt nhất sau khi dùng danh sách hiệu chỉnh, phải hiệu chỉnh thêm cho việc chọn mô hình hoặc tách dữ liệu. Một cặp hợp lệ không bảo đảm an toàn cho nhiều lần thử lặp thích nghi.

## 8. Phần mở rộng và phép đối chiếu nhiều hạng

Cận nhiều hạng cần phân biệt giữ $k$ ô cao nhất toàn bảng với giữ $k$ cực đại của các cột khác nhau. [Phụ lục công thức và kiểm tra](notes/limits_refill.md) trình bày hai cận, giả thiết và đối chứng. Trên 152 người mỗi phía, ở $10^{-3}$, mức tin cậy 95% theo từng ma trận, các cận đang dùng lần lượt cho phép hai và ba hạng. Khi giữ cùng ba hạng, ràng buộc theo cột giảm tổng 49 lượt nhận đúng và 28 lượt nhận nhầm trên 52 cấu hình lặp. Lợi ích tăng số đúng quan sát được đến từ nới số hạng. Chưa có căn cứ dùng kết quả này để kết luận một mô hình nhận dạng tốt hơn. Xem thêm [hình chữ nhật](notes/risk_limits.md), [cặp đối xứng](notes/sym_check.md) và [mô hình đường tròn](notes/circle.md).
