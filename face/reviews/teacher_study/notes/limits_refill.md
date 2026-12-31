# Phụ lục bổ sung về hạng $k>1$ và giới hạn một ô mỗi hồ sơ

**Ý nghĩa của thử nghiệm.** Với 152 người mỗi phía và FMR mục tiêu $10^{-3}$, cận đang dùng cho phép giữ hai hạng toàn cục hoặc ba cực đại hồ sơ. Trên CFP, lợi ích về số nhận đúng đến từ việc nới hạng. Khi giữ cùng ba hạng, giới hạn một ô mỗi hồ sơ làm giảm tổng số nhận đúng. Đây là phân tích bổ sung cho [ghi chú về rủi ro](../RISK.md), chưa phải một kết quả về cải thiện mô hình nhận dạng.

## Bậc mômen và số hạng được nhận

Gọi $C$ là danh sách hiệu chuẩn và $R_k(C)$ là xác suất chấp nhận một cặp khác người mới khi đã cố định $C$. Hàm điểm và quy tắc nhận được khóa độc lập với $C$. Mỗi người là một đơn vị lấy mẫu, độc lập và cùng phân phối trong từng vai trò. Hai dãy độc lập khi chia vai. Mỗi giao dịch thêm hai đầu mới và được chấm riêng trên bảng tăng cường, kể cả các cạnh nối tới hai đầu đó. Thiết kế đối xứng cần điểm đối xứng. Hạng bằng một cộng số điểm khác lớn hơn hoặc bằng điểm đang xét.

Với bậc nguyên $p\ge1$, đặt $H=\binom{k+p-1}{p}$. Khi các điểm không hòa, các cận cho hạng toàn cục là

$$
\frac{H}{D_p}B_p\ \le\ \mathbb E_C[R_k(C)^p]\ \le\ k^p B_p.
$$

| Thiết kế | $B_p$ | $D_p$ |
|---|---|---|
| Đối xứng, $m$ đối chứng | $1/\binom{m+2p}{2p}$ | $(2p-1)!!$ |
| Chữ nhật, $m$ hồ sơ và $n$ truy vấn đối chứng | $1/[\binom{m+p}{p}\binom{n+p}{p}]$ | $p!$ |

Ở $p=1$ hai vế bằng $k B_1$. Để đếm ở bậc $p$, rút $p$ cặp mới dùng chung danh sách. Có $D_p/B_p$ cách chọn và ghép cặp thử không nhãn. Mỗi chuỗi $p$ hạng không giảm từ 1 đến $k$ sinh một ghép thắng riêng bằng cách chọn cạnh rồi xóa hai đầu. Cận trên dùng tô màu các vị trí có thể mang nhãn thử đầu tiên. Trong mỗi màu, các đa thức triệt tiêu ở mọi vị trí đứng trước tạo ma trận tam giác có đường chéo khác 0. Đếm theo số chiều rồi lặp trên các nhãn còn lại cho hệ số $k^p$. Xem [lập luận cho hai thiết kế](critique.md) và [chứng minh chữ nhật](risk_limits.md).

Trong bảng chữ nhật, **refill** chỉ nhận cực đại duy nhất của một cột hồ sơ nếu cực đại ấy thuộc $k$ cực đại cột cao nhất, $k\le m+1$. Cột có hòa ở cực đại vẫn chiếm chỗ khi xét hạng ([mã quyết định](../analysis/caps.py#L19-L31)). Cận dưới giữ nguyên, cận trên giảm còn $H B_p$. Ở bước còn $j$ cặp, ngoài các đầu của $j-1$ cặp khác, chỉ cần che thêm tối đa $k-1$ cột. Số chiều còn $j(j+k-1)$. Nhân qua mọi bước cho hệ số $H$. Điểm cộng hai thành phần liên tục độc lập đạt cận trên này cho mọi $p$, chưa suy ra đuôi xác suất lớn nhất tại từng ngưỡng ([chi tiết](risk_limits.md)).

## Chọn hạng trước khi quan sát danh sách

Gọi $U_p$ là cận trên mômen tương ứng và $\mu=k B_1$. Với xác suất ít nhất $1-\delta$ theo lần rút $C$, cận dùng trong bảng là

$$
R_k(C)\le \min\left\{1,\ \mu+\sqrt{(U_2-\mu^2)(1-\delta)/\delta},\
\min_{1\le p\le16}(U_p/\delta)^{1/p}\right\}.
$$

Nếu có hòa, dùng quy tắc phá hòa ngẫu nhiên theo người để chặn trên quy tắc bảo thủ. Cận dưới cần giả thiết không hòa. Đây là điều kiện đủ cho từng quy tắc đã khóa, chưa bảo đảm cho từng người hay từng danh sách cụ thể. [Cận riêng ở $k=p=2$](novelty.md) có thể tốt hơn hệ số chung.

Với $m=n=152$, bảng tăng cường có $153^2=23.409$ ô. Ở $\delta=0{,}05$ và $\alpha=10^{-3}$, nếu chỉ xét kỳ vọng thì $k=23$ hợp lệ. Cận 95% tương ứng là 8.336 và 4.799 phần triệu cho hạng toàn cục và refill, đều vượt mục tiêu. [Cách tính hiện tại](../analysis/refill.py#L15-L45) cho hạng toàn cục $k=2$ với cận 724,88 phần triệu, $k=3$ cho 1.087,32. Refill cho $k=3$ với cận 814,23 phần triệu, $k=4$ cho 1.025,87. Tại $10^{-4}$, cả hai chỉ cho $k=0$, tức từ chối mọi cặp. Điều này phản ánh giới hạn của các cận đang dùng.

## Thử nghiệm CFP

[Thiết kế](../analysis/refill.py#L69-L116) chia cùng 304 người thành hai nhóm 152 theo 13 cách. Với mỗi cách, 170 người đánh giá tạo 2.040 lượt cùng người và 344.760 lượt khác người. Mỗi hồ sơ gồm một ảnh chính diện và một ảnh nghiêng, truy vấn là một trong ba ảnh nghiêng còn lại. Điểm $M$ là cosine với trung bình chuẩn hóa. Điểm $F$ điều chỉnh theo độ giống hai ảnh và bình phương hình chiếu lên hướng hiệu. Bảng cộng **lượt nhận đúng / lượt nhận nhầm** qua 13 cách chia phụ thuộc.

| Bộ mã hóa và điểm | Toàn cục 2 | Toàn cục 3 | Refill 3 |
|---|---:|---:|---:|
| CNN, $M$ | 25.875 / 538 | 25.956 / 771 | 25.956 / 760 |
| CNN, $F$ | 25.916 / 598 | 25.985 / 847 | 25.979 / 843 |
| ViT, $M$ | 26.099 / 374 | 26.143 / 532 | 26.117 / 522 |
| ViT, $F$ | 26.118 / 383 | 26.138 / 572 | 26.121 / 569 |

Qua 52 cấu hình, từ toàn cục 2 đến refill 3 tăng **165 lượt đúng và 801 lượt nhầm**. Lượt đúng tăng ở 42 cấu hình, bằng nhau ở 5 và giảm ở 5. Lượt nhầm tăng cả 52. Riêng bước nới hạng toàn cục từ 2 lên 3 tăng 214 đúng và 829 nhầm. Đổi sang refill khi giữ $k=3$ giảm 49 đúng và 28 nhầm. Ở cùng $k=2$, refill cũng giảm 35 đúng và 4 nhầm. Cột toàn cục 3 là đối chứng để tách tác động. Số liệu lặp trên cùng người không kiểm định được xác suất 95% qua các quần thể mới.

**Kiểm tra.** Tính lại các cận bằng phân số trước khi lấy căn, đối chiếu 60 dòng [cỡ mẫu chung](../results/theory/sizes.csv), 14 dòng [cỡ mẫu refill](../results/theory/refill_sizes.csv) và 312 dòng [kết quả CFP](../results/theory/refill_pilot.csv). Kiểm tra mẫu số, tỷ lệ, cận và chênh lệch số nhận đúng từng dòng. Hai cột `fixed/lost` cùng lấy hạng toàn cục 2 làm mốc. Cả 14 [kiểm thử tổ hợp](../tests/test_many_ranks.py) đều đạt.
