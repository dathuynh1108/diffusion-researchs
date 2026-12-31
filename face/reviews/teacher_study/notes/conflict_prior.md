# Chỉ trừ điểm khi hai ảnh cùng có bằng chứng nhưng khác vùng tham chiếu

**Kết luận.** Quy tắc chỉ dùng bằng chứng chống ghép cặp và dạng điểm $\log(1-C)$ đều có tiền lệ trực tiếp. Giả thuyết cần kiểm tra trong xác minh khuôn mặt 1:1 là dùng độ khác nhau giữa hai phân bố trên ảnh tham chiếu, điều chỉnh theo khả năng hiện diện của cả hai người. Chưa xác nhận bài dùng đúng tổ hợp này với tập không nhãn và khuếch tán.

## Đối chiếu công thức

| Nguồn sơ cấp | Phần trùng và phạm vi |
|---|---|
| El Zoghby, Cherfaoui và Denœux, [*Optimal object association from pairwise evidential mass functions*](https://www.hds.utc.fr/~tdenoeux/dokuwiki/_media/en/publi/pid2797673.pdf), FUSION 2013 | Tiền lệ sát nhất. (16) đặt khối lượng chống ghép bằng độ tin cậy nhân độ bất tương đồng. (17)–(19) dùng xung đột lớp để chống ghép, phần còn lại để ngỏ. (12b) cho trọng số $\log[(1-\beta)/(1-\alpha)]$, đúng $\log(1-C)$ khi $\alpha=0,\ \beta=C$. Bài ghép đối tượng giữa hai cảm biến. |
| Han và cộng sự, [*Trusted Multi-View Classification*](https://arxiv.org/pdf/2102.02051#page=5), ICLR 2021, (4) | Với khối lượng lớp đơn $pA_i,qB_i$ và phần chưa biết $1-p,1-q$, xung đột Dempster–Shafer bằng $\sum_{i\ne j}pA_iqB_j=pq(1-A^\top B)$. Tác giả dùng nó trong phép chuẩn hóa khi hợp nhất nhiều góc nhìn. |
| Xu và cộng sự, [*Reliable Conflictive Multi-View Learning*](https://ojs.aaai.org/index.php/AAAI/article/download/29546/30911#page=4), AAAI 2024, (10)–(12). Bezirganyan và cộng sự, [*Discounted Belief Fusion*](https://proceedings.mlr.press/v258/bezirganyan25a.html), AISTATS 2025, (12) | Dùng tích độ chắc chắn của hai nguồn nhân khoảng cách biến phân toàn phần giữa hai phân phối dự đoán. Xác suất có mặt trong tập và độ chắc chắn của dự đoán có ý nghĩa khác nhau. |
| Zhang và cộng sự, [*On the effectiveness of soft biometrics for increasing face verification rates*](https://doi.org/10.1016/j.cviu.2015.03.003), CVIU 2015 | **Xác minh 1:1.** So loại hẳn cặp có thuộc tính dự đoán bất tương thích với điều chỉnh điểm liên tục. Sai số dự đoán thuộc tính có thể khiến cách loại cứng làm giảm hiệu quả. |
| Uyanhewage và cộng sự, [*SigID*](https://doi.org/10.1016/j.neucom.2026.135561), Neurocomputing 2026, §4.4–4.6 | **Nhận dạng 1:N.** Cosine trên giao lân cận giúp xét lại ứng viên đứng đầu ngay dưới ngưỡng. Thư viện có nhãn. Cơ chế này có thể cứu cặp dưới ngưỡng. |

## Cách hiểu điểm thực tế

Trong [mã tính điểm](../analysis/state_model.py), các biến thể `overlap_conflict` và `diffuse_conflict` dùng $s'=s+\log(1-C)$ với $C=pq(1-h)$. Hai [vector tham chiếu](../analysis/state_kernel.py) không âm, chuẩn hóa theo chuẩn 2. Đặt $A_i=u_i^2,B_i=v_i^2$. Khi đó $h=u^\top v=\sum_i\sqrt{A_iB_i}$ là hệ số Bhattacharyya và $C=pqH^2(A,B)$ theo quy ước [Hellinger](https://jmlr.csail.mit.edu/papers/volume5/jebara04a/jebara04a.pdf#page=4) có bình phương tối đa 1. Với cùng $A,B,p,q$,

$$
pqH^2(A,B)\ \le\ pq\,\mathrm{TV}(A,B)\ \le\ pq(1-A^\top B).
$$

Điều này theo $\sqrt{A_iB_i}\ge\min(A_i,B_i)\ge A_iB_i$. Khi $A=B$ đều trên $K$ ảnh, hai độ đo đầu bằng 0, còn xung đột lớp đơn bằng $pq(1-1/K)$.

Ở cấp quyết định, đặt khối lượng ban đầu cho cùng người và khác người là $\sigma(s)$ và $1-\sigma(s)$. Đặt nguồn phụ có khối lượng $C$ cho khác người và $1-C$ cho toàn bộ hai khả năng. Theo [quy tắc kết hợp (3)–(5)](https://www.hds.utc.fr/~tdenoeux/dokuwiki/_media/en/publi/pid2797673.pdf), tỷ số sau kết hợp bằng $e^s(1-C)$. Đây là tương đương đại số. Các nguồn dùng chung embedding nên tính độc lập chưa được xác lập. Mã chặn đối số log ở $10^{-30}$. Biến thể này trừ điểm liên tục. Chỉ khi giữ nguyên ngưỡng mới bảo đảm tập cặp được nhận chỉ có thể thu hẹp.

## Đối chứng quyết định

- So loại cứng, phạt không nhân $pq$, phạt chỉ theo $pq$ và ba độ đo trên. Cân chỉnh hệ số phạt trên tập phát triển để so ở cùng tỷ lệ loại, rồi khóa ngưỡng và báo cáo cả TAR lẫn FMR.
- Đếm riêng cặp cùng người bị loại khi mỗi ảnh chọn một ảnh tham chiếu khác của chính người đó. So trước và sau khi thêm bản sao. Hai chỉ số ảnh khác nhau chưa đủ chứng minh hai danh tính khác nhau.
- Khi một người có vẻ vắng mặt, quy tắc giảm phạt. So với [mô hình có trạng thái ngoài tập](state_prior.md) để đo số chấp nhận nhầm phải trả cho quyết định coi thiếu hỗ trợ là thiếu bằng chứng.

*Phạm vi tra cứu ngày 31/12/2026 UTC.* Tra web và chỉ mục bài báo theo “pairwise evidential association”, “conflictive degree”, “belief fusion”, “face verification hard pruning” và “open-set face identification”. Các đối chứng là đề xuất.
