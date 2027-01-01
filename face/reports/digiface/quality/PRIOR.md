# Câu hỏi nghiên cứu và các tiền lệ gần

**Câu hỏi hẹp.** Khi một khuôn mặt và ảnh lật của nó cho hai embedding khác nhau, có thể giữ thông tin về độ khác nhau trong đúng một vector đơn vị 512 chiều để cải thiện xác minh ở FMR thấp không? Đối chứng trực tiếp là cosine sau gộp ảnh gốc và ảnh lật, cùng encoder và cùng số lượt tính. Các đối chứng có thêm hàm so điểm đo chi phí cơ hội của ràng buộc dùng cosine.

Đối chiếu có mục tiêu qua các bài gốc tại CVF Open Access, PMLR, ACL Anthology và arXiv. Nhóm từ khóa gồm `flip consistency face image quality`, `quality-aware face verification cosine`, `unrecognizable identity`, `unit sphere lifting inner product`, `compatible ensembles face recognition` và `two-way partial AUC`. Chọn bài có công thức hoặc phép can thiệp trùng trực tiếp với một thành phần. Đây là rà soát theo cơ chế, chưa phải tổng quan hệ thống có thể xác lập quyền ưu tiên.

| Công trình | Điều đã có | Điều cần phân biệt bằng thực nghiệm |
|---|---|---|
| [FaceQAN, mục về ảnh lật](https://arxiv.org/pdf/2212.02127#page=4) | Cosine giữa ảnh và bản lật góp vào ước lượng chất lượng. | $r^2=(1+x^\top x')/2$ là phép đổi thang của chính tín hiệu này. Không nhận tính mới cho tín hiệu lật. Đo giá trị của việc đưa tín hiệu vào hướng của vector cuối. |
| [Deng và cộng sự, WACV 2023](https://arxiv.org/abs/2106.04112) | Khoảng cách tới cụm ảnh khó nhận diện cho biết khả năng nhận diện. | Trục ở đây lấy từ moment bậc hai của ảnh huấn luyện. Thử dấu ngược và trục ngẫu nhiên để kiểm tra vai trò của phương ít biến thiên. |
| [Neyshabur và Srebro, ICML 2015](https://proceedings.mlr.press/v37/neyshabur15.pdf#page=4) | Bổ sung $\sqrt{1-\|v\|^2}$ là phép nâng quen thuộc từ quả cầu lên mặt cầu trong tìm kiếm tích vô hướng. | Bản 513 chiều thêm tọa độ trực giao chính xác. Bản 512 cộng theo trục hiện hữu rồi chuẩn hóa. So thêm bản loại thành phần cũ trên trục trước khi cộng. |
| [QMagFace, phương trình 3–4](https://arxiv.org/pdf/2111.13475#page=3) | Học trọng số hiệu chỉnh dựa trên cosine và chất lượng thấp hơn trong cặp. | Đối chứng `add_min` dùng $s+a(1-\min(r_1,r_2))$. Tương đương về thứ tự với trường hợp hệ số dốc bằng 0 khi thay chất lượng bằng $r$. Không tái lập huấn luyện MagFace. |
| [SER-FIQ, CVPR 2020](https://arxiv.org/abs/2003.09373) | Độ ổn định của các biểu diễn ngẫu nhiên đã được dùng để ước lượng chất lượng ảnh mặt. | Thí nghiệm dùng lật xác định hoặc nhiều mô hình học riêng. Không gán độ bất đồng cho riêng tư thế, ánh sáng hay chất lượng cảm biến. |
| [Shoshan và cộng sự, WACV 2024](https://arxiv.org/abs/2303.17531) và [Caciularu và cộng sự, 2021](https://aclanthology.org/2021.starsem-1.28/) | Đưa nhiều embedding về không gian chung rồi lấy trung bình đã có ở truy hồi khuôn mặt và biểu diễn từ. | Căn Procrustes phục vụ phép đo gộp nhiều seed. Thí nghiệm một encoder không cần phép căn giữa các mạng. |
| [Yang và cộng sự, ICML 2021](https://proceedings.mlr.press/v139/yang21k.html) | Tối ưu AUC từng phần hai phía đã tập trung vào dương điểm thấp và âm điểm cao. | Hiệu hai trung bình đuôi là surrogate đơn giản. Không đồng nhất với tối ưu chính xác log-TAR. Câu hỏi kiểm chứng riêng là ảnh học cho từng nhánh có trùng ảnh backbone từng thấy hay không. |

## Phân biệt cải thiện vector và thay cách tính điểm

Với $d_i$ là hướng trung bình đã chuẩn hóa, $u$ là trục đơn vị chung, $b_i=r_i^2/2$, $h_i=\sqrt{1-b_i^2}$ và $e_i=d_i^\top u$, vector $z_i=\mathrm{norm}(b_i d_i+h_i u)$ cho

$$
z_i^\top z_j=
\frac{b_i b_j d_i^\top d_j+h_i h_j+b_i h_j e_i+b_j h_i e_j}
{\sqrt{1+2b_i h_i e_i}\sqrt{1+2b_j h_j e_j}}.
$$

Khi $e_i=e_j=0$, khoảng cách cosine là $b_i b_j(1-d_i^\top d_j)+1-\cos(\theta_i-\theta_j)$ với $\theta_i=\arccos b_i$. Thành phần đầu thay đổi khoảng cách theo từng ảnh. Thành phần sau phạt cặp có mức đồng thuận khác nhau. Trường hợp hệ số hằng và trục trực giao giữ nguyên thứ tự mọi cặp. Khi $e$ khác 0, các số hạng chéo có thể gây hại. Đây là lý do kiểm tra trục ngẫu nhiên, dấu, bản trực giao và cặp âm cùng ít đồng thuận.

Nếu bản 513 và bản trực giao hóa cho kết quả tương tự, có thể đề xuất cách giữ giao diện cosine ở 512 và mô tả sự phân bố lại lỗi. Không thể quy lợi ích cho riêng thành phần gốc theo $u$. Nếu hiệu chỉnh điểm trực tiếp cũng đạt mức tương tự, cần ghi rõ giới hạn đó. Chưa xác lập tính mới của toàn bộ họ phép nâng hay ưu thế trên các hệ thống nhận diện quy mô lớn.
