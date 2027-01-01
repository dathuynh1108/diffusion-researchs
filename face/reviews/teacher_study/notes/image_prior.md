# Định vị câu hỏi tự chưng cất qua đồ thị

Đây là rà soát có mục tiêu cho [thí nghiệm ảnh](../../../IMAGE_PLAN.md) và [phép can thiệp cuối lịch](../../../IMAGE_LATE_PLAN.md). Truy vấn tập trung vào thời điểm dừng chưng cất, khuếch tán quan hệ trong lô, chưng cất trong nhận diện khuôn mặt, chuẩn hóa sau khi bỏ đường chéo và suy biến biểu diễn trong lớp. Không coi việc chưa tìm thấy thiết kế giống hệt là bằng chứng về tính mới tuyệt đối.

## Những phần đã có tiền lệ

| Công trình | Điều đã được nghiên cứu | Hệ quả cho luận án |
|---|---|---|
| [Cho và Hariharan, ICCV 2019, tr. 4](https://arxiv.org/pdf/1910.01348#page=4) | Dừng loss chưng cất sớm và tiếp tục tối ưu phân loại. Bài cũng phân biệt dừng chưng cất với dừng huấn luyện teacher sớm. | Không nhận tính mới cho việc tắt teacher giữa lịch. |
| [AdaDistill, ECCV 2024](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/07206.pdf) | Chưng cất tâm lớp thích nghi trong huấn luyện nhận diện khuôn mặt với biên góc. | Nêu rõ teacher ở đây là phân phối chuyển tiếp được tính lại từ cùng embedding và nhãn. |
| [OBD-SD, Visual Intelligence 2024](https://link.springer.com/article/10.1007/s44267-024-00051-0) | Dùng khuếch tán có khởi động lại trên quan hệ trong lô để tự chưng cất. | Khuếch tán trong lô tự nó đã có tiền lệ. Cần đối chứng về thành phần được giữ khi tắt một phần loss. |
| [Rosenthal và cộng sự, mệnh đề 2](https://www.probability.ca/jeff/ftpdir/rejectionfree.pdf#page=8) | Khi mẫu số dương, xóa đường chéo rồi chia cho xác suất thoát chính là ma trận chuyển của chuỗi nhảy. | Với mỗi khối tám ảnh, Cut áp dụng điều này cho từng $P^t$. Đường đi vẫn có thể quay về ở giữa. |
| [SupCon, NeurIPS 2020, công thức 2](https://proceedings.neurips.cc/paper_files/paper/2020/file/d89a66c7c80a29b1bdbab0f2a1a94af8-Paper.pdf#page=4) | Trung bình log xác suất dương, loại chỉ số mốc. | Đích đều U là đối chứng trực tiếp với cùng student. |
| [Chen và cộng sự, ICML 2022](https://proceedings.mlr.press/v162/chen22d.html) và [Lee và cộng sự, AISTATS 2025](https://proceedings.mlr.press/v258/lee25a.html) | Suy biến trong lớp liên quan đến mất phân biệt giữa các biểu diễn trong cùng lớp. | Đo thêm phương sai nội lớp, phổ hiệp phương sai và TAR. Cosine giữa hai gradient không trả lời câu hỏi này. |

## Khoảng trống thực nghiệm

Trong cấu hình đặc thù của repo, teacher cứng lấy cùng kernel với student, bỏ cạnh khác người rồi chuẩn hóa. Độ lệch một bước **sau khi điều kiện hóa theo đúng người** bằng 0 bởi cấu trúc. Với nhiều bước, [phân rã KL](teacher.md) cho phép giữ nguyên hạng loss cho xác suất về đúng danh tính và chỉ bỏ phần khớp phân phối điểm cuối trong danh tính. Đối chứng A5v2 trừ A3 với cùng tiền sử 30 epoch kiểm tra giá trị của phần khớp đó ở 47 epoch cuối. A3 trừ tắt muộn kiểm tra phần khối lượng với cùng tiền sử. Việc tách hai tác động trên cùng checkpoint rồi chấm xác minh một ảnh mỗi phía ở FMR thấp là câu hỏi cụ thể có thể bảo vệ trước các tiền lệ trên.

Đối với student một bước, ký hiệu $Q_{it}$ là đích đã loại đường chéo và chuẩn hóa sau $t$ bước, $r_{it}$ là xác suất quay về ảnh gốc và $U_i$ là đích đều. Khi đó

$$
M_i-C_i=\frac13\sum_{t=2}^4 r_{it}(U_i-Q_{it}),\qquad
\mathrm{TV}(M_i,C_i)\leq\frac13\sum_{t=2}^4 r_{it}\mathrm{TV}(U_i,Q_{it}).
$$

Với đích dừng gradient, hiệu gradient entropy chéo theo logits ngoài đường chéo của một hàng bằng $C_i-M_i$. Hệ thức này áp dụng trước khi lan truyền ngược qua cosine và encoder. Nếu cosine của mọi cặp ảnh khác nhau trong mỗi người bằng nhau, $r_{i2}=1/7$ nhưng Move, Cut và U đều trùng. Từ đó phải đo cả khoảng cách giữa đích, chênh gradient và kết quả xác minh.

Kể cả khi Move vượt Cut và U, cần thêm can thiệp giữ tổng khối lượng, entropy hàng hoặc hoán vị có kiểm soát để quy lợi ích riêng cho việc gán trọng số đúng ảnh. [Thảo luận trước](return_prior.md) trình bày chi tiết các giới hạn. Phép chiếu tĩnh 128 chiều dùng tiêu chuẩn phổ, khác hàm mục tiêu khi huấn luyện toàn encoder.
