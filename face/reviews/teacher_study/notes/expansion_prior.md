# Điểm chéo giữa vector gốc và vector mở rộng

**Kết luận.** Đã có tiền lệ trực tiếp trong xác minh khuôn mặt cho phép lấy trung bình hai điểm, mỗi điểm giữ nguyên một đầu và dùng mô hình thích nghi ở đầu kia. Việc gộp các láng giềng có trọng số ở cả phía truy vấn và phía cơ sở dữ liệu cũng có tiền lệ. Trong các bài kiểm tra dưới đây, chưa xác nhận công trình dùng đồng thời đúng quy tắc ngưỡng tham chiếu, cập nhật bằng trọng tâm cục bộ, chuẩn hóa từng đầu và lấy trung bình chéo. Kết quả tra cứu này chưa đủ để khẳng định tính mới.

## Mức độ tương đồng

| Công trình | Phần trùng và giới hạn |
|---|---|
| Wolf, Hassner và Taigman, [*The One-Shot Similarity Kernel*](https://talhassner.github.io/home/projects/Ossk/WolfHassnerTaigman_ICCV09.pdf#page=2), ICCV 2009, §1–2 | Điểm OSS lấy trung bình hai dự đoán. Mỗi bộ phân loại học từ một đầu và tập mẫu nền rồi đánh giá đầu đối diện. Tiền lệ ở đây là cách kết hợp điểm OSS. Kết quả về tính chất kernel trong bài phụ thuộc vào mô hình phân loại cụ thể. |
| Crosswhite và cộng sự, [*Template Adaptation for Face Verification and Identification*](https://doi.org/10.1109/FG.2017.11), IEEE FG 2017, [§3 và §4.1](https://arxiv.org/pdf/1603.03958#page=4) | Tiền lệ sát nhất về công thức. Trên IJB-A, tác giả xét $\tfrac12[P(q)+Q(p)]$, với $P(q)=w_P^\top q+b_P$ và tương tự cho chiều kia. Thay $w_P,w_Q$ bằng hai vector đã mở rộng và đặt hai hệ số chặn bằng 0 sẽ cho đúng dạng điểm chéo. Bài gốc thích nghi bằng SVM với mẫu âm. |
| Radenović, Tolias và Chum, [*Fine-Tuning CNN Image Retrieval with No Human Annotation*](https://arxiv.org/pdf/1711.02512#page=6), TPAMI 2019, §5.3 | $\alpha$QE lấy tổ hợp truy vấn và láng giềng với trọng số phụ thuộc lũy thừa độ tương tự. Đây là tiền lệ cho phép cập nhật một đầu. |
| Gordo và cộng sự, [*Attention-Based Query Expansion Learning*](https://arxiv.org/pdf/2007.08019#page=5), ECCV 2020, [§3.4](https://arxiv.org/pdf/2007.08019#page=8) | Học trọng số cho láng giềng và áp dụng cả cho mở rộng truy vấn (QE) lẫn làm giàu cơ sở dữ liệu (DBA). DBA lập chỉ mục trên vector đã cập nhật. Cần phân biệt giao thức này với việc giữ lại hai vector gốc để tính điểm chéo. |

## Đối chứng nhận diện cơ chế

Cho $x'=(x+\mu_x)/Z_x$, $Z_x=\|x+\mu_x\|>0$, trong đó $\mu_x=0$ nếu không đạt ngưỡng và $x$ đã chuẩn hóa. Đặt $d_x=x'-x$, $S_0=q^\top t$, $S_b=q'^\top t'$ và $S_c=(q^\top t'+q'^\top t)/2$. Khai triển trực tiếp cho

$$
\frac{S_0+S_b}{2}-S_c=\frac{d_q^\top d_t}{2},
\qquad
S_b-(2S_c-S_0)=d_q^\top d_t.
$$

So sánh $S_c$ với $(S_0+S_b)/2$ giữ nguyên hệ số của hai số hạng tuyến tính. So sánh $2S_c-S_0$ với $S_b$ kiểm tra cùng giả thuyết ở mức cập nhật đầy đủ. Nếu chỉ một đầu thay đổi thì $S_c=(S_0+S_b)/2$ chính xác. Lợi ích so với $S_b$ khi đó có thể hoàn toàn do giảm mức cập nhật. Nếu mục tiêu là loại riêng tích **hai trọng tâm trước chuẩn hóa** thì đối chứng thích hợp là $S_b-\mu_q^\top\mu_t/(Z_q Z_t)$. Hai cách loại tích khác nhau do hệ số chuẩn hóa.

Nên báo cáo bốn nhóm theo trạng thái đạt ngưỡng của từng đầu, thêm hai điểm một chiều $q^\top t'$ và $q'^\top t$, giữ nguyên tập tham chiếu và hiệu chuẩn ngưỡng quyết định riêng cho từng quy tắc. Đo cả TAR tại cùng ngân sách sai trên ROC và số chấp nhận nhầm khi chuyển ngưỡng đã khóa. Chỉ nhóm cả hai đầu cùng thay đổi mới giúp kiểm tra tác dụng của $d_q^\top d_t$.

*Phạm vi tra cứu ngày 31/12/2026.* Tra cứu web và chỉ mục bài báo theo các cụm “bidirectional query expansion original database augmented similarity”, “symmetric face verification template adaptation one-shot similarity” và “QE DBA confidence threshold”. Đối chiếu công thức trong các bản toàn văn dẫn ở trên.
