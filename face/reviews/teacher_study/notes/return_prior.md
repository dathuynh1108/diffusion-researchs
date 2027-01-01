# Xác suất quay về chính ảnh trong chưng cất qua đồ thị

**Tắt cạnh tự nối chưa loại xác suất quay về.** Với ma trận chuyển $P$ có $P_{ii}=0$, sau hai bước vẫn có $(P^2)_{ii}=\sum_jP_{ij}P_{ji}$. Xóa đường chéo của $P^t$ chỉ loại các đường **kết thúc** tại ảnh gốc. Đường $i\to j\to i\to k$ với $k\ne i$ vẫn được tính ở bước ba. Cấm quay ngược ngay từng bước lại là một quy tắc khác.

## Các tiền lệ gần nhất

| Nguồn gốc | Điều đã được thực hiện |
|---|---|
| Zeng và cộng sự, [OBD-SD, Visual Intelligence 2024, mục 3.2–3.3](https://link.springer.com/article/10.1007/s44267-024-00051-0) | Tự chưng cất quan hệ qua khuếch tán trong lô. Phần dựng đồ thị đặt $W_{ii}=0$. Công thức (5) truyền ma trận tương đồng có khởi động lại. Đường chéo của ma trận tương đồng đã truyền không mặc nhiên là xác suất trở về của một chuỗi Markov. |
| Yang và cộng sự, [SeHGNN, AAAI 2023, tr. 5 bản tác giả](https://arxiv.org/pdf/2207.02547#page=5) | Xóa đường chéo **sau khi nhân** các ma trận kề để nút không nhận lại chính nhãn của nó. Đây là tiền lệ trực tiếp của thao tác loại đường quay về ở đầu ra. Bài không phân phối lại khối lượng cho ảnh cùng người. |
| Haeusser và cộng sự, [Learning by Association, CVPR 2017, công thức (3)–(7)](https://cvai.cit.tum.de/_media/spezial/bib/haeusser_cvpr_17.pdf#page=3) | Sau hành trình $A\to B\to A$, đích cho xác suất đều trên mọi mẫu cùng lớp, **kể cả mẫu khởi đầu**. Đây là tiền lệ về đích cùng nhãn khi đi nhiều bước. |
| Khosla và cộng sự, [Supervised Contrastive Learning, NeurIPS 2020, công thức (2)](https://proceedings.neurips.cc/paper_files/paper/2020/file/d89a66c7c80a29b1bdbab0f2a1a94af8-Paper.pdf#page=4) | Loại chỉ số mốc khỏi tập ứng viên rồi lấy trung bình log xác suất của các mẫu dương còn lại. Một biến thể khác của cùng ảnh gốc vẫn có thể là mẫu dương. Nếu cần ảnh chụp khác, phải tách theo ảnh nguồn. |
| Huang và cộng sự, [Evaluation-Oriented Knowledge Distillation for Deep Face Recognition, CVPR 2022, thuật toán 1](https://openaccess.thecvf.com/content/CVPR2022/papers/Huang_Evaluation-Oriented_Knowledge_Distillation_for_Deep_Face_Recognition_CVPR_2022_paper.pdf#page=5) | Chưng cất quan hệ giữa các cặp khuôn mặt liên quan đến sai khác TPR và FPR. Đây là đối chứng cho đích hướng tới quyết định xác minh, không phải bằng chứng cho hiệu quả chuyển xác suất quay về. |

## Điều cần kiểm chứng riêng

Gọi $T=P^t$ là đích teacher đã dừng gradient, $r_i=T_{ii}$, $U_i$ là phân phối đều trên các ảnh khác cùng người trong lô. Với $r_i<1$, đặt $Q_{ij}=T_{ij}/(1-r_i)$ khi $j\ne i$, $Q_{ii}=0$. Chuyển đều phần quay về cho các ảnh dương khác cho đích

$$
T'_i=(1-r_i)Q_i+r_i U_i.
$$

Phép chuyển này giữ nguyên từng xác suất khác người của $T_i$. Chỉ xóa đường chéo và chuẩn hóa lại sẽ nhân các xác suất ấy với $1/(1-r_i)$. Nếu $r_i=1$, đích chuyển đều là $U_i$ còn $Q_i$ không xác định. Cần có ít nhất một ảnh dương khác trong lô.

Với cùng phân phối student trên các ảnh ngoài đường chéo, entropy chéo của $T'_i$ **đúng bằng** tổ hợp hai entropy chéo với trọng số $1-r_i,r_i$. Gradient KL theo student cũng có đẳng thức tương ứng. Khi student dùng softmax cosine trực tiếp trên cùng tập ứng viên, nhánh $U_i$ chính là dạng SupCon ở công thức (2). Vì vậy, câu hỏi hẹp là **xác suất quay về có chọn đúng ảnh cần thêm giám sát cùng người hay không**. Giữ nguyên $Q_i$, so $r_i$ thật với trung bình theo từng độ sâu trong lô và với $r_i$ hoán vị giữa các mốc cùng mức khó. Báo riêng các hàng $r_i=1$. Nếu $Q_i=U_i$ thì mọi trọng số đều cho cùng đích.

Trong các nguồn đã rà, chưa thấy mô tả đúng phép chuyển trên cho xác minh khuôn mặt một ảnh bằng cosine. Điều này chưa xác lập tính mới. Riêng việc bỏ đường chéo, dùng đích đều cùng lớp hoặc khuếch tán trong lô đều có tiền lệ.
