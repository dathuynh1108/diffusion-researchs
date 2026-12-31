# Học xác minh khi kho phụ thiếu một trong hai người

**Tiền lệ gần nhất về cách tạo dữ liệu** là cho cùng một truy vấn khuôn mặt xuất hiện hai lần, lần có và lần thiếu toàn bộ ảnh của người đó trong kho. **Tiền lệ gần nhất về hàm điểm** là học hồi quy logistic từ điểm gốc và hai dãy điểm so với kho. Trong sáu nguồn dưới đây, chưa xác nhận thí nghiệm vừa giữ nguyên cặp và nhãn xác minh 1:1, vừa so hai cách phân bố sự hiện diện có cùng biên trên từng người như [MASK_PLAN](../MASK_PLAN.md). Phạm vi này chưa xác lập tính mới.

| Công trình | Phần trùng và giới hạn |
|---|---|
| [Bhatta và cộng sự, ICCVW 2025, §5 và hình 4](https://openaccess.thecvf.com/content/ICCV2025W/CV4BIOM/papers/Bhatta_Are_you_In_or_Out_of_gallery_Wisdom_from_the_ICCVW_2025_paper.pdf#page=5) | Đăng ký bốn ảnh khác của người trong truy vấn, rồi loại toàn bộ ảnh đó và tìm lại. Huấn luyện phân loại có mặt hay vắng mặt bằng thứ hạng các ảnh cùng danh tính với kết quả đầu tiên. Đích học thay đổi theo kho và cần biết nhóm ảnh cùng người. Ở đây đích học là nhãn của cặp cố định. |
| [Tistarelli, Sun và Poh, IEEE TIFS 2014, §III và công thức 5](https://yunliansun.github.io/papers/DiscriminativeCohort.pdf#page=5) | Hồi quy logistic hợp nhất điểm gốc với hệ số đa thức mô tả hai dãy điểm tham chiếu đã sắp xếp. Có tiền lệ cụ thể về học điểm từ thông tin của hai phía, kể cả đối chứng chỉ dùng kho. |
| [Su và cộng sự, *LocalScore*, bản arXiv 2026, công thức 3–4](https://arxiv.org/pdf/2602.01012#page=3) | Cộng cosine thứ $k$ ở mức ảnh vào điểm đứng đầu ở mức danh tính. Đây là kết hợp có điều kiện theo mật độ lân cận, dùng quy tắc cố định. Cần phân biệt thứ hạng cosine với tổng trọng số cạnh và với các điểm H2, H3. |
| [Shen và cộng sự, STAR-FC, CVPR 2021, thuật toán 1 và bảng 2](https://openaccess.thecvf.com/content/CVPR2021/papers/Shen_Structure-Aware_Face_Clustering_on_a_Large-Scale_Graph_With_107_Nodes_CVPR_2021_paper.pdf#page=4) | Lấy mẫu cụm mặt cùng các cụm gần để có cạnh âm khó, chọn ngẫu nhiên cụm và nút rồi dựng lại đồ thị. Mục tiêu là dự đoán cạnh trong đồ thị dùng để phân cụm. Khi bỏ cả cụm, các cặp cần dự đoán cũng có thể biến mất. |
| [Gordo và cộng sự, *Attention-Based Query Expansion Learning*, ECCV 2020, §4.1](https://arxiv.org/pdf/2007.08019#page=10) | Học mở rộng truy vấn với 5 mẫu âm mỗi mẫu dương, chọn 32–64 láng giềng và bỏ ngẫu nhiên từng láng giềng theo xác suất riêng cho truy vấn. Bỏ vài ảnh vẫn có thể để lại ảnh khác của cùng người. |
| [Rong và cộng sự, *DropEdge*, ICLR 2020](https://arxiv.org/abs/1907.10903) | Bỏ ngẫu nhiên một phần cạnh khi huấn luyện GCN. Thay toàn bộ ảnh của một người bằng ảnh người ngoài còn làm xuất hiện láng giềng mới, thay hạng và trọng số. |

## Thiếu một phía và thiếu một nửa kho

Trong [mã thí nghiệm](../analysis/masking.py), đối chứng chính A học với kho đủ và kho ngoài. B học với hai kho bù, phủ lần lượt 39 và 40 trên 79 người. Học chỉ bằng kho đủ là đối chứng phụ. **B chỉ tạo đúng một phía có mặt cho các cặp khác người thuộc hai nửa đối nhau**, tức $2\times39\times40\times16=49.920$ trong 98.592 lượt âm mỗi kho, bằng $40/79$. Khi đổi nửa, các lượt đó chuyển $10\leftrightarrow01$. Các lượt âm còn lại và tất cả lượt dương chuyển $11\leftrightarrow00$. Thay một nửa kho còn thay bối cảnh của các cặp khác. Can thiệp cô lập một người cần giữ nguyên mọi vị trí còn lại.

## Một đối chứng dễ bỏ sót

Gọi $M_P,M_F$ là chỉ báo **thật** của hai người có mặt trong kho. Xét ví dụ lý tưởng thay hai cosine lớn thứ hai trong `support` bằng hai chỉ báo này. Với cả A và B, mỗi cặp xuất hiện hai lần có cùng nhãn $y$, cosine $s$ và cùng trọng số. Hai vector đã trừ trung bình $m=(M_P-1/2,M_F-1/2)$ đối nhau. Tại hệ số của $m$ bằng 0, đóng góp của cặp vào gradient logistic theo hai hệ số đó bằng

$$
[\sigma(b+\beta s)-y]\,(m+(-m))=0.
$$

Tính lồi và phạt L2 dương buộc hai hệ số tối ưu bằng 0. Dù vậy, $|M_P-M_F|$ bằng 1 chỉ ở lượt âm và chỉ trong B. Hồi quy cộng tuyến tính không biểu diễn được dấu hiệu này. Hai cosine thật còn phụ thuộc chất lượng ảnh và người ngoài, nên kết luận hệ số bằng 0 chỉ áp dụng cho ví dụ lý tưởng.

**Kiểm tra mô phỏng.** Dùng một lượt mỗi cặp trong 79 người với $s_{ij}=\tanh(Z_{ij}+0{,}8\,1_{i=j})$, $Z$ Gaussian chuẩn từ `numpy.random.default_rng(73)`, lấy 39 người đầu cho nửa thứ nhất. [Hàm logistic](../analysis/learn_cohort.py) với `tilt=0` cho độ lớn hai hệ số hiện diện dưới $10^{-12}$ ở A và B. Thêm $|M_P-M_F|$ cho hệ số −3,84 ở B. Đây là kiểm tra cơ chế trên dữ liệu giả lập.

**Đối chứng hậu kiểm đề xuất.** Cho $q_P,q_F$ là hai cosine lớn thứ hai, so `support` với chính nó thêm $|q_P-q_F|$ và $q_Pq_F$ trước khi quy chênh lệch của `local` cho thông tin từ trọng tâm. Chỉ báo hiện diện thật dùng để dựng kho và phân tầng. Giữ cùng cặp âm giữa A và B. Nếu cần chọn âm khó, khóa danh sách theo cosine gốc chung trước khi thay kho. Dùng thêm một thang chuẩn hóa chung ước lượng trên tập học để kiểm tra tác động của phạt L2, vì chuẩn hóa riêng từng chế độ thay mức phạt trên hệ số ở thang gốc.

Tra cứu có mục tiêu ngày 31/12/2026 UTC với *in-gallery versus out-of-gallery training, discriminative cohort score fusion, local density, face graph sampling hard negatives, query expansion neighbor dropout, DropEdge*. Không truy cập ảnh hay embedding.
