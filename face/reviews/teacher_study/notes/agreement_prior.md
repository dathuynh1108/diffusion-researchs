# Đồng thuận về sự hiện diện trong tập tham chiếu

**Kết luận.** Công thức log đồng thuận đã có tiền lệ toán học trực tiếp. Trong xác minh khuôn mặt, tích hai đầu ra của cùng một bộ phân loại nhị phân cũng đã được dùng. Chưa xác nhận công trình kết hợp đúng ba yếu tố gồm ước lượng riêng cho từng ảnh về khả năng danh tính hiện diện trong một tập tham chiếu không nhãn, học từ các danh tính huấn luyện, rồi cộng log đồng thuận vào logit cosine để xác minh 1:1. Phạm vi này là giả thuyết cần kiểm chứng, chưa đủ căn cứ xác lập tính mới.

## Tiền lệ gần nhất

| Nguồn sơ cấp | Mức trùng |
|---|---|
| Bhatta và cộng sự, [*Are you In or Out (of gallery)? Wisdom from the Same-Identity Crowd*](https://openaccess.thecvf.com/content/ICCV2025W/CV4BIOM/papers/Bhatta_Are_you_In_or_Out_of_gallery_Wisdom_from_the_ICCVW_2025_paper.pdf), ICCV Workshops 2025 | Học dự đoán một người có mặt trong thư viện 1:N từ thứ hạng các ảnh khác của danh tính đứng đầu. Cách tạo đặc trưng cần biết ảnh nào cùng danh tính trong thư viện. |
| Pangelinan và cộng sự, [*Rank-1 Identity Consensus Predicts Gallery Enrollment in 1:N Face Matching More Accurately than Score Thresholding*](https://arxiv.org/abs/2607.12903), arXiv 2026 | Xét đồng thuận về danh tính đứng đầu giữa nhiều bộ so khớp cho **một** truy vấn. Bài toán ở đây so hai xác suất hiện diện của **hai** ảnh. |
| Kumar và cộng sự, [*Attribute and Simile Classifiers for Face Verification*](https://www.cs.columbia.edu/CAVE/publications/pdfs/Kumar_ICCV09.pdf#page=5), ICCV 2009, §3.4 | Trong xác minh 1:1, dùng tích có dấu $ab$ và $\lvert a-b\rvert$ của hai đầu ra phân loại thuộc tính hoặc độ giống người tham chiếu, có trọng số Gauss rồi học SVM. Với $a=2p-1,b=2q-1$, số hạng đang xét bằng $\log(1+ab)$. |
| Breuel, [*On the Relationship between the Posterior and Optimal Similarity*](https://arxiv.org/pdf/0712.0130#page=3), bản arXiv 2007, (7)–(8) | Độ tương tự Bayes hai lớp cho đúng $pq+(1-p)(1-q)$ khi hai nhãn được rút độc lập theo hai hậu nghiệm. Ở đây lớp là trạng thái hiện diện, nhiều người cùng thuộc một lớp. |
| Jebara, Kondor và Howard, [*Probability Product Kernels*](https://jmlr.csail.mit.edu/papers/volume5/jebara04a/jebara04a.pdf#page=4), JMLR 2004, (3) | Với $\rho=1$ và hai phân phối Bernoulli, nhân tích xác suất bằng biểu thức trên trước khi nhân 2 và lấy log. Tính xác định dương của nhân gốc không tự động chuyển sang log. |
| Ghahramani và Heller, [*Bayesian Sets*](https://papers.nips.cc/paper_files/paper/2005/file/182e6c2d3d78eef40e5dac7da77a748f-Paper.pdf#page=2), NeurIPS 2005, (1)–(2) | Tỷ số mật độ chung trên tích hai mật độ biên so mô hình dùng chung tham số ẩn với hai lần rút độc lập. Áp dụng cho hai quan sát và một biến ẩn nhị phân cho diễn giải bên dưới. |
| Kong và Schoenebeck, [*Water from Two Rocks*](https://arxiv.org/pdf/1802.08887#page=13), EC 2018, định nghĩa 4.2 và ví dụ 4.3. Cao và cộng sự, [*Max-MIG*](https://arxiv.org/pdf/1905.13436#page=5), ICLR 2019, (1) và bảng 1 | **Trùng công thức trực tiếp.** Thành phần thưởng cho cặp cùng nhiệm vụ với phân kỳ KL là $1+\log\sum_z p_z q_z/\pi_z$. Với hai lớp cân bằng, bỏ hằng số 1 cho đúng số hạng đề xuất. Hàm mục tiêu huấn luyện đầy đủ của các bài này còn xét cặp khác nhiệm vụ. |

## Khi nào có thể diễn giải là bằng chứng Bayes?

Cố định tập tham chiếu $R$. Đặt $Z=1$ khi có ít nhất một ảnh của danh tính đó trong $R$, $\pi=P(Z=1)\in(0,1)$. Gọi $u,v$ là hai quan sát dùng để dự đoán trạng thái, với hậu nghiệm $p,q$ cùng tính theo tiên nghiệm $\pi$. Giả thuyết chung rút một $Z$ rồi sinh $u,v$ độc lập có điều kiện theo $Z$. Giả thuyết đối chiếu rút hai trạng thái độc lập, dùng cùng các phân phối quan sát theo trạng thái. Theo Bayes,

$$
A_\pi=\log\frac{\sum_z \pi_z f(u\mid z)g(v\mid z)}{f(u)g(v)}
=\log\left[\frac{pq}{\pi}+\frac{(1-p)(1-q)}{1-\pi}\right]
=\log\left[1+\frac{(p-\pi)(q-\pi)}{\pi(1-\pi)}\right].
$$

Tại $\pi=1/2$, $A_\pi=\log(2[pq+(1-p)(1-q)])$. Nếu tỷ lệ hiện diện thay đổi, cần kiểm tra lại hiệu chuẩn của cả hai hậu nghiệm trước khi thay $\pi$. **Dùng chung trạng thái yếu hơn cùng danh tính.** Hai ảnh cùng người có thể còn phụ thuộc sau khi biết $Z$. Hai người khác nhau có thể cùng hiện diện hoặc cùng vắng mặt. Nếu các đặc trưng dự đoán $Z$ và cosine cùng lấy từ embedding, phép cộng điểm có thể đếm lặp bằng chứng. Cần ước lượng phần thông tin bổ sung khi đã biết cosine để diễn giải điểm tổng như log tỷ số khả năng xác minh.

## Đối chứng quyết định

- Với tiên nghiệm cân bằng, $(p,q)=(0.1,0.1)$ và $(0.9,0.9)$ đều cộng $\log(1.64)$, còn $(0.9,0.1)$ cộng $\log(0.36)$. Nếu một đầu bằng $0.5$ thì mức cộng bằng 0. Cần so với $\min(A_{1/2},0)$ để tách tác dụng phạt bất đồng và thưởng đồng thuận, đồng thời so với tích có dấu $ab$ và độ lệch $|p-q|$.
- Tạo nhãn hiện diện cho dữ liệu huấn luyện bằng các tập tham chiếu dựng từ danh tính huấn luyện. Loại ảnh truy vấn và bản sao khỏi tập tham chiếu. Khi đánh giá, cố định cùng một tập cho hai đầu và chỉ dùng nhãn thật để phân tích. Tách lỗi chấp nhận nhầm thành các nhóm cùng có mặt, cùng vắng mặt và chỉ một bên có mặt. Cặp cùng người chỉ có hai trạng thái thật đầu tiên.
- Giữ nguyên cặp ảnh, thay đổi có kiểm soát tỷ lệ danh tính được đại diện ở cùng kích thước tập. Báo cáo TAR tại cùng ngân sách sai và FMR khi chuyển ngưỡng đã khóa. Nếu mọi người đều vắng mặt, trạng thái thật là hằng số. Mọi thay đổi thứ hạng khi đó phải đến từ biến thiên dự đoán hoặc tín hiệu khác.

*Phạm vi.* Tra cứu web và chỉ mục bài báo ngày 31/12/2026 UTC theo các cụm “gallery enrollment”, “in-gallery out-of-gallery”, “attribute and simile classifiers”, “Bayesian similarity”, “probability product kernels”, “Bayesian Sets” và “posterior agreement mutual information”. Các đối chứng trên là đề xuất thiết kế thực nghiệm.
