# Xác minh hai ảnh đơn với phép biến đổi học trước

**Phạm vi.** Mỗi giao dịch chỉ nhận hai ảnh, mỗi bên một ảnh. Khi suy luận, hệ thống giữ trọng số mô hình, thống kê tổng hợp và ngưỡng đã khóa. Không tra cứu ảnh, vector, mẫu đại diện theo người hay đồ thị mẫu huấn luyện. Mọi phép ước lượng và chọn siêu tham số cần tách danh tính khỏi tập đánh giá.

**Kết luận.** Biến đổi tuyến tính rồi tính cosine, giảm biến thiên trong cùng người, học phép chiếu từ đồ thị và hiệu chỉnh góc mặt trên bộ trích đặc trưng đóng băng đều đã có tiền lệ. Phần cần chứng minh là cấu trúc đường đi trên dữ liệu huấn luyện có giúp phân biệt các cặp khó hơn một phép biến đổi hiệp phương sai cùng kích thước hay không.

## Đối chứng gần nhất

| Nguồn sơ cấp | Ý nghĩa cho phép thử |
|---|---|
| Barkan và cộng sự, [*Fast High Dimensional Vector Multiplication Face Recognition*](https://openaccess.thecvf.com/content_iccv_2013/papers/Barkan_Fast_High_Dimensional_2013_ICCV_paper.pdf#page=3), ICCV 2013, §3, §5–6 | **Tiền lệ trực tiếp trên LFW 1:1.** Nhánh tuyến tính dùng $M=W^{-1/2}LP$ rồi tính cosine giữa $Mx,My$ với PCA, LDA và chuẩn hóa hiệp phương sai trong lớp (WCCN). Nhánh Diffusion Maps ở §6.2 cần tính chuyển tiếp từ ảnh mới tới từng mẫu huấn luyện, nên nằm ngoài giao thức này. [Hatch và cộng sự, Interspeech 2006, (2)](https://www.isca-archive.org/interspeech_2006/hatch06_interspeech.pdf) đã co $W$ về ma trận đơn vị trong xác minh người nói. |
| Tomé và cộng sự, [*Variability Compensation using NAP for Unconstrained Face Recognition*](https://bidalab.eps.uam.es/static/files/CONTEXTS2012_PTome.pdf#page=5), PAAMS 2012 | Chiếu bỏ các phương chính của phần dư sau khi trừ trung bình từng người. Đối chứng phù hợp là học $I-U_rU_r^\top$ trên tập huấn luyện rồi dùng cosine. Bài gốc dùng dữ liệu đích để ước lượng phép chiếu và bộ so khớp dựa trên từ điển. |
| He và cộng sự, [*Laplacianfaces*](https://doi.org/10.1109/TPAMI.2005.55), TPAMI 2005. Sugiyama, [*Local Fisher Discriminant Analysis*](https://jmlr.org/papers/volume8/sugiyama07b/sugiyama07b.pdf#page=7), JMLR 2007, §3 | Đã có phép chiếu tuyến tính học từ Laplacian của đồ thị và ma trận phân tán gán trọng số cục bộ cho cặp cùng lớp. LFDA đầy đủ còn dùng phân tán giữa lớp. |
| Radenović và cộng sự, [*Fine-Tuning CNN Image Retrieval*](https://arxiv.org/pdf/1711.02512#page=6), TPAMI 2019, (7). [KISSME](https://www.tugraz.at/institute/icg/research/team-bischof/learning-recognition-surveillance/downloads/kissme), CVPR 2012. Liao và cộng sự, [*XQDA*](https://www.cv-foundation.org/openaccess/content_cvpr_2015/papers/Liao_Person_Re-Identification_by_2015_CVPR_paper.pdf#page=4), CVPR 2015, §4 | Trong truy hồi ảnh đã có làm trắng từ hiệu vector cặp dương. KISSME dùng hiệu hai ma trận nghịch đảo hiệp phương sai cặp cùng và khác người. XQDA học thêm không gian con giữa hai góc nhìn trong tái nhận dạng người. Chuyển sang ảnh chính diện và nghiêng là phép áp dụng cần đo lại. |
| Chen và cộng sự, [*Bayesian Face Revisited*](https://www.microsoft.com/en-us/research/wp-content/uploads/2012/01/JointBayesian.pdf#page=4), ECCV 2012. Prince và cộng sự, [*Tied Factor Analysis*](https://www.elderlab.yorku.ca/wp-content/uploads/2016/12/PrincePAMI08.pdf), TPAMI 2008. Li và cộng sự, [*Cross-pose Face Recognition by CCA*](https://arxiv.org/pdf/1507.08076), arXiv 2015 | Đối chứng lần lượt là điểm toàn phương trên cặp có thành phần riêng mỗi ảnh, biến danh tính chung với phép sinh phụ thuộc góc, và hai phép chiếu từ cặp khác góc cùng người. Cần cho mọi phương pháp cùng quyền truy cập thông tin góc khi thử. |
| Cao và cộng sự, [*DREAM*](https://openaccess.thecvf.com/content_cvpr_2018/papers/Cao_Pose-Robust_Face_Recognition_CVPR_2018_paper.pdf#page=4), CVPR 2018, §3.3. Stanishev và cộng sự, [ICIP 2025](https://cmsworkshops.com/ICIP2025/view_paper.php?PaperNum=1607), [Bảng 1](https://arxiv.org/pdf/2505.16412#page=4) | DREAM gắn nhánh hiệu chỉnh theo góc vào mạng cố định. Stanishev đóng băng hai bộ trích ResNet50 huấn luyện với ArcFace ở giai đoạn hai. Tác giả báo cáo CFP-FP từ 98,48% lên 98,67% khi cùng dùng MS1M và PoseSim. Đây là độ chính xác, chưa cho biết TAR tại FMR $10^{-4}$. |
| Öztürk và cộng sự, [*TEMPER*](https://arxiv.org/pdf/2604.11250), arXiv 2026 | Học biến đổi tuyến tính hậu xử lý ArcFace có ràng buộc giữ tương tự của cặp cùng người. Mục tiêu là giảm rò rỉ thuộc tính, có đánh giá tới FMR $10^{-4}$. Kết quả trên IJB-C và RFW không trực tiếp xác lập cải thiện cho cặp chính diện và nghiêng. |

## Khi nào khuếch tán chỉ lặp lại WCCN?

Với $X$ chứa các vector theo cột, đồ thị vô hướng có trọng số $a_{ij}$ và Laplacian $L=D-A$,

$$
XLX^\top=\tfrac12\sum_{ij}a_{ij}(x_i-x_j)(x_i-x_j)^\top.
$$

Nếu mỗi người có một đồ thị đầy đủ với $L_c=I-\mathbf1\mathbf1^\top/n_c$, thì $L_c^2=L_c$ và $I-e^{-tL_c}=(1-e^{-t})L_c$. Vì vậy $X(I-e^{-tL})X^\top$ chỉ thay đổi tỷ lệ phân tán trong lớp. Khi số ảnh mỗi người bằng nhau, chuẩn hóa này cho WCCN tới một hệ số. Với số ảnh khác nhau cần khớp trọng số mỗi người. Nếu có điều chuẩn, phải khớp cả tỷ lệ điều chuẩn. Lập luận này chỉ áp dụng cho dạng đồ thị và phép lọc đã nêu.

**Phép thử có thể bác bỏ giả thuyết.** So cosine gốc, NAP, WCCN có co, làm trắng cặp khác góc, LFDA hoặc XQDA và bộ lọc nhiều bước. Giữ cố định dữ liệu, số chiều, chuẩn hóa và ngân sách chọn siêu tham số. So riêng đồ thị gốc với một bước và đồ thị đảo cạnh bảo toàn bậc cùng số cặp theo góc. Báo cáo TAR tại cùng ngân sách chấp nhận nhầm và FMR khi chuyển ngưỡng đã khóa. Để quy lợi ích cho cấu trúc nhiều bước, kết quả cần vượt các đối chứng này và lặp lại trên danh tính mới.

*Phạm vi tra cứu ngày 31/12/2026 UTC.* Web và chỉ mục bài báo theo WCCN, NAP, Laplacianfaces, LFDA, KISSME, XQDA, cross-pose CCA và frozen ArcFace post-processing. Đây là rà soát có mục tiêu.
