# Nén vector xác minh bằng đặc trưng của mô hình dạy đóng băng

**Câu hỏi hẹp.** Hai bộ mã hóa khác kiến trúc được giữ cố định khi học phép chiếu. Khi xác minh 1:1, cả hai ảnh đều đi qua cùng bộ mã hóa nhỏ và cùng phép chiếu xuống $r$ chiều. Không dùng mô hình dạy, mẫu tham chiếu hay đồ thị ảnh khi suy luận. Mục tiêu cần đo là TAR tại FMR thấp với cùng ngân sách lưu vector.

## Những tiền lệ sát nhất

| Nguồn sơ cấp | Ranh giới của kết luận |
|---|---|
| Rubab, Tong và Ross, [*Compatibility of Face Embeddings Across Deep Neural Networks*](https://arxiv.org/pdf/2604.07282#page=4), bản tác giả ghi nhận đã được IJCB 2026 chấp nhận | §5.3 căn chỉnh đặc trưng hai mạng bằng Procrustes từ SVD của $X^\top Y$, hồi quy tuyến tính và ridge. Có xác minh giữa hai mô hình, báo cáo AUC và TMR tại FMR 1%. Đây là tiền lệ trực tiếp cho căn chỉnh khuôn mặt, với hai đầu thuộc hai mô hình. |
| Lewis và cộng sự, [*Representation Selection via Cross-Model Agreement using Canonical Correlation Analysis*](https://arxiv.org/pdf/2604.00921#page=5), arXiv 2026 | CCA hậu xử lý hai ViT đóng băng. Bảng II giảm chiều của mạng lớn, Bảng III chuyển thông tin từ mạng lớn sang mạng nhỏ **giữ nguyên chiều của mạng nhỏ**. Đánh giá bằng phân loại tuyến tính. |
| Sharma và Jacobs, [*Bypassing Synthesis*](https://www.cs.umd.edu/~bhokaal/files/documents/PLS_Face_Rec.pdf), CVPR 2011. Li và cộng sự, [*Cross-pose Face Recognition by CCA*](https://arxiv.org/pdf/1507.08076), arXiv 2015 | Đã học hai phép chiếu từ các cặp ảnh cùng người khác góc hoặc khác điều kiện bằng PLS và CCA. |
| Lee và cộng sự, [*Self-supervised Knowledge Distillation Using Singular Value Decomposition*](https://www.ecva.net/papers/eccv_2018/papers_ECCV/papers/SEUNG_HYUN_LEE_Self-supervised_Knowledge_Distillation_ECCV_2018_paper.pdf), ECCV 2018. Li và cộng sự, [*Rethinking Feature-Based Knowledge Distillation for Face Recognition*](https://openaccess.thecvf.com/content/CVPR2023/papers/Li_Rethinking_Feature-Based_Knowledge_Distillation_for_Face_Recognition_CVPR_2023_paper.pdf), CVPR 2023 | SVD trên đặc trưng trung gian và chênh lệch số chiều nội tại giữa mạng dạy và mạng học đã được nghiên cứu trong chưng cất. Các quy trình này còn huấn luyện mạng. |
| Chen và cộng sự, [*Blessing of Dimensionality*](https://openaccess.thecvf.com/content_cvpr_2013/papers/Chen_Blessing_of_Dimensionality_2013_CVPR_paper.pdf), CVPR 2013. Schroff và cộng sự, [*FaceNet*](https://openaccess.thecvf.com/content_cvpr_2015/papers/Schroff_FaceNet_A_Unified_2015_CVPR_paper.pdf), CVPR 2015, Bảng 5 | Đã có nén đặc trưng cho xác minh khuôn mặt và so các kích thước 64–512 chiều. Số chiều, số byte mỗi mẫu và chi phí chạy mạng là ba chỉ tiêu riêng. |

## Nhận diện đúng phép toán

Cho $X,Y$ chứa các vector huấn luyện theo hàng, đã trừ trung bình riêng, từ mạng nhỏ và mạng dạy. Viết $C=X^\top Y=U\Sigma V^\top$.

- Giữ $XU_r$ chính là phía mạng nhỏ của [PLS-SVD](https://papers.neurips.cc/paper_files/paper/2025/file/93fce71def4e3cf418918805455d436f-Paper-Conference.pdf#page=35) trên dữ liệu đã xử lý. Vì $CC^\top=X^\top(YY^\top)X$, đây cũng là [PCA có giám sát của Barshan và cộng sự](https://uwaterloo.ca/data-analytics/sites/default/files/uploads/documents/barshan_supervised_preprint.pdf), (11), với nhân tuyến tính của mạng dạy. Nếu $Y=X$ thì thu lại PCA. Nhân phải thêm $V_r^\top$ giữ nguyên cosine giữa hai đầu đã chiếu. Nhân thêm $\Sigma_r$ sẽ đổi trọng số các trục.
- Đặt $G_X=X^\top X+\lambda I$ và định nghĩa $G_Y$ tương tự. [CCA có điều chuẩn](https://ijcai.org/proceedings/2009/0207.pdf#page=2) lấy SVD của $G_X^{-1/2}CG_Y^{-1/2}$ rồi áp dụng $G_X^{-1/2}$ trước phép chiếu phía mạng nhỏ. [Hồi quy ridge hạng thấp](https://doi.org/10.1002/sam.10138) lấy SVD $G_X^{-1/2}C=P D Q^\top$. Mã $r$ chiều giữ cosine của đầu ra dự đoán là $XG_X^{-1/2}P_rD_r$. Cắt SVD trực tiếp trên hệ số ridge nói chung cho nghiệm khác.

**Đối chứng cần thiết.** Giữ cùng chuẩn hóa, dữ liệu và hạng $r$ khả dụng. So mạng nhỏ nguyên chiều, PCA, chiếu ngẫu nhiên trực chuẩn, PLS-SVD, CCA và ridge hạng thấp. Thử đổi mô hình dạy, tráo cặp giữa danh tính và tráo ảnh trong cùng người để tách thông tin danh tính khỏi điều kiện chụp. Quay trực chuẩn toàn bộ vector dạy giữ nguyên $YY^\top$, nên không phá tín hiệu. Khóa tham số trên tập phát triển, báo cáo TAR và FMR chuyển ngưỡng trên danh tính mới. Chưa có căn cứ tuyên bố phép SVD hay việc nén nhờ hai mạng đóng băng là mới.

*Tra cứu có mục tiêu ngày 31/12/2026 UTC qua web và chỉ mục bài báo theo cross-model face compatibility, frozen encoder CCA, PLS-SVD, reduced-rank ridge, spectral distillation và face descriptor compression.*
