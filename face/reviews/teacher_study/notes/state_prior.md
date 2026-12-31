# Đồng thuận theo vùng tham chiếu khi có danh tính ngoài tập

**Kết luận về tiền lệ.** Đã có mô hình xác minh qua biến ẩn chung, mô hình nhận dạng khuôn mặt với hậu nghiệm trên các danh tính đã biết và phần chưa biết, cùng các phép so khớp mã tham chiếu. Ngay cả tích hai phân phối gán mềm có chia cho tiên nghiệm cũng trùng với một phép tính trên đồ thị điểm neo. Câu hỏi còn đáng thử là liệu **biết hai ảnh ủng hộ cùng vùng nào** có giúp xác minh 1:1 sau khi đã biết cosine và xác suất hiện diện của mỗi người, nhất là khi tập tham chiếu không nhãn có ảnh trùng danh tính. Chưa có căn cứ khẳng định tính mới của toàn bộ tổ hợp.

## Các tiền lệ gần nhất

| Nguồn sơ cấp | Phần trùng và giới hạn |
|---|---|
| Wen và cộng sự, [*Optimal Strategies for Matching and Retrieval Problems by Comparing Covariates*](https://arxiv.org/pdf/1807.04834#page=4), arXiv 2018, §3, (8)–(9) | **Xác minh 1:1 trực tiếp.** Hai quan sát nhiễu sinh từ một biến ẩn chung hoặc hai biến ẩn độc lập. Khi hai tiên nghiệm bằng nhau, biến đổi Bayes cho tỷ số $\sum_j p_j q_j/\pi_j$. Bài phân tích chính sách tại EER. Công thức nhiều trạng thái đã có nền tảng riêng ngoài [trường hợp nhị phân](agreement_prior.md). |
| Guo và cộng sự, [*Face Verification Using Sparse Representations*](https://rpwang.net/publications/Face%20Verification%20Using%20Sparse%20Representations_CVPRW2012.pdf#page=3), CVPR Workshops 2012 | Mã hóa riêng mỗi ảnh trên cùng từ điển mặt rồi so hai mã thưa. Có đối chứng dùng danh tính huấn luyện tách khỏi danh tính đánh giá. Các hệ số thưa không có diễn giải hậu nghiệm như mô hình đang xét. |
| Shi và Jain, [*Probabilistic Face Embeddings*](https://openaccess.thecvf.com/content_ICCV_2019/papers/Shi_Probabilistic_Face_Embeddings_ICCV_2019_paper.pdf#page=4), ICCV 2019, (4) | Xác minh bằng log tích phân tích hai phân phối trên mã ẩn liên tục. Đây là tiền lệ trực tiếp cho log độ chồng lấp trong xác minh khuôn mặt. |
| Castro và cộng sự, [*From Face Recognition to Models of Identity*](https://openaccess.thecvf.com/content_ECCV_2018/papers/Daniel_Castro_From_Face_Recognition_ECCV_2018_paper.pdf), ECCV 2018, (7), (18), Hình 4 | Mô hình Bayes phi tham số cho danh tính đã gặp và người mới. Hình 4a so sự trùng nhau của nhãn MAP trên $K+1$ trạng thái, trong đó các người lạ cùng nhận nhãn chưa biết. Đánh giá này phục vụ phát hiện người lạ. |
| Erlygin và Zaytsev, [*Holistic Uncertainty Estimation for Open-Set Recognition*](https://doi.org/10.1109/ACCESS.2026.3654179), IEEE Access 2026, [mô hình ở trang 4](https://arxiv.org/pdf/2408.14229#page=4). Erlygin và cộng sự, [*Mixed-Prior Decision Risk for Open-Set Recognition*](https://arxiv.org/abs/2609.35043), arXiv 2026 | HolUE dùng tiên nghiệm hỗn hợp gồm $K$ danh tính rời rạc và một miền liên tục ngoài thư viện, với phân phối von Mises–Fisher quanh các mẫu đại diện. MPRisk dùng hậu nghiệm để đánh giá rủi ro của quyết định nhận hoặc từ chối một truy vấn. |
| Uyanhewage và cộng sự, [*SigID*](https://doi.org/10.1016/j.neucom.2026.135561), Neurocomputing 2026, §4.3–4.6 | So hai chữ ký lân cận bằng cosine trên giao của các danh tính tham chiếu, rồi xét lại ứng viên hạng nhất sát ngưỡng. Đây là đối chứng sát cho bằng chứng cùng vùng. Giao thức 1:N có nhãn và mẫu đại diện theo người. |
| De Feyter và cộng sự, [*Cluster-Inferred Gallery Augmentation*](https://lirias.kuleuven.be/2910982), ACPR 2019, kỷ yếu 2020 | Phân cụm tập truy vấn để tạo đại diện cho người chưa đăng ký. Giả định có nhiều truy vấn cùng lúc cần được tách khỏi xác minh từng cặp độc lập. |
| Steorts, Hall và Fienberg, [*SMERED*](https://proceedings.mlr.press/v33/steorts14.pdf#page=4), AISTATS 2014, §3 | Xác suất liên kết hai bản ghi được ước lượng từ tần suất chúng trỏ tới cùng cá thể trong các mẫu hậu nghiệm chung. Tích hai phân phối gán riêng không tự động cho xác suất này khi phân cụm còn bất định. |
| Srivastava, [*Mixture Density Mercer Kernels*](https://doi.org/10.1137/1.9781611972740.34), SDM 2004. Liu và cộng sự, [*Hashing with Graphs*](https://icml.cc/2011/papers/6_icmlpaper.pdf#page=3), ICML 2011, §2.2 | Bài đầu cộng tích các xác suất thuộc thành phần hỗn hợp rồi chuẩn hóa. Bài sau dùng trực tiếp $Z\Lambda^{-1}Z^\top$ trên các trọng số gán mềm cho điểm neo, với $\Lambda=\mathrm{diag}(Z^\top\mathbf1)$. |
| Coifman và Lafon, [*Diffusion Maps*](https://doi.org/10.1016/j.acha.2006.04.006), ACHA 2006, §2.4. Iscen và cộng sự, [*Efficient Diffusion on Region Manifolds*](https://openaccess.thecvf.com/content_cvpr_2017/papers/Iscen_Efficient_Diffusion_on_CVPR_2017_paper.pdf), CVPR 2017 | Khoảng cách khuếch tán so các phân phối chuyển tiếp với trọng số nghịch đảo xác suất dừng. Trong truy hồi ảnh đã có cách khuếch tán từ láng giềng của truy vấn mới trên đồ thị đã dựng sẵn. |

## Phần thông tin vượt quá hiện diện nhị phân

Xét $K$ vùng và trạng thái 0 cho người ngoài tập. Gọi $\pi$ là xác suất hiện diện, $w_j$ là tiên nghiệm vùng có điều kiện đã hiện diện. Đặt $p,q$ là xác suất hiện diện của hai ảnh, $a,b$ là hai phân phối trên $K$ vùng khi đã hiện diện. Khi đó hai vector trạng thái là $(1-p,pa)$ và $(1-q,qb)$. Mọi tiên nghiệm ở mẫu số phải dương.

$$
B_{\rm bin}=\frac{(1-p)(1-q)}{1-\pi}+\frac{pq}{\pi},
\qquad C=\sum_{j=1}^{K}\frac{a_jb_j}{w_j},
\qquad B_{\rm full}=B_{\rm bin}+\frac{pq}{\pi}(C-1).
$$

Đây là đồng nhất thức đại số. Để diễn giải $B_{\rm full}$ thành tỷ số khả năng, cần hai hậu nghiệm hiệu chuẩn cùng tiên nghiệm và mô hình sinh độc lập có điều kiện như trong Wen và cộng sự. Nếu $a,b$ chỉ là trọng số lân cận, có thể dùng công thức như điểm so khớp. Tại các điểm hữu hạn, $\Delta=\log(B_{\rm full}/B_{\rm bin})$ tách riêng phần do phân biệt vùng. Khi một đầu có xác suất hiện diện bằng 0 hoặc một phân phối vùng bằng $w$, phần bổ sung bằng 0 nếu tỷ số xác định.

**Hai tương đương cần đối chứng.** Với $N$ hàng gán mềm $Z$, nếu lấy $w_j=\Lambda_{jj}/N$ thì $C=N[Z\Lambda^{-1}Z^\top]_{xy}$ cho hai hàng $a,b$. Nếu khuếch tán riêng trên các vùng qua ma trận chuyển hàng $P$ thuận nghịch theo $w$, đặt $D_w=\mathrm{diag}(w)$. Từ $D_wP=P^\top D_w$ suy ra

$$
C_t=(aP^t)D_w^{-1}(bP^t)^\top
=aP^{2t}D_w^{-1}b^\top.
$$

Hai chiều khuếch tán tương đương một chiều dài gấp đôi. Với chuỗi hữu hạn bất khả quy và phi chu kỳ, $C_t\to1$, tức phần phân biệt vùng biến mất. Kết luận này cần kiểm tra lại nếu dùng đồ thị có hướng, tiên nghiệm khác phân phối dừng, cắt top-k giữa chừng hoặc cho xác suất lan sang trạng thái 0.

## Cùng vắng mặt có đủ để nhận là cùng người?

Xét một trường hợp lý tưởng để thấy giới hạn. Mỗi vùng đã biết đại diện **đúng một** danh tính riêng với xác suất $\pi_j=\pi w_j$, phần ngoài tập có khối lượng $\pi_0=1-\pi$ và phân phối danh tính liên tục. Ký hiệu $p_j,q_j$ là hậu nghiệm toàn phần, kể cả $j=0$. Giả thuyết cùng người rút một danh tính và sinh hai quan sát độc lập có điều kiện. Giả thuyết khác người rút hai danh tính độc lập rồi điều kiện hóa để chúng khác nhau. Đặt $\rho=\sum_{j>0}\pi_j^2$ và $c=\sum_{j>0}p_jq_j$. Khi mẫu số dương, tỷ số khả năng là

$$
\mathrm{LR}_{\rm same/distinct}=
\frac{1-\rho}{1-c}
\left[
\sum_{j>0}\frac{p_jq_j}{\pi_j}
+\frac{p_0q_0}{\pi_0}B_0(x,y)
\right].
$$

Trong mô hình rút độc lập, xác suất trùng danh tính trước và sau khi quan sát lần lượt là $\rho$ và $c$. Phần liên tục có xác suất trùng chính xác bằng 0. Vì vậy mật độ cặp khác người bằng tích mật độ biên nhân $(1-c)/(1-\rho)$. Tử số tách theo nguồn đã biết và ngoài tập. $B_0$ là tỷ số mật độ cặp cùng người ngoài tập trên tích hai mật độ biên ngoài tập. [Brümmer và cộng sự, PSDA, Interspeech 2022, §3.2](https://arxiv.org/pdf/2203.14893#page=3) minh họa cách tích phân trên danh tính ẩn liên tục trong xác minh người nói.

Đặt $B_0=1$ bỏ qua mọi dấu hiệu phân biệt hai người lạ bên trong thành phần nền. Gán tất cả người lạ cho cùng một cá thể sẽ sai theo hướng khác. Công thức trên là phép suy ra dưới giả định đã nêu, **không áp dụng trực tiếp cho các vùng gồm nhiều người hay nhiều điểm neo của cùng người**. Cũng không thể cộng tùy ý log tỷ số này với logit cosine nếu cả hai khai thác cùng bằng chứng.

## Phép thử có khả năng bác bỏ giả thuyết

1. Giữ cùng cặp, cùng dự đoán hiện diện và cùng tập tham chiếu. So cosine, cosine cộng điểm nhị phân, thêm $\Delta$ ở $t=0$, rồi thay bằng $\Delta$ ở $t>0$. Thêm đối chứng giao lân cận kiểu SigID và thay nhiệt độ gán mềm để kiểm tra ảnh hưởng của độ tập trung.
2. Thay một điểm neo bằng hai bản sao, chia đôi đồng thời trọng số của cả hai ảnh và tiên nghiệm tương ứng. Khi đó $C$ phải bất biến vì hai đóng góp mới cộng lại thành đóng góp cũ. Tích không chia tiên nghiệm chỉ còn một nửa ở tọa độ này. Sau phép thử đại số, lặp lại bằng ảnh trùng thực qua toàn bộ bước chọn láng giềng để phát hiện sai lệch do top-k.
3. Với ngưỡng riêng được khóa trên tập hiệu chuẩn, báo cáo số chấp nhận nhầm theo ba nhóm cùng có mặt, cùng vắng mặt và chỉ một bên có mặt. Đo TAR ở cùng ngân sách sai và FMR khi chuyển ngưỡng. Nếu lợi ích biến mất khi đối chiếu với $t=0$ hoặc thay nhiệt độ, chưa có bằng chứng cho vai trò của đường đi nhiều bước.

*Phạm vi tra cứu ngày 31/12/2026 UTC.* Tra web và chỉ mục bài báo theo “open-set face recognition posterior unknown gallery”, “face verification reference dictionary”, “matching by comparing covariates”, “graphical record linkage”, “mixture density kernels”, “anchor graph hashing” và “diffusion maps retrieval”. Các đồng nhất thức và phép thử trên là phần phân tích, chưa phải kết quả thực nghiệm.
