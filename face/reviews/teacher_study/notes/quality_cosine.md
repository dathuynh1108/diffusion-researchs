# Có thể đưa ngưỡng theo chất lượng vào một phép cosine không?

**Với một ngưỡng và hai vai trò riêng, có thể mã hóa bất kỳ bảng ngưỡng hữu hạn nào.** Nếu dùng cùng cách mã hóa cho mọi ảnh, điều kiện nửa xác định dương của ma trận Gram loại được một số quy tắc quen thuộc. Phân biệt này hữu ích khi hệ thống chỉ lưu một vectơ đơn vị cho mỗi ảnh, không tra kho ảnh phụ và không chạy mô hình trên cặp lúc xác minh.

## Tiền lệ gần nhất

- [QMagFace, Terhörst và cộng sự, WACV 2023, phương trình 3–4](https://openaccess.thecvf.com/content/WACV2023/papers/Terhorst_QMagFace_Simple_and_Accurate_Quality-Aware_Face_Recognition_WACV_2023_paper.pdf#page=3) điều chỉnh cosine $s$ thành $s+m\min(0,\beta s-\alpha)$, với $m$ là chất lượng thấp hơn. [Phuangpan và Visutsak, *Inventions* 2026, §3](https://www.mdpi.com/2411-5134/11/6/141) dùng hồi quy logistic trên điểm và đặc trưng của cặp, gồm chênh lệch độ mờ, sáng và tương phản, rồi khóa ngưỡng trên người hiệu chỉnh. Cả hai đều đã xử lý chất lượng khi so ảnh đơn.
- [MagFace, CVPR 2021](https://openaccess.thecvf.com/content/CVPR2021/papers/Meng_MagFace_A_Universal_Representation_for_Face_Recognition_and_Quality_Assessment_CVPR_2021_paper.pdf#page=1) dùng độ dài trước chuẩn hóa. [AdaFace, CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/papers/Kim_AdaFace_Quality_Adaptive_Margin_for_Face_Recognition_CVPR_2022_paper.pdf#page=1) dùng độ dài để đổi biên khi học. [Đầu vào CFP](../analysis/cfp.py#L41-L61) đã chuẩn hóa. Độ dài hiện có không khôi phục được chất lượng MagFace.
- [CR-FIQA, CVPR 2023](https://openaccess.thecvf.com/content/CVPR2023/papers/Boutros_CR-FIQA_Face_Image_Quality_Assessment_by_Learning_Sample_Relative_Classifiability_CVPR_2023_paper.pdf#page=3) học dự đoán khả năng phân biệt mẫu qua vị trí so với tâm đúng và tâm sai gần nhất. [SER-FIQ, CVPR 2020](https://openaccess.thecvf.com/content_CVPR_2020/papers/Terhorst_SER-FIQ_Unsupervised_Estimation_of_Face_Image_Quality_Based_on_Stochastic_CVPR_2020_paper.pdf#page=3) đo độ ổn định qua nhiều lần chạy dropout. [ViTNT-FIQA, WACV Workshops 2026](https://openaccess.thecvf.com/content/WACV2026W/WVAQ/papers/Ozgur_ViTNT-FIQA_Training-Free_Face_Image_Quality_Assessment_with_Vision_Transformers_WACVW_2026_paper.pdf) cần đặc trưng giữa các khối ViT. Một vectơ cuối duy nhất không cung cấp các quan sát đó.
- Tiền lệ sát với chất lượng ẩn trong hướng vectơ là [Deng và cộng sự, WACV 2023, §2.2](https://openaccess.thecvf.com/content/WACV2023/papers/Deng_Harnessing_Unrecognizable_Faces_for_Improving_Face_Recognition_WACV_2023_paper.pdf#page=4). Điểm ERS bằng $1-x^\top u$ với $u$ là tâm cố định của ảnh khó nhận dạng. Muốn so đúng ERS cần dựng được tâm này từ dữ liệu độc lập.

## Điều kiện biểu diễn

Xét các mức chất lượng hữu hạn $i,j$, hướng đơn vị $x,y$ và quy tắc $s=x^\top y>T_{ij}$ với $T=T^\top$, $-1<T_{ij}<1$. Yêu cầu đúng với mọi $s\in[-1,1]$ cho từng cặp mức. Dùng chung ánh xạ $\phi_i(x)=(a_i x,b_i)$, $a_i>0$, $b_i\in\mathbb R^r$, chuẩn bằng 1. Với ngưỡng cosine $c\in(-1,1)$, điều kiện cần và đủ là

$$
a_i^2=\frac{1-c}{1-T_{ii}},\qquad
B_{ij}=c-a_i a_j T_{ij},\qquad B\succeq0,\quad \operatorname{rank}B\le r.
$$

Thật vậy, so khớp biên buộc $b_i^\top b_j=B_{ij}$. Đường chéo cho công thức $a_i^2$. Chiều ngược lại, phân tích Gram của $B$ cho các $b_i$ thỏa điều kiện. Từ $\|b_i-b_j\|^2\ge0$ suy ra $2a_i a_jT_{ij}\ge a_i^2T_{ii}+a_j^2T_{jj}$. Khi hai ngưỡng đường chéo dương, $T_{ij}\ge\sqrt{T_{ii}T_{jj}}$.

**Phản ví dụ.** Trong nhánh điều chỉnh của QMagFace, với $\beta>0$, $\alpha>\beta t$, ngưỡng đầu ra $t$ tương ứng $T_{ij}=(t+\alpha m)/(1+\beta m)$. Biểu thức tăng theo $m=\min(q_i,q_j)$. Nếu $0<T_{ii}<T_{jj}<1$, ta có $T_{ij}=T_{ii}<\sqrt{T_{ii}T_{jj}}$. Tăng số chiều phụ vẫn không khắc phục được vi phạm này trong họ ánh xạ đã xét.

**Nếu biết vai trò truy vấn và đăng ký**, dùng hai vectơ $\operatorname{unit}(x,e_i)$ và $\operatorname{unit}(y,-T_{:j})$, với $e_i$ là vectơ cơ sở. Dấu của cosine chính là dấu của $s-T_{ij}$. Phép dựng giữ quyết định ở ngưỡng 0, thứ hạng có thể đổi. Việc thêm tọa độ để đưa tích vô hướng lên mặt cầu đã có tiền lệ trong [Neyshabur và Srebro, ICML 2015, phương trình 9–10](https://proceedings.mlr.press/v37/neyshabur15.pdf#page=4).

## Phép thử phân biệt

Giữ nguyên hai ánh xạ, mỗi phía nhân hướng gốc với một hệ số dương $a_i,d_j$. Khi đổi ngưỡng từ $c_1$ sang $c_2$, bảng chênh lệch ngưỡng trên cosine gốc phải có **hạng một**, vì $\Delta T_{ij}=(c_2-c_1)/(a_i d_j)$. Với hai mức chất lượng khác nhau, cùng xuất hiện ở cả hai vai trò, QMagFace trong nhánh trên cho $\Delta T_{ij}=\Delta t/(1+\beta\min(q_i,q_j))$, có định thức cấp hai âm. Giới hạn này không bao trùm ánh xạ phi tuyến tùy ý.

Vì vậy, nên so **một bộ mã cố định** ở cả $10^{-3}$ và $10^{-4}$ với cosine gốc, hiệu chỉnh theo cặp dùng cùng tín hiệu chất lượng và hai bộ mã tối ưu riêng. Tách người học, hiệu chỉnh và đánh giá. Báo TA, FA khi chuyển ngưỡng và [TAR trên cả dải FMR](../analysis/single_stats.py). Đây là đề xuất kiểm tra, chưa có kết quả hoặc xác nhận tính mới.

*Tra cứu chọn lọc ngày 01/01/2027 UTC* trên CVF, arXiv, trang tạp chí và PMLR với các cụm `quality-aware face verification fixed threshold`, `QMagFace`, `CR-FIQA`, `SER-FIQ`, `embedding recognizability` và `asymmetric inner product search`. Phần điều kiện và phản ví dụ là suy luận trực tiếp trong ghi chú.
