# Học từ ảnh nghiêng, hợp nhất điểm và cách kiểm tra khả năng chuyển giao

**Chưa có bằng chứng tăng độ chính xác ổn định trên cả hai bộ mã hóa.** Các phép thử học trên 100 người, hiệu chỉnh ngưỡng trên 204 người và chấm trên 170 người CFP đã tham gia các chẩn đoán trước. Mỗi cột dưới đây dùng 2.720 cặp cùng người và 459.680 cặp khác người. Số liệu theo thứ tự CNN rồi ViT.

| Đối chiếu trên cùng truy vấn | Số nhận đúng tại 45 lượt nhận nhầm | Số nhận đúng / nhận nhầm khi chuyển ngưỡng nhắm $10^{-4}$ |
|---|---|---|
| [Một ảnh chính diện, cosine](../results/screen/learn_pose.csv) | 2.635 · 2.666 | 2.640/53 · 2.666/47 |
| [Làm trắng theo hiệu nghiêng trừ thẳng](../results/screen/learn_pose.csv) | 2.611 · 2.664 | 2.625/66 · 2.664/46 |
| [Cosine và thống kê kho, logistic thường](../results/screen/learn_cohort.csv) | 2.632 · 2.662 | 2.637/50 · 2.662/50 |
| [Ba ảnh thẳng, học gộp có góc](../results/screen/learn_fusion.csv) | 2.671 · 2.690 | 2.672/60 · 2.688/22 |
| [Một ảnh thẳng và hai ảnh nghiêng, học gộp có góc](../results/screen/learn_fusion.csv) | 2.671 · 2.683 | 2.679/94 · 2.682/29 |

Ba dòng đầu so cùng ngân sách một ảnh đăng ký. Hai dòng sau so cùng ngân sách ba ảnh. ROC đặt ngưỡng ngay trên tập chấm nên chỉ chẩn đoán khả năng phân biệt. Khi chuyển ngưỡng, tăng 7 lượt đúng trên CNN ở hai dòng cuối đi cùng thêm 34 lượt nhầm.

## Hiệp phương sai của biến thiên cùng người

Trong [learn_pose.py](../analysis/learn_pose.py), $F_i,P_i$ là trung bình 10 ảnh thẳng và 4 ảnh nghiêng của người $i$. Với $\Delta_i=P_i-F_i$,

$$
C_\Delta=C_P+C_F-C_{PF}-C_{FP}.
$$

Hai hạng chéo mang thông tin ghép người. Ma trận mẫu có hạng tối đa 99 trong 512 chiều. Sau khi dịch hai trung bình vai trò về trung điểm, cùng một phép làm trắng có co [OAS của Chen và cộng sự, IEEE TSP 2010](https://doi.org/10.1109/TSP.2010.2053029) được áp cho cả hai phía. Hệ số co 0,720 và 0,918 cho thấy mức chính quy hóa lớn. OAS nhắm sai số ước lượng ma trận dưới giả thiết Gaussian. Tối ưu TAR ở FMR thấp là bài toán khác. Phép biến đổi vẫn cần biết ảnh thẳng hay nghiêng.

[CORAL, AAAI 2016](https://cdn.aaai.org/ojs/10306/10306-13-13834-1-2-20201228.pdf) căn chỉnh hai hiệp phương sai biên, không cần ghép người. [XQDA, CVPR 2015](https://openaccess.thecvf.com/content_cvpr_2015/papers/Liao_Person_Re-Identification_by_2015_CVPR_paper.pdf) dùng hiệu giữa hai góc nhìn và cả hai lớp cặp khi tái nhận dạng người. Riêng khuôn mặt, [Prince và Elder, CVPR 2005](https://www.elderlab.yorku.ca/wp-content/uploads/2016/12/PrinceElderCVPR05.pdf) học ánh xạ phụ thuộc tư thế. [Stanishev và cộng sự, ICIP 2025](https://cmsworkshops.com/ICIP2025/view_paper.php?PaperNum=1607) học [mô-đun đưa đặc trưng ảnh nghiêng về chính diện](https://arxiv.org/abs/2505.16412). Câu hỏi hẹp còn lại là ghép người có giúp khi chỉ có ít danh tính và giữ nguyên bộ mã hóa hay không.

Có thể kiểm tra bằng một đối chứng đại số. Trước khi chia bậc tự do và co, tổng tích ngoài của phần dư `within` bằng

$$
S_{\mathrm{within}}=S_{F,\text{nội}}+S_{P,\text{nội}}
 +\frac{10\cdot4}{14}\sum_i(\Delta_i-\bar\Delta)(\Delta_i-\bar\Delta)^\top ,
$$

với hai số hạng đầu lấy sai lệch từng ảnh quanh trung bình cùng người, cùng vai trò. Vì vậy `within` đã chứa thành phần đang khảo sát. Để tách riêng thành phần này, bỏ hạng cuối rồi so ở cùng tỷ lệ co sau chuẩn hóa vết. Để tách riêng tác dụng ghép người, thay $C_\Delta$ bằng $C_P+C_F$. Đổi cặp theo một hoán vị vòng chỉ tạo một mẫu đối chứng.

## Đề xuất hợp nhất điểm của hai bộ mã hóa

[learn_fusion.py](../analysis/learn_fusion.py) học thứ hạng trên 9.600 hiệu điểm từ 100 người **riêng từng bộ mã hóa**. Góc quay đầu là thông tin tư thế. Chưa có phép đo chất lượng ảnh độc lập hay mô hình hợp nhất CNN và ViT ở bảng trên.

[Bhatt và cộng sự, IJCB 2011](https://www.cse.msu.edu/~rossarun/pubs/BhattQualityFusion_IJCB2011.pdf) đã chọn và gộp bộ so khớp theo chất lượng hai phía. [QME, ICCV 2025](https://cvlab.cse.msu.edu/pdfs/Zhu_Su_Kim_Jain_Liu_QME_ICCV2025.pdf) gộp nhiều phương thức gồm mặt, dáng người và dáng đi. [Phuangpan và Visutsak, Inventions 2026](https://www.mdpi.com/2411-5134/11/6/141) học hiệu chỉnh điểm xác minh 1:1 theo chất lượng trên SurvFace. [Pararajasingham, bản thảo arXiv 2026](https://arxiv.org/abs/2611.40008) ghi nhận trọng số học giữa hai vùng mặt không luôn thắng trọng số cố định.

Đề xuất so hai điểm đã chuẩn hóa trên tập học $c,v$ bằng
$s=b+\beta_C c+\beta_V v+\theta^\top u+\gamma^\top u(c-v)$.
Chỉ hạng cuối thay đổi trọng số **tương đối** theo thuộc tính $u$ của hai ảnh. So với từng bộ riêng, trung bình đều, hồi quy tuyến tính cố định và cùng hồi quy có $u$ nhưng $\gamma=0$. Nếu chỉ có yaw, kết luận giới hạn ở tư thế. Khi học cả tầng dưới, tạo điểm ngoài mẫu theo người cho cả hai đầu cặp trước khi học tầng gộp.

## Chuẩn hóa bằng kho tham chiếu có giám sát

[Tistarelli, Sun và Poh, IEEE TIFS 2014](https://yunliansun.github.io/papers/DiscriminativeCohort.pdf) đã học chuẩn hóa bằng hồi quy đa thức theo kho tham chiếu và kiểm tra riêng thông tin của kho. [learn_cohort.py](../analysis/learn_cohort.py) dùng cosine $s$ và tám thống kê hai phía. Kho có 98 người lúc học, 100 khi chấm. Đối chứng bổ sung gồm giữ kích thước cố định, thay danh sách kho và chỉ dùng đặc trưng kho.

[Chẩn đoán hồi quy](learn_cohort.md) chỉ ra hai vấn đề của trọng số âm $e^{25s}$. Đích logit tối ưu giảm $25s$ cộng hằng số. Đồng thời, một cặp danh tính nhận trên 93% khối lượng âm. Phép thử tách hai cơ chế là cộng lại $25s$ vào điểm đã học, rồi đặt lại ngưỡng ở tập hiệu chuẩn. Khi đó hệ số cosine thành 23,04 và 24,68, còn các hệ số kho giữ nguyên. Đây là đối chứng đề xuất theo nguyên lý [hiệu chỉnh odds, Wang và cộng sự, NeurIPS 2021](https://proceedings.neurips.cc/paper/2021/hash/a51c896c9cb81ecb5a199d51ac9fc3c5-Abstract.html). Hồi quy có phạt trên mẫu hữu hạn không bảo đảm phục hồi tỷ số mật độ sau phép cộng.

## Từ sàng lọc tới xác nhận

1. Giữ toàn bộ kết quả [sàng lọc](../SCREEN.md), bao gồm thất bại. Chia lại 474 người dùng để đo độ nhạy. Các lần chia chồng lấn không tạo thêm quần thể kiểm chứng.
2. Trước khi mở tập người mới, chốt một câu hỏi, đối chứng chính cùng thông tin đầu vào, số ảnh, mô hình, kho, ngưỡng mục tiêu, mức tăng TAR có ý nghĩa và giới hạn FMR chấp nhận được. Đặt trước cách xử lý nhiều so sánh nếu có nhiều tuyên bố chính. Không thay điểm đích bằng $10^{-3}$ sau khi đã thấy kết quả.
3. Kiểm tra chuyển giao trên giao thức mới tương thích bằng trọng số và ngưỡng đã khóa. Báo riêng trường hợp chỉ hiệu chỉnh lại ngưỡng bằng người độc lập ở miền đích và trường hợp học lại trọng số. Ghép cặp so sánh theo người ở cả hai vai trò, tính lại ngưỡng trong mỗi lần lấy mẫu lại nếu có hiệu chỉnh. Báo số lượt đúng, nhầm, bất định và chi phí. Nếu không đủ người để phân giải đuôi, kết quả vẫn ở mức thăm dò.

Phạm vi tra cứu ngày 31/12/2026 gồm các nhóm từ khóa *cross-view difference covariance, CORAL, pose frontalization, quality-guided face score fusion, supervised cohort normalization, nonuniform negative sampling*. Đây là đối chiếu có mục tiêu. Chưa xác lập tính mới của tổ hợp CNN và ViT. Số liệu trên được đọc từ bảng tổng hợp và đối chiếu mã nguồn, không chạy lại trên ảnh hay vector.
