# Đăng ký thêm ảnh nghiêng làm tăng biên trung bình nhưng có giảm lỗi ở FMR thấp?

**Chưa thấy lợi ích ở cùng ngân sách nhận nhầm.** Trên CFP, dùng một ảnh chính diện và hai ảnh nghiêng (FPP) thay ba ảnh chính diện (3F) làm biên cosine trung bình tăng 7,8% trên CNN và 9,4% trên ViT. Khi chỉ cho phép 45 lần nhận nhầm, số lượt nhận đúng lại ít hơn 2 và 9. Khoảng tin cậy ghép theo người của cả hai chênh lệch đều chứa 0. Đây là phân tích hậu kiểm. Chưa đủ bằng chứng kết luận FPP gây hại trên quần thể.

## Chênh lệch xuất hiện khi siết ngưỡng

Bốn ảnh mốc chính diện, mỗi ảnh ghép với bốn truy vấn nghiêng, tạo 2.720 lượt đúng danh tính và 459.680 lượt khác danh tính trên 170 người. 3F dùng cùng hai ảnh bổ sung ở mọi vòng. FPP lấy hai ảnh nghiêng của nửa còn lại, không trùng truy vấn trong lần chấm. Các ảnh nghiêng được hoán vị ngẫu nhiên trong từng người, có thể cùng phía. Đơn vị suy luận là người (`analysis/cfp.py:51–58`, `analysis/transfer.py:31–53,56–84`).

Gọi $g$ là cosine đúng người, $h$ là cosine lớn nhất trong 169 đối thủ của từng truy vấn và $\tau_k$ là điểm khác người đầu tiên bị loại ở ngân sách $k$ lượt nhận nhầm (FA). Biên trung bình là $\overline{g-h}$. Xác minh đếm số $g>\tau_k$ trên toàn tập. FMR là tỷ lệ cặp khác người bị nhận nhầm.

| Bộ mã hóa và mẫu | $\bar g$ | $\bar h$ | Biên | $\tau_{459}$ | $\tau_{45}$ | Số nhận đúng, 459 → 45 FA | Số mất khi siết |
|---|---:|---:|---:|---:|---:|---:|---:|
| CNN, 3F | 0,61981 | 0,20251 | 0,41730 | 0,24123 | 0,31321 | 2.684 → 2.670 | 14 |
| CNN, FPP | 0,66368 | 0,21365 | 0,45003 | 0,25426 | 0,34224 | 2.684 → 2.668 | 16 |
| ViT, 3F | 0,56961 | 0,12886 | 0,44075 | 0,14836 | 0,18144 | 2.698 → 2.689 | 9 |
| ViT, FPP | 0,61777 | 0,13546 | 0,48231 | 0,15472 | 0,20526 | 2.698 → 2.680 | 18 |

Tính lại từ `results/v2/transfer.csv:26–31,62–67` cho ba nhận xét.

1. **Phần đuôi khác người giãn rộng trên tập đánh giá.** Khoảng $\tau_{45}-\tau_{459}$ tăng 22,2% ở CNN, 52,8% ở ViT. Một phép cộng hằng giữ nguyên khoảng này. Một biến đổi affine tăng duy nhất áp lên mọi điểm sẽ nhân khoảng và biên trung bình với cùng hệ số. Hai tỷ lệ quan sát khác nhau nên cả hai mô tả đơn giản đều không khớp.
2. **Ngưỡng tăng chưa giải thích đủ.** Ngay cả $\bar g-\tau_{45}$ vẫn tăng 0,01484 và 0,02435. Phần dưới của phân phối điểm thật mới quyết định số ca mất. Cụ thể, số $g$ trong $(\tau_{459},\tau_{45}]$ của FPP nhiều hơn 3F đúng 2 và 9. Mỗi phương pháp có khoảng riêng. Hai tổng bằng nhau ở 459 FA không chứng tỏ cùng danh sách nhận đúng. Cột `fixed/lost` của `transfer.csv` so với một ảnh mốc, không trực tiếp so FPP với 3F.
3. **Kết quả nhạy với mẫu.** Trên 204 người hiệu chỉnh, khoảng giữa hai ngưỡng ở cùng hai FMR mục tiêu thay đổi −3,0% trên CNN và +18,6% trên ViT. Chuyển ngưỡng nghiêm ngặt sang 170 người đánh giá, CNN đổi từ 2.672 TA / 64 FA thành 2.678 / 92 và ViT từ 2.689 / 36 thành 2.681 / 58. Ở cùng 45 FA trên tập đánh giá, khoảng 95% của chênh lệch TAR là [−0,846, +0,588] và [−0,809, +0,257] điểm phần trăm (`results/v2/transfer.csv:32–37,68–73`, `results/v2/transfer_ci.csv:6–9,14–17`).

Khoảng tin cậy lấy từ 2.000 lần lấy mẫu lại theo người [trong mã tính chênh lệch](../analysis/transfer_ci.py#L14-L35). [Phân rã quyết định](tail.md) cho thấy mọi lượt mất vẫn chọn đúng người ở hạng nhất. Trong 45 cặp 3F nhận nhầm, cosine trung bình của chính các cặp này **giảm** 0,00748 và 0,00387 khi dùng FPP. Tuy nhiên, FPP đưa 27 và 29 cặp khác vào nhóm 45 lỗi ([bảng chính sách](../results/v3/pose_policy.csv), dòng 18 và 46). Việc chọn theo điểm 3F cao có thể gây hồi quy về trung bình. Cần xem những cặp mới vượt ngưỡng.

## Vì sao chẩn đoán bằng gradient không dự báo trực tiếp kết quả này?

Đặt $x$ là vector chính diện đơn vị, $y$ là trung bình chưa chuẩn hóa của hai ảnh bổ sung và $P_x=I-xx^\top$. Đạo hàm tại 0 của $\mathrm{unit}(x+t y)$ bằng $P_x y$. Đó là hướng kéo trong `analysis/witness.py:19–44`. Điểm FPP dùng $t=2$, tức quay một góc $\operatorname{atan2}(2\|P_x y\|,1+2x^\top y)$ phụ thuộc từng bộ ảnh. Khi $P_x y=0$, hai vector cùng phương, trừ trường hợp tổng triệt tiêu.

Phép thử `witness` chuẩn hóa độ lớn RMS trên lô. Khi loại A3, một hệ số chiếu chung được dùng cho cả khối vector. Đối thủ mỗi mốc là ảnh truy vấn gần nhất trong 15 người khác. Chỉ 128 người có đủ hai dấu góc được chọn. Ở cả tám lô, hướng từ hai ảnh nghiêng cho độ dốc biên lớn hơn hai ảnh chính diện, trung bình +0,08340 và +0,07310 trước khi loại A3. Trong `transfer`, ngược lại, mỗi truy vấn tìm mẫu đăng ký gần nhất trong 169 người khác. Cả trục lấy cực đại, tập người, độ lớn bước và điều kiện góc đều thay đổi (`analysis/witness.py:15–16,47–95`, `results/v2/witness.csv:5–8,20–23`). Không thể lấy độ dốc này làm ước lượng mức tăng TAR sau huấn luyện.

## Đổi hướng mà giữ nguyên góc quay

Gọi $U$ là mẫu 3F đơn vị và $T$ là mẫu FPP đơn vị của cùng người, $T=U\cos\theta+v\sin\theta$, $v\perp U$, $\|v\|=1$ khi $\sin\theta\ne0$. Mọi truy vấn $q$ thỏa

$$
\Delta s=(\cos\theta-1)q^\top U+\sin\theta\,q^\top v.
$$

Góc quay từ 3F đến FPP trung bình là 31,44° trên CNN và 35,09° trên ViT. Mỗi bộ mã hóa có 1.360 lượt tạo mẫu và không có góc tù. Giữ nguyên $U,q,\theta$ rồi thay $v$ trong [phép kiểm tra hướng](../analysis/rotation.py#L24-L121).

- **Đẳng hướng.** Lấy đều $v$ trên mặt cầu đơn vị trong tiếp diện 511 chiều. Đặt $u=q^\top U$. Khi đó $q^\top v=\sqrt{1-u^2}\,Z$ với $Z$ có dấu đối xứng và $Z^2\sim\mathrm{Beta}(1/2,255)$. Công thức suy ra bằng cách chuẩn hóa 511 biến Gaussian chuẩn độc lập. Dùng hàm phân phối beta để tính xác suất từng cặp vượt ngưỡng rồi cộng kỳ vọng. Các cặp có thể phụ thuộc.
- **Khác người.** Mỗi người trong tập 100 người ước lượng cho một hướng $w$ tại mẫu 3F của họ, ký hiệu $D$. Vận chuyển song song theo cung ngắn đến $U$ cho $v=w-(w^\top U)(D+U)/(1+D^\top U)$. Lấy trung bình đều trên cả 100 người hoặc trên 10 người có cặp góc yaw đăng ký gần nhất theo khoảng cách Euclid sau sắp thứ tự. Không dùng góc truy vấn.
- **Cùng người.** Giữ ảnh mốc và thay hai ảnh bổ sung bằng từng cặp trong bốn ảnh chính diện chưa dùng. Chiếu hướng mới lên tiếp diện tại $U$, chuẩn hóa rồi quay đúng góc $\theta$ của FPP. Lấy trung bình sáu tổ hợp. Góc thực được cung cấp cho đối chứng nên đây là chẩn đoán cơ chế.

Một **lượt nhận nhầm mới** là một cặp khác người bị loại ở ngưỡng 3F nhưng vượt ngưỡng FPP sau khi quay. Hai cột số đầu dùng ngưỡng của từng cách đăng ký lấy trên 204 người hiệu chuẩn. Hai cột cuối dùng lại ngưỡng ROC của 3F và FPP thật trên 170 người. Cố định ngưỡng FPP cho mọi hướng thay thế nên các đối chứng có thể có tổng số lỗi khác 45.

| Hướng quay | CNN chuyển | ViT chuyển | CNN ROC | ViT ROC |
|---|---:|---:|---:|---:|
| FPP thật | **59** | **42** | **27** | **29** |
| Đẳng hướng, kỳ vọng | 0,086 | 2,000 | 0,004 | 0,984 |
| Khác người, trung bình 100 | 4,50 | 6,06 | 0,98 | 3,16 |
| Khác người, 10 cặp yaw gần nhất | 3,90 | 6,90 | 0,50 | 3,50 |
| Cùng người, sáu cặp chính diện | 17,00 | 5,83 | 5,83 | 3,83 |

Ở ngưỡng chuyển, đối chứng cùng người tái hiện trung bình 8,67 trong 59 lỗi mới thực tế trên CNN và 1,83 trong 42 trên ViT. FPP thật cũng nhận **đúng** nhiều hơn đối chứng này 44,33 và 11,50 lượt. Hướng từ ảnh nghiêng liên quan đến cả hai thay đổi. Góc quay lớn đơn thuần và thay ảnh cùng người theo các đối chứng trên đều chưa tái hiện mức thay đổi quan sát. Chất lượng, ánh sáng, bối cảnh chụp và độ tương đồng giữa các ảnh vẫn có thể góp phần. Những con số này mô tả cơ chế trên mẫu đã xem, không xếp hạng các cách đăng ký ở FMR cố định.

Nguồn [bảng đối chứng](../results/v3/rotation_owner.csv), dòng 2–21. Bốn [kiểm thử tổng hợp](../tests/test_rotation.py) đạt, gồm xác suất có nghiệm đóng, vận chuyển hướng, sáu cặp ảnh cùng người và đối chiếu với mã chấm gốc trên dữ liệu mô phỏng.

## Giả thuyết về phương sai theo góc nhìn

Giả thuyết là một số mẫu quay về hướng mà điểm của ảnh nghiêng khác người phân tán mạnh hơn.

Với nhóm góc $a$, ước lượng trung bình $\mu_a$ và hiệp phương sai $\Sigma_a$ của ảnh truy vấn khác người từ tập độc lập. Thay đổi kỳ vọng điểm là $(T-U)^\top\mu_a$. Thay đổi phương sai là

$$
T^\top\Sigma_a T-U^\top\Sigma_a U
=\sin^2\theta\,(v^\top\Sigma_a v-U^\top\Sigma_a U)
+2\sin\theta\cos\theta\,U^\top\Sigma_a v.
$$

Nếu hiệp phương sai đẳng hướng, thay đổi phương sai bằng 0. Một phương sai lớn hơn cũng chưa chứng minh phân vị cực trị cao hơn. Cần kiểm tra trực tiếp trên người mới.

**Phép thử đề xuất.** Kiểm tra xem thay đổi phương sai ước lượng có dự báo đúng mẫu phát sinh FA mới trên người khác sau khi đã kiểm soát thay đổi kỳ vọng, chất lượng ảnh và độ tương đồng của ba ảnh đăng ký hay không. Đối chiếu với [trung bình trọng số 2:1:1](policy.md). Chấm riêng truy vấn cùng phía, khác phía và nhóm ảnh nghiêng đăng ký không phủ cả hai phía. Nếu quan hệ chỉ còn với thay đổi kỳ vọng, hoặc không lặp qua lần chia người và thiết bị độc lập, chưa có căn cứ quy lỗi cho tính dị hướng.

## Công trình đối chiếu

Tra cứu ngày 31/12/2026 UTC với các cụm `pose template pooling`, `face recognition conditional impostor variance`, `probabilistic face embedding covariance` và `threshold transferability`. [Pooling Faces, CVPR Workshop 2016](https://openaccess.thecvf.com/content_cvpr_2016_workshops/w4/papers/Hassner_Pooling_Faces_Template_CVPR_2016_paper.pdf) đã xét gộp ảnh theo tư thế và chất lượng. [Probabilistic Face Embeddings, ICCV 2019](https://openaccess.thecvf.com/content_ICCV_2019/papers/Shi_Probabilistic_Face_Embeddings_ICCV_2019_paper.pdf#page=4) ước lượng bất định theo tọa độ để gộp biểu diễn. [Spherical Confidence Learning, CVPR 2021](https://openaccess.thecvf.com/content/CVPR2021/papers/Li_Spherical_Confidence_Learning_for_Face_Recognition_CVPR_2021_paper.pdf#page=2) dùng độ tập trung trên mặt cầu. [Klare và Jain, BTAS 2012](https://openbiometrics.org/publications/klare2012quality.pdf#page=4) đã đo tính phân biệt bằng điểm với người khác. [Decision-Threshold Transferability and Robustness in Masked Face Verification, Sensors 2026](https://www.mdpi.com/1424-8220/26/22/7234) khảo sát chuyển ngưỡng khi thay điều kiện đeo khẩu trang. [Goldilocks Test Sets for Face Verification, CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/papers/Wu_Goldilocks_Test_Sets_for_Face_Verification_CVPR_2026_paper.pdf) phân biệt cặp cùng người khác thuộc tính với cặp khác người giống thuộc tính khi xây dựng bộ kiểm tra. Câu hỏi hẹp ở đây là **hướng quay của mẫu khi đổi thành phần ảnh có dự báo thay đổi đuôi điểm khác người theo góc truy vấn hay không**. Phân tích dùng mã và bảng tổng hợp, chưa trực tiếp ước lượng $\Sigma_a$ hay kiểm tra ảnh nguồn.
