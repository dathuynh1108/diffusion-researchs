# Khi nào kho ảnh phụ giúp xác minh khuôn mặt?

**Kho ảnh phụ giúp rõ nhất khi chứa ảnh của người cần xác minh.** Ở cùng 220 lần nhận nhầm, điểm chéo giữa ảnh gốc và ảnh đã bổ sung thông tin từ kho vượt cosine trong cả 60 cấu hình có độ phủ 50% hoặc 100%. Một đối chứng chỉ giảm mức cập nhật cũng đạt 60/60. Khi chuyển ngưỡng nhắm $10^{-3}$, chỉ cập nhật ảnh thẳng cho kết quả trung bình tốt hơn điểm chéo, thêm 0,78 lượt nhận đúng và bớt 6,83 lượt nhận nhầm. Bằng chứng mạnh nhất ở đây là vai trò của độ phủ và cách phân bổ lỗi. Lợi ích riêng của bước đi thứ ba trên đồ thị còn yếu.

## 1. Giữ nguyên cặp ảnh, thay người trong kho

Theo [kế hoạch ban đầu](GALLERY_PLAN.md), mỗi lần chia CFP dùng bốn nhóm 118 người để hiệu chỉnh, cung cấp ảnh ngoài cho hiệu chỉnh, đánh giá và cung cấp ảnh ngoài cho đánh giá. Mỗi người đánh giá có bốn ảnh nghiêng P và bốn ảnh thẳng F để tạo 16 lượt P–F. Tổng cộng có 1.888 cặp thật và 220.896 cặp khác người. Kho phụ gồm 708 ảnh thẳng khác các ảnh trên, sáu ảnh mỗi người. Kho chứa đủ 118 người đánh giá, một trong hai nửa bù nhau gồm 59 người, hoặc chỉ người ngoài. Khi chấm điểm, thuật toán không biết danh tính trong kho.

TA và FA lần lượt là số lượt nhận đúng và nhận nhầm. ROC chẩn đoán chọn ngưỡng trên tập đánh giá để so cùng 220 FA ở $10^{-3}$ hoặc 22 FA ở $10^{-4}$. Phép chuyển ngưỡng cố định ngưỡng từ kho hiệu chỉnh phủ đủ rồi đếm FA thực tế.

[Thí nghiệm đồ thị](results/gallery/rates.csv) dùng 30 láng giềng với nhiệt độ 0,07. H2 nối hai ảnh qua một ảnh chung, H3 thêm một cạnh trong kho. Ở 220 FA với kho đủ, tâm có trọng số tăng 30 TA trên CNN và 14 trên ViT. Khi yêu cầu cosine lớn thứ hai của **cả hai** ảnh vượt ngưỡng hỗ trợ và giữ nguyên quyết định cosine ngoài cổng, cả H2, H3 và tâm đều tăng đúng 8 và 2 TA. Đây là [trần số lỗi có thể sửa](notes/gate.md). Phần lớn lỗi cosine nằm ngoài cổng.

Đổi kho đủ thành kho ngoài ở ngưỡng chuyển $10^{-3}$ làm H3 dùng vô điều kiện [đổi quyết định](results/gallery/context.csv) trên 1.881/1.888 cặp thật CNN và 1.871/1.888 cặp thật ViT. Một mô hình chỉ nhìn cặp ảnh sẽ khó bắt chước đồng thời hai quyết định. Xem [tiền lệ và giới hạn suy luận](notes/gallery_prior.md).

## 2. Hai đầu qua cổng có thể chỉ ứng với một người trong kho

[Thử nghiệm tiếp theo](SUPPORT_PLAN.md) cho từng ảnh $x$ qua cổng tự cập nhật thành $x'=\operatorname{unit}(x+m_x)$ với $m_x$ là tâm có trọng số đã chuẩn hóa. Ảnh còn lại giữ nguyên nếu thiếu hỗ trợ. Phương pháp `independent` dùng một ngưỡng chung cho mọi cặp.

Trên CNN với nửa kho đầu tiên ở 22 FA, [cả 22 lượt nhận nhầm](results/gallery/coverage.csv) đều qua cổng hai đầu dù mỗi lượt chỉ có **một trong hai người** hiện diện trong kho. Riêng một cặp người, gộp hai chiều, chiếm 17 lượt. [Ngưỡng ROC](results/gallery/support.csv) tăng từ 0,3082 lên 0,6637, kéo TA từ 1.827 xuống 1.082. Trong 747 lượt mất, [712 lượt](results/gallery/sides.csv) thuộc nhóm không đầu nào qua cổng. Điểm của nhóm này giữ nguyên nhưng quyết định đổi theo ngưỡng.

## 3. Tách ảnh hưởng của việc cập nhật đồng thời

Với $u$ là ảnh P và $v$ là ảnh F, [phép thử điểm chéo](CROSS_PLAN.md) so hai cách giảm một nửa mức cập nhật tuyến tính.

$$
S_{\text{cross}}=\frac{u'^\top v+u^\top v'}{2},\qquad
S_{\text{dose}}=\frac{u^\top v+u'^\top v'}{2}.
$$

Hiệu `dose − cross` bằng $(u'-u)^\top(v'-v)/2$, bằng 0 nếu chỉ đổi một đầu. Đối chứng `only_f` chỉ thay ảnh thẳng. [Các nghiên cứu trước](notes/expansion_prior.md) đã dùng điểm hai chiều và mở rộng lân cận.

Trong [ca CNN vừa nêu](results/gallery/cross.csv), tại 22 FA, `cross` đạt 1.749 TA, hơn `dose` 45 lượt nhưng kém `only_f` 61 và kém cosine 78. Khi chuyển ngưỡng, TA/FA lần lượt là 1.843/62, 1.843/61, 1.842/54 và 1.839/40. Lợi ích khi bỏ tích hai dịch chuyển phụ thuộc cách xác định ngưỡng.

## 4. Độ nhạy qua mười lần chia lại

[Chia lại vai trò](analysis/resplit.py) mười lần trên cùng 474 người, mỗi lần bỏ dư hai người. Hai encoder và ba kho có người đánh giá tạo 60 cấu hình. Bảng tính từ [3.200 dòng chi tiết](results/gallery/resplit.csv), đối chiếu [bản tổng hợp](results/gallery/summary.csv). Các chênh lệch lấy trung bình so với cosine trên cùng cấu hình. Cột cuối đếm số cấu hình chuyển ngưỡng tăng TA mà không tăng FA so với cosine.

| Mục tiêu | Cách chấm | ΔTA cùng FA | Số lần tăng TA cùng FA | ΔTA chuyển | ΔFA chuyển | Tăng TA và FA không tăng |
|---|---|---:|---:|---:|---:|---:|
| $10^{-3}$ | `cross` | +6,00 | 60/60 | +5,62 | −0,10 | 29/60 |
| | `dose` | +5,73 | 60/60 | +5,43 | −3,87 | 31/60 |
| | `only_f` | +6,97 | 58/60 | +6,40 | −6,93 | 35/60 |
| $10^{-4}$ | `cross` | +4,78 | 49/60 | +10,67 | +5,57 | 17/60 |
| | `dose` | +1,00 | 49/60 | +10,30 | +6,20 | 15/60 |
| | `only_f` | +4,52 | 51/60 | +9,03 | +5,53 | 18/60 |

Ở 220 FA, `cross` hơn `dose` 14 lần, hòa 46 lần, trung bình hơn 0,27 TA. So với `only_f`, kết quả là 10 thắng, 17 hòa và 33 thua. Khi chuyển ngưỡng $10^{-3}$, `cross` tăng TA mà không tăng FA so với `dose` trong 4/60 cấu hình, so với `only_f` trong 1/60. Số FA thực của `cross` dao động từ 147 đến 335.

Ở 22 FA, `cross` tăng trung bình 16 TA với kho đủ, giảm 2,35 ở nửa đầu và tăng 0,70 ở nửa bù. Riêng hai nửa CNN của lần chia `trial=5` đóng góp 169/227 lượt chênh lệch ròng giữa `cross` và `dose`. Với kho ngoài, ở 220 FA, `cross` chỉ hơn cosine 1 lần, hòa 17, kém 2.

Các lần chia dùng lại người và hai nửa dùng chung cặp. Tỷ lệ 60/60 mô tả độ ổn định trên CFP đã khảo sát. Để đánh giá khả năng khái quát cần dữ liệu độc lập, giữ `only_f` và `dose` làm đối chứng, báo riêng lỗi khi cổng và sự hiện diện thật trong kho trái nhau.
