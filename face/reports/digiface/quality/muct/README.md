# Tách ảnh hưởng của Graph và cách gộp bốn encoder trên MUCT

Cùng cách gộp $C/R^2$, **A0 gốc đạt log-TAR 32,048%, Graph đạt 31,049%**. Hiệu Graph trừ gốc là −1,000 điểm phần trăm, khoảng 95% [−1,496, −0,439]. Với mỗi ảnh, $C$ là trung bình bốn vector đơn vị đã căn theo Procrustes, $R=\|C\|_2$. Hai ảnh được so bằng tích vô hướng, giữ cả điểm vượt 1.

Đối chứng `mean_over_r` chia trung bình bốn điểm cosine cho tích $R$ của hai ảnh. So với đối chứng này, $C/R^2$ tăng 4,408 điểm log-TAR [2,585, 5,925] trên Graph và 4,430 [2,410, 6,087] trên A0 gốc. Lợi ích của cách gộp xuất hiện cả khi bỏ Graph.

## Rủi ro ở ngưỡng chuyển

Ngưỡng riêng lấy tại FMR mục tiêu 0,1% trên 138 người hiệu chỉnh. Trên 138 người kiểm tra, A0 gốc nhận đúng 1.174/3.450 và nhận nhầm 214/472.650. Graph nhận đúng 1.135 và nhận nhầm 211. Chênh lệch FMR là −0,00063 điểm phần trăm [−0,00769, +0,01088]. Graph có thêm hai lượt nhận nhầm cùng camera và bớt năm lượt khác camera. **Chưa đủ bằng chứng Graph giảm rủi ro nhận nhầm.**

Các đối chứng bổ sung sau khi xem kết quả Graph dùng lại MUCT. Khoảng riêng từ 2.000 lượt bootstrap ghép theo người, lấy lại mẫu hiệu chỉnh và kiểm tra độc lập. Không học trọng số trên MUCT.

[Chỉ tiêu](scores.csv) · [Hiệu bên trái trừ bên phải](effects.csv) · [Mã đánh giá](../../../../studies/quality_muct.py) · [Giao thức camera](../../../../CAMERA_PLAN.md)
