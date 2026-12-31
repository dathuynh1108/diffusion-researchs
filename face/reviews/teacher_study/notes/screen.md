# Sàng lọc năm cách khai thác ảnh khác góc

**Chưa có bằng chứng để chọn teacher hay khuếch tán cho một lịch huấn luyện dài.** Khi chỉ có một ảnh đăng ký chính diện, ở cùng 45 lượt nhận nhầm, teacher từ bộ mã hóa khác kém cosine 6 lượt nhận đúng trên CNN và 2 trên ViT. Khuếch tán trên đồ thị láng giềng kém 3 lượt trên CNN và hòa trên ViT. Khi cho phép đăng ký ba ảnh, học cách gộp có cải thiện so với trung bình đều ba ảnh của cùng bộ, nhưng chưa vượt cách học tương ứng với ba ảnh thẳng trên cả hai bộ mã hóa.

## Giao thức và cách đọc

[Kế hoạch](../SCREEN.md) và [mã chạy](../analysis/screen.py) dùng 100 người CFP để học, 204 người để hiệu chỉnh và 170 người để đánh giá, giữ cố định hai bộ mã hóa. Mỗi lượt so một ảnh đăng ký thẳng (1F) với một ảnh truy vấn nghiêng (P). Bốn lựa chọn cho mỗi phía cho 2.720 lượt cùng người và 459.680 lượt khác người. Mẫu ba ảnh cũng có cùng số lượt. Tách riêng thí nghiệm đăng ký hai ảnh do số truy vấn khác nhau.

- **ROC** ghi số lượt nhận đúng (TA) khi chọn ngưỡng ngay trên tập đánh giá để khớp 45 lượt nhận nhầm (FA). Đây là cách so thứ hạng ở cùng ngân sách lỗi thực nghiệm.
- **Chuyển ngưỡng** ghi **TA / FA** khi giữ ngưỡng riêng của từng phương pháp lấy từ nhóm hiệu chỉnh với FMR mục tiêu $10^{-4}$. Số lỗi thực tế có thể khác 45. Trên tập này, thêm một TA tương ứng 0,0368 điểm phần trăm TAR, thêm một FA tương ứng 2,18 phần triệu FMR.

## 1. Đăng ký một ảnh thẳng

| Nhóm | Phương pháp | CNN, TA ở ROC | ViT, TA ở ROC | CNN, chuyển ngưỡng | ViT, chuyển ngưỡng |
|---|---|---:|---:|---:|---:|
| Nền | Cosine | 2.635 | 2.666 | 2.640 / 53 | 2.666 / 47 |
| Teacher | `role` | 2.630 | 2.666 | 2.636 / 57 | 2.666 / 45 |
| Teacher | `s_norm` | 2.631 | 2.663 | 2.634 / 47 | 2.663 / 44 |
| Teacher | `hard` | 2.627 | 2.664 | 2.632 / 54 | 2.663 / 43 |
| Teacher | `self` | 2.632 | 2.664 | 2.636 / 53 | 2.664 / 43 |
| Teacher | `cross` | 2.629 | 2.664 | 2.635 / 52 | 2.664 / 44 |
| Teacher | `cross_swap` | 2.628 | 2.664 | 2.633 / 51 | 2.664 / 45 |
| Đồ thị | `pooled` | 2.634 | 2.666 | 2.640 / 55 | 2.666 / 49 |
| Đồ thị | `one_hop` | 2.633 | 2.666 | 2.640 / 52 | 2.666 / 47 |
| Đồ thị | `wide` | 2.632 | 2.666 | 2.640 / 52 | 2.666 / 48 |
| Đồ thị | `diffusion` | 2.632 | 2.666 | 2.640 / 52 | 2.666 / 47 |
| Đồ thị | `outside` | 2.633 | 2.666 | 2.640 / 52 | 2.666 / 46 |
| Đồ thị | `shuffled` | 2.632 | 2.666 | 2.640 / 52 | 2.666 / 47 |
| Đồ thị | `wrong_owner` | 2.635 | 2.666 | 2.640 / 54 | 2.666 / 49 |
| Góc | `midpoint` | 2.637 | 2.666 | 2.640 / 58 | 2.666 / 44 |
| Góc | `pose` | 2.611 | 2.664 | 2.625 / 66 | 2.664 / 46 |
| Góc | `front_only` | 2.616 | 2.665 | 2.621 / 58 | 2.665 / 48 |
| Góc | `wrong_owner` | 2.604 | 2.661 | 2.609 / 59 | 2.659 / 38 |
| Góc | `within` | 2.591 | 2.661 | 2.594 / 50 | 2.661 / 34 |
| Kho | `snorm` | 2.631 | 2.663 | 2.636 / 53 | 2.663 / 38 |
| Kho | `asnorm10` | 2.503 | 2.651 | 2.515 / 51 | 2.650 / 39 |
| Kho | `csls10` | 2.634 | 2.665 | 2.639 / 49 | 2.665 / 45 |
| Kho | `logit` | 2.632 | 2.662 | 2.637 / 50 | 2.662 / 50 |
| Kho | `hard_logit` | 0 | 0 | 4 / 622 | 4 / 676 |

**Teacher có thêm ảnh khi học.** [Mô hình](../analysis/learn_teacher.py) cộng vào cosine một hiệu chỉnh ridge từ góc nhìn và thống kê trên kho tham chiếu. `hard` chỉ dùng nhãn để xác định điểm trung bình từng lớp. `self` và `cross` thêm sai lệch điểm của teacher, tính từ 9 ảnh thẳng và 3 ảnh nghiêng còn lại của hai phía, lần lượt bằng cùng bộ mã hóa hoặc bộ mã hóa còn lại. `cross_swap` tráo đồng thời hai chỉ số người, giữ quan hệ cùng hay khác người. So với `hard` tại 45 FA, `cross` sửa 3 và mất 1 trên CNN, không đổi quyết định trên cặp thật nào của ViT. Trên CNN, `self` sửa 5 và không mất lượt nào so với `hard`. Khi chuyển ngưỡng, `cross` hơn `hard` 3 và 1 TA, nhưng vẫn kém cosine 5 và 2 TA. [Kết quả ghép cặp](../results/screen/learn_teacher.csv) cho thấy lợi thế so với nhãn cứng chưa tách được lợi ích của bộ mã hóa khác.

**Khuếch tán.** [Đồ thị](../analysis/learn_diffusion.py) chỉ gồm 100 người trong tập huấn luyện. Mô hình dự báo dịch chuyển trong không gian tiếp tuyến của ảnh thẳng, dùng trung bình chung, 8 hoặc 32 láng giềng trực tiếp, rồi thử thêm đường đi hai và ba bước. `outside` loại đích đã có từ bước đầu, `shuffled` tráo đỉnh đồ thị, `wrong_owner` tráo dịch chuyển. [Điểm sau khuếch tán](../results/screen/learn_diffusion.csv) có biên so với đối thủ gần nhất tăng 0,000198 trên CNN và 0,000097 trên ViT. Số TA và FA trùng với đồ thị tráo trên cả hai bộ mã hóa ở cả hai quy tắc ngưỡng nghiêm ngặt. ViT thay 4 lượt nhầm trong 45 so với cosine dù tổng TA không đổi.

**Loại biến thiên theo góc.** [Ước lượng hiệp phương sai có co OAS](../analysis/learn_pose.py) dùng chênh lệch tâm ảnh nghiêng và thẳng từng người (`pose`). Trừ độ dịch trung bình theo vai trò về cùng trung điểm (`midpoint`) cho thêm 2 TA trên CNN ở ROC. Thêm phép làm trắng `pose` lại mất 26 TA so với trung điểm, ViT mất 2. [Đối chứng](../results/screen/learn_pose.csv) gồm hiệu hai nửa ảnh thẳng, ghép sai người và phần dư cả 14 ảnh sau khi trừ hiệu ứng người và vai trò. `role` trừ hẳn tâm của từng vai trò và cho cùng số đếm với nhánh tương ứng của teacher.

**Chuẩn hóa theo kho tham chiếu.** [Hồi quy logistic](../analysis/learn_cohort.py) dùng cosine và tám thống kê của kho tham chiếu. Hai biến thể S-norm của các nhóm thí nghiệm dùng lần lượt 10 và 4 ảnh thẳng để lập tâm, nên có thể khác kết quả. [Khi tăng trọng số cặp dễ nhầm](learn_cohort.md) theo $\exp(25s)$, một cặp người có hướng chiếm 98,51% trọng số âm trên CNN và 93,92% trên ViT. Hệ số cosine đổi dấu. [Cả 45 FA](../results/screen/cohort_check.csv) tập trung vào một ảnh truy vấn ở mỗi bộ mã hóa. Trong [các đối chứng](../results/screen/learn_cohort.csv), CSLS dùng 10 người lân cận kém cosine 1 TA ở cả hai bộ mã hóa tại 45 FA.

**Độ nhạy ở $10^{-3}$.** Cùng 459 FA, `cross` hơn cosine 3 TA trên CNN, hòa trên ViT. `hard` tương ứng +4 và 0. Khuếch tán tăng 2 và 0. Chuyển ngưỡng, khuếch tán hòa TA trên CNN và kém 1 TA trên ViT. Dấu hiệu trên CNN phụ thuộc vùng ROC và đối chứng.

## 2. Đăng ký thêm ảnh

**Một thẳng, một nghiêng.** Loại chính ảnh nghiêng đã đăng ký khỏi truy vấn nên còn 2.040 lượt cùng người và 344.760 lượt khác người. Cùng 34 FA, `pose` đạt 1.984 và 2.011 TA so với 1.993 và 2.010 của cosine trên CNN và ViT. Khi chuyển ngưỡng, `pose` đạt 1.989 / 65 và 2.011 / 45 so với 1.994 / 48 và 2.013 / 44. Trên ViT, ghép sai người cũng đạt 2.011 TA ở ROC. Chênh một TA chưa cho thấy tác dụng riêng của hiệp phương sai đúng người.

**Ba ảnh.** [Đầu học xếp hạng](../analysis/learn_fusion.py) so từng cặp thật với ba đối thủ gần nhất theo mỗi phía, tổng cộng 9.600 chênh lệch trên 100 người huấn luyện. Mỗi cách dùng cùng một ảnh thẳng làm mốc. 3F thêm hai ảnh thẳng, FPP thêm hai ảnh nghiêng khác truy vấn. Các mô hình học riêng cho mỗi kiểu đăng ký. `learn` dùng cosine với truy vấn và độ tương đồng giữa các ảnh đăng ký, `learn_abs` thêm độ lớn của góc quay, `learn_yaw` giữ cả dấu góc. `yaw` gộp cosine theo độ gần góc, `weighted` đặt trọng số 2:1:1 cho mốc và hai ảnh nghiêng.

| Nhóm | Phương pháp | CNN, TA ở ROC | ViT, TA ở ROC | CNN, chuyển ngưỡng | ViT, chuyển ngưỡng |
|---|---|---:|---:|---:|---:|
| 3F | `add_front` | 2.670 | 2.689 | 2.672 / 64 | 2.689 / 36 |
| 3F | `yaw_front` | 2.670 | 2.686 | 2.670 / 50 | 2.685 / 42 |
| 3F | `learn_front` | 2.670 | 2.691 | 2.672 / 60 | 2.688 / 17 |
| 3F | `learn_abs_front` | 2.671 | 2.690 | 2.672 / 61 | 2.688 / 22 |
| 3F | `learn_yaw_front` | 2.671 | 2.690 | 2.672 / 60 | 2.688 / 22 |
| FPP | `add_profile` | 2.668 | 2.680 | 2.678 / 92 | 2.681 / 58 |
| FPP | `yaw_profile` | 2.636 | 2.653 | 2.637 / 51 | 2.653 / 40 |
| FPP | `weighted` | 2.666 | 2.683 | 2.670 / 76 | 2.683 / 50 |
| FPP | `learn_profile` | 2.670 | 2.685 | 2.678 / 95 | 2.682 / 33 |
| FPP | `learn_abs_profile` | 2.669 | 2.685 | 2.680 / 103 | 2.682 / 33 |
| FPP | `learn_yaw_profile` | 2.671 | 2.683 | 2.679 / 94 | 2.682 / 29 |

**So hai đầu học cùng dùng góc có dấu.** Tại 45 FA, thay 3F bằng FPP trên CNN sửa 4 và mất 4. Trên ViT sửa 4 và mất 11. Khi chuyển ngưỡng, CNN sửa 7, không mất lượt đúng nào nhưng có thêm 65 lượt nhầm mới và bỏ được 31, tức tăng ròng **34 FA**. ViT sửa 4, mất 10 và tăng ròng **7 FA**. Nếu chỉ so với trung bình đều FPP ở ROC, học có dấu tăng 3 TA trên cả hai bộ mã hóa. [Bảng ghép cặp](../results/screen/learn_fusion.csv) cho thấy kết luận thay đổi khi giữ cùng cách học và chỉ thay loại ảnh. Các cột `gain_vs_learn_front` và `loss_vs_learn_front` thực tế dùng `learn_yaw_front` làm mốc.

## 3. Phạm vi kết luận

Đã đối chiếu số đếm, tỷ lệ, ngân sách ROC và các chênh lệch ghép cặp được lưu trong 368 dòng của năm bảng chính. Bốn dòng chẩn đoán bổ sung khớp tổng FA của `hard_logit`. Các con số dùng lại người đã xuất hiện trong phân tích trước, có nhiều đối chứng và hai mức FMR. 16 lượt mỗi người dùng chung ảnh. Tập sàng lọc không cung cấp khoảng bất định cho việc chọn mô hình. Những chênh lệch nhỏ hoặc bằng 0 trên một cách chia chưa xác lập tính tương đương trên người mới.
