# Học với kho tham chiếu chỉ chứa một người trong cặp khác danh tính

**Học trên hai nửa kho giúp mô hình tận dụng ảnh tham chiếu tốt hơn, nhưng chưa vượt đối chứng đơn giản.** Khi chỉ khoảng nửa số người có mặt trong kho, cách học này tăng trung bình 15,95 lượt nhận đúng trên CNN và 8,55 trên ViT so với học luân phiên trên kho đủ và kho ngoài. So với cosine, vẫn mất 1,55 và 1,20 lượt đúng. Ở cùng 98 lượt nhận nhầm, ngay cả khi thêm H2 và H3, mô hình vẫn kém cách chỉ bổ sung thông tin phía đăng ký 4,05 và 3,05 lượt đúng.

## Phép so sánh

[Thí nghiệm trước](GALLERY.md) gợi ý lỗi tập trung ở các cặp khác danh tính mà kho chỉ có ảnh của một người. [Kế hoạch](MASK_PLAN.md) giữ nguyên cặp ảnh, nhãn, số lượt học và số lần từng người xuất hiện trong kho. Hai chế độ khác nhau ở cách ghép người vào kho khi học.

- **A** (`endpoints`) chấm mỗi cặp hai lần, một lần với kho đủ và một lần với kho chỉ chứa người ngoài. Với cặp khác danh tính, cả hai người đều có mặt hoặc đều vắng.
- **B** (`halves`) dùng hai kho bù nhau. Kho đầu chứa 39 người trong nhóm và 40 người ngoài. Kho sau thay đúng 79 người đó bằng 40 người còn lại trong nhóm và 39 người ngoài còn lại. Cặp khác danh tính thuộc hai nửa khác nhau luôn có đúng một người trong kho.

[Mô hình chính](analysis/masking.py#L14-L69) (`local`) học hồi quy logistic cân bằng lớp, phạt L2 hệ số 0,01. Ba đặc trưng đầu là cosine trực tiếp và cosine lớn thứ hai của mỗi ảnh với kho (`support`). Ba đặc trưng tiếp theo là hai cosine giữa ảnh gốc và tâm lân cận của phía kia, cùng cosine giữa hai tâm. Tâm dùng 30 ảnh gần nhất, nhiệt độ 0,07. Các nhánh H2 và H3 thêm lần lượt $\log(1+H_2)$ rồi $\log(1+H_3)$. Nhãn hiện diện dùng để dựng kho và đếm lỗi, không làm đầu vào dự báo.

Mỗi lần chia có sáu nhóm rời, mỗi nhóm 79 người. Ba nhóm học, hiệu chỉnh và đánh giá đều có nhóm người ngoài riêng. Mỗi người cung cấp 4 ảnh nghiêng truy vấn, 4 ảnh thẳng đăng ký chấm riêng và 6 ảnh thẳng khác dành cho kho. Mỗi kho đánh giá có **1.264 lượt cùng người và 98.592 lượt khác người**. Các bảng lấy trung bình trên 10 lần chia × 2 nửa kho **riêng từng encoder**. Mỗi đối chiếu ghép đúng lần chia và nửa kho. Hai nửa dùng chung cặp, 790 vị trí đánh giá chỉ gồm 398 danh tính khác nhau theo [hoán vị seed 18071](analysis/masking.py#L109-L131). Các lần lặp đo độ nhạy trên CFP đã xem.

## Kết quả chính ở FMR mục tiêu $10^{-3}$

Với `worst_cal`, mỗi phương pháp dùng ngưỡng lớn nhất trong bốn ngưỡng hiệu chỉnh từ kho đủ, hai nửa và kho ngoài. **TA / FA** là lượt nhận đúng / nhận nhầm sau khi chuyển ngưỡng. **FA₁** là phần FA có đúng một người trong kho. Hai cột ROC ghi TA khi dùng nhãn đánh giá để giữ đúng 98 FA, chỉ nhằm so thứ hạng. [Bảng gốc gồm 7.680 dòng](results/gallery/masking.csv).

| Phương pháp | CNN TA / FA | CNN FA₁ | ViT TA / FA | ViT FA₁ | CNN ROC | ViT ROC |
|---|---:|---:|---:|---:|---:|---:|
| Cosine | 1.241,90 / 123,40 | 63,30 | 1.240,90 / 92,10 | 48,30 | 1.241,30 | 1.241,00 |
| Chỉ bổ sung phía đăng ký (`only_f`) | 1.245,00 / 118,15 | 62,00 | 1.244,30 / 88,80 | 51,75 | 1.244,25 | 1.244,70 |
| Điểm chéo (`cross`) | 1.244,15 / 119,00 | 62,15 | 1.244,15 / 87,10 | 47,00 | 1.244,00 | 1.244,50 |
| Chỉ học trên kho đủ, local | 830,30 / 102,50 | 101,50 | 1.014,40 / 90,20 | 84,60 | 825,80 | 1.024,20 |
| A, local | 1.224,40 / 105,10 | 102,95 | 1.231,15 / 89,95 | 88,15 | 1.223,55 | 1.231,85 |
| B, support | 1.241,30 / 81,10 | 40,40 | 1.239,60 / 45,75 | 20,85 | 1.242,30 | 1.242,60 |
| **B, local** | **1.240,35 / 109,20** | **100,90** | **1.239,70 / 89,65** | **83,60** | **1.238,75** | **1.240,30** |
| B, local + H2 | 1.241,25 / 109,35 | 100,05 | 1.240,45 / 89,50 | 82,80 | 1.239,65 | 1.241,00 |
| B, local + H2 + H3 | 1.241,65 / 109,80 | 99,35 | 1.241,05 / 88,90 | 81,60 | 1.240,20 | 1.241,65 |

**B so với A, cùng đặc trưng local.** TA tăng ở cả 20/20 trường hợp trên mỗi encoder. FA₁ giảm ở 11/20 trường hợp trên CNN và 14/20 trên ViT. Tính thêm điều kiện tăng TA mà không tăng tổng FA so với cosine, chỉ **0/20 và 3/20** trường hợp thỏa đồng thời. Mức hụt TA lớn nhất của B so với cosine là 18 và 14. Hai nửa cũng cho kết luận khác nhau.

| Chênh trung bình ở ngưỡng chuyển | B − A, TA | B − A, FA₁ | B − A, tổng FA | B − cosine, TA | B − cosine, tổng FA |
|---|---:|---:|---:|---:|---:|
| CNN, nửa đầu | +15,8 | −1,7 | +4,9 | −4,8 | −15,6 |
| CNN, nửa bù | +16,1 | −2,4 | +3,3 | +1,7 | −12,8 |
| ViT, nửa đầu | +8,6 | −5,3 | −1,2 | −2,7 | −6,8 |
| ViT, nửa bù | +8,5 | −3,8 | +0,6 | +0,3 | +1,9 |

**Lỗi chuyển sang đâu?** Trung bình hai nửa trên CNN, B giảm 2,05 FA₁ nhưng tăng 5,75 FA khi cả hai vắng và 0,40 khi cả hai có mặt. Tổng tăng 4,10 FA. Trên ViT, ba thay đổi là −4,55, +4,20 và +0,05, tổng giảm 0,30 FA. FA₁ chiếm 92,4% và 93,3% tổng lỗi của B dù nhóm này chỉ chiếm 49.920/98.592 lượt khác người. Nhóm này không có cặp thật. Cột `fa_cov1` gộp hai hướng hiện diện, mỗi hướng 24.960 lượt, nên chưa biết phía nào gây nhiều lỗi hơn.

**Phần tăng thêm từ đồ thị.** Ở 98 FA, thêm H3 sau H2 tăng 0,55 và 0,65 TA. Nhánh này vẫn kém cả `only_f`, `cross` và B chỉ dùng ba đặc trưng hỗ trợ trên cả hai encoder. Khi chuyển ngưỡng, H3 so với H2 tăng 0,40 và 0,60 TA, tổng FA tăng 0,45 trên CNN và giảm 0,60 trên ViT. Chưa đạt tiêu chí mở rộng khuếch tán nhiều bước.

## Ngưỡng có chuyển được sang kho khác?

**Hiệu chỉnh trên kho đủ rồi áp cho hai nửa.** Với B local, trung vị ngưỡng `transfer` là −1,042 trên CNN và −1,841 trên ViT. Trung vị `worst_cal` lần lượt là 1,022 và 0,416. Đây là điểm logistic trên từng mô hình. Mỗi lần chia dùng ngưỡng riêng. Với `transfer`, B đạt trung bình 1.253,90 / 1.078,45 trên CNN và 1.256,35 / 2.348,35 trên ViT, tương ứng FMR **1,09% và 2,38%** khi mục tiêu là 0,1%. A cũng có 906,75 và 1.347,75 FA. Ngay cả `worst_cal` của B vẫn có lần lên 176 và 136 FA. [Quy tắc chọn ngưỡng](analysis/masking.py#L72-L106) chỉ giới hạn lỗi quan sát trên tập hiệu chỉnh.

**Hai mức phủ biên.** Với cùng `worst_cal`, B local trên kho đủ đạt 1.251,50 / 6,20 và 1.251,30 / 3,40. Khi kho chỉ gồm người ngoài, còn 1.228,90 / 30,60 và 1.228,40 / 21,90. Số đúng giảm cùng lúc với biến động lớn về số nhầm. Đối chứng `centroid` dùng ngưỡng riêng cho cosine ngoài cổng và tâm trong cổng. Hai nhánh có thể cộng dồn lỗi. ROC của nó chỉ khớp ngân sách trong cổng nên được tách khỏi bảng ROC toàn cục.

**Mức phụ $10^{-4}$.** Chỉ còn 9 FA để đặt ngưỡng ROC. Với `worst_cal`, B local mất trung bình 26,45 và 33,45 TA so với cosine, trường hợp xấu nhất mất 70 và 286. Ở ViT lần chia 4, nửa đầu, B chỉ nhận 496 lượt đúng so với 782 của cosine, cả hai đều có 0 FA. Đối chứng đơn giản cũng có rủi ro. Ở nửa bù cùng lần chia, `only_f` chỉ còn 177 TA so với 782 của cosine, cùng 0 FA.

**Kết luận.** Giữ `only_f` và `cross` làm đối chứng thực nghiệm bên cạnh cosine. Lợi ích của B so với A thuộc về toàn bộ cách tạo tập học. Thành phần những người khác trong kho cũng đổi, và [chuẩn hóa riêng từng chế độ](analysis/learn_cohort.py#L30-L54) làm thay đổi mức phạt trên thang đặc trưng gốc. Chưa tách được tác dụng riêng của việc bỏ một người. Kết quả chưa đủ để chọn mô hình triển khai hay khởi động lịch huấn luyện dài. Xem thêm [đối chiếu với nghiên cứu trước](notes/masking_prior.md).
