# Vì sao tăng trọng số cặp dễ nhầm làm mất khả năng xác minh

**Cấu hình `hard_logit` thất bại ngay cả khi chọn ngưỡng trên chính ROC đánh giá.** Với 45 lần nhận nhầm trong 459.680 lượt khác người, cả hai encoder đều nhận đúng **0/2.720** lượt cùng người. Đổi sang ngưỡng hiệu chuẩn độc lập ở FMR danh định $10^{-4}$ chỉ khôi phục 4 lượt ở mỗi encoder. [Bảng kết quả](../results/screen/learn_cohort.csv) cho thấy mức mất mát so với các đối chứng.

| Phương pháp | CNN, số nhận đúng tại 45 lỗi | ViT, số nhận đúng tại 45 lỗi | CNN, đúng / nhầm khi chuyển ngưỡng | ViT, đúng / nhầm khi chuyển ngưỡng |
|---|---:|---:|---:|---:|
| Cosine | 2.635 | 2.666 | 2.640 / 53 | 2.666 / 47 |
| S-norm | 2.631 | 2.663 | 2.636 / 53 | 2.663 / 38 |
| AS-norm, 10 người | 2.503 | 2.651 | 2.515 / 51 | 2.650 / 39 |
| CSLS, 10 người | 2.634 | 2.665 | 2.639 / 49 | 2.665 / 45 |
| Logistic đều trong từng lớp | 2.632 | 2.662 | 2.637 / 50 | 2.662 / 50 |
| Logistic tăng trọng số cặp dễ nhầm | 0 | 0 | 4 / 622 | 4 / 676 |

## Trọng số và chiều của bằng chứng

[Mã huấn luyện](../analysis/learn_cohort.py#L30-L79) dùng 100 người, 4 ảnh thẳng và 4 ảnh nghiêng mỗi người. Hai hồi quy logistic cùng dùng cosine $s$ và tám thống kê tham chiếu. Ở mỗi phía, lấy trung bình và độ lệch chuẩn cosine đến các tâm của vai trò đối diện, trên cả kho và trên 10 người gần nhất. Khi học, kho loại cả hai chủ thể của cặp. Với cặp cùng người, loại thêm người kế tiếp để giữ 98 người. [Chấm điểm](../analysis/learn_cohort.py#L82-L122) dùng đủ 100 người tham chiếu cố định cho 204 người hiệu chuẩn và 170 người đánh giá. Mỗi lượt chỉ cần một ảnh đăng ký và một ảnh truy vấn.

Hai lớp có tổng trọng số bằng nhau. Gọi $\mathcal N$ là tập các lượt khác người. Riêng `hard_logit` phân bổ trọng số lớp khác người theo $w_i=\exp(25s_i)/\sum_{j\in\mathcal N}\exp(25s_j)$. [Chẩn đoán tổng hợp](../results/screen/cohort_check.csv) cho thấy sự tập trung cực mạnh.

| Đại lượng | CNN | ViT |
|---|---:|---:|
| Tỷ trọng lớn nhất của một cặp có thứ tự trong lớp khác người, cộng 16 lượt | 98,51% | 93,92% |
| $1/\sum_i w_i^2$ trên 158.400 lượt khác người | 2,62 | 1,26 |
| Cosine trung bình cùng người | 0,560 | 0,471 |
| Cosine trung bình khác người sau khi tăng trọng số | 0,665 | 0,575 |
| Hệ số cosine của logistic thường → `hard_logit` | +20,26 → −1,96 | +27,66 → −0,32 |

Cách đặt trọng số đã đổi mục tiêu học. Gọi $p_+, p_-$ là mật độ đặc trưng của hai lớp trước khi thay đổi trọng số. Với hai lớp cân bằng, logit Bayes sau khi thay $p_-$ bằng $p_-\exp(25s)/Z$ bằng $\log(p_+/p_-)-25s+\log Z$. Vì vậy, chính cách chọn cặp đã trừ đi một phần bằng chứng cosine. Hệ số ước lượng thực tế còn phụ thuộc mẫu hữu hạn, dạng tuyến tính và phạt L2. Đại lượng $1/\sum w_i^2$ chỉ đo độ tập trung trọng số, không ước lượng số người độc lập.

## Một ảnh chi phối phần đuôi

Trên các lượt đánh giá khác người, độ lệch chuẩn tổng đóng góp của tám đặc trưng tham chiếu là **2,600 và 2,188**, so với **0,135 và 0,014** của số hạng cosine. Phần điểm gắn với riêng từng ảnh vì thế có thể lấn át mức giống nhau của cặp. Trong từng encoder, một ảnh truy vấn gây cả 45 lần nhận nhầm trên ROC. Khi chuyển ngưỡng, một ảnh gây cả 622 lỗi ở CNN và cả 676 lỗi ở ViT. Với ViT, 676 bằng toàn bộ $169\times4$ ảnh đăng ký khác người mà truy vấn đó gặp. Ở FMR danh định $10^{-3}$ trên ROC, mô hình vẫn chỉ nhận đúng 4 lượt ở CNN và 2 lượt ở ViT.

[Kiểm thử trên dữ liệu mô phỏng](../tests/test_learn_cohort.py) đối chiếu cách loại chủ thể, công thức chấm điểm, tính độc lập với các ảnh khác trong lô và mốc cosine. Bảng tổng hợp không cho biết hai encoder có gặp cùng ảnh hay cặp huấn luyện đó có sai nhãn. Kết quả bác bỏ cấu hình trọng số này trên lần chia CFP đã xét. Thử nghiệm chỉ học hàm chấm điểm trên embedding cố định, không đo tác động của teacher A5v2.
