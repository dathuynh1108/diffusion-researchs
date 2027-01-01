# Biến thiên theo camera và đợt chụp trên MUCT

Phân tích sau khi chấm [giao thức đã khóa](../../../../CHANNEL_TRANSFER.md). Cả WCCN và đầu trừ phần dự đoán từ kênh dùng cùng ảnh học và λ = 100. Điểm và hai ngưỡng của tám tổ hợp phương pháp × seed khớp chính xác với [kết quả gốc](../muct/points.csv). Khoảng 95% dùng 2.000 lượt lấy mẫu lại theo 138 người kiểm tra, cùng lượt giữa phương pháp, loại cặp và seed 42–45. Hai đầu cặp giả cùng được lấy trọng số. Lấy trung bình bốn seed trong mỗi lượt.

| Nhóm | Cặp thật / giả | Log-TAR WCCN → kênh (%) | Hiệu [95%] (điểm phần trăm) | FMR chuyển ngưỡng WCCN → kênh (‰) |
|---|---:|---:|---:|---:|
| Cùng camera, khác đợt (`light`) | 690 / 94.530 | 75,63 → 77,82 | +2,19 [+0,69, +3,98] | 2,29 → 2,11 |
| Khác camera, cùng đợt (`camera`) | 2.760 / 378.120 | 97,00 → 97,28 | +0,28 [−0,06, +0,70] | 3,20 → 3,10 |
| Khác camera và đợt (`both`) | 2.760 / 378.120 | 55,20 → 56,82 | +1,62 [+0,22, +2,82] | 1,11 → 1,04 |

Mỗi nhóm tính ROC riêng từ cặp giả có cùng bố trí camera và vị trí đợt. FMR và TAR chuyển ngưỡng dùng ngưỡng chung đã hiệu chỉnh ở đích 1‰ trên 25 tổ hợp giữa hai đợt, riêng từng seed và từng phương pháp. Do đó nhóm cùng đợt nằm ngoài phân bố hiệu chỉnh. Ngưỡng đích 0,5‰ nằm ở các cột `strict`. Giao thức gốc (`locked`) chỉ gồm nhóm thứ nhất và thứ ba.

[Chênh lệch mức tăng](contrasts.csv) giữa nhóm cùng camera khác đợt và nhóm khác camera cùng đợt là +1,91 điểm, dải đồng thời 95% [+0,09, +3,73]. Hai chênh lệch còn lại có dải đồng thời chứa 0. Dải được dựng từ phân vị 95% của sai lệch tuyệt đối lớn nhất trong ba hiệu log-TAR đã trừ giá trị quan sát. Các khoảng từng hiệu trong bảng là khoảng riêng.

[Hai đợt](../../../../studies/camera_data.py) là bộ ảnh có mã ánh sáng đầu và cuối theo thứ tự chữ cái của từng người. Mỗi bộ gồm năm ảnh đồng bộ. Trong từng bộ, lấy đúng mười tổ hợp camera theo thứ tự a < b, giữ cả hai thứ tự danh tính khác nhau cho cặp giả. Cùng vị trí đầu hoặc cuối giữa hai người chưa chắc cùng mã ánh sáng thực tế. Cặp thật cùng đợt có thể chia sẻ biểu cảm và thời điểm, đồng thời WCCN đã gần trần. Không thể quy chênh lệch cho riêng ánh sáng.

[Điểm từng seed](points.csv) · [Điểm theo nhóm](scores.csv) · [Hiệu ghép](gains.csv)

```bash
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m face.studies.channel_conditions --runs runs --out runs/quality/conditions-replay
```
