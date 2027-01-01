# Giữ đủ 512 chiều có tăng chất lượng xác minh?

**Có trên cả hai mẫu DigiFace cân bằng.** Phần lớn mức tăng đã xuất hiện ở 512 chiều. Phân tích bổ sung sau khi xem [kết quả chính](../README.md), không chọn lại hệ số hay số chiều. Mỗi phần dùng cùng 1.000 người test, tám ảnh mỗi người, bốn seed A0 và cùng tỷ lệ 6/7 cặp khác khối.

## Đổi cách đo và giảm chiều

Graph 512 giữ toàn bộ trục. Trong [công thức đầu chiếu](../../../../studies/metric_head.py), thay $V$ bằng ma trận đơn vị. Vẫn trừ tâm, giảm trọng số theo $S$, chuẩn hóa L2 và so cosine. Ma trận biến đổi 512 × 512 có hạng đầy đủ. Điểm cosine có thể thay đổi vì trọng số theo hướng thay đổi. Giữ nguyên cả vector lẫn phép đo sẽ cho lại đúng điểm gốc.

| [Log-TAR](points.csv) tại FMR 0,01–0,1% | Phần 4 | Phần 5 |
|---|---:|---:|
| ArcFace 512 gốc | 79,558% | 80,834% |
| Chỉ trừ tâm, 512 | 79,623% | 80,854% |
| WCCN 512, hệ số 0,1 | 79,616% | 80,766% |
| Graph 512 | 80,105% | 81,239% |
| Graph 128 | 80,163% | 81,294% |

| [Chênh lệch log-TAR](contrasts.csv), điểm phần trăm | Phần 4 | Phần 5 |
|---|---:|---:|
| Graph 512 trừ gốc | +0,547 [+0,410, +0,677] | +0,405 [+0,266, +0,533] |
| Graph 512 trừ WCCN 512 | +0,489 [+0,355, +0,609] | +0,473 [+0,359, +0,592] |
| Graph 128 trừ Graph 512 | +0,059 [+0,049, +0,069] | +0,055 [+0,047, +0,063] |

Các hiệu tính trước khi làm tròn. Mỗi hiệu cùng dấu trên bốn seed. Khoảng 95% từng hiệu ghép theo người kiểm tra, 1.000 lượt ở phần 4 và 2.000 lượt ở phần 5. Các khoảng có điều kiện trên bốn seed, chưa điều chỉnh cho nhiều so sánh. Hai đầu Graph dùng cùng thống kê học. Bản 128 giới hạn không gian con PCA và tính phép co trên không gian này, không cắt 384 tọa độ cuối của đầu ra Graph 512.

## Các quyết định thay đổi sau khi nén

Tại FMR 0,1% trên ROC test, mỗi mô hình nhận nhầm đúng 31.968 trong 31.968.000 cặp giả mỗi phần và seed. Ngưỡng của từng phương pháp có thể khác nhau. Bảng đếm các cặp thật qua bốn seed. Cùng một cặp được chấm bốn lần. Các cột mất và được lần lượt đếm chuyển từ nhận đúng sang từ chối và ngược lại khi đổi Graph 512 sang Graph 128.

| [Số lượt](decisions.csv) | Tổng | Mất | Được | Ròng |
|---|---:|---:|---:|---:|
| Phần 4 | 112.000 | 27 | 71 | +44 |
| Phần 5 | 112.000 | 24 | 73 | +49 |

Tổng điểm tăng vẫn đi cùng 51 lượt nhận đúng bị mất. Đây là đối chiếu thứ hạng tại cùng ngân sách lỗi, không ước lượng tổn thất ở ngưỡng triển khai cố định. Cùng số nhận nhầm không bảo đảm cùng danh sách cặp giả bị nhận nhầm.

Trên [CFP với hai encoder khác](../../metric/real/contrasts.csv), log-TAR Graph 128 trừ Graph 512 bằng −1,366 [−2,092, −0,692] điểm trên CNN và −9,413 [−12,259, −7,277] trên ViT. Đầu chiếu CFP học từ LFW theo [giao thức riêng](../../metric/README.md). Chưa thể suy rộng sang mọi mức nén hoặc tách tác động của miền dữ liệu với kiến trúc. Giảm số chiều giới hạn thông tin có thể giữ lại, mức ảnh hưởng đến xác minh phụ thuộc tín hiệu nằm trên các hướng bị bỏ.

## Tái lập

Sau bước trích ảnh của [hai phần cân bằng](../REPRODUCE.md), chạy từ gốc repo. Chỉ cần dữ liệu DigiFace. `balanced` tương ứng phần 4, `part5` là phần 5. Trong CSV, `full` là Graph 512, `graph` là Graph 128, `within` là WCCN 512. Các tỷ lệ ở dạng phân số. `tar_*` trong bảng này dùng ROC test, khác với TAR vận hành trong báo cáo chính.

~~~bash
python -m face.studies.balanced_width --original "$original" --work "$work" --out "$work/width"
python -m pytest -q -p no:cacheprovider face/tests/test_balanced*.py
~~~

Kiểm lại điểm log-TAR của các phương pháp giao nhau với báo cáo trước theo từng seed và nhóm cặp. Đếm độc lập bằng cách liệt kê đầy đủ các cặp với [balanced_audit](../../../../studies/balanced_audit.py) cho cùng số lượt mất và được.
