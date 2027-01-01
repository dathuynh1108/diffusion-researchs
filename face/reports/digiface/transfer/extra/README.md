# Chuyển sang ảnh FEI 11–14

**Khi chuyển từ ảnh 11–12 sang 13–14, log-TAR giảm 23,08 điểm phần trăm với WCCN và 20,82 điểm với hiệu chỉnh theo kênh.** Chênh lệch giữa hai mức giảm là +2,27 điểm, khoảng bootstrap 95% [−0,30, +5,11]. Trên ảnh 13–14, hiệu chỉnh theo kênh cho ít chấp nhận nhầm hơn ở ngưỡng chuyển từ validation, còn lợi ích về thứ hạng vẫn chưa chắc chắn.

## Phạm vi

Đây là kiểm tra bổ sung sau [thí nghiệm FEI](../fei/points.csv). Dùng lại 50 người học, 50 người hiệu chỉnh và 100 người kiểm tra. Mọi tham số và ngưỡng chỉ dựa trên ảnh 1–10. Dựng lại đúng WCCN cùng ảnh học (`matched`, λ = 10) và hiệu chỉnh theo kênh (`channel`, λ = 30) từ tập học ban đầu. Kiểm tra log-TAR validation và cả hai ngưỡng cho tám tổ hợp phương pháp và seed. Ma trận, hai tâm và hệ số hồi quy của cả bốn mô hình `channel` khớp chính xác với bản đã lưu.

Ảnh 11–14 là các lần chụp khác của chính những người đó. Chín người trong nhóm kiểm tra thiếu phát hiện ở ảnh 14. Cả ba hàng dưới đây cùng dùng 91 người đủ 14 ảnh. Khi so ảnh 1–5 với 6–10, mỗi seed có 2.275 cặp thật và 204.750 cặp giả. Khi so từng ảnh 1–10 với từng ảnh trong nhóm 11–12 hoặc 13–14, mỗi seed có 1.820 cặp thật và 163.800 cặp giả. So sánh trực tiếp hai nhóm sau giữ nguyên tập ảnh tham chiếu và số cặp. Kết quả có điều kiện trên những người đủ ảnh.

## Thay đổi quan sát được trên ảnh căn chỉnh

Dùng giá trị số Y′ = 0,299R + 0,587G + 0,114B trên miền 0–255. Ở vùng giữa (hàng 24–95, cột 24–87, tính từ 0), lấy trị tuyệt đối của hiệu trung bình nửa trái và nửa phải từng ảnh rồi mới lấy trung bình theo nhóm. [Bảng đo](brightness.csv) còn ghi kết quả toàn khung, hiệu có dấu và sai khác trung bình từng cặp điểm ảnh đối xứng.

| Nhóm ảnh | Y′ giữa | Chênh trái–phải tuyệt đối | Y′ toàn khung |
|---|---:|---:|---:|
| 1–10 | 105,97 | 28,97 | 107,54 |
| 11–12 | 88,32 | 14,64 | 86,58 |
| 13–14 | 59,19 | 14,07 | 58,03 |

Ảnh 13 và 14 khác nhau đáng kể về giá trị quan sát. Y′ vùng giữa lần lượt là 76,48 và 41,90, chênh trái–phải là 23,36 và 4,77. Các số này có thể chịu ảnh hưởng của tư thế, biểu cảm, nền, vùng cắt và độ phơi sáng. Không có nhãn chiếu sáng hoặc phép đo quang học để quy nguyên nhân.

## Xác minh

Trung bình bốn seed. Hiệu tính theo kênh trừ WCCN, đơn vị điểm phần trăm. Ngưỡng cho TAR và FMR được cố định riêng từng mô hình ở mục tiêu FMR 0,1% trên validation. Log-TAR tích phân theo log FMR từ 0,01% đến 0,1%.

| Phép so | Log-TAR WCCN → kênh (%) | Hiệu và khoảng 95% | TAR WCCN → kênh (%) | FMR WCCN → kênh (%) |
|---|---:|---:|---:|---:|
| 1–5 với 6–10 | 78,96 → 78,46 | −0,51 [−2,76, +1,35] | 87,59 → 86,63 | 0,1414 → 0,1299 |
| 1–10 với 11–12 | 79,28 → 79,62 | +0,34 [−1,62, +2,11] | 86,35 → 86,17 | 0,1186 → 0,1175 |
| 1–10 với 13–14 | 56,20 → 58,80 | +2,60 [−0,86, +5,63] | 64,77 → 64,59 | 0,0981 → 0,0707 |

Trên ảnh 13–14, bốn seed đều tăng log-TAR. Ở ngưỡng chuyển, số chấp nhận đúng giảm trung bình 3,25 còn số chấp nhận nhầm giảm 45 trên mỗi seed. Chênh FMR là −0,0275 điểm [−0,0639, −0,0023]. Ở ngưỡng nghiêm hơn với mục tiêu 0,05%, TAR tăng 0,63 điểm [−0,33, +1,59] và FMR giảm 0,0128 điểm [−0,0470, +0,0076]. Đây là các khoảng thăm dò riêng lẻ. Cùng 2.000 lượt bootstrap theo người với seed 8118 được dùng cho mọi mô hình và nhóm ảnh. Các ngưỡng, hệ số và seed huấn luyện được giữ cố định.

[Xem số đếm từng seed](points.csv), [trung bình](scores.csv), [hiệu ghép cặp](effects.csv), [thay đổi giữa các nhóm](drift.csv) và [kiểm tra đầu vào](audit.csv). Phép đếm độc lập trên toàn bộ điểm của 24 hàng khớp ở cả hai ngưỡng, log-TAR lệch tối đa 2,3×10⁻¹⁶.

## Tái lập

Sau khi có các cache FEI, lớp và mô hình của thí nghiệm chính, chạy từ gốc repo. Các lệnh cần thư mục đầu ra mới. Lệnh đầu chỉ tạo cache riêng trong `runs/quality/extra`. Giữ ảnh và vector cục bộ theo [điều kiện nghiên cứu của FEI](https://fei.edu.br/~cet/facedatabase.html).

~~~bash
python -m face.studies.channel_extra --runs runs --prepare --device mps
python -m face.studies.channel_extra --runs runs --out runs/quality/extra-replay
~~~
