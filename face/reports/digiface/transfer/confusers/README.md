# Dự báo người dễ bị nhận nhầm khi đổi camera và ánh sáng

**Trên 98 người MUCT có ba bộ ảnh, trộn vector theo camera tăng top-5 từ 28,90% lên 30,61% trên ArcFace. Top-1 gần như giữ nguyên.** Lợi ích phụ thuộc mô hình đích và số ứng viên giữ lại. Chưa có bằng chứng cải thiện TAR ở cùng mức nhận nhầm, nên tạm dừng hướng huấn luyện chọn cặp âm.

## Cách đo

Với mỗi truy vấn, loại chính người đó khỏi danh sách. Top-1 và top-5 đo tỷ lệ người có cosine cao nhất ở cặp ảnh đích đứng đầu hoặc nằm trong năm vị trí đầu khi dự báo bằng ảnh khác. Hai phép thử thăm dò chỉ chấm trên tập phát triển [đã sàng lọc nhãn](../centering/README.md). Lấy trung bình 20 cặp camera khác nhau có thứ tự, hai chiều và bốn seed A0 42–45.

Gọi $c$ là trung bình năm vector đơn vị, chuẩn hóa lại, và $x_i$ là vector ảnh từ camera $i$. Trộn vector dùng $\mathrm{norm}(c+x_i)$ cho mỗi bên theo camera đích. Trộn điểm lấy trung bình cosine giữa hai tâm và cosine giữa hai ảnh đúng camera. Đối chứng `disjoint` thay cả hai camera nguồn bằng hai camera ngoài cặp đích, lấy trung bình qua sáu cách thay.

## Dự báo trong cùng một bộ ảnh đích

[Thử nghiệm hai bộ](../../../../studies/confuser_predict.py) dùng bộ đầu để dự báo cặp ảnh đều thuộc bộ cuối và đổi chiều. Thứ tự theo mã ánh sáng riêng của từng người. Chấm trên 68 người validation. Nhánh `fitted` học trọng số trộn điểm trên 68 người khác bằng bình phương tối thiểu cho từng cặp camera, chiều và seed.

| [Cách dự báo](controls-summary.csv) | Top-1 (%) | Top-5 (%) |
|---|---:|---:|
| Tâm năm ảnh | 9,68 | 35,75 |
| Ảnh đúng camera | 10,42 | 35,23 |
| Trộn điểm với trọng số đã học | 10,69 | 37,06 |
| Trộn đều hai điểm | 10,88 | 37,67 |
| Trộn đều hai vector | 11,16 | 37,96 |

[Trộn đều hai điểm so với tâm](controls-effects.csv) tăng top-1 1,20 điểm phần trăm [0,48, 1,96] và top-5 1,91 điểm [0,91, 2,90].

## Dùng bộ giữa dự báo cặp đầu–cuối

[Thử nghiệm ba bộ](../../../../studies/confuser_middle.py) chỉ dùng ảnh giữa để dự báo cho hai chiều đầu–cuối. Có 41 người thuộc tập học và 57 người thuộc tập validation đủ ba bộ. [WCCN](../../pose/README.md) dùng **toàn bộ 68 người trong tập học** với $\lambda=100$, mỗi người năm ảnh đầu và năm ảnh cuối. Chỉ chấm WCCN trên 57 người thuộc tập validation.

| [Dự báo → đích](middle-summary.csv) | Người | Top-1 tâm → trộn vector (%) | Top-5 tâm → trộn vector (%) |
|---|---:|---:|---:|
| A0 → A0 | 98 | 9,95 → 9,88 | 28,90 → 30,61 |
| A0 → A0 | 57 | 10,77 → 10,82 | 32,38 → 34,17 |
| A0 → WCCN | 57 | 12,42 → 11,81 | 39,81 → 38,84 |
| WCCN → WCCN | 57 | 19,58 → 20,69 | 53,86 → 54,58 |

[Hiệu trộn vector trừ tâm](middle-effects.csv) trên 98 người là −0,07 điểm [−0,75, +0,54] ở top-1 và +1,70 [+0,91, +2,50] ở top-5. So với trộn điểm, cả hai khoảng chứa 0. Khi dùng WCCN cho cả dự báo và đích, hiệu so với tâm đạt +1,11 [+0,20, +2,07] và +0,72 [−0,27, +1,73].

Khoảng 95% từng hiệu dùng 10.000 lượt lấy mẫu lại theo người truy vấn, giữ cố định danh sách ứng viên và mô hình, chưa hiệu chỉnh nhiều phép so sánh. Hai thử nghiệm có chung người.

## Tái lập

Từ gốc dự án, dùng [đặc trưng MUCT](../REPRODUCE.md) và [bộ giữa](../../pose/REPRODUCE.md). CSV giữ các dòng `stratum=cross`, `split=both`. Tỷ lệ và hiệu ở dạng phân số, hiệu bằng `method` trừ `control`.

```sh
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
r=$(mktemp -d runs/quality/confusers.XXXXXX)
python -B -m face.studies.confuser_predict --runs runs --controls --out "$r/controls"
python -B -m face.studies.confuser_middle --runs runs --out "$r/middle"
python -B -m pytest -q -p no:cacheprovider face/tests/test_confuser_predict.py face/tests/test_confuser_middle.py
```
