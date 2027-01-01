# Chuyển ngưỡng sang camera chưa quan sát trên MUCT

Chỉ dùng 138 người phát triển của phép chia 7842. Cố định λ = 100, A0 seed 42–45 và suy luận một lượt trên ảnh gốc. Với mỗi camera ngoài, học WCCN hoặc WCCN bổ sung ảnh lật trên bốn camera còn lại của 69 người đầu. Chia 69 người sau thành ba nhóm 23 người. Lần lượt dùng hai nhóm để hiệu chỉnh ngưỡng và nhóm còn lại để đo. Không dùng ảnh camera ngoài để học hoặc hiệu chỉnh. Mỗi lượt đo 184 cặp thật và 4.048 cặp giả khác camera, khác ánh sáng, có đúng một đầu ở camera ngoài. Tại FMR 1‰ chỉ kỳ vọng khoảng bốn lỗi mỗi lượt. Các lượt, seed và camera dùng chung người.

## Kết quả

[Điểm chuyển ngưỡng](summary.csv) là trung bình các lượt, seed và camera. Các giá trị FMR trong bảng dưới tính theo phần nghìn và TAR theo phần trăm.

| Ngưỡng | WCCN FMR | WCCN TAR | Bổ sung ảnh lật FMR | Bổ sung ảnh lật TAR |
|---|---:|---:|---:|---:|
| Thông thường | 1,112 | 54,72 | 1,128 | 59,36 |
| Lớn nhất trên từng camera đã thấy | 0,848 | 52,15 | 0,910 | 56,94 |
| Gộp điểm bỏ lần lượt một camera | 0,515 | 48,53 | 0,836 | 56,00 |
| Lớn nhất khi bỏ lần lượt một camera | 0,358 | 45,01 | 0,585 | 53,16 |

Với ảnh lật, [FMR từng camera](cameras.csv) ở ngưỡng thông thường là 1,791, 1,709, 0,679, 0,535 và 0,926‰ theo thứ tự a–e. Trên cùng người đánh giá, FMR của các cặp không có camera ngoài khi bỏ a và b là 0,906 và 1,084‰. [Phân tích đuôi điểm giả](camera_drift.csv) cho thấy phân vị trên ở a và b tăng lần lượt 0,0130 và 0,0162. Thay đổi trung bình chỉ đóng góp 0,0005 và 0,0022. Phần còn lại đến từ độ lệch chuẩn và hình dạng đuôi. Đây là phân rã mô tả. Với ngưỡng lớn nhất khi bỏ từng camera, FMR trung bình ở b vẫn là 1,091‰. Chưa thể bảo đảm FMR theo camera.

[ROC riêng](drift.csv) dùng toàn bộ 69 người đánh giá để xếp hạng tại cùng ngân sách nhận nhầm, không chuyển ngưỡng. Trên camera ngoài, TAR ở FMR 1‰ đạt 55,63% cho WCCN và 59,95% khi bổ sung ảnh lật. Các chính sách ngưỡng trên không thay đổi thứ hạng.

## Cách đọc các đối chứng

- `standard` dùng phân vị thực nghiệm từ 12 tổ hợp có thứ tự của bốn camera đã thấy. Chấp nhận khi điểm lớn hơn điểm giả đầu tiên vượt ngân sách. `seen_max` lấy ngưỡng lớn nhất trong bốn nhóm, mỗi nhóm có một đầu thuộc camera chỉ định.
- `oof_pool` và `oof_max` lần lượt bỏ thêm một trong bốn camera, học lại đầu chiếu trên ba camera và hiệu chỉnh bằng sáu tổ hợp có một đầu thuộc camera vừa bỏ. Hai cách dùng phân vị của điểm gộp hoặc ngưỡng lớn nhất. Các điểm gộp có cặp dùng lại qua các lần học.
- Hai đối chứng bổ sung sau khi xem kết quả tách tác động của việc giảm số camera học. `oof_shift` cộng vào ngưỡng thông thường hiệu giữa hai phân vị gộp của cặp có và không có camera vừa bỏ, cùng đầu chiếu ba camera. `oof_shift_max` cộng mức tăng lớn nhất theo từng lần bỏ, tối thiểu bằng 0. Với ảnh lật, ngưỡng gộp ba camera cao hơn ngưỡng thông thường 0,0100, trong khi hiệu phân vị cùng đầu chiếu là −0,0008. Mức bảo thủ của ngưỡng gộp có thể đến từ thay đổi thang điểm khi học trên ba camera.
- Với điểm giả có trung bình μ, độ lệch chuẩn σ và phân vị q, đặt z = (q − μ)/σ. Hiệu phân vị bằng Δμ + z₀Δσ + σ₁Δz. Các cột `location`, `scale`, `shape` lần lượt ghi ba số hạng, chỉ số 0 ứng với camera đã thấy, 1 ứng với camera ngoài.

[Điểm từng seed](rates.csv) · [Phân rã từng seed](diagnostic.csv). Các cột `cut` là trung bình ngưỡng đã dùng từng lượt. Tái lập từ thư mục gốc với các vector A0 và ảnh lật đã lưu.

```bash
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m face.studies.transfer_calibration --runs runs --out runs/quality/fmrdev/reproduction
```
