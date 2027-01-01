# Điểm cặp thật và đuôi điểm cặp giả

Phân tích sau khi mở kết quả. Dùng đúng λ đã chọn cho WCCN và đầu kênh, lần lượt 100/100 trên MUCT và 10/30 trên FEI. Từng seed dùng điểm giả thứ k + 1 theo thứ tự giảm dần làm ngưỡng, k = ⌊0,001 N giả⌋. Chỉ nhận khi điểm lớn hơn ngưỡng. Đây là phép so ROC trên tập kiểm tra. Không chuyển ngưỡng từ validation.

| Bộ | FA mỗi seed | TP WCCN → kênh | Nhận lại / mất | FA giữ / thay | Quyết định cặp giả đổi |
|---|---:|---:|---:|---:|---:|
| MUCT | 472 | 9.463 → 9.717 | 489 / 235 | 1.384 / 504 | 1.008 |
| FEI | 247 | 8.621 → 8.561 | 175 / 235 | 597 / 391 | 782 |

Số quyết định cộng trên bốn seed 42–45, cùng cặp ảnh được đo lại ở từng seed. Mỗi FA được thay tương ứng một lần bỏ và một lần thêm. [Số liệu từng seed](points.csv).

| Hiệu kênh trừ WCCN, trung bình bốn seed | MUCT | FEI |
|---|---:|---:|
| Điểm thật trung bình | −0,01059 | −0,06424 |
| Trung bình 20% điểm thật thấp nhất | −0,00663 | −0,05421 |
| Trung bình k điểm giả cao nhất | −0,01539 | −0,06063 |
| Ngưỡng cùng ngân sách | −0,01480 | −0,05756 |
| Thành phần Shapley cặp thật (điểm % log-TAR) | −3,094 | −12,768 |
| Thành phần Shapley cặp giả (điểm % log-TAR) | +4,890 | +12,284 |
| Tổng (điểm % log-TAR) | +1,796 | −0,484 |

[Điểm trung bình và phân phối hoán đổi](means.csv). Mỗi nhóm đuôi được xếp lại riêng theo mô hình. Thành phần Shapley của một phân phối là trung bình thay đổi log-TAR khi thay riêng phân phối đó, giữ phân phối còn lại lần lượt ở WCCN và đầu kênh. Kết quả mô tả trên thang cosine quan sát. Đổi thang đơn điệu ở riêng một phương pháp có thể thay đổi hai thành phần dù ROC gốc giữ nguyên. Không suy ra quan hệ nhân quả. FEI còn thay cả cường độ WCCN.

```bash
python -m face.studies.channel_tail --runs runs --out runs/quality/tail-replay
```
