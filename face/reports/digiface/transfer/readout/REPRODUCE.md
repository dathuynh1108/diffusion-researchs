# Tái lập thí nghiệm hiệu chỉnh lớp cuối

Chạy từ gốc dự án. Giữ nguyên [kế hoạch](../../../../READOUT_PLAN.md), các checkpoint A0 và [dữ liệu MUCT, FEI](../REPRODUCE.md), gồm cả đặc trưng MobileFaceNet, ảnh đã căn chỉnh và các tệp trong `runs/quality/layers`. Mỗi lệnh ghi vào một thư mục mới và dừng nếu thư mục đích đã có. Dùng thư mục chạy riêng khi tái lập. Không đưa dữ liệu ảnh, đặc trưng, tệp trọng số hay danh sách người lên Git.

## Dữ liệu ngoài miền

[Pgu-Face v1, Salari và Rostami](https://data.mendeley.com/datasets/znpyrgbfdr/1), CC BY 4.0, [mô tả thu thập](https://doi.org/10.1016/j.dib.2016.09.002). Đặt năm phần lưu trữ gốc trong `data/face-pose/pgu` và `buffalo_sc.zip` của thí nghiệm FEI trong `data/face-pose`. [Mã chuẩn bị](../../../../studies/pgu_input.py) kiểm tra SHA-256, dùng bsdtar, OpenCV và ONNX Runtime. Chỉ xử lý ảnh, bỏ tệp thông tin cá nhân. Căn chỉnh năm điểm về RGB 112 × 112. [Biên bản dữ liệu](dev/pgu.json) ghi cách biến đổi, phiên bản, hàm băm và tiêu chí loại ảnh.

## Các bước

```sh
export VECLIB_MAXIMUM_THREADS=2 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
python -B -m face.studies.pgu_input --out runs/quality/pgu-clean
python -B -m face.studies.readout_features --subset dev --device mps
python -B -m face.studies.readout_dev --out runs/quality/readout-selection
python -B -m face.studies.readout_features --subset check --device mps
python -B -m face.studies.readout_check --out runs/quality/readout-final --device mps
python -B -m face.studies.readout_span --out runs/quality/readout-span
python -B -m face.studies.readout_held --out runs/quality/readout-held
python -B -m face.studies.readout_export --out runs/quality/readout-export
python -B -m face.studies.readout_replay --out runs/quality/readout-replay --device mps
python -B -m face.studies.readout_shift --out runs/quality/readout-shift --device mps
MPLBACKEND=Agg python -B face/reports/digiface/transfer/readout/plot.py
python -B -m pytest -q -p no:cacheprovider face/tests/test_readout*.py face/tests/test_pgu_input.py
```

- [Trích xuất](../../../../studies/readout_features.py) kiểm tra checkpoint và đối chiếu lại đầu ra với cache cũ. Bản đồ trích trên MPS và tích Gram bản đồ dùng FP32. Trung bình kênh, giải hệ, WCCN và tính chỉ số dùng FP64. Khi đổi backend có thể phát sinh sai khác số học và cần đối chiếu lại hàm băm.
- [Học đầu đọc](../../../../studies/readout.py) và [chọn hệ số](../../../../studies/readout_dev.py) chỉ dùng dữ liệu phát triển sau bước sàng lọc đã có. Trong [summary.csv](dev/summary.csv), `selected` dùng hệ số WCCN riêng, `common` dùng hệ số của mixed cho mọi nhánh. Hai cột `mixed_minus` và `mixed_wins` so với mixed, không dùng chúng để suy ra số lần spatial thắng. Tính chênh lệch spatial từ [points.csv](dev/points.csv) bằng trung bình bốn seed mỗi lần chia 1 đến 10. Lần chia 0 là validation ban đầu.
- [Đánh giá](../../../../studies/readout_check.py) kiểm tra lại validation với [lưới đã khóa](dev/grid.csv). Dùng một ngưỡng cho từng cấu hình, seed và nguồn học. `log_tar` là trung bình TAR trên trục log FMR từ 0,01% đến 0,1%. `roc` là TAR ở ngân sách tối đa 0,1% trên đích. `tar` và `fmr` dùng ngưỡng validation nhắm 0,1%. Hậu tố `strict` dùng ngưỡng nhắm 0,05%. Tất cả ở dạng phân số, chấp nhận khi cosine lớn hơn ngưỡng.
- [Phân rã cập nhật](../../../../studies/readout_span.py) là phân tích thăm dò trên validation gốc. [Gộp](../../../../studies/readout_fold.py) và [xuất](../../../../studies/readout_export.py) dùng hệ số FP32, chỉ xuất seed 42 làm mẫu suy luận cục bộ. Không gộp điểm của các seed.

- [Kiểm tra góc chụp](../../../../studies/readout_held.py) loại hai trong mười vị trí trước khi học. [Kết quả từng seed](dev/held-points.csv) dùng trung bình các camera trong seed trước khi tính số seed thắng. [Chạy lại từ ảnh](../../../../studies/readout_replay.py) chỉ dùng tệp đã xuất và đếm trực tiếp các cặp, so với [bảng từng seed](check/points.csv). [Phân tích chuyển ngưỡng](../../../../studies/readout_shift.py) giữ WCCN trên đầu ra affine làm đối chứng. Không dùng điểm Pgu-Face để chọn ngưỡng hay đầu mới.
- Kiểm tra dữ liệu và sai số số học tại [trích đặc trưng phát triển](dev/audit.csv), [trích đặc trưng kiểm tra](check/features.csv), [gộp đầu đọc](check/audit.csv) và [xuất TorchScript](check/export.csv). TorchScript dùng cùng định dạng các thí nghiệm trước và hiện có cảnh báo ngừng hỗ trợ trên PyTorch cục bộ.

## Suy luận cục bộ

Mỗi tệp TorchScript dùng riêng cho nguồn học tương ứng. Đầu vào là ảnh đã căn chỉnh. Hai phía phải dùng cùng mô hình. Mã sau nhận mảng `rgb` uint8 dạng [N,112,112,3] theo thứ tự RGB.

```python
import torch

model = torch.jit.load("runs/quality/readout-export/spatial-muct-42.pt", map_location="cpu").eval()
images = torch.as_tensor(rgb).float().permute(0, 3, 1, 2).sub(127.5).div(127.5)
with torch.inference_mode():
    embedding = model(images)
    similarity = embedding[0] @ embedding[1]
```

Mỗi embedding đơn vị có 512 chiều. Tệp FEI tên `spatial-fei-42.pt`. Ngưỡng lưu kèm theo nguồn học nhằm tái lập kết quả validation. Không dùng chúng làm bảo đảm FMR trên một miền mới.
