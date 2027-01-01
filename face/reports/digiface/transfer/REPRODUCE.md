# Tái lập kiểm tra hiệu chỉnh theo kênh

## Dữ liệu và phạm vi

Chạy từ gốc repo với Python 3.12. Lần đo dùng PyTorch 2.10.0, NumPy 2.5.4, Pillow 12.3.0, OpenCV 5.0.0, ONNX Runtime 1.32.0, Matplotlib và pytest. MPS trích đặc trưng FP32. Hồi quy, hiệp phương sai và chấm điểm dùng CPU FP64. Mỗi seed là một lần huấn luyện encoder riêng. Kết quả tổng hợp là trung bình các chỉ tiêu, không ghép embedding của bốn mạng.

- [Chuẩn bị MUCT và encoder](../camera/REPRODUCE.md) cung cấp `runs/multiview/muct`, `runs/multiview/a0`, `data/face-pose` và `runs/graph_full/results/seed-{42,43,44,45}`. Cần các checkpoint gốc A0 epoch 77. Đối chứng U và Cut cần thêm checkpoint từ cùng lần huấn luyện. Các lần chạy mới dùng lại encoder. Chỉ hai ma trận và các tâm được học cho đầu mới.
- Dùng [FEI](https://fei.edu.br/~cet/facedatabase.html) cho nghiên cứu theo điều kiện của tác giả. Bốn tệp `originalimages_part1.zip` đến `originalimages_part4.zip` ở `data/face-pose/fei`. [Hướng dẫn bộ phát hiện và căn chỉnh](../../../reviews/manifold/REPRODUCE.md) dùng `data/face-pose/buffalo_sc.zip`. Tệp nén, ảnh, đặc trưng và mô hình giữ cục bộ.
- [Kiểm tra FEI](input/fei.json) và [đối chiếu CPU](input/fei.csv) xác nhận 2.778/2.800 ảnh đạt ngưỡng phát hiện 0,5. Mọi ảnh 1–10 đều đủ. 22 lỗi ở vị trí 14. Bốn ZIP và RGB gốc khớp lần trước, tọa độ, crop và MobileFaceNet không khớp mã băm lịch sử. Các so sánh hiện tại dùng chung crop mới, không lấy hiệu giữa hai phiên bản. [Tám bộ đặc trưng](layers/audit.csv) có kiểm tra thứ tự và đối chiếu số học.
- Với các phân tích phụ, [lượt trước](../pose/REPRODUCE.md) cung cấp `muct-flip-*.npy`, `runs/multiview/middle`, `runs/multiview/part5` và `runs/quality/part5-flip`. Các bảng mobile và synthetic chỉ sàng lọc trên validation.

## Thứ tự chạy

Lệnh dưới giả định đã có các đầu vào trên, chưa có thư mục sinh ra từ nghiên cứu này. Đầu ra mới tránh thay thế lịch sử. Nếu đã có cache đúng phiên bản thì bỏ qua bước tạo cache tương ứng. Một số phép kiểm đối chiếu trực tiếp với checksum hoặc bảng đã lưu trong Git và sẽ dừng khi không khớp. Sai số phần cứng và phiên bản thư viện có thể làm thay đổi các kiểm tra khớp tuyệt đối.

~~~bash
set -e
export OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 OPENBLAS_NUM_THREADS=2
r=runs/channel-replay
mkdir -p "$r" runs/quality
python -m face.studies.transfer_fei --original runs/graph_full --out runs/quality/fei
for panel in muct fei; do
  python -m face.studies.transfer_features --runs runs --panel "$panel" --out "$r/layers"
  python -m face.studies.channel_transfer --runs runs --panel "$panel" --out "$r/$panel"
done
python -m face.studies.channel_export --runs runs --out runs/quality/channel-export
for m in sources variation resplit conditions tail middle exposure; do
  python -m "face.studies.channel_$m" --runs runs --out "$r/$m"
done
python -m face.studies.channel_extra --runs runs --prepare
python -m face.studies.channel_extra --runs runs --out "$r/extra"
python -m face.studies.channel_backbones --runs runs --cache
python -m face.studies.channel_backbones --runs runs --out "$r/backbones"
python -m face.studies.transfer_views --runs runs --cache --out "$r/views"
python -m face.studies.channel_budget --runs runs --out "$r/budget"
python -m face.studies.channel_five --runs runs --cache --out "$r/five"
python -m face.studies.transfer_mobile --runs runs --cache --out "$r/mobile"
for m in overlap calibration synthetic; do
  python -m "face.studies.transfer_$m" --runs runs --out "$r/$m"
done
cp face/reports/digiface/transfer/plot.py "$r/plot.py"
MPLBACKEND=Agg python "$r/plot.py"
python -m pytest -q -p no:cacheprovider face/tests face/reviews/teacher_study/tests
~~~

## Đọc bảng và chạy mô hình

Trong các thư mục `muct` và `fei`, `selection.csv` lưu toàn bộ lưới cùng cột `selected`. `points.csv` lưu từng seed và điều kiện, gồm `val_log_tar` trên nhóm hiệu chỉnh, `log_tar` trên người kiểm tra, `roc` tại cùng ngân sách nhận nhầm, `tar` và `fmr` khi chuyển ngưỡng. Hậu tố `_strict` dùng ngưỡng hiệu chỉnh ở 0,05%. `scores.csv` tổng hợp, `effects.csv` lấy `channel` trừ đối chứng. Các [bảng điều kiện](conditions/README.md), [đuôi điểm](tail/README.md), [phân rã](variation/README.md) và [ảnh bổ sung](extra/README.md) dùng chính đầu được chọn. [Thử lịch hiệu chỉnh](calibration/README.md) là thăm dò trước đó với WCCN và ảnh lật, tách khỏi kết quả chính.

`runs/quality/channel-models` chứa tám đầu MUCT và FEI. `runs/quality/channel-export/arcface-channel-512.pt` gồm A0 seed 42 và đầu MUCT 30 ảnh. Đầu vào là RGB đã căn chỉnh 112 × 112. Dùng cùng mô hình cho cả hai phía. Ma trận và ngưỡng gắn với encoder, miền dữ liệu và cách tính số học.

~~~python
import torch

model = torch.jit.load("runs/quality/channel-export/arcface-channel-512.pt", map_location="cpu").eval()

@torch.inference_mode()
def embed(rgb):
    x = torch.as_tensor(rgb, dtype=torch.float32).permute(0, 3, 1, 2)
    return model(((x - 127.5) / 127.5).contiguous())
~~~

[Kiểm tra bản xuất](export/audit.json) dùng 690 ảnh hiệu chỉnh, 1.725 cặp thật và 117.300 cặp giả. Sai số cosine tối đa 1,67 × 10⁻⁶. Quy tắc nhận là điểm lớn hơn ngưỡng. Với ngưỡng lúc chọn, phép nhân theo cơ sở riêng cho 117 nhận nhầm, nhân ma trận đầy đủ FP64 và TorchScript cho 118. Một điểm biên lệch ngay cả ở FP64. Sau hiệu chỉnh riêng trên cùng tập, không còn quyết định lệch. Gói không chứa ngưỡng. TorchScript có cảnh báo ngừng hỗ trợ trong phiên bản đã dùng.
