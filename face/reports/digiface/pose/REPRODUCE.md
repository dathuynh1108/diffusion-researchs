# Tái lập thí nghiệm hình học, góc nhìn và camera

Chạy từ gốc repo với Python 3.12, NumPy 2.5.4, PyTorch 2.10, Pillow và Matplotlib. Dùng thêm ONNX Runtime 1.32 và OpenCV 5.0 cho MUCT. MPS trích đặc trưng A0 ở FP32. CPU fit các phép biến đổi, kiểm lại một số ảnh và tính các bảng. Dùng đầu ra mới cho từng lệnh. Git lưu mã, quy tắc, số tổng hợp và mã băm. Ảnh, vector, chỉ số từng người, checkpoint và mô hình lần chạy ở ngoài Git.

- [Đầu vào và trích đặc trưng](../camera/REPRODUCE.md) với `work=runs/multiview` chuẩn bị `muct`, `a0` và kho nén gốc trong `data/face-pose`. Thí nghiệm cần bốn A0 trong `runs/graph_full/results`, mỗi seed đúng checkpoint. [Lượt A0 tới epoch 30](../activation/README.md) dùng `runs/graph_on/on` với `fork/resume.pt` chứa cả classifier.
- [Lệnh chuẩn bị DigiFace](../quality/REPRODUCE.md) tạo `runs/metric/photo`, `runs/quality/models`, `runs/quality/part5-flip`, `runs/multiview/part5` và các tập validation dùng trong sàng lọc. Chỉ cần cho `pose_dispersion` và `pose_digiface`.
- `CACHE` chỉ trỏ tới [cache CFP công khai đã được phép dùng](../../../reviews/teacher_study/analysis/cfp.py). Bỏ qua lệnh `pose_teacher` khi không có. Không có dữ liệu CFP nào đi vào các mô hình trên MUCT hoặc DigiFace.

## Thứ tự chạy

~~~bash
export OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 OPENBLAS_NUM_THREADS=2
r=runs/pose-replay
mkdir -p "$r" runs/quality
python -m face.studies.pose_teacher --cache "$CACHE" --out "$r/teacher"
python -m face.studies.pose_gradients --out "$r/gradients"
for m in overlap shared diffuse components dispersion; do
  python -m "face.studies.pose_$m" --runs runs --out "$r/$m"
done

python -m face.studies.pose_parity --runs runs --extract --out "$r/parity"
for mode in original flip; do
  args=()
  if [ "$mode" = flip ]; then args=(--flip); fi
  python -m face.studies.pose_middle --data data/face-pose --original runs/graph_full \
    --work runs/multiview --device mps "${args[@]}"
done
python -m face.studies.pose_transfer --runs runs --out "$r/transfer" \
  --models runs/quality/pose-models
for m in mechanism intrusions resplit unseen digiface augment nested; do
  python -m "face.studies.pose_$m" --runs runs --out "$r/$m"
done
python -m face.studies.pose_mobile --runs runs --data data/face-pose --out "$r/mobile"
python -m face.studies.pose_export --runs runs --out runs/quality/pose-export
cp face/reports/digiface/pose/plot.py "$r/plot.py"
python "$r/plot.py"
python -m pytest -q -p no:cacheprovider face/tests face/reviews/teacher_study/tests
~~~

`pose_parity --extract` tạo `runs/quality/muct-flip-{seed}.npy` từ ảnh đầu/cuối và đối chiếu ảnh gốc qua bốn seed. Nếu đã có cache tương ứng thì bỏ `--extract`. `pose_middle` và `pose_middle --flip` lần lượt tạo `runs/multiview/middle` và `runs/multiview/middle-flip`, gồm [bảng kiểm tra](middle/audit.csv). Bỏ hai lượt này khi đã có dữ liệu đã kiểm. Đọc cột `seed=mean` trong bảng validation để so phương pháp ở cùng hệ số. [Danh sách tiêu chí chính](../../../POSE_TRANSFER.md) được lưu trước khi tính điểm nhóm ảnh thứ ba. Các phép thử sau đó được ghi riêng trong [phân tích](README.md).

## Kiểm tra mô hình xuất

Gói `runs/quality/pose-export/arcface-512.pt` của seed 42 chứa encoder và ma trận khớp với `runs/quality/pose-models/one-42.npz`. Nhận ảnh RGB đã căn chỉnh 112 × 112. Mỗi hàng đầu ra có 512 số, chuẩn L2 bằng 1. Cần mã hóa lại cả hai phía của cặp bằng cùng mô hình và hiệu chỉnh ngưỡng theo miền. Không có ngưỡng nhúng trong gói.

~~~python
import torch

model = torch.jit.load("runs/quality/pose-export/arcface-512.pt", map_location="cpu").eval()

@torch.inference_mode()
def embed(rgb):
    x = torch.as_tensor(rgb, dtype=torch.float32).permute(0, 3, 1, 2)
    return model(((x - 127.5) / 127.5).contiguous())
~~~

[Đối chiếu](export/audit.json) trên 690 ảnh hiệu chỉnh, gồm 1.725 cặp thật và 117.300 cặp giả khác nhóm ánh sáng. Cosine lệch tối đa $2.32\times10^{-6}$ so với MPS và NumPy, không đổi quyết định nào ở ngưỡng đã hiệu chỉnh của seed 42. Đây là kiểm tra tái lập số học. Độ chính xác trên người mới dùng bảng riêng. TorchScript trong môi trường đã thử phát cảnh báo ngừng hỗ trợ.
