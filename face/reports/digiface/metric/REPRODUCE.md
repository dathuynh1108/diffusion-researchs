# Tái lập phép chiếu và đánh giá một ảnh

[Thiết kế đã khóa](../../../METRIC_PLAN.md) · [Kết quả](README.md)

Dùng Python 3.12, PyTorch 2.10.0, NumPy 2.5.4 và Matplotlib 3.11.2. Trích ảnh mới ở FP32 trên MPS, giải bài toán trị riêng và chấm trên CPU. Không huấn luyện lại backbone trong vòng này. Từ gốc repo, dùng lại đầu ra của [lịch gốc](../../../IMAGE_STATUS.md) và [phép bật muộn](../activation/REPRODUCE.md), cùng cấu trúc thư mục như dưới đây. Nếu tái lập từ đầu, thay `original` và `frozen` bằng gốc của hai lượt đó. Các bước sau cần checkpoint và dữ liệu cục bộ. Git chỉ lưu mã và kết quả tổng hợp.

## 1. Dữ liệu và mô hình

- `original/results` chứa năm nhánh hoàn tất mỗi seed. `original/fit` chứa 32 vector A0 của mỗi người học theo thứ tự `image_fit_data`. `original/embeddings` và `original/five` cung cấp U học cả lịch. U của thí nghiệm bật muộn có trọng số khác.
- `frozen/{main,five,reserve}` cung cấp A0. Trước khi so, kiểm SHA-256 tệp theo provenance và so trực tiếp tất cả tensor encoder giữa `frozen/on` và `original/results`. Các checkpoint có thể chứa metadata khác nhau. Trong lần đo này A0 ở hai tập giao nhau cho vector giống hệt nhau giữa hai lượt.
- Bổ sung ZIP phần 5 từ [DigiFace-1M](https://github.com/microsoft/DigiFace1M) theo [điều khoản nghiên cứu](https://github.com/microsoft/DigiFace1M/blob/main/LICENSE). `metric_panel` xác nhận SHA-256, kích thước, CRC, thành viên ZIP, danh tính, cân bằng khối và trùng RGB chính xác với pilot, phần 4 và trong lần rút. Tập 9.600–9.999 nằm ngoài [nhóm routing](../../../studies/routing_data.py). Các tập năm ảnh dùng dải danh tính khác. Chưa rà ảnh gần trùng theo nội dung.

~~~bash
set -eu
export VECLIB_MAXIMUM_THREADS=2 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
original=runs/graph_full
frozen=runs/graph_on
work=runs/metric-reproduction
a=data/digiface1m/archives
panel=data/face-metric
mkdir -p "$work"

# Bỏ qua bước tạo nếu panel đã được chuẩn bị và kiểm tra.
python -m face.studies.metric_panel --archive "$a/subjects_8000-9999_72_imgs.zip" \
  --pilot data/face-pilot-v1 --primary data/face-return-eval --out "$panel"
python -m face.studies.metric_encode --root "$original/results" \
  --source "$panel" --out "$work/fresh" --device mps
python -m face.studies.metric_encode --root "$original/results" \
  --source "$panel" --out "$work/supcon" --supcon --device mps
python -m face.studies.metric_audit --original "$original" --work "$work" \
  --data data --out "$work/replay.csv"
~~~

[Đối chiếu A0](checks/fresh.csv) · [Đối chiếu U](checks/supcon.csv) · [Kiểm lại nguồn](checks/replay.csv). Mỗi lượt trích so tám ảnh đầu và cuối mỗi tập với CPU. Lần kiểm bổ sung lấy 16 ảnh trải đều theo thứ tự từng tập, tổng cộng 320 lượt, nạp lại encoder từ checkpoint và đối chiếu cả tập học đã đan khối. Sai lệch L2 lớn nhất 0,000563, dưới ngưỡng 0,001. SHA-256 trong báo cáo gắn với các tệp của lần chạy này, có thể thay đổi khi huấn luyện hoặc đóng gói lại.

## 2. Chấm và xuất

~~~bash
for p in fresh main five reserve; do
  python -m face.studies.metric_study --original "$original" --frozen "$frozen" \
    --work "$work" --panel "$p" --out "$work/output/$p"
done
python -m face.studies.metric_export --original "$original" --work "$work" \
  --panel "$panel" --out "$work/export"
python -m face.studies.metric_replay --work "$work" --panel "$panel" \
  --out "$work/export_replay.json" --device mps
~~~

Ở mỗi seed, lưu rồi nạp lại từng `CompactHead` FP32. `metrics.csv` chứa các tỷ lệ theo seed và trung bình. Chỉ dùng ngưỡng của đúng seed để đưa ra quyết định, dùng so sánh nghiêm ngặt `score > threshold`. `contrasts.csv` ghi hiệu trái trừ phải dạng tỷ lệ, nhân 100 để đổi sang điểm phần trăm. `raw` là A0. `local` chỉ dùng G, `wccn` chỉ dùng W, `graph` dùng hỗn hợp nén, `full` giữ 512 chiều. `near` và `far` thay G bằng tổng tích ngoài của các hiệu cặp với trọng số softmax trên cosine hoặc âm cosine. `block` thay G bằng scatter giữa bốn trung bình khối. `shuffle` tráo liên kết giữa đồ thị và embedding bằng một hoán vị riêng trong từng người.

[Mô hình xuất](checks/export.json) dùng seed 42 theo quy ước cũ. Đầu vào RGB đã căn chỉnh, tensor `float32 [N,3,112,112]`, biến đổi `(pixel-127.5)/127.5`. Kết quả là vector đơn vị `[N,128]`. Tệp gồm backbone và đầu chiếu, không chứa bộ phát hiện hay căn chỉnh mặt. Tỷ lệ trên bốn seed là trung bình bốn phép đo riêng. Mô hình đơn không phải ensemble.

~~~python
import torch

model = torch.jit.load("runs/metric-reproduction/export/arcface-graph128.pt",
                       map_location="cpu").eval()
with torch.inference_mode():
    vectors = model(rgb_batch)
    cosine = (vectors[0] * vectors[1]).sum().item()
~~~

[Chạy lại trên MPS](checks/export_replay.json) với toàn bộ 10.000 ảnh hiệu chỉnh và 4.000 ảnh kiểm tra cho sai lệch L2 tối đa 2,55 × 10⁻⁷ so với trích đặc trưng rồi chiếu bằng NumPy. So từng quy trình ở ngưỡng tự hiệu chỉnh, seed 42 có cùng 15.330 nhận đúng và 7.608 nhận nhầm ở mục tiêu 0,1%, cùng 13.160 và 744 ở mục tiêu 0,01%. Đây là đối chiếu số lượng, chưa so từng quyết định. Log-TAR của hai quy trình lệch 2,06 × 10⁻⁸ theo thang 0–1.

## 3. Các kiểm tra bổ sung

~~~bash
python -m face.studies.metric_sensitivity --work "$work" \
  --results "$work/output/fresh" --out "$work/sensitivity.csv"
python -m face.studies.metric_mechanism --original "$original" --frozen "$frozen" \
  --work "$work" --results "$work/output" --out "$work/mechanism.csv"
python -m face.studies.metric_blocks --original "$original" --frozen "$frozen" \
  --work "$work" --data data --results "$work/output" --out "$work/interaction.csv"
python -m face.studies.metric_encode --root "$original/results" \
  --source "$a/subjects_0-1999_72_imgs.zip" --pilot data/face-pilot-v1 \
  --out "$work/photo" --device mps
python -m face.studies.metric_screen --original "$original" --frozen "$frozen" \
  --work "$work" --out "$work/validation.csv"
~~~

`metric_screen` tái lập các đối chiếu chính trên val bằng đầu FP32 đã chuẩn hóa, có thể khác phép sàng lọc ban đầu ở mức làm tròn. [Ảnh bổ sung](checks/photo.csv) lấy hai ảnh mỗi khối, bỏ qua hai ứng viên đầu của lần xáo cũ. Rà trùng RGB và ảnh lật trên 56.000 ứng viên so với pilot và các ảnh đã duyệt. `metric_sensitivity` giữ đúng thứ tự sinh các lượt bootstrap. Chỉ dùng hạng ROC kiểm tra trong phép kiểm độ nhạy log-TAR.

Hai phép kiểm tra trên ảnh thật dùng riêng cache vector benchmark công khai được phép nghiên cứu theo [giao thức trước](../../../reviews/teacher_study/REPRODUCE.md#compact). `LFW` trỏ đến thư mục có `paired/block-*.npz`, `CACHE` chứa 55 khối đặc trưng CFP. Đầu tiên học từ LFW. Phép thử sau dùng 158 người phát triển CFP để học đầu chiếu và giữ nguyên người kiểm tra. Không lưu vector cá nhân hoặc trọng số học trên cache trong báo cáo.

~~~bash
python -m face.studies.metric_cfp --lfw "$LFW" --cfp "$CACHE" --out "$work/real"
python -m face.studies.metric_support --cfp "$CACHE" --out "$work/support"
python -m pytest -q -p no:cacheprovider face/tests face/reviews/teacher_study/tests
MPLBACKEND=Agg python face/reports/digiface/metric/plot.py
~~~

Lệnh vẽ đọc các bảng tổng hợp đã công bố nằm cạnh mã vẽ. Các chương trình trên cần thư mục hoặc tệp đầu ra mới.
