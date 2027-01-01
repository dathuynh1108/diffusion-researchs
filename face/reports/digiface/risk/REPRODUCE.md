# Tái lập kiểm tra KL trên các cặp ảnh giữ ngoài

Đầu vào là [checkpoint và ba tập từ thí nghiệm bật muộn](../activation/REPRODUCE.md). Thư mục `d` chứa các nhánh A0 và A5v2 gốc dùng cho phép thay xác suất. Thư mục `r` chứa checkpoint chung epoch 30 của ArcFace và vector cuối của bốn nhánh. Dùng bảng đếm và ngưỡng được tạo cùng lần huấn luyện tại `$r/report`. Nếu dùng các tệp gốc của nghiên cứu, bảng đếm đã công bố tại `face/reports/digiface/activation`.

Lệnh dưới đây chạy từ gốc repo với thư mục đầu ra mới. Môi trường phân tích dùng Python 3.12, PyTorch 2.10.0, NumPy 2.5.4, Pillow 12.3.0 và Matplotlib 3.11.2. MPS chỉ dùng suy luận FP32. Có thể chọn CPU bằng cách đặt `device=cpu`. Tính đặc trưng và kiểm tra thống kê bằng FP64 trên CPU. Không đưa dữ liệu, trọng số hoặc embedding vào Git.

~~~bash
set -eu
d=runs/image-reproduction
r=runs/activation-reproduction
t=runs/risk-reproduction
device=mps
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python -m face.studies.risk_fork --root "$r" --panels data \
  --out "$t/fork" --device "$device"
for panel in main five reserve; do
  python -m face.studies.risk_report --root "$r" --fork "$t/fork" \
    --reports "$r/report" --panel "$panel" --out "$t/paired/$panel"
done
python -m face.studies.risk_retention \
  --archive data/digiface1m/archives/subjects_0-1999_72_imgs.zip \
  --pilot data/face-pilot-v1 --root "$d/results" \
  --out "$t/retention.csv" --device "$device"
python -m pytest -q -p no:cacheprovider face/tests face/reviews/teacher_study/tests
~~~

## Chỉ kiểm tra số liệu đã công bố

Hai lệnh sau không đọc dữ liệu ảnh. `check.py` kiểm tra mọi chênh lệch nhận đúng theo số cặp sửa và làm sai, trung bình seed, đối chiếu với thí nghiệm ảnh trước và tính lại các quyết định. `plot.py` dựng hình từ CSV.

~~~bash
python face/reports/digiface/risk/check.py
python face/reports/digiface/risk/plot.py
~~~

## Đọc kết quả

- [risk_fork.py](../../../studies/risk_fork.py) kiểm tra dữ liệu, tái lập embedding từ checkpoint A0 cuối epoch 30, ghi `fork/audit.csv`. Mỗi tổ hợp seed và giao thức kiểm tra hai ảnh đầu cùng hai ảnh cuối trên từng phía với đường đọc ảnh trực tiếp và encoder CPU.
- [risk_pairs.py](../../../studies/risk_pairs.py) kiểm tra SHA-256 của embedding cuối theo hồ sơ của lần chạy, chấm lại các cặp thật và đối chiếu số chấp nhận với `counts.csv` trước khi bỏ phần dư chưa đủ 16 người. Bất đẳng thức chấp nhận là $s>\tau$. Toàn bộ ảnh của mỗi cặp đích bị loại trước khi tính đặc trưng. Giữ nguyên thứ tự trong hai phép tính.
- [risk_model.py](../../../studies/risk_model.py) khớp hồi quy trên tập hiệu chỉnh theo từng seed và giao thức. [risk_rank.py](../../../studies/risk_rank.py) tính AUROC có trọng số, cho điểm hòa 0,5. [risk_report.py](../../../studies/risk_report.py) tổng hợp `metrics.csv` và `pairs.csv`. Các hàng `mean` là trung bình trên bốn seed trong từng lượt bootstrap. Dùng tỷ lệ thập phân cho TAR, nhân 100 để được điểm phần trăm. `fixed` đếm cặp đối chứng từ chối và A5v2 chấp nhận. `lost` đếm trường hợp ngược lại. `residual` là phần dư của log KL, `raw` chia nhóm trực tiếp theo log KL.
- [risk_kernel.py](../../../studies/risk_kernel.py) và [risk_retention.py](../../../studies/risk_retention.py) tính lại đồ thị bước bốn trước và sau khi phân bổ đều xác suất đi đúng người cho từng người. Trong `retention.csv`, `flat` chỉ phép thay trọng số, `stay` chỉ xét các đường chưa từng rời lớp. Giá trị `retained` trong mỗi hàng là tỷ số của seed đó. Bảng chung dùng tỷ số sau khi lấy trung bình hai chênh lệch qua seed.
