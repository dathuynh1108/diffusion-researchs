# Tái lập đối chứng lớp chiếu cuối

Chạy ở gốc repo bằng Python 3.12, NumPy 2.5.4 và PyTorch 2.10. Dùng [quy trình trước](../readout/REPRODUCE.md) để chuẩn bị A0, ảnh căn chỉnh, `pgu-clean`, đặc trưng các đầu trên MUCT/FEI và các tệp `readout-dev`, `readout-check`. Các lệnh ghi vào thư mục mới, từ chối ghi đè. Giữ ảnh, danh sách người, vector và trọng số ngoài Git.

## Học và chọn cấu hình

```bash
export VECLIB_MAXIMUM_THREADS=2 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
q=runs/quality
python -B -m face.studies.readout_pgu --runs runs --device mps
python -B -m face.studies.readout_anchor --out "$q/readout-anchor"
for panel in muct fei pgu; do
  python -B -m face.studies.readout_budget --panel "$panel" --out "$q/budget-dev/$panel"
  python -B -m face.studies.readout_budget --extended --panel "$panel" --out "$q/budget-long/$panel"
done
VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -B -m face.studies.readout_size --out "$q/readout-size"
```

[Đầu vào Pgu-Face](dev/pgu-input.csv) gồm 206 người × 3 biến đổi × 4 ảnh × 4 seed. Đối chiếu 48 lượt mã hóa trên CPU, sai số L2 tương đối lớn nhất lần lượt dưới $2{,}44\times10^{-6}$ và $3{,}23\times10^{-6}$ cho bản đồ và đầu ra affine. Thứ tự từng người là hai ảnh phiên một rồi hai ảnh phiên hai. Ở mỗi phiên, ảnh không kính râm đứng trước ảnh đeo kính râm.

Mỗi `grid.csv` trong `budget-dev` hoặc `budget-long` tương ứng với `dev/<panel>.csv` hoặc `dev/<panel>-long.csv` trong Git. Ghép các `selection.csv` theo từng bộ, lưới chính trước, để đối chiếu [24 lựa chọn đã khóa](dev/selection.csv). Không dùng test để đổi lựa chọn. Các mã băm của lần gốc ràng buộc checkpoint, đầu vào, thiết bị và tệp cache. Khi khác môi trường, cần đối chiếu nguồn, thứ tự, sai số số học và ghi nhận lần lặp riêng.

## Xác minh và đo thời gian

```bash
for panel in muct fei pgu; do
  python -B -m face.studies.readout_budget_check --panel "$panel" --out "$q/budget-check/$panel"
done
VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -B -m face.studies.readout_size_check --out "$q/budget-size-check"
python -B -m face.studies.readout_budget_export --device mps --out "$q/budget-export"
python -B -m face.studies.readout_timing --out "$q/budget-timing"
python -B -m pytest -q -p no:cacheprovider face/tests face/reviews/teacher_study/tests
python -B face/reports/digiface/transfer/budget/plot.py
```

[Bộ chấm](../../../../studies/readout_budget_check.py) nối các hàng test vào sau validation. Mọi cột Gram tương ứng với ảnh học. Đối chiếu lại log-TAR và hai ngưỡng validation của từng cấu hình trước khi chấm. [Bộ chấm 16 người](../../../../studies/readout_size_check.py) đối chiếu 480 giá trị log-TAR validation. Các tệp `points.csv` ghi tỉ lệ theo seed. Cột `roc` là TAR theo ROC test tại FMR 0,1%. Cột `tar` và `fmr` dùng ngưỡng `cut` đặt trên validation, các cột `strict` tương ứng mục tiêu 0,05%. Chấp nhận khi cosine lớn hơn ngưỡng. Mỗi `effects.csv` ghi trung bình và khoảng phân vị của từng đại lượng hoặc hiệu ghép cặp. Nhân 100 khi chuyển sang phần trăm hoặc điểm phần trăm.

Với các cấu hình khớp nghiên cứu trước, chênh lệch log-TAR nhỏ nhất có thể bằng 0 và lớn nhất dưới 0,00024 điểm phần trăm giữa cách tính Gram và cách gộp trọng số trước đây. Đầu affine trên MUCT seed 43 cho 778 thay vì 779 lần nhận nhầm ở ngưỡng chính. Riêng `pool` trên FEI đã chọn lại ridge 64 thay cho 4.

## Mô hình

[Chương trình xuất](../../../../studies/readout_budget_export.py) gộp các đầu `spatial`, `long`, `warm` vào lớp tuyến tính của A0 seed 42. Mỗi tệp `runs/quality/budget-export/<panel>-<method>-42.pt` nhận ảnh mặt đã căn chỉnh RGB FP32 dạng `[N,3,112,112]` trong khoảng −1 đến 1, trả vector đơn vị `[N,512]`. [Hồ sơ phát lại](check/replay.csv) lưu tên tệp, SHA-256 và ngưỡng riêng từng mô hình. Có thể dùng `torch.jit.load` với mô hình được tạo cục bộ từ mã đã kiểm tra.

Chín mô hình chạy lại trên MPS với 8.310 lượt ảnh kiểm tra. Sai số L2 lớn nhất so với đường tính Gram dưới $1{,}15\times10^{-5}$. Khi đếm trực tiếp từ cosine, cả chín khớp số nhận đúng và nhận nhầm ở ngưỡng chính. Không có phép kiểm đếm độc lập tương ứng cho ngưỡng 0,05%. Bốn seed dùng cho báo cáo là bốn lần chạy riêng, không gộp mô hình lúc suy luận.
