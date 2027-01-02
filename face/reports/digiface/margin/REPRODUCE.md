# Tái lập phép thử biên góc

Chạy ở gốc repo. Môi trường đo dùng Python 3.12.0, PyTorch 2.10.0, NumPy 2.5.4, MPS khi trích đặc trưng và CPU khi học đầu, chấm điểm. Dùng thư mục chạy mới. Mã từ chối ghi đè kết quả. Git chỉ chứa mã, tóm tắt, hình và mã băm.

## Đầu vào

- [Quy trình DigiFace](../quality/REPRODUCE.md) tạo A0 bốn seed trong `runs/graph_full`, Graph512 và hai phần tám ảnh trong `runs/multiview`, `runs/metric/photo`, các đầu `runs/quality/models` và ba lượt rút `fresh-images`, `confirm-images`, `mirror-images`. Các bước dùng CFP/LFW và ensemble không cần cho thí nghiệm này.
- Nhánh dữ liệu thật dùng phần phát triển của [quy trình lớp cuối](../transfer/readout/REPRODUCE.md), gồm bản đồ đặc trưng, phân chia và bộ lọc nhãn. Không dùng điểm test MUCT, FEI hay Pgu-Face để chọn biên.
- Các lệnh dưới đây áp dụng với đúng checkpoint, thứ tự ảnh và cache gốc. [Bộ chấm](../../../studies/margin_check.py) kiểm tra mã băm tệp với số liệu đã lưu. Đổi thiết bị, thư viện hoặc huấn luyện lại có thể làm mã băm khác. Khi đó cần ghi nhận lần lặp riêng và đối chiếu số học trước khi xác lập lại danh sách mã băm.

## Phát triển

```bash
export VECLIB_MAXIMUM_THREADS=2 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
q=runs/quality
python -B -m face.studies.margin_probe --out "$q/margin-probe"
python -B -m face.studies.margin_mass --out "$q/margin-mass"
python -B -m face.studies.margin_digi --out "$q/margin-digi"
python -B -m face.studies.margin_digi --controls --out "$q/margin-controls"
python -B -m face.studies.margin_spatial --out "$q/margin-spatial"
python -B -m face.studies.margin_spatial --controls --out "$q/margin-spatial-controls"
```

Hai lượt `margin_digi` lưu các đầu `seed-*/<method>.npz`. [Học biên cố định](digi/train.csv) cho ma trận cách đầu ArcFace trước đó tối đa $1{,}20\times10^{-7}$ theo trị tuyệt đối từng phần tử. [Lượt đối chứng](controls/train.csv) học lại biên cố định để kiểm tra. [Thí nghiệm không gian](../../../studies/margin_spatial.py) dùng tích Gram với đầu vào đã trừ tâm. Nếu $Y=XW$ thì cập nhật toàn tập cho $Y$ là $-\eta XX_\mathrm{train}^\top \nabla_{Y_\mathrm{train}}L$. [Kiểm thử](../../../tests/test_margin_spatial.py) đối chiếu với cập nhật trực tiếp. Cột `grad_cos` là cosine gradient tham số ở khởi tạo, `move` là độ dịch chuyển đầu ra tương đối tại từng bước.

## Xác nhận

Giữ nguyên [kế hoạch và danh sách đầu đã khóa](https://github.com/dathuynh1108/diffusion-researchs/blob/8114ee4/face/MARGIN_PLAN.md).

```bash
q=runs/quality
python -B -m face.studies.quality_fresh prepare \
  --archive data/digiface1m/archives/subjects_100000-133332_5_imgs.zip \
  --pilot data/face-pilot-v1 --primary data/face-return-eval \
  --five-dir data/face-five --reserve-dir data/face-reserve \
  --previous-fresh "$q/fresh-images" --previous-confirm "$q/confirm-images" \
  --previous-mirror "$q/mirror-images" --out "$q/margin-images"
python -B -m face.studies.quality_fresh encode --original runs/graph_full \
  --source "$q/margin-images" --out "$q/margin-fresh" --device mps
for panel in margin balanced part5; do
  python -B -m face.studies.margin_check --panel "$panel" --out "$q/margin-check/$panel"
done
python -B -m pytest -q -p no:cacheprovider face/tests face/reviews/teacher_study/tests
python -B face/reports/digiface/margin/plot.py
```

- [Hồ sơ lượt thứ sáu](digi/manifest.json) ghi các lát của hoán vị seed 2030 và dấu vân tay theo tập. Không phát hiện trùng mã hay ảnh RGB chính xác với các nhóm liệt kê trong hồ sơ. Phép kiểm này không loại trừ ảnh gần trùng. [Đối chiếu khi mã hóa](digi/vectors.csv) kiểm 16 ảnh mỗi seed trên CPU, sai số L2 tối đa $3{,}49\times 10^{-6}$. Sau mã hóa, kiểm thêm 8 ảnh ngẫu nhiên mỗi tập mỗi seed với bộ sinh NumPy 9151, bỏ bốn ảnh đầu và cuối, sai số L2 tối đa $3{,}35\times10^{-6}$.
- Mỗi `points.csv` ghi tỉ lệ theo seed. `roc_1000` và `roc_10000` dùng thứ hạng trên test. `tar_` và `far_` dùng ngưỡng riêng của từng đầu trên tập hiệu chỉnh. Chỉ chấp nhận khi cosine lớn hơn ngưỡng. [Đối chiếu CPU độc lập](check/replay.csv) từ ma trận, độ lệch và các vector kiểm tra cho 36 tổ hợp của `fixed`, `reverse` và `shuffle`. Sai khác log-TAR lớn nhất $2{,}23\times10^{-16}$ trở xuống, TAR theo ROC tại 0,1% khớp hoàn toàn. Lượt kiểm này chỉ đối chiếu ước lượng điểm.
- Mỗi `effects.csv` lưu `log_tar` của đối chứng ghi ở `method`. Cột `delta`, `lo` và `hi` luôn là hiệu `reverse` trừ đối chứng cùng hai cận 95% của **hiệu**. `wins_reverse` đếm seed có hiệu dương. Không dùng khoảng đồng thời, để trống `sim_lo` và `sim_hi`. Nhân các tỉ lệ với 100 để đọc theo phần trăm hoặc điểm phần trăm.
- [Mã vẽ](plot.py) đọc ba bảng `effects.csv` đã công bố trong `check/`. Hình tái lập được trực tiếp từ Git.
