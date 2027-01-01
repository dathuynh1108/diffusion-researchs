# Tái lập từ checkpoint A0

Thực hiện ở gốc repo. Môi trường đã chạy dùng Python 3.12, PyTorch 2.10 và NumPy 2.5.4. Các lệnh tạo đầu ra mới. Tránh ghi đè thư mục của lần đã chạy. Tệp lớn, ảnh, vector từng người và gói TorchScript giữ ngoài Git.

## Đầu vào

- [Huấn luyện và trích đặc trưng](../metric/REPRODUCE.md) tạo `runs/graph_full/results/seed-{42,43,44,45}/A0/final.pt`, `runs/graph_full/fit` và `runs/graph_on/five`. [Thí nghiệm camera](../camera/REPRODUCE.md) tạo `runs/multiview/score-a0` cùng `balanced`, `part5`, `muct` và `a0`. Giữ nguyên thứ tự hàng giữa các seed.
- Tập nguồn gồm các thư mục đã kiểm `data/face-pilot-v1`, `face-return-eval`, `face-metric`, `face-five`, `face-reserve` trong `data` cùng các kho nén DigiFace. Các mảng `photo` dùng ảnh khác cùng người, không dùng lại ảnh train. Chỉ chạy lệnh `metric_encode` dưới đây khi chưa có cache.
- Biến `LFW` và `CACHE` chỉ trỏ tới hai cache vector benchmark công khai LFW và CFP mà người dùng có quyền nghiên cứu, theo định dạng [đánh giá trước](../metric/REPRODUCE.md). Không có cache này vẫn chạy được toàn bộ DigiFace và MUCT. Kết quả CFP không tái lập được từ tệp CSV tổng hợp đơn thuần.

```bash
export VECLIB_MAXIMUM_THREADS=2 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
a=data/digiface1m/archives
q=runs/quality
r=$q/report
mkdir -p "$r"
python -m face.studies.metric_encode --root runs/graph_full/results \
  --source "$a/subjects_0-1999_72_imgs.zip" --pilot data/face-pilot-v1 \
  --out runs/metric/photo --device mps
```

## Ba nhóm năm ảnh mới

Mỗi lần chuẩn bị kiểm ZIP, CRC, ảnh RGB, trùng danh tính và hoán vị với các nhóm trước. Các khoảng [8000,12000), [12000,16000) và [16000,20000) lần lượt ứng với `fresh`, `confirm` và `mirror`. Mỗi khoảng chia đôi cho hiệu chỉnh và test. Chỉ lần cuối lưu thêm vector ảnh lật. [Mã chọn và kiểm](../../../studies/quality_fresh.py) · [Hồ sơ tổng hợp](fit/).

```bash
prepare_panel() {
  name="$1"
  shift
  python -m face.studies.quality_fresh prepare \
    --archive "$a/subjects_100000-133332_5_imgs.zip" \
    --pilot data/face-pilot-v1 --primary data/face-return-eval \
    --five-dir data/face-five --reserve-dir data/face-reserve \
    --out "$q/$name-images" "$@" &&
  python -m face.studies.quality_fresh encode --original runs/graph_full \
    --source "$q/$name-images" --out "$q/$name" --device mps
}
prepare_panel fresh
prepare_panel confirm --previous-fresh "$q/fresh-images"
prepare_panel mirror --previous-fresh "$q/fresh-images" --previous-confirm "$q/confirm-images"
```

## Một encoder với ảnh lật

```bash
python -m face.studies.quality_mirror_screen --runs runs --data data --device mps \
  --out "$r/mirror-val/screen.csv"
python -m face.studies.quality_mirror_study --runs runs --out "$r/mirror"
python -m face.studies.quality_mirror_risk --runs runs --out "$r/mirror-risk"
python -m face.studies.quality_additive_risk --runs runs --mirror "$r/mirror" \
  --out "$r/additive-risk"
python -m face.studies.quality_mirror_muct --runs runs --device mps --out "$r/mirror-muct"
python -m face.studies.quality_mirror_export --runs runs --out "$q/mirror-export"
```

`quality_mirror_screen` dùng hai tập validation cũ. Bỏ `--data` để chấm lại từ `runs/quality/flip`. Gói `arcface-mirror512.pt` nhận tensor RGB đã căn chỉnh, kích thước N × 3 × 112 × 112, FP32, miền [−1,1]. Gọi mô hình bằng ảnh gốc, mô hình tự lật. Mỗi hàng đầu ra 512 phần tử có chuẩn đơn vị. Đo cosine trực tiếp. Phải xác định ngưỡng mới trên dữ liệu hiệu chỉnh. Các phép thử sử dụng seed riêng và không trộn vector với hệ cũ. TorchScript có cảnh báo ngừng hỗ trợ trong phiên bản PyTorch đã dùng.

## Đo ảnh hưởng của giới hạn điều chỉnh

Lấy phần 5 gốc theo [hướng dẫn trích ảnh cân bằng](../camera/REPRODUCE.md). Nhóm MUCT giữ nguyên thứ tự và phép chia ánh sáng trước đây. Nhóm rủi ro xác định trước khi áp dụng giới hạn. Hai phép so dùng ngưỡng hiệu chỉnh riêng của từng biến thể.

```bash
python -m face.studies.quality_limit --runs runs --panel screen --out "$r/limit/screen"
python -m face.studies.quality_part5_flip --original runs/graph_full \
  --work runs/multiview --archive "$a/subjects_8000-9999_72_imgs.zip" \
  --primary data/face-metric --pilot data/face-pilot-v1 \
  --out "$q/part5-flip" --device mps
for p in mirror part5; do
  python -m face.studies.quality_limit --runs runs --panel "$p" --out "$r/limit/$p"
done
python -m face.studies.quality_limit_muct --runs runs --device mps --out "$r/limit/muct"
python -m face.studies.quality_mirror_export --runs runs --calibration mirror \
  --out "$q/mirror-median-export"
cp face/reports/digiface/quality/plot.py "$r/plot.py"
python "$r/plot.py"
```

Lệnh `--panel screen` đọc các tệp trong `runs/quality/flip` do `quality_mirror_screen` tạo. Gói có sàn dùng trung vị của tập hiệu chỉnh năm ảnh. Phần 5 và MUCT lấy trung vị từ tập hiệu chỉnh tương ứng. [Mã vẽ](plot.py) cần Matplotlib và đọc hai bảng `limit/{mirror,part5}/effects.csv` cạnh bản sao trong thư mục kết quả, rồi ghi `$r/risk.png`.

## Các thí nghiệm dẫn tới giả thuyết

```bash
python -m face.studies.quality_train --runs runs --out "$q/models"
python -m face.studies.quality_fusion --runs runs --panel fit --out "$q/maps"
for p in fresh balanced part5; do
  for study in study fusion ablation; do
    python -m "face.studies.quality_$study" --runs runs --panel "$p" --out "$r/$study/$p"
  done
done
python -m face.studies.quality_risk --runs runs --out "$r/risk.csv"
python -m face.studies.quality_confirm --runs runs --out "$r/confirm"
python -m face.studies.quality_exposure --runs runs --out "$r/exposure"
python -m face.studies.quality_spatial --data data --runs runs --device mps --out "$r/spatial"
python -m face.studies.quality_distill --runs runs --out "$r/distill/validation.csv"
python -m face.studies.quality_alignment --original runs/graph_full \
  --frozen runs/graph_on --work runs/multiview --out "$r/alignment/validation.csv"
python -m face.studies.quality_export --original runs/graph_full --work "$q" --out "$q/export"
python -m face.studies.quality_fusion_export --runs runs --out "$q/fusion-export"
python -m face.studies.quality_muct --runs runs --out "$r/muct"
python -m face.studies.quality_cfp --lfw "$LFW" --cfp "$CACHE" --out "$r/cfp"
python -m face.studies.quality_cfp_alignment --lfw "$LFW" --cfp "$CACHE" --out "$r/cfp-alignment"
for study in calibration boundary; do
  python -m "face.studies.quality_$study" --runs runs --lfw "$LFW" --cfp "$CACHE" --out "$r/$study"
done
python -m pytest -q -p no:cacheprovider face/tests face/reviews/teacher_study/tests
```

`study` so các đầu học bằng loss, `fusion` so cách gộp và `ablation` so cách hiệu chỉnh thêm. `scores.csv` chứa điểm quan sát, `effects.csv` ghi hiệu trái trừ phải trừ khi tên ghi rõ chiều giảm lỗi. Các bảng `fit` và `audit` lấy từ thư mục chạy tương ứng. Tính log-TAR bằng tích phân chính xác trên các bước ROC, dấu bằng ngưỡng bị từ chối. Các phép tích vô hướng có thể vượt 1 dùng kernel riêng hoặc chia cả hai vector cho cùng hằng số trước khi gọi kernel giới hạn điểm, sau đó hoàn lại thang ngưỡng. Mã số băm kiểm tra tệp trong từng lần chạy. Sai số FP32 khác thiết bị có thể làm thay đổi một số cặp sát ngưỡng.
