# Tái lập thí nghiệm ảnh DigiFace

Đang thực hiện [nghiên cứu chính](IMAGE_PLAN.md), [can thiệp muộn](IMAGE_LATE_PLAN.md), [phép lặp năm ảnh](IMAGE_FIVE_PLAN.md) và [đối chứng nén](IMAGE_COMPACT_PLAN.md). [Tổng quan liên quan](reviews/teacher_study/notes/image_prior.md) tách giá trị muộn của teacher khỏi tác dụng chung của loss phân loại.

## Dữ liệu và môi trường

Dùng [Microsoft DigiFace-1M](https://github.com/microsoft/DigiFace1M) theo [R-UDA](https://github.com/microsoft/DigiFace1M/blob/main/LICENSE) cho nghiên cứu phi thương mại. Đặt ba ZIP nguyên bản trong `data/digiface1m/archives`. Tập 72 ảnh dùng phần 1 để học và phần 4 để xác minh. Tập năm ảnh dùng phần 1 cho phép lặp. Kiểm tra SHA-256, CRC và trùng ID, pixel đã giải mã trong các nhóm dùng để học hoặc chấm. SHA-256 phần 1 có trong `face/prepare_digiface.py`. Phần 4 có SHA-256 `227ab9f733a7b2e4952b283774e83f461484c55d177a185e86d0b69e82d71964`. Các SHA mới là dấu nhận diện bản đã dùng, không phải chữ ký của nhà phát hành.

Môi trường học gồm bốn RTX 4090, PyTorch 2.8.0+cu128, CUDA 12.8. Mỗi seed dùng một GPU. Dùng Python từ 3.11, PyTorch, NumPy, Pillow và Matplotlib. Phân tích trên CPU. Chạy từ gốc repo với thư mục mới. Có thể chạy độc lập từng seed thay vì tuần tự như dưới đây. Giữ dữ liệu, đặc trưng và toàn bộ trọng số ngoài Git.

~~~bash
set -eu
d=runs/image-reproduction
a=data/digiface1m/archives
p=data/face-pilot-v1
v=data/face-return-eval
f=data/face-five
python -m face.prepare_digiface --seed 2026
python -m face.studies.image_panel --archive "$a/subjects_6000-7999_72_imgs.zip" \
  --pilot "$p" --out "$v"
python -m face.studies.image_five_panel --archive "$a/subjects_100000-133332_5_imgs.zip" \
  --sha256 998253e11e8c3cca20e92fd51a6b6a40dd6661344ee6c0a2e46a8586cd84f641 \
  --pilot "$p" --primary "$v" --out "$f"
~~~

## Mô hình và đặc trưng

Lệnh `image_train` tiếp tục từ ranh giới epoch đã lưu khi cấu hình, dấu vân tay và môi trường khớp. Đặt `--late` ngay từ đầu trên cùng hệ thống tệp hỗ trợ hard link để giữ trạng thái A5v2 cuối epoch 30 trước khi tệp khôi phục bị thay thế. Trong lần chạy gốc, tiến trình quan sát giữ hard link vào đúng hai tệp sau lần ghi đó. Mã tích hợp nay thực hiện cùng thao tác tại chỗ. `image_late` xác minh lịch sử với nhánh gốc và đối chiếu khi chạy lại epoch 31. Mỗi lệnh xuất vector yêu cầu đích của seed chưa tồn tại.

~~~bash
for s in 42 43 44 45
do
  python -m face.studies.image_train --seed "$s" --data "$p" --output "$d/results" --late "$d/late"
  python -m face.studies.image_extract --seed "$s" --root "$d/results" --panel "$v" --out "$d/embeddings"
  python -m face.studies.image_late --seed "$s" --data "$p" --root "$d/results" \
    --late "$d/late" --panel "$v" --out "$d/late_embeddings"
  python -m face.studies.image_extract --seed "$s" --root "$d/results" --panel "$f" --out "$d/five" --five
  python -m face.studies.image_extract --seed "$s" --root "$d/results" --panel "$f" \
    --out "$d/five_late" --late "$d/late" --five
  python -m face.studies.image_fit_data --seed "$s" --root "$d/results" --data "$p" --arm A0 --out "$d/fit"
  python -m face.studies.image_fit_data --seed "$s" --root "$d/results" --data "$p" --arm A5v2 --out "$d/fit-a5"
done
~~~

## Đánh giá trên CPU

Giữ nguyên thứ tự ảnh và người do trình xuất tạo. `image_counts` đếm lại bằng ma trận điểm theo khối và lưu số lượt thực. `image_export` kiểm tra checkpoint, nạp lại các encoder độc lập của seed 42 và đối chiếu một mẫu tám ảnh cho mỗi checkpoint. Các checkpoint còn lại cũng được đối chiếu bằng mô hình PyTorch gốc. Thư mục đầu ra phải mới.

~~~bash
for protocol in main five
do
  if test "$protocol" = main
  then
    panel=$v
    original=$d/embeddings
    switched=$d/late_embeddings
    set --
  else
    panel=$f
    original=$d/five
    switched=$d/five_late
    set -- --five
  fi
  r=$d/report/$protocol
  python -m face.studies.image_report --root "$original" --out "$r" "$@"
  python -m face.studies.image_late_report --embeddings "$original" --late "$switched" --out "$r/late" "$@"
  python -m face.studies.image_counts --embeddings "$original" --metrics "$r/metrics.csv" --out "$r/counts.csv" "$@"
  python -m face.studies.image_counts --embeddings "$original" --late "$switched" \
    --metrics "$r/late/metrics.csv" --out "$r/late/counts.csv" "$@"
  python -m face.studies.image_export --root "$d/results" --panel "$panel" \
    --embeddings "$original" --out "$d/exports/$protocol" "$@"
  python -m face.studies.image_export --root "$d/late" --primary "$d/results" --panel "$panel" \
    --embeddings "$switched" --out "$d/exports/$protocol-late" "$@"
  cp "$d/exports/$protocol/audit.csv" "$r/audit.csv"
  cp "$d/exports/$protocol-late/audit.csv" "$r/late/audit.csv"
done
python -m face.studies.image_curves --root "$d/results" --out "$d/report"
python -m face.studies.image_spectrum --embeddings "$d/embeddings" --out "$d/report/spectrum.csv"
python -m face.studies.image_bound --fit "$d/fit" --fit-a5 "$d/fit-a5" \
  --embeddings "$d/embeddings" --out "$d/report/bounds.csv"
python -m face.studies.image_compact --fit "$d/fit" --embeddings "$d/embeddings" \
  --heads-dir "$d/heads" --out "$d/report/compact"
~~~

Các tệp CSV ghi tỷ lệ dạng phân số. Nhân chênh lệch với 100 để được điểm phần trăm. Khi cộng thời gian học, chỉ tính hai epoch đầu một lần mỗi seed. Các nhánh tắt muộn chỉ tốn thêm epoch 31–77 và phép chạy lại epoch 31 để kiểm tra.
