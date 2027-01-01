# Tái lập thí nghiệm ảnh DigiFace

**Thử nghiệm tiếp theo** gồm [bật teacher sau 30 epoch ArcFace](reports/digiface/activation/README.md) và [thay ảnh trên cùng danh tính](reports/digiface/activation/PHOTOS.md). [Hướng dẫn bổ sung](reports/digiface/activation/REPRODUCE.md) sử dụng các checkpoint gốc dưới đây.

**Đã hoàn thành [28 encoder và hai giao thức xác minh](reports/digiface/image/README.md).** Bốn thiết kế gồm [nghiên cứu chính](IMAGE_PLAN.md), [can thiệp muộn](IMAGE_LATE_PLAN.md), [phép lặp năm ảnh](IMAGE_FIVE_PLAN.md) và [đối chứng nén](IMAGE_COMPACT_PLAN.md). [Tổng quan liên quan](reviews/teacher_study/notes/image_prior.md) tách giá trị muộn của teacher khỏi tác dụng chung của loss phân loại.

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
for s in 42 43 44 45; do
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
for protocol in main five; do
  if test "$protocol" = main; then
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
  # Exploratory checks after the locked analysis.
  python -m face.studies.image_sensitivity --embeddings "$original" --late "$switched" \
    --out "$r/late/sensitivity.csv" "$@"
  python -m face.studies.image_schedule --embeddings "$original" --late "$switched" \
    --out "$r/late/schedule.csv" "$@"
done
python -m face.studies.image_curves --root "$d/results" --late "$d/late" --out "$d/report"
python face/reports/digiface/image/plot.py --root "$d/report"
python -m face.studies.image_spectrum --embeddings "$d/embeddings" --out "$d/report/spectrum.csv"
python -m face.studies.image_bound --fit "$d/fit" --fit-a5 "$d/fit-a5" \
  --embeddings "$d/embeddings" --out "$d/report/bounds.csv"
python -m face.studies.image_compact --fit "$d/fit" --embeddings "$d/embeddings" \
  --heads-dir "$d/heads" --out "$d/report/compact"
~~~

Các tệp CSV ghi tỷ lệ dạng phân số. Nhân chênh lệch với 100 để được điểm phần trăm. Khi cộng thời gian học, chỉ tính hai epoch đầu một lần mỗi seed. Các nhánh tắt muộn chỉ tốn thêm epoch 31–77 và phép chạy lại epoch 31 để kiểm tra.

## Kiểm tra lần chạy đã báo cáo

- Bốn seed × (5 nhánh ban đầu + 2 nhánh sau can thiệp) cho 28 checkpoint cuối. Mỗi quỹ đạo đủ 77 epoch. Sau khi loại các epoch dùng chung, số epoch thực học là $4(2+5\times75+2\times47)=1.884$, tương ứng 282.600 lần cập nhật và 36.172.800 lượt ảnh. [Lịch sử chính](reports/digiface/image/curves.csv) giữ các dòng chung, [lịch sử muộn](reports/digiface/image/late_curves.csv) chỉ chứa epoch 31–77.
- Tổng thời gian trong vòng học của các epoch đó là 11.318,59 giây khi cộng qua các GPU. Bộ nhớ cấp phát cực đại do PyTorch ghi nhận là 5,733 GiB trên một GPU. Số giây này bao gồm probe, loại trừ nạp dữ liệu, chấm phát triển, lưu tệp và bốn lần chạy lại epoch 31. Máy bốn GPU được thuê khoảng 59 phút. Chi phí Vast ghi nhận sau khi hủy máy là 1,52 USD gồm GPU, đĩa và truyền dữ liệu.
- Kiểm tra SHA-256 sau khi chuyển 148 tệp kết quả về máy phân tích. Khớp lịch sử, checkpoint cha và dấu nhận diện dữ liệu. Chạy lại epoch 31 từ A5v2 cuối epoch 30 cho sai lệch 0 trên 26 trường ở mỗi seed, ngoài các trường liên quan tài nguyên. Điều này chỉ xác minh lần khôi phục trên môi trường gốc.
- Tái tính trực tiếp chín chỉ tiêu từ mọi cặp bằng `image_counts`, sai lệch tuyệt đối tối đa cho phép $10^{-12}$. Bảng chỉ tiêu, tương phản và quyết định của năm nhánh chính ở cả hai giao thức khớp từng byte khi đổi từ một sang hai luồng CPU. Kiểm tra mở rộng 10.000 lượt tái lập đúng 1.000 lượt đầu của bốn tương phản TAR và ROC giữa A5v2 và A3 trên từng giao thức.
- Đối chiếu 28 checkpoint × 2 giao thức, mỗi trường hợp 8 ảnh và 12 cặp trên CPU so với đặc trưng đã lưu từ GPU. Sai lệch cosine tuyệt đối lớn nhất là 0,00017708. Bảy encoder TorchScript của seed 42 nạp lại cho kết quả khớp từng giá trị với PyTorch trên CPU trong các mẫu này. Đây là kiểm tra mẫu. Toàn bộ số đo trong báo cáo dùng embedding GPU gốc.

## Dùng lại mô hình nghiên cứu

Sau bước xuất, thư mục `$d/exports/main/seed-42/` chứa `A0.pt`, `U.pt`, `Cut.pt`, `Move.pt` và `A5v2.pt`. Hai encoder tắt muộn ở `$d/exports/main-late/seed-42/` có tên `A0.pt` và `A3.pt`. Đầu vào là tensor RGB float32 có dạng `[N, 3, 112, 112]` trong [−1, 1]. Đầu ra là vector đơn vị 512 chiều cho mỗi ảnh. Với hai ảnh, lấy tích vô hướng để chấm cosine. Các ngưỡng báo cáo gắn với từng checkpoint và giao thức.

~~~python
import torch

encoder = torch.jit.load("runs/image-reproduction/exports/main/seed-42/A0.pt", map_location="cpu")
encoder.eval()

@torch.inference_mode()
def similarity(pair):
    a, b = encoder(pair).unbind(0)
    return torch.dot(a, b).item()
~~~

Đầu chiếu nghiên cứu 128 chiều nằm trong `$d/heads/seed-42/`. Tệp mô hình, ảnh, embedding và dữ liệu từng người chỉ lưu cục bộ. Phần công bố gồm mã, giao thức và thống kê tổng hợp.
