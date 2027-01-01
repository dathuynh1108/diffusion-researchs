# Tái lập phép bật muộn và các phép đổi ảnh

Từ gốc repo, thực hiện hai mục **Dữ liệu và môi trường** và **Mô hình và đặc trưng** trong [hướng dẫn gốc](../../../IMAGE_STATUS.md). Thư mục `d` dưới đây chứa các checkpoint ban đầu, gồm trạng thái cuối epoch 30 của A5v2. Dùng một thư mục `r` mới. Các đầu ra chứa ảnh, ID, checkpoint và embedding được giữ cục bộ.

Máy huấn luyện dùng PyTorch 2.8.0+cu128, CUDA 12.8 và tám RTX 4090. Mỗi seed chạy trên hai GPU độc lập, một tiến trình `--group controls` và một tiến trình `--group graph` bắt đầu sau khi có `on/seed-$s/fork/history.json`. Không dùng DDP. Các lệnh dưới chạy tuần tự trên một GPU, giữ cùng thứ tự cập nhật trong từng nhánh. Độ chính xác khi học là BF16 với autocast, trích xuất ở FP32. Máy phân tích dùng Python 3.12, PyTorch 2.10.0, NumPy 2.5.4, Pillow 12.3.0 và Matplotlib 3.11.2.

## Dữ liệu và huấn luyện

~~~bash
set -eu
d=runs/image-reproduction
r=runs/activation-reproduction
a=data/digiface1m/archives
p=data/face-pilot-v1
v=data/face-return-eval
f=data/face-five
b=data/face-reserve
python -m face.studies.image_reserve --archive "$a/subjects_100000-133332_5_imgs.zip" \
  --pilot "$p" --primary "$v" --five-dir "$f" --out "$b"
for s in 42 43 44 45; do
  python -m face.studies.image_on --root "$r/on" --data "$p" --seed "$s"
  for protocol in main five reserve; do
    case "$protocol" in
    main) panel=$v ;;
    five) panel=$f ;;
    reserve) panel=$b ;;
    esac
    python -m face.studies.image_on_extract --root "$r/on" --panel "$panel" \
      --protocol "$protocol" --seed "$s" --out "$r/$protocol"
  done
done
~~~

## Kiểm tra và chấm

Kiểm tra SHA-256 của manifest và tệp theo từng seed. So lịch sử, trạng thái optimizer, scheduler, classifier và encoder tại các mốc tương ứng. Tại epoch 77 so toàn bộ tensor encoder A0 giữa hai lần. Nạp lại 16 checkpoint trên CPU. Với mỗi mô hình trên từng giao thức, lấy hai ảnh đầu của hai người đầu ở cả hai tập, đối chiếu tám vector và 12 cosine. Xuất và nạp lại bốn mô hình seed 42 ở dạng TorchScript. Mỗi tệp `$r/exports/seed-42/{A0,A3,A5v2,U}.pt` nhận tensor RGB float32 chuẩn hóa về [−1, 1], kích thước [N, 3, 112, 112], trả vector đơn vị 512 chiều.

~~~bash
python -m face.studies.image_on_audit --root "$r" --original "$d/results" \
  --panels data --out "$r/report/audit" --exports "$r/exports"
audit="$r/report/audit/history_audit.csv"
python -m face.studies.image_factorial --on "$r/main" --original "$d/embeddings" \
  --late "$d/late_embeddings" --audit "$audit" --out "$r/report/main"
python -m face.studies.image_factorial --on "$r/five" --original "$d/five" \
  --late "$d/five_late" --audit "$audit" --five --out "$r/report/five"
python -m face.studies.image_factorial --on "$r/reserve" --five --out "$r/report/reserve"
for protocol in main five reserve; do
  extra=()
  if [[ $protocol != main ]]; then extra=(--five); fi
  python -m face.studies.image_on_counts --on "$r/$protocol" \
    --metrics "$r/report/$protocol/metrics.csv" --out "$r/report/$protocol/counts.csv" \
    "${extra[@]}"
done
~~~

Khi A0 không tái lập chính xác, bỏ cả ba tham số `--original`, `--late` và `--audit` của `image_factorial` và chỉ báo cáo so sánh trong nhóm mới. Mỗi giao thức kiểm tra trùng từng byte mảng A0 trên cả `val` và `test` trước khi ghép. Tùy chọn `--cache` lưu các lượt bootstrap tổng hợp cục bộ để tránh tính lại. Trong lần chạy báo cáo, lịch sử A0 được kiểm tra ngay khi tải xong checkpoint. Bảng kiểm tra này được đối chiếu lại sau khi tải đủ kết quả.

## Đổi ảnh trên checkpoint gốc

Dùng `mps` để khớp lần chạy báo cáo hoặc `cpu` nếu cần. Không huấn luyện thêm. Các phép đổi ảnh dùng checkpoint gốc học từ epoch 3, không dùng các checkpoint bật muộn. `image_novelty_check` còn chạy lại seed 42 ở epoch 77 trên CPU.

~~~bash
common=(--archive "$a/subjects_0-1999_72_imgs.zip" --pilot "$p" --root "$d/results" --device mps)
python -m face.studies.image_novelty "${common[@]}" --out "$r/novelty.csv"
python -m face.studies.image_photo_swap "${common[@]}" --out "$r/swap.csv"
python -m face.studies.image_novelty_check "${common[@]}" --late "$d/late" --out "$r/temporal"
python -m face.studies.image_single_photo "${common[@]}" --out "$r/single.csv"
python -m pytest -q -p no:cacheprovider face/tests face/reviews/teacher_study/tests
~~~

Các bảng `history.csv` và `replay.csv` trong báo cáo lấy từ `temporal/`. Thư mục `audit/` ghi các kiểm tra mô hình và lịch sử huấn luyện. Tỷ lệ trong CSV dùng thang 0–1. Nhân chênh lệch tỷ lệ với 100 để chuyển sang điểm phần trăm.

## Kiểm tra báo cáo từ Git

Hai lệnh sau đọc trực tiếp CSV tổng hợp, không cần tải DigiFace. `check.py` đối chiếu các ô chung, các tương phản khi giữ A5v2 của nghiên cứu trước, phép trừ giữa hai tiền sử và quy tắc dừng. `plot.py` vẽ lại hai hình.

~~~bash
python face/reports/digiface/activation/check.py
python face/reports/digiface/activation/plot.py
~~~
