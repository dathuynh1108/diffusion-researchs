# Tái lập thí nghiệm cân bằng và kiểm tra camera

[Thiết kế và diễn giải](README.md) · [Đối chiếu tài liệu](PRIOR.md)

Dùng Python 3.12, PyTorch 2.10.0, NumPy 2.5.4 và Matplotlib 3.11.2. Phần MUCT dùng thêm ONNX Runtime 1.32.0 và OpenCV 5.0.0. Trích đặc trưng A0 trên MPS ở FP32, MobileFaceNet trên CPU. Tính ma trận và điểm cặp ở FP64, lưu đầu chiếu và đặc trưng ở FP32. Từ thư mục gốc, dùng lại [bốn A0 và các đầu chiếu đã fit](../metric/REPRODUCE.md). Các lệnh yêu cầu thư mục đầu ra mới. Git lưu mã và số liệu tổng hợp. Ảnh, vector, checkpoint và tệp xuất mô hình đặt ngoài Git.

## Chuẩn bị

~~~bash
set -eu
export VECLIB_MAXIMUM_THREADS=2 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
original=runs/graph_full
metric=runs/metric
work=runs/multiview-reproduction
archive=data/digiface1m/archives
pose=data/face-pose
mkdir -p "$work"
~~~

`original/results/seed-{42,43,44,45}/A0/final.pt` là bốn checkpoint cố định, `original/fit` lưu mảng học, `metric/output/fresh/heads` lưu đầu chiếu tham chiếu. Thay biến `metric` theo thư mục tái lập thực tế. Thư mục `data` có các tập đã kiểm `face-pilot-v1`, `face-return-eval`, `face-metric` và ZIP phần 4, 5 của [DigiFace-1M](https://github.com/microsoft/DigiFace1M/blob/main/LICENSE).

Nếu chỉ chạy DigiFace, tạo các đầu chiếu bằng lệnh sau rồi đi thẳng đến mục DigiFace. Nếu chạy cả MUCT, bỏ qua lệnh này vì lượt A0 bên dưới tạo cùng đầu ra. Đã đối chiếu 40 tệp NPZ học theo hai đường và thấy chúng giống nhau từng byte.

~~~bash
python -m face.studies.camera_study --encoder a0 --heads-only \
  --original "$original" --metric "$metric" --work "$work" --out "$work/score-a0"
~~~

## MUCT

Dùng [năm tệp MUCT](https://github.com/StephenMilborrow/muct) theo [điều kiện nghiên cứu](https://github.com/StephenMilborrow/muct/blob/master/README.txt) trong `data/face-pose/muct/muct-{a,b,c,d,e}-jpg-v1.tar.gz` và `buffalo_sc.zip` của [InsightFace](https://github.com/deepinsight/insightface/tree/master/model_zoo) trong `data/face-pose`. Kiểm SHA-256 khi đọc. SCRFD 500M lấy phát hiện điểm cao nhất qua ngưỡng 0,5. Căn chỉnh theo năm mốc, RGB 112 × 112. Ghép theo số danh tính, ánh sáng và camera. Không dùng hậu tố tùy chọn trong tên ảnh. Mỗi bên đủ năm camera. NumPy RNG 7842 cho phép chia, 7843 cho bootstrap.

~~~bash
python -m face.studies.camera_data --data "$pose" --out "$work/muct"
python -m face.studies.camera_extract --original "$original" \
  --data "$work/muct" --out "$work/a0" --device mps
python -m face.studies.camera_mobile --data data/face-pilot-v1 \
  --model "$pose/buffalo_sc.zip" --out "$work/fit-mobile.npy"
for family in a0 mobile; do
  python -m face.studies.camera_study --encoder "$family" --original "$original" \
    --metric "$metric" --work "$work" --out "$work/score-$family"
done
python -m face.studies.camera_precision --work "$work" --out "$work/precision.csv"
~~~

[Kiểm nguồn](metadata.json) · [Đối chiếu CPU–MPS](a0/audit.csv) · [Kiểm tra 10.000 lượt](a0/precision.csv). Mỗi seed A0 đối chiếu tám ảnh, sai lệch L2 tối đa dưới $3{,}2\times 10^{-6}$. MobileFaceNet dùng 1.400 × 32 ảnh DigiFace giống A0 để fit phép chiếu, chín ảnh chạy lẻ khớp chạy lô tám. Mỗi tập MUCT có 472.650 cặp giả giữa hai bộ ánh sáng, gồm 94.530 cùng và 378.120 khác camera. Một ngưỡng hiệu chỉnh chung cho các nhóm trong từng phương pháp. ROC phụ dùng phân phối giả riêng nhóm. Đã chạy lại và so khớp cả hai bảng điểm và hiệu của mỗi backbone. Các dòng 2.000 lượt ở phép kiểm tra độ ổn định trùng kết quả ban đầu.

## DigiFace

~~~bash
python -m face.studies.balanced_extract --original "$original" \
  --archive "$archive/subjects_6000-7999_72_imgs.zip" \
  --primary data/face-return-eval --pilot data/face-pilot-v1 \
  --out "$work/balanced" --device mps
python -m face.studies.balanced_study --original "$original" \
  --work "$work" --out "$work/mixture"
python -m face.studies.balanced_audit --work "$work" --out "$work/balanced_audit.csv"
python -m face.studies.balanced_wccn --original "$original" \
  --work "$work" --out "$work/wccn"
python -m face.studies.balanced_adaptive --original "$original" \
  --work "$work" --out "$work/adaptive.csv"
python -m face.studies.balanced_extract --part5 --original "$original" \
  --archive "$archive/subjects_8000-9999_72_imgs.zip" \
  --primary data/face-metric --pilot data/face-pilot-v1 \
  --out "$work/part5" --device mps
python -m face.studies.balanced_neighbors --original "$original" \
  --work "$work" --out "$work/neighbors"
python -m face.studies.balanced_audit --neighbors --work "$work" \
  --out "$work/neighbor_audit.csv"
~~~

RNG chọn ảnh và lấy mẫu lại là 7844, 7845 cho phần 4 và 7846, 7847 cho phần 5. Xác minh SHA-256 ZIP, kiểm tra các tập cũ và loại trùng nội dung RGB chính xác trong từng lần rút với pilot và tập 10 ảnh tương ứng. Chưa kiểm tra gần trùng. Mỗi seed đối chiếu CPU trên 16 ảnh, sai số L2 lớn nhất dưới $3{,}5\times10^{-6}$ theo [phần 4](part4/audit.csv) và [phần 5](part5/audit.csv).

Bảng `points.csv` giữ từng seed. `contrasts.csv` dùng đồ thị trừ cột `right`, mọi tỷ lệ ở dạng phân số. `lo,hi` là khoảng từng hiệu. `sim_lo,sim_hi` là dải đồng thời theo nhóm đã ghi trong kế hoạch. `positive` đếm seed có hiệu dương. `decisions.csv` dùng hiệu val để chọn đầu chiếu. `loss` là thiệt so với chọn theo hiệu test. `crossings.csv` đảo dải để lấy miền điểm cắt.

[Kiểm độc lập phần 4](part4/balanced_audit.csv) và [phần 5](part5/neighbor_audit.csv) liệt kê toàn bộ cặp, chia khoảng tích phân theo từng ngân sách số nguyên. Mã chính giữ đuôi điểm giả và tính phần diện tích mỗi cặp thật đóng góp bằng thứ hạng. Với $r$ là tỷ lệ điểm giả lớn hơn hoặc bằng điểm cặp thật, phần đóng góp bằng $-\log_{10}(\mathrm{clip}(1000r,0.1,1))$. So 16 dòng phần 4 và 24 dòng phần 5 trên ngưỡng, FMR, hai TAR và hai log-TAR, độ lệch tuyệt đối tối đa dưới $1{,}5\times10^{-15}$.

## Kiểm tra lại từ các bảng công khai

~~~bash
python face/reports/digiface/camera/check.py
MPLBACKEND=Agg python face/reports/digiface/camera/plot.py
python -m pytest -q -p no:cacheprovider face/tests face/reviews/teacher_study/tests
~~~

Mô hình một ảnh sử dụng cùng [bản xuất và kiểm tra lại](../metric/REPRODUCE.md) với seed 42. Số đo bốn seed là trung bình kết quả đánh giá riêng từng mô hình. Không gộp bốn vector để suy luận.
