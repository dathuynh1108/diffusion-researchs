# Điểm dừng trước khi huấn luyện từ ảnh DigiFace

**Đã tạm dừng theo yêu cầu trước khi tắt máy.** Không có lượt huấn luyện ảnh mới nào đã chạy. Chưa thuê GPU, chưa tạo phiên Vast, không có tiến trình tải tiếp. Có thể khởi động lại máy. Không tự khởi động lại việc học.

## Kết quả đã xác minh

- [Nghiên cứu từ đặc trưng đóng băng](reviews/teacher_study/SINGLE.md) ở `adf568a` có 11 bảng đã tái lập. Với ViT 128 chiều, chuyển phần quay về giúp tăng 2,77 điểm phần trăm so với giữ nguyên ở bước hai. CNN không cho cùng kết quả. Sau học đầu chiếu bằng A5v2, chênh lệch ViT còn 1,17 điểm. Chưa chứng minh vượt đích đều và LDA điều chuẩn. Trọng số cục bộ nằm trong `runs/compact-c792597` và `runs/compact-finetune-c792597`.
- [Kế hoạch từ ảnh gốc](IMAGE_PLAN.md) đã khóa tại `a4b8e96`. Mỗi seed có hai epoch chung rồi tách năm nhánh. Mục tiêu là kiểm tra đủ 77 epoch cho bốn seed với iResNet-18, chỉ cần một encoder và cosine lúc chấm. Không có memory bank. Số liệu từ đầu chiếu và số liệu DigiFace cũ không thay cho thí nghiệm này.
- Các mô-đun `image_batches`, `image_walk`, `image_panel` và `image_verify` đã có kiểm thử dữ liệu giả. `image_train.py` mới có các hàm dựng cấu hình, tính loss, kiểm tra gradient, cập nhật một epoch và theo dõi tập phát triển. Chưa có vòng điều phối đủ lịch, lưu và khôi phục checkpoint, hay lệnh chạy huấn luyện hoàn chỉnh.

## Khôi phục sau khi mở máy

1. Tại thư mục gốc repo, giữ nguyên `data/digiface1m/archives/subjects_0-1999_72_imgs.zip.part` và `data/digiface1m/archives/p1-partials/`. Khi dừng đã có tổng 302.579.295 trong 2.938.553.163 byte gồm phần đầu và 26 đoạn, trong đó 10 đoạn đủ 16 MiB. Đây là dữ liệu tạm, chưa xác thực toàn bộ. Bản sao trình tải đã lưu cục bộ tại `runs/graph_full/download_p1.py`, ngoài Git. Dùng cùng máy để tiếp tục, không nối thủ công hay sửa độ dài phần đầu. Lệnh chỉ dùng sau khi tiếp tục công việc.

~~~bash
PYTHONPATH="$PWD" python runs/graph_full/download_p1.py
python -m face.prepare_digiface --seed 2026
~~~

2. Trình tải kiểm tra SHA-256 khóa trong `face/prepare_digiface.py` trước khi đổi tên. Đối chiếu vân tay với `face/studies/prepare_eval.py`. Phần 4 chưa tải. Chuẩn bị bằng `python -m face.studies.image_panel --archive data/digiface1m/archives/subjects_6000-7999_72_imgs.zip --pilot data/face-pilot-v1 --out data/face-return-eval`. Ghi SHA-256, kiểm tra CRC và trùng pixel. Chỉ chấm các checkpoint cuối đã khóa.
3. Hoàn thành điều phối và kiểm thử khôi phục đúng trạng thái chung, chạy thử toàn bộ đường đi trên dữ liệu giả trước khi thuê. MPS với ảnh ngẫu nhiên chạy được ở bố trí chuẩn, lỗi backward với channels-last trên cấu hình đã thử. Đánh giá lại tốc độ, giá GPU, ngưỡng chi phí và cơ chế hủy trước khi thuê. Không có phiên trả phí nào đang chờ.
4. Theo `IMAGE_PLAN.md`, lưu lịch sử, mô hình cuối, kết quả từng seed và khoảng ghép cặp. Kiểm tra encoder xuất riêng trên từng ảnh, kết luận theo các tiêu chí đã khóa. Chỉ đẩy mã, tài liệu và số liệu tổng hợp. Dữ liệu, trọng số và cấu hình truy cập giữ ngoài Git.

Kiểm thử khi tiếp tục bằng `python -m pytest -q -p no:cacheprovider face/tests/test_image_*.py`. [DigiFace-1M](https://github.com/microsoft/DigiFace1M) chỉ dùng cho nghiên cứu phi thương mại theo [R-UDA](https://github.com/microsoft/DigiFace1M/blob/main/LICENSE).
