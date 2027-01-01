# Huấn luyện iResNet-18 trên DigiFace

Đang thực hiện [kế hoạch đã khóa](IMAGE_PLAN.md) ở `a4b8e96`. Mỗi seed có hai epoch ArcFace chung trước khi tách nhánh. Chỉ đánh giá sau khi năm nhánh của seed đó đủ 77 epoch. Kết quả trên [đặc trưng đóng băng](reviews/teacher_study/SINGLE.md) thuộc thí nghiệm riêng.

Phần 1 khớp dấu vân tay pilot. Phần 4 đã kiểm tra CRC, ID và pixel để loại trùng. SHA-256 của tệp nén phần 4 là `227ab9f733a7b2e4952b283774e83f461484c55d177a185e86d0b69e82d71964`. Bản chuẩn bị độc lập trên máy huấn luyện và máy phân tích có cùng manifest phần 4. Môi trường huấn luyện gồm bốn RTX 4090, PyTorch 2.8.0+cu128, CUDA 12.8. Mỗi seed dùng một GPU.

## Quy trình tái lập

Sau khi lấy phần 1 và 4 từ [Microsoft DigiFace-1M](https://github.com/microsoft/DigiFace1M) theo [R-UDA](https://github.com/microsoft/DigiFace1M/blob/main/LICENSE), đặt hai tệp ZIP nguyên bản trong `data/digiface1m/archives`. Các lệnh dưới đây dùng thư mục kết quả mới và chạy lần lượt trên một GPU. Có thể chạy độc lập từng seed trên các GPU riêng.

~~~bash
python -m face.prepare_digiface --seed 2026
python -m face.studies.image_panel \
  --archive data/digiface1m/archives/subjects_6000-7999_72_imgs.zip \
  --pilot data/face-pilot-v1 --out data/face-return-eval

d=runs/image-reproduction
for seed in 42 43 44 45
do
  python -m face.studies.image_train --output "$d/results" --seed "$seed" --device cuda:0
  python -m face.studies.image_extract --root "$d/results" --panel data/face-return-eval \
    --out "$d/embeddings" --seed "$seed" --device cuda:0
done
python -m face.studies.image_report --root "$d/embeddings" --out "$d/report"
python -m face.studies.image_curves --root "$d/results" --out "$d/report"
~~~

`image_train` tiếp tục từ ranh giới epoch đã lưu nếu cấu hình, dấu vân tay và môi trường khớp. Giữ nguyên thứ tự người và ảnh do `image_extract` tạo để ghép cặp khi lấy mẫu lại. Các tệp ảnh, ma trận đặc trưng, checkpoint và lịch sử thô được giữ ngoài Git. Chỉ công bố mã, tài liệu và số liệu tổng hợp.
