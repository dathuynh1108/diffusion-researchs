# Đối chiếu trên nhóm danh tính DigiFace có năm ảnh

Ghi trước khi chấm bất kỳ nhánh nào trên phần 4 hoặc nhóm năm ảnh. Khi lập kế hoạch bổ sung này đã thấy số đo phát triển của A0 và Move. Giữ nguyên [thử nghiệm chính](IMAGE_PLAN.md) và [can thiệp muộn](IMAGE_LATE_PLAN.md).

## Lý do

ID 6000–7999 của phần 4 tách khỏi pilot nhưng [đã xuất hiện trong E1–E2](CONNECTIVITY.md) với checkpoint khác và một số ảnh có thể trùng. Để kiểm tra sự phụ thuộc vào các ID cũ, dùng [phần đầu của nhóm năm ảnh](https://facesyntheticspubwedata.z6.web.core.windows.net/wacv-2023/subjects_100000-133332_5_imgs.zip) thuộc [Microsoft DigiFace-1M](https://github.com/microsoft/DigiFace1M), theo [R-UDA](https://github.com/microsoft/DigiFace1M/blob/main/LICENSE). Trong nhóm này một người chỉ có một bộ phụ kiện thay vì bốn bộ. Đây là phép lặp trên các danh tính khác kèm thay đổi điều kiện ảnh, cùng nguồn tổng hợp. Không dùng để xác nhận hiệu quả trên người thật.

## Thiết kế

- Xáo `list(range(100000, 133333))` bằng `random.Random(2030)`. Lấy 2.000 người đầu hiệu chỉnh và 2.000 người tiếp kiểm tra. Sắp ID tăng dần trong mỗi tập. Dùng toàn bộ năm ảnh mỗi người. Kiểm tra CRC, ID và trùng pixel đã giải mã với pilot và phần 4 trước khi chấm. Nếu có ảnh trùng, dừng để ghi nhận thay vì chọn lại theo hiệu quả.
- Giữ đúng 28 checkpoint 512 chiều, mỗi seed gồm năm nhánh gốc và hai nhánh tắt muộn. Không cập nhật trọng số hay chọn checkpoint. Mỗi tập có 20.000 cặp thật và 49.975.000 cặp giả không thứ tự. Hiệu chỉnh ngưỡng riêng trên nhóm mới cho mỗi checkpoint. Lặp lại cách đếm nghiêm ngặt, 1.000 lượt bootstrap theo người seed 7811, tính lại cả ngưỡng lẫn điểm kiểm tra.
- Cùng thứ tự đọc kết quả Move so với A0, Cut, U và cùng tiêu chí. Đối chiếu riêng A5v2 so với A3 sau epoch 30. Không gộp hai tập hay dùng tập này thay cho quyết định chính. Mọi tuyên bố lặp lại về lợi ích phải đạt tiêu chí trên cả hai. Các nhánh nén và probe hình học không thuộc đối chiếu này.
