# Bật teacher sau khi ArcFace đã học 30 epoch

## Động cơ

Trong [lần chạy trước](reports/digiface/image/README.md), khi đã dùng A5v2 sớm, giữ loss này từ epoch 31 hơn chuyển về ArcFace 0,231 điểm TAR trên phần 4. Tuy nhiên lịch dùng A5v2 suốt giai đoạn 3–77 lại kém ArcFace 0,017 điểm. Có hai cách giải thích. Đồ thị có ích cả khi chỉ bật muộn, hoặc ảnh hưởng của nó phụ thuộc việc đã dùng từ đầu. Đặc biệt, thành phần KL có điều kiện có thể nhỏ ngay cả khi giá trị của thành phần xác suất đúng danh tính vẫn đáng kể.

Đăng ký sau khi xem phần 4 và nhóm năm ảnh cũ, trước khi chạy bất cứ nhánh bật muộn nào. Hai tập cũ dùng phân tích cơ chế. Dành riêng một nhóm mới để kiểm tra tính lặp lại của lợi ích. Dữ liệu cùng nguồn tổng hợp, mỗi phía chỉ có một ảnh lúc xác minh.

## Thiết kế

Giữ nguyên [cấu hình gốc](IMAGE_PLAN.md), seed 42–45, PyTorch 2.8.0 CUDA 12.8, RTX 4090, iResNet-18, lịch cosine 77 epoch. Hai epoch đầu dùng ArcFace. Sau đó thay đổi hai giai đoạn. Ký hiệu A0 chỉ dùng ArcFace, A3 thêm âm log xác suất đúng người và A5v2 thêm cả hạng đó lẫn 10 lần KL có điều kiện. U thêm SupCon với đích đều trên bảy ảnh dương. Từ epoch 31, mọi nhánh có loss phụ đều dùng hệ số 0,05 ngay lập tức theo lịch của epoch tuyệt đối.

| Epoch 3–30 | Epoch 31–77 | Nguồn |
|---|---|---|
| A5v2 | A0, A3, A5v2 | Đã đo trong [can thiệp tắt muộn](IMAGE_LATE_PLAN.md) |
| A0 | A0, A3, A5v2 | Chạy mới, A0 là đối chứng tái lập |
| A0 | U | Đối chứng bật một loss cặp dương đơn giản cùng thời điểm |

Chạy lại A0 theo đúng lịch vì lần trước chỉ giữ trạng thái giữa lịch của A5v2. Lưu trạng thái A0 cuối epoch 30 gồm encoder, classifier, optimizer và scheduler, dùng chung cho các nhánh bật muộn. Giữ cùng thứ tự lô, lật ảnh, lịch tốc độ học và phép đo. Kiểm tra chạy lại A0 ở epoch 31, đối chiếu lịch sử và tensor của A0 cuối lịch với lần trước. Chỉ ghép hai lần chạy khi A0 trùng trọng số và embedding trên tập liên quan. Nếu không trùng, chỉ báo cáo so sánh trong nhóm mới cùng tiền sử A0.

## Đánh giá

- Phép so chính là **A0 → A5v2 trừ A0 → A0**. Kiểm tra kế tiếp so với A0 → U rồi A0 → A3 để tách hiệu quả so với giám sát cặp đều và vai trò riêng của KL. Không gán lợi ích cho KL nếu A5v2 chưa vượt A3. U suốt lịch là đối chứng bổ sung trên hai tập cũ.
- Trên hai tập cũ, với từng tiền sử $h$, tính $G_h=Y(h,5)-Y(h,0)$, $K_h=Y(h,5)-Y(h,3)$ và $M_h=Y(h,3)-Y(h,0)$, trong đó $Y$ là TAR cuối lịch và 5 chỉ A5v2. Tương tác $G_5-G_0$ đo mức thay đổi hiệu ứng bật graph khi thay tiền sử. Tương tự cho $K$ và $M$. Tính trực tiếp trong mỗi lượt ghép. Tương tác dương cho thấy giữ graph sau A5v2 có lợi hơn bật graph sau A0. Chỉ coi có bằng chứng nhất quán về sự phụ thuộc tiền sử nếu khoảng 95% cùng loại trừ 0 về một phía trên cả hai tập và chênh ROC cùng dấu. Không suy diễn rằng cơ chế duy nhất là bù tổn thất.
- **Tập mới** lấy từ ZIP năm ảnh và cùng hoán vị seed 2030 trong [kế hoạch cũ](IMAGE_FIVE_PLAN.md). Bỏ qua 4.000 danh tính đã dùng, lấy vị trí [4000, 6000) cho hiệu chỉnh và [6000, 8000) cho kiểm tra. Đối chiếu ID và pixel đã giải mã với pilot, phần 4 và nhóm năm ảnh cũ. Giữ đủ năm ảnh mỗi người. Chỉ dùng bốn nhánh mới có tiền sử A0. Không chọn lại seed, epoch hay thiết kế theo điểm. Không gộp các tập.
- Dùng quy tắc chấm, dấu lớn hơn nghiêm ngặt, hiệu chỉnh lại ngưỡng FMR 0,1%, bootstrap ghép theo người 1.000 lượt seed 7811 và khoảng phân vị 95% có điều kiện trên bốn seed như trước. Báo thêm ROC cùng số lỗi, FMR 0,01% và TAR theo log FMR. Các chênh lệch theo điểm phần trăm. Chỉ xem một bước so sánh có lợi ích thực dụng nếu tăng ít nhất 0,30 điểm, cận dưới dương, ít nhất ba seed dương và chênh ROC dương. Kiểm tra theo thứ tự trên từng tập, dừng kết luận xác nhận khi không đạt, vẫn xuất mọi kết quả. Chỉ đưa ra khuyến nghị thay ArcFace khi vượt đối chứng trên cả ba tập. Khoảng chứa 0 không chứng minh hai phương pháp tương đương.
- Chỉ sử dụng dữ liệu DigiFace được công bố cho nghiên cứu. Không tải ảnh cá nhân, dữ liệu nội bộ hay tập tham chiếu lên máy thuê. Đầu ra công bố gồm mã, số đo tổng hợp và cách tái lập.
