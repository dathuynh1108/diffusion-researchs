# Kiểm tra giá trị của biến thiên nội lớp khi đổi điều kiện chụp

Bốn iResNet-18 A0 học trên DigiFace. MUCT gồm 276 người, mỗi người năm camera tại hai mã ánh sáng đầu và cuối. 199 người có thêm ảnh ứng với mã nằm giữa hai mã này theo bảng chữ cái. Chưa đo xác minh trên nhóm ảnh thứ ba trong nghiên cứu. Mã không biểu thị cường độ hay phiên chụp. Camera, thiết bị và góc nhìn có thể thay đổi cùng nhau.

Dùng `camera_scores.split`. 69 người đầu để học, 69 tiếp để chọn hệ số trên ROC và hiệu chỉnh ngưỡng. 138 người còn lại đã đánh giá phương pháp khác, trong đó 100 người có ảnh thứ ba. Không học từ 138 người này hoặc từ bất kỳ ảnh thuộc nhóm thứ ba. Mỗi seed có đầu riêng. Mỗi ảnh sinh một vector đơn vị 512 chiều so cosine. Không cần định danh hay mã camera lúc suy luận.

[Đối chứng](reports/digiface/pose/diffuse/best.csv) cho thấy đồ thị chưa vượt WCCN tối ưu cùng lưới. [Validation](reports/digiface/pose/parity/best.csv) cho thấy log-TAR từ 52,23% lên 55,34% khi bổ sung ảnh lật vào ước lượng phân tán nội lớp và giữ một lượt suy luận. Khi dùng hai lượt, từ 57,40% lên 59,13%. Kiểm tra độ bền của hai hiệu này khi đổi người và nhóm ảnh.

- `one` dùng ảnh gốc. `two` dùng hướng trung bình gốc và lật. Trừ tâm chung của đầu vào tương ứng, nhân ma trận rồi chuẩn hóa.
- `wccn` ước lượng phân tán sau trừ tâm riêng của 10 vector cùng người. `augmented` dùng 20 vector gốc và lật riêng rẽ, cùng tâm riêng mỗi người. Cả hai chia phân tán cho trace, dùng $(I+100\cdot512\,S)^{-1/2}$. Cùng ảnh nguồn, mức điều chuẩn và số lần suy luận, khác số lần mã hóa để fit ở nhánh `one`.
- So thêm vector thô, hiệp phương sai gộp không cần danh tính theo lưới validation và tráo trục đặc trưng cho phần chênh gốc và lật, giữ phổ của phần này, RNG 7901.

Chỉ tiêu chính là log-TAR trên FMR từ 0,01% tới 0,1%, trung bình bốn seed. So `augmented` trừ `wccn`, một và hai lượt suy luận trên hai tập.

1. 138 người, nhóm đầu đối chiếu nhóm cuối, 25 tổ hợp camera.
2. 100 người, hai nhóm đầu và cuối đối chiếu nhóm giữa, gộp 50 tổ hợp. Báo riêng cùng và khác camera theo ROC từng nhóm. Ngưỡng của 69 người hiệu chỉnh từ nhóm đầu và cuối để đo TAR và FMR thực cho cả hai tập.

Lấy 2.000 mẫu bootstrap ghép theo người từng tập, RNG 7902 và 7903, chung trọng số trên bốn seed. Giữ nguyên đầu và ngưỡng. Báo khoảng 95% từng hiệu và cận dưới một phía đồng thời bằng phân vị 1,25% cho bốn hiệu. Chỉ giữ nhánh nếu cả hai cận của nhánh đó dương và ít nhất ba seed có hiệu dương trên từng tập. Muốn quy lợi ích cho hướng cần vượt đối chứng tráo hướng. Hai tập có chung người. Không xem ảnh lật là phép đổi tư thế vật lý.
