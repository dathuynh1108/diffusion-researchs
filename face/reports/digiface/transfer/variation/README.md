# Thành phần biến thiên giảm sau dự đoán từ trung bình kênh

Phân tích thăm dò sau khi khóa [thiết kế kiểm định](../../../../CHANNEL_TRANSFER.md). Dùng đúng tám đầu `channel` đã lưu cho hai bộ dữ liệu và bốn seed 42–45. Chỉ tính trên ảnh gốc của 138 người kiểm tra MUCT và 100 người kiểm tra FEI. Mỗi người có mười ảnh. Không chọn thêm mô hình hoặc hệ số.

**Mức giảm tương đối của biến thiên trong người cao hơn giữa người ở cả tám đầu. Khi loại phần dịch chuyển chung theo điều kiện khỏi phép đo, thứ tự này đảo lại ở cả tám đầu.** Do đó, nhận định mô hình giảm mọi loại biến thiên trong người một cách có chọn lọc là quá rộng.

## Trước WCCN

| Thành phần | MUCT trước → sau | Giảm | FEI trước → sau | Giảm |
|---|---:|---:|---:|---:|
| Giữa các tâm người | 0,38645 → 0,31697 | 17,98% | 0,45012 → 0,38614 | 14,24% |
| Trong người | 0,32745 → 0,25360 | 22,56% | 0,22451 → 0,18680 | 16,79% |
| Dịch chuyển chung theo điều kiện | 0,03436 → 0,00606 | 82,41% | 0,03274 → 0,00551 | 83,09% |
| Tương tác người × điều kiện và sai số | 0,29309 → 0,24754 | 15,54% | 0,19177 → 0,18129 | 5,48% |

Chênh lệch tỷ lệ giảm trong và giữa người là +4,57 điểm phần trăm trên MUCT và +2,56 điểm trên FEI. Thay biến thiên trong người bằng riêng phần tương tác, chênh lệch là −2,44 và −8,76 điểm. Trên FEI, mức giảm tuyệt đối giữa người còn lớn hơn trong người, 0,06397 so với 0,03771. Tâm của mười ảnh chỉ là đại lượng đại diện cho danh tính. Mức giảm phương sai tâm không trực tiếp đo lượng thông tin định danh bị mất.

Dịch chuyển chung đóng góp 38,33% mức giảm trong người trên MUCT và 72,22% trên FEI. Tỷ trọng phần tương tác trong biến thiên trong người sau dự đoán lần lượt là 97,61% và 97,05%.

- **MUCT.** Dịch chuyển trung bình theo camera giảm 82,52%, còn tương tác người × camera giảm 6,94%. Dịch chuyển giữa hai mã ánh sáng đầu và cuối giảm 88,27%, tương tác người × mã giảm 29,01%. Riêng tương tác người × mã đóng góp 48,23% mức giảm trong người. Mã đầu và cuối được xếp theo tên trong từng người. Thiết bị, góc chụp và ánh sáng có thể cùng thay đổi.
- **FEI.** Ảnh số 1 và 10 đóng góp 34,52% phần biến thiên trong người còn lại sau dự đoán, dù chỉ chiếm 2/10 vị trí. Không gán góc quay theo độ cho từng vị trí.

Sau cả WCCN và chuẩn hóa L2, biến thiên trong người chiếm 52,14% tổng phương sai trên MUCT và 42,64% trên FEI, cao hơn mức 44,45% và 32,60% ngay sau dự đoán. Thay đổi trọng số các hướng và chuẩn hóa thay đổi thang đo. Các tỷ lệ này không đo khả năng phân biệt ở đuôi phân bố điểm xác minh.

## Cách đọc bảng

Trong [test.csv](test.csv), với mỗi ảnh dùng `before` là z − μ_z, `prediction` là (u − μ_u)B, `after` là hiệu của hai vector trên, `final` là vector sau nhân ma trận WCCN và chuẩn hóa L2. Mọi con số trước và sau là vết của ma trận phân tán chia cho số quan sát, tương đương trung bình bình phương độ dài của thành phần tương ứng. Với thành phần X và dự đoán P, mức giảm tuyệt đối là 2⟨X,P⟩ − ‖P‖² tính trung bình trên ảnh. Cột `removed` là 1 − after/before. Hàng `mean` lấy trung bình từng cột qua bốn seed. Tỷ trọng và đóng góp dùng tỷ số các vết trung bình.

Với mỗi giai đoạn, trừ tâm người khỏi từng ảnh để được wᵢⱼ. Gọi cⱼ là trung bình wᵢⱼ qua người, eᵢⱼ = wᵢⱼ − cⱼ. Tổng phương sai bằng `between` + `within`, trong đó `within` bằng `condition` (từ c) + `interaction` (từ e). Mỗi ô người × điều kiện chỉ có một ảnh, nên không tách được tương tác khỏi sai số. Các dòng `within_view_01` đến `within_view_10` cộng thành `within`. MUCT xếp lần lượt camera a–e của mã đầu rồi a–e của mã cuối. Các dòng `camera`, `endpoint`, `camera_endpoint` cộng thành `condition`. Ba dòng tương ứng có tiền tố `owner_` cộng thành `interaction`.

Kiểm tra ảnh hưởng của số người hữu hạn bằng `condition_cross`, trung bình tích vô hướng wᵢⱼ và wₖⱼ của hai người khác nhau ở cùng vị trí. Đại lượng này bằng `condition` − `interaction`/(n − 1), giảm 86,85% và 87,98%. Đây là phép kiểm riêng, không cộng tiếp vào các thành phần trên.

Tái lập từ thư mục dự án với các tệp đã lưu trong `runs/quality/layers` và `runs/quality/channel-models`, dùng thư mục đầu ra mới.

```sh
python -B -m face.studies.channel_variation --runs runs --out runs/quality/variation
python -B -m pytest -p no:cacheprovider -q face/tests/test_channel_variation.py
```
