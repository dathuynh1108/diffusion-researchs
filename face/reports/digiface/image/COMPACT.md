# Nén embedding 512 xuống 128 chiều

**Trên bốn CNN học từ ảnh DigiFace, tác dụng của việc sửa đường quay về trong phép chiếu là rất nhỏ.** Ở khối hai ảnh, mức tăng chỉ 0,0075 điểm phần trăm. Cùng số chiều, PCA trừ tâm vẫn cao hơn cách sửa này 0,0745 điểm. Không tái hiện được mức tăng 2,77 điểm của ViT trên [thí nghiệm CFP trước](../../../reviews/teacher_study/SINGLE.md).

## Đối chứng

Theo [kế hoạch](../../../IMAGE_COMPACT_PLAN.md), mỗi A0 cuối lịch tạo 44.800 vector của ảnh học không lật. Dùng đúng các hàng đó, lần lượt giới hạn khối có thể chuyển đến trong cùng người ở 2, 4 và 8 ảnh. Mỗi khối dùng đích hai bước, nhiệt độ 0,07 như nghiên cứu CFP. Chiếu theo các vector riêng của mô men chéo đã đối xứng. Ở đây Move sửa đích của **phép chiếu tĩnh**. Không dùng encoder đã học với loss Move.

Tất cả đầu chiếu được lưu rồi nạp lại ở float32. Chỉ tiêu trong bảng là TAR trung bình theo log FMR trong khoảng 0,01%–0,1% trên phần 4, dùng thứ hạng ROC kiểm tra. Đơn vị chênh lệch là điểm phần trăm. Các khoảng 95% ghép theo người mang tính mô tả, có điều kiện trên bốn seed.

| Số ảnh trong khối | Xác suất quay về | TAR giữ nguyên | TAR sau sửa | Chênh lệch [95%] |
|---:|---:|---:|---:|---:|
| 2 | 100% | 80,3239% | 80,3315% | +0,0075 [0,0065, 0,0087] |
| 4 | 36,29% | 80,3280% | 80,3319% | +0,0038 [0,0032, 0,0045] |
| 8 | 17,20% | 80,3284% | 80,3308% | +0,0024 [0,0020, 0,0028] |

Chênh lệch lấy trước khi làm tròn. Với khối hai ảnh, giữ nguyên là $P^2=I$, tương đương PCA không trừ tâm. Move trùng chuyển đều sang ảnh còn lại. Ở khối tám ảnh, đích đều đạt 80,3296% và Cut đạt 80,3311%. Độ lớn của các chênh lệch rất nhỏ dù có thể đo được trên cùng cặp. Chênh hiệu ứng giữa khối hai và tám là +0,0052 điểm [0,0044, 0,0059]. Đổi cỡ khối cũng đổi cạnh khả dụng.

**So chuẩn hóa.** Dùng hệ số cố định $a=0,5$ của mô hình phổ làm TAR của Move khối hai còn 74,2698%, khối tám còn 74,2608%. Nén có thể bị ảnh hưởng bởi cách chuẩn hóa mạnh hơn nhiều so với thay đổi đích. LDA điều chuẩn hệ số 1 đạt 79,3912%. PCA trừ tâm đạt 80,4060%, so với 80,2861% của encoder gốc. Các kết quả này không tách được tác động của kiến trúc khỏi tập dữ liệu, số người học, checkpoint và giao thức khác nhau giữa CFP và DigiFace.

**Ý nghĩa triển khai.** Mỗi vector float32 giảm từ 2.048 xuống 512 byte. Phép chiếu dùng một ma trận 512 × 128 và vector dịch 512 chiều, tổng 258 KiB dữ liệu số dùng chung. Máy vẫn chạy toàn bộ backbone rồi thêm phép chiếu. Không có bằng chứng về giảm thời gian chạy backbone. Không cần kho tham chiếu khi suy luận.

[Chỉ tiêu theo seed](compact/metrics.csv) · [Hiệu ghép và tương tác](compact/contrasts.csv) · [Mã](../../../studies/image_compact.py) · [Kết quả chính](README.md)
