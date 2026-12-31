# Học một ma trận chung từ ảnh chính diện và ảnh nghiêng

**Chưa thấy lợi ích ổn định của KL riêng trong A5v2.** Khi giữ hệ số loss đã định, tắt KL ở nửa sau lịch học không đổi số nhận đúng hoặc nhận nhầm. Khi chủ động tăng chuẩn gradient, KL làm đổi nhiều quyết định nhưng chưa vượt A3 ở cùng ngân sách lỗi trên cả hai bộ mã hóa. Kéo về hai ảnh nghiêng đúng người có tín hiệu nhỏ trên ViT, trái chiều với CNN.

## Thiết kế và cách đọc

[Thí nghiệm đầu](../MPS_PLAN.md) có 48 lượt học, gồm 2 bộ mã hóa × 3 seed (42–44) × 8 nhánh. [Thí nghiệm sau](../POSTHOC.md) có 42 lượt, thay 8 bằng 7 nhánh, trong đó chạy lại A3. Hai thí nghiệm dùng cùng danh sách CFP, 100 người học, 204 người hiệu chỉnh và 170 người đánh giá. Mỗi lượt chỉ học một ma trận chung $W$ kích thước $512\times512$ khởi tạo đơn vị và đầu phân loại ArcFace. CNN và ViT được giữ cố định. Mỗi epoch lấy 6 lô, mỗi lô 16 người, 8 ảnh chính diện mỗi người. Hai epoch đầu cùng học ArcFace, sau đó tách nhánh đến hết epoch 12. Xem [lịch học, cách tách mô hình và momentum](../analysis/adapter.py#L20-L141).

Mỗi người có 4 ảnh đăng ký chính diện chấm riêng với 4 truy vấn nghiêng. Mỗi hàng dưới đây ghi trung bình qua ba seed trên **cùng** 2.720 cặp đúng và 459.680 cặp khác người. Nền đóng băng chỉ đo một lần. Cột chuyển ngưỡng ghi số nhận đúng / nhận nhầm (TA / FA) khi mỗi mô hình đặt ngưỡng riêng trên 204 người, nhắm FMR $10^{-4}$. Cột ROC ghi TA khi đặt ngưỡng trên chính tập đánh giá để cùng có 45 FA. ROC là đối chiếu khả năng phân biệt, không ước lượng hiệu quả của một ngưỡng triển khai. Xem [phép tính ngưỡng](../analysis/benchmark.py#L18-L41) và [giao thức chấm](../analysis/adapter.py#L167-L198).

## 1. Giữ nguyên hệ số loss

Từ epoch 3, A0 chỉ dùng ArcFace, A3 thêm 0,05 lần loss khối lượng, A5v2 thêm tiếp $0{,}05\times10$ lần KL có điều kiện. Nhánh chuyển tiếp giữ cả mô hình và momentum của A5v2 đến hết epoch 6 rồi học A3. Các nhánh 2F, 2P và sai người thêm vào A3 loss cosine với tâm hai ảnh gốc đóng băng, lần lượt là chính diện, nghiêng và nghiêng của người khác qua phép dịch vòng trong lô. Nhánh joint thêm ArcFace trên hai ảnh nghiêng. Cả bốn nhánh thêm vào A3 đều dùng hệ số 0,05. [Mã các đối chứng](../analysis/adapter.py#L36-L73).

| Nhánh | CNN chuyển ngưỡng | CNN ROC | ViT chuyển ngưỡng | ViT ROC |
|---|---:|---:|---:|---:|
| Đóng băng | 2.640 / 53 | 2.635 | 2.666 / 47 | 2.666 |
| A0 | 2.636 / 52 | 2.633 | 2.663 / 43 | 2.664,67 |
| A3, A5v2, chuyển tiếp, 2F, 2P, sai người | 2.636 / 52 | 2.633 | 2.663 / 42,67 | 2.664,67 |
| joint | 2.635,33 / 51 | 2.632,67 | 2.663,67 / 42,67 | 2.664,67 |

Trong [200 dòng kết quả](../results/mps/scores.csv), sáu nhánh gộp cùng hàng cho tổng TA và FA trùng nhau **ở từng seed**, cả với truy vấn nghiêng và đối chứng truy vấn chính diện. Số đếm bằng nhau chưa cho biết từng cặp được xử lý giống nhau. Cột fixed và lost ở đây đều lấy nền đóng băng làm mốc. [Nhật ký học](../results/mps/train.csv) khớp giữa hai nhánh A5v2 và chuyển tiếp qua epoch 6. Ở cuối lịch, khoảng cách Frobenius giữa hai ma trận chỉ từ 0,000048 đến 0,000878, trong khi khoảng cách A3 tới ma trận đơn vị là 5,51–5,89. 2P cách A3 khoảng 0,00318–0,00353. [Bảng độ dịch của 48 ma trận](../results/mps/shifts.csv).

## 2. Tăng chuẩn của hướng bổ sung trên ma trận

Ở mỗi bước từ epoch 3, [mã can thiệp](../analysis/direction.py#L16-L36) lấy gradient nền của ArcFace và 0,05 lần A3 trên $W$, rồi cộng hướng bổ sung có chuẩn bằng 25% chuẩn nền. KL dùng gradient của hiệu loss đồ thị A5v2 trừ A3 trên cùng lô và trạng thái. Nhánh đảo dấu dùng hướng ngược lại. Đầu phân loại chỉ nhận gradient nền, kể cả ở joint. Tỷ lệ 25% áp dụng trước khi cắt chuẩn toàn mô hình và cập nhật momentum. Các nhánh có thể đi qua những trạng thái khác nhau. Đây là can thiệp vào hướng học, không tương ứng với tăng một hệ số loss cố định.

| Nhánh, áp dụng $W$ cả hai phía | CNN chuyển ngưỡng | CNN ROC | ViT chuyển ngưỡng | ViT ROC |
|---|---:|---:|---:|---:|
| A3 | 2.636 / 52 | 2.633 | 2.663 / 42,67 | 2.664,67 |
| KL | 2.634 / 50 | 2.633 | 2.663,67 / 38,67 | 2.664 |
| Đảo dấu KL | 2.632 / 53,67 | 2.627,67 | 2.663,67 / 43,33 | 2.664 |
| 2F | 2.633 / 50 | 2.631 | 2.663,33 / 39,33 | 2.664,67 |
| 2P | 2.634,33 / 51 | 2.631 | 2.664 / 38,67 | 2.666,67 |
| 2P sai người | 2.634 / 51,67 | 2.631,33 | 2.663,67 / 41,33 | 2.664,33 |
| joint | 2.635 / 50,33 | 2.630 | 2.663,67 / 42 | 2.664,67 |

Các số lấy từ [252 dòng chấm điểm](../results/direction/scores.csv), lọc `side=both`. Lần này fixed, lost, fa_new và fa_gone so trực tiếp với A3 cùng seed, cùng phía biến đổi và cùng cách đặt ngưỡng. A3 hai phía khớp ngưỡng, TA và FA với lượt chạy đầu trên cả hai bộ mã hóa.

* **Đối chiếu chính 2P với 2F.** Khi chuyển ngưỡng, CNN tăng 1,33 TA và 1 FA, ViT tăng 0,67 TA và giảm 0,67 FA. Ở 45 FA, chênh lệch TA theo seed là $+1,+1,-2$ trên CNN và $+1,+2,+3$ trên ViT. So với A3 tại 45 FA, 2P mất trung bình 2 TA trên CNN và thêm 2 TA trên ViT, tương ứng $\mp0{,}074$ điểm phần trăm TAR. Trên ViT, 2P không làm mất lượt đúng nào so với A3 ở cả ba seed, nhưng chỉ hơn nền đóng băng 0,67 TA trung bình. Khi chuyển ngưỡng, ViT 2P còn kém nền đóng băng 2 TA đồng thời ít hơn 8,33 FA.
* **KL so với A3 và đảo dấu.** [Độ dịch của 42 ma trận](../results/direction/steps.csv) cho thấy KL đã cách A3 khoảng 0,884–0,944 theo chuẩn Frobenius. Có 37–47 trong 60 bước KL bị cắt chuẩn. Ở 45 FA trên CNN, KL sửa và làm mất cùng 2,67 TA trung bình, đồng thời thay 6,33 FA. Lợi thế 5,33 TA so với đảo dấu xuất phát từ kết quả thấp hơn của nhánh đảo dấu, trong khi KL hòa A3. Trên ViT, hai dấu cùng thấp hơn A3 0,67 TA.
* **Áp dụng một phía.** [Cùng một ma trận được chấm lại](../analysis/direction.py#L39-L72) ở phía đăng ký hoặc truy vấn. Trên CNN ở 45 FA, chỉ đổi phía đăng ký cho 2P hơn A3 cùng phía 2,33 TA, nhưng tổng 2.625,67 TA vẫn dưới A3 hai phía (2.633) và nền đóng băng (2.635). Mốc so sánh thay đổi theo giao thức.

Đã đối chiếu số đếm ghép cặp với mốc của từng bảng. [Kiểm tra số học lượt đầu](../results/mps/parity.csv) và [lượt sau](../results/direction/parity.csv) chỉ so MPS với CPU trên một bước của ba nhánh mỗi bộ mã hóa, sai lệch tuyệt đối lớn nhất của từng phần tử ma trận khoảng $1{,}2\times10^{-7}$. Ba seed phản ánh biến động huấn luyện trên cùng người. Các kết quả thăm dò này chưa xác nhận lợi ích trên quần thể mới, cũng chưa đo tác động khi huấn luyện lại toàn bộ encoder trên DigiFace.
