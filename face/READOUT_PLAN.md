# Hiệu chỉnh lớp cuối trên bản đồ không gian trước chuẩn hóa

Khóa sau [sàng lọc phát triển](reports/digiface/transfer/readout/dev/summary.csv), trước khi chạy đầu mới trên phần kiểm tra của MUCT, FEI và trước khi chấm Pgu-Face. MUCT và FEI đã xuất hiện trong các nghiên cứu trước. [Sàng lọc mã gần nhau](reports/digiface/transfer/centering/README.md) đã dùng đặc trưng ngoài trên toàn bộ danh sách. Pgu-Face chỉ mới kiểm tra nguồn ảnh, căn chỉnh và trùng dữ liệu.

## Câu hỏi và giới hạn

Liệu điều chỉnh đầu đọc *trước* khi bản đồ không gian bị thu về 512 chiều có giúp xếp cặp thật trên các cặp giả sát ngưỡng tốt hơn việc chỉ học ma trận trên 512 đầu ra? Cả hai dùng đúng cùng số ảnh. Mỗi phía khi xác minh chỉ dùng một ảnh và một lượt encoder, so cosine hai vector đơn vị 512 chiều.

Với $X$ là bản đồ 512 × 7 × 7 trải phẳng, $Y=XF+b$ là đầu ra affine sau BN cuối ở chế độ đánh giá. $H$ trừ trung bình mười ảnh trong từng nhóm người × phép biến đổi. Đặt $m$ là số hàng học, $s=m/\|HX\|_F^2$. Nhánh **spatial** giải

$$
\min_W \|HXW\|_F^2+(4/s)\|W-F\|_F^2,\qquad
W=F-sX^\top H(sHXX^\top H+4I)^{-1}HY.
$$

Học WCCN trên $XW+b$ theo phân tán quanh tâm người gộp 30 ảnh. Gọi $A$ là ma trận WCCN có điều chuẩn, $\mu$ là tâm chung đầu ra mới trên các ảnh gốc tập học. Gộp thành trọng số $WA$ và bias $(b-\mu)A$ rồi mới chuẩn hóa L2. Không có nhãn hay tâm riêng của người khi suy luận. Phạt lệch khỏi $F$ chỉ hạn chế thay đổi trọng số. Không có bảo đảm giữ tâm danh tính, tách riêng pose hay triệt tiêu mọi nuisance.

Phân tán này liên quan đến [center loss, §3.2](https://ydwen.github.io/papers/WenECCV16.pdf#page=5) với tâm tính trực tiếp và điều chuẩn [L²-SP](https://proceedings.mlr.press/v80/li18a.html). [Xie và cộng sự, phụ lục A.2](https://www.ecva.net/papers/eccv_2020/papers/123530613-supp.pdf#page=1) đã xét L²-SP-Q trong chuyển miền khuôn mặt. [WCCN](https://www.isca-archive.org/interspeech_2006/hatch06_interspeech.pdf#page=2) điều chỉnh không gian đầu ra. Đóng góp cần kiểm chứng nằm ở vị trí thích nghi và hiệu quả trên người mới dưới ràng buộc một ảnh. Chưa có cơ sở nhận công thức ridge là mới.

## Chọn cấu hình

- A0 iResNet-18 epoch 77, bốn seed 42–45. Fit/validation/kiểm tra sau lọc lần lượt 68/68/138 MUCT và 49/50/99 FEI. Giữ cách ghép 5 × 5 của [thí nghiệm trước](CHANNEL_TRANSFER.md), học ảnh gốc, lật và zoom, chấm ảnh gốc. Fit riêng từng bộ, không gộp validation vào fit. MUCT có hai bộ theo ánh sáng. FEI dùng chỉ số ảnh 1–5 và 6–10, không có góc đo.
- Đã thăm dò trên cả hai tập phát triển, gồm trừ trước/sau L2, hướng ngoài không gian cột FC, trung bình kênh, toàn bản đồ, phối hợp kernel và các hệ số ridge 0,1 / 1 / 4 / 10 trên một phần tổ hợp. Chọn chung ridge 4. [Lưới WCCN](reports/digiface/transfer/readout/dev/grid.csv) tối đa hóa log-TAR validation trung bình bốn seed theo từng phương pháp và bộ, ưu tiên hệ số nhỏ hơn khi hòa. Mười lần [chia lại](reports/digiface/transfer/readout/dev/points.csv) dùng hệ số đã chọn trên lần chia gốc. Các lần chia có chung người và chỉ đo độ nhạy.
- Cùng ridge 4, thêm trung bình kênh cho chênh lệch trung bình +0,077 và +0,162 điểm phần trăm qua mười lần chia. Chọn **spatial** đơn giản hơn làm nhánh chính. Bản đồ đầy đủ đã chứa trung bình kênh. Trộn hai kernel thay đổi mức phạt theo hướng, không bổ sung ảnh hay thông tin mới.
- Đối chứng bắt buộc gồm **matched** (WCCN trên vector đơn vị), **affine** (WCCN trên $Y$) và **channel** (đầu kênh cũ). Chấm thêm A0 chưa hiệu chỉnh, **output** (ridge trên $Y$ rồi WCCN), **pool** (chỉ dùng trung bình kênh để dự đoán biến thiên của $Y$), **mixed** (90% kernel bản đồ, 10% kernel trung bình sau chuẩn hóa từng trace nội nhóm), **target** (như mixed, đầu vào trừ tâm chung, đích vẫn là $HY$). Nhánh target phạt cả thay đổi giữa các tâm nhóm quanh tâm chung. Nhánh global trong CSV chỉ phục vụ phát triển.
- Cố định hệ số WCCN theo thứ tự matched, affine, channel, output, pool, spatial, mixed, target. MUCT dùng 100, 100, 100, 10, 100, 100, 100, 100. FEI dùng 10, 30, 30, 1, 30, 10, 10, 10.

## Tiêu chí

1. Trên từng bộ, so log-TAR tích phân đều theo log FMR từ 0,01% đến 0,1%. Chỉ kết luận spatial vượt WCCN trên cả hai bộ khi **cả bốn** cận dưới khoảng bootstrap 95% ghép với matched và affine đều dương. Đây là tiêu chí đồng thời. Chỉ kết luận vượt channel nếu cả hai cận dưới tương ứng dương. Các so sánh khác để diễn giải, không đổi nhánh chính sau khi chấm.
2. Dùng 2.000 lượt lấy mẫu lại theo người kiểm tra, ghép seed và phương pháp, seed lấy mẫu 8103. Giữ mô hình, ảnh và ngưỡng validation cố định. Báo thêm TAR ở FMR 0,1% theo thứ hạng trên tập chấm và TAR/FMR khi chuyển ngưỡng validation 0,1% và 0,05% theo từng seed. Kết quả xếp hạng không bảo đảm vận hành ở ngưỡng đã hiệu chỉnh.
3. [Pgu-Face v1](https://data.mendeley.com/datasets/znpyrgbfdr/1) là kiểm tra chuyển thẳng ngoài miền. Dùng đầu MUCT làm chính, đầu FEI để kiểm tra độ nhạy. Không học lại hay hiệu chỉnh trên Pgu-Face. Chỉ chấm A0, matched, affine, channel, spatial. Giữ đủ bốn ảnh và loại cả hai phía của nhóm trùng RGB hay crop. Dùng bốn so sánh 01/02 với 03/04 qua hai phiên, **206 mã sau lọc**. Hai phiên đi kèm thay đổi râu, mỗi phiên có ảnh không và có kính râm theo [Salari và Rostami, §2.1](https://www.sciencedirect.com/science/article/pii/S2352340916305741). Mẫu chỉ gồm nam giới. Cùng cách tính log-TAR và bootstrap theo người. Chỉ nhận có lợi ngoài miền khi đầu MUCT vượt A0 và cả hai WCCN với cận dưới dương. Không suy rộng kết quả sang dân số khác.
4. Nếu chưa đạt, phân biệt thất bại trong miền với thất bại chuyển miền. Không chọn lại theo kết quả kiểm tra hoặc mở lượt train GPU lớn dựa vào một mức tăng điểm đơn lẻ.
