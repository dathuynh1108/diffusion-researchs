# KL có dự báo lỗi và lợi ích huấn luyện trên hai ảnh khác không?

Kế hoạch bổ sung sau khi thấy [tác động đổi ảnh và TAR các nhánh](reports/digiface/activation/README.md), trước khi tính nhóm theo checkpoint chung. Dùng lại danh tính, ngưỡng và mô hình của lần chạy đó. Đây là kiểm tra cơ chế trên dữ liệu đã xem kết quả tổng thể.

## Thiết kế

- Đo $C_4$ từ checkpoint ArcFace cuối epoch 30, trước khi bật loss phụ. Dự báo từ chối nhầm của A0 ở epoch 77. Đo lợi ích riêng của KL bằng quyết định đúng của A5v2 trừ quyết định đúng của A3 trên cùng cặp. Đếm cả cặp được sửa và cặp bị làm sai. Báo thêm A5v2 trừ A0. Giữ ngưỡng đã hiệu chỉnh ở FMR 0,1% cho từng mô hình, seed 42–45 và từng giao thức `main`, `five`, `reserve`.
- Dùng `numpy.random.default_rng` seed 7821 cho hiệu chỉnh và 7822 cho kiểm tra. Hoán vị người, lấy số lớn nhất chia hết cho 16, rồi hoán vị ảnh riêng từng người. Giữ cùng lô, thứ tự ảnh và cặp giữa các seed, nhánh. Có 992, 2.000 và 2.000 người mỗi phía.
- Lần lượt giữ ngoài mỗi cặp vị trí không thứ tự của mọi người trong lô. Tính lại đồ thị từ phần còn lại, 8 ảnh mỗi người trên phần 4 và 3 ảnh ở hai nhóm năm ảnh. Mỗi cặp được chấm một lần. Cả hai ảnh đích đều vắng mặt trong đồ thị của lượt đó. Dùng kernel và phép đi bước bốn FP64 như phép đổi ảnh. Chỉ dùng ảnh hỗ trợ có nhãn để phân tích ngoại tuyến. Mô hình xác minh vẫn chấm cosine một ảnh mỗi phía.
- Đối chứng hình học gồm 1 trừ cosine trung bình, 1 trừ cosine nhỏ nhất, 1 trừ trung vị và độ lệch chuẩn cosine ngoài đường chéo. Bổ sung trung bình và độ lệch chuẩn của $\log p_i$ ở bước một, trung bình $-\log m_{i4}$ và trung bình xác suất từng rời lớp có điều kiện trên điểm cuối đúng người. Mô hình đầy đủ thêm $\log(\operatorname{mean}_i C_{i4}+10^{-15})$. Báo riêng xếp hạng bằng KL và bằng 1 trừ cosine trung bình.
- Khớp logistic riêng theo giao thức và seed trên hiệu chỉnh, chuẩn hóa theo chính tập đó, chỉ dùng hiệu ứng tuyến tính. Phạt $\|\beta\|^2/2$ trên tổng âm log likelihood, không phạt hệ số chặn. AUROC dự báo lỗi tính riêng từng cặp vị trí, sau đó trung bình đều. Brier lấy trung bình bình phương sai lệch xác suất. So mô hình đầy đủ với đối chứng đã biết cả hình học và rò xác suất. Dịch vòng nhãn lỗi A0 một lô để kiểm tra âm.
- Trên tập hiệu chỉnh khớp ridge cùng mức phạt từ tám biến đối chứng tới log KL. Lấy phân vị 80% phần dư trên hiệu chỉnh, giữ ngưỡng khi chia nhóm kiểm tra. Đo chênh lệch TAR A5v2 trừ A3 của nhóm phần dư cao và hiệu của chênh lệch ấy với phần còn lại. Báo thêm cùng phép so với phân nhóm trực tiếp theo log KL. Các nhóm có thể khác nhau theo cặp và seed. Đo mức khác biệt hiệu quả khi huấn luyện toàn cục, chưa đánh giá huấn luyện chọn mẫu.
- Bootstrap 1.000 lần theo lô 16 người đã cố định trên kiểm tra, RNG 7823, chung cho mọi cặp vị trí, nhánh và seed. Lấy trung bình bốn seed trong từng lượt trước phân vị 2,5% và 97,5%. Khoảng có điều kiện theo mô hình, ngưỡng, tập hiệu chỉnh và cách ghép lô.

## Quyết định

1. Chỉ tiếp tục nhánh dự báo nếu thêm KL cải thiện AUROC ít nhất 0,01, cận dưới dương và giảm Brier trên phần 4 cùng ít nhất một nhóm năm ảnh.
2. Chỉ đề xuất thử huấn luyện chọn mẫu chi phí thấp nếu lợi ích A5v2 so với A3 trên nhóm phần dư cao ít nhất +0,30 điểm TAR, cận dưới dương và tương tác cao trừ còn lại có cận dưới dương trên phần 4 cùng ít nhất một nhóm năm ảnh.

Đây là các tiêu chí sàng lọc của nghiên cứu này. Nếu cả hai đều không qua, dừng đầu tư huấn luyện theo độ lớn KL trong thiết kế này. Kết quả âm không loại trừ mọi cách dùng diffusion hay teacher độc lập.
