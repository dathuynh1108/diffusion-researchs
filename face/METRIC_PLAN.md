# Phép chiếu một ảnh từ đồ thị nội lớp

Khóa sau khi xem hai tập hiệu chỉnh cũ, trước khi chấm các đầu mới trên bất kỳ tập kiểm tra nào. Đã có kết quả A0 và PCA trên một số tập cũ. Phép thử chính dùng danh tính dự trữ của phần 5.

## Tín hiệu dùng để chọn

[Đo trước đây](reports/digiface/ATTRIBUTION.md#does-the-embedding-retain-within-person-block-structure) cho thấy ảnh cùng người vẫn phân nhóm trong embedding sau huấn luyện. [PCA 128](reports/digiface/image/COMPACT.md) giữ gần nguyên độ chính xác trên phần 4. Vì vậy thử giảm trọng số các hướng mà **trung bình lân cận** của cùng một người vẫn khác nhau.

Thăm dò với A0 seed 42, 43 chỉ đọc val phần 4 và val năm ảnh. Dùng log-TAR trên FMR từ 10⁻⁴ đến 10⁻³. Đã xem chuẩn hóa tổng, nội lớp, theo bốn khối chỉ số, khối ngẫu nhiên, trong khối, làm trơn nội lớp 1/2/4 bước, vài hỗn hợp và PCA. Mức co tương đối thử 0,1, một số đối chứng có thêm 0,25 hoặc 1. So với A0, scatter của các trung bình sau một bước ở 512 chiều tăng lần lượt 0,92 và 1,04 điểm trên phần 4, giảm 0,45 và 0,50 điểm trên nhóm năm ảnh. Tăng bước làm xấu kết quả. Thêm tám ảnh chưa học mỗi người để ước lượng scatter thông thường cũng không giải quyết được phần 4. Dừng các nhánh này.

Trộn 1/3 scatter sau một bước với 2/3 scatter nội lớp, kết hợp PCA 128 cho chênh lệch so A0 khoảng +0,60/+0,56 điểm trên phần 4 và +0,20/+0,08 điểm trên nhóm năm ảnh. Chọn một cấu hình đó để kiểm tra. Không đổi hệ số theo tập.

## Mô hình và đối chứng

- Bốn A0 iResNet-18 epoch 77 seed 42–45. Chỉ dùng 1.400 × 32 vector đơn vị của ảnh học không lật. Không dùng 8 ảnh mới trong mô hình. Khi xác minh chỉ cần một ảnh mỗi phía, một ma trận, một vector dịch chung và cosine.
- Với từng danh tính, X gồm 32 hàng. P là softmax cosine nội lớp, nhiệt độ 0,07, bỏ đường chéo. H trừ trung bình hàng trong một người. Tính W từ HX, G từ HPX bằng cách cộng tích chuyển vị nhân chính ma trận trên tất cả người. Ký hiệu N(S) = S / tr(S). Dùng S = (2 N(W) + N(G))/3. V là 128 trục PCA đầu của toàn bộ ảnh đã trừ tâm toàn cục m. Đầu chiếu là V [I + 0,1 × 512 Vᵀ S V]⁻¹ᐟ². Trừ m trước khi chiếu, chuẩn hóa L2 sau khi chiếu.
- Đối chứng chính gồm A0 gốc 512, PCA 128, WCCN 128 chỉ dùng N(W). Đối chứng cơ chế thay G bằng scatter khi chuyển đồ thị sang các hàng ngẫu nhiên trong cùng người (liên hợp P bởi cùng một hoán vị hàng và cột, RNG 881, hoán vị riêng từng người). Giữ mọi siêu tham số, bậc và trọng số cạnh theo hoán vị.
- Thăm dò thêm trọng số trực tiếp trên hiệu cặp với P và với softmax của cosine đổi dấu, trung bình bốn khối tên tệp, chỉ G, hỗn hợp 512. Đối chiếu U 512 đã học SupCon nếu có. Chênh lệch cùng và khác khối ở một ngưỡng chung giúp xác định tác dụng tập trung ở đâu. Khối chỉ số chưa phải nhãn phụ kiện đã kiểm chứng.

## Tiêu chí trước khi mở điểm

- Chính, DigiFace phần 5. Xáo 8.000–9.599 bằng Python Random(7820) lấy 1.000 người hiệu chỉnh, kiểm tra toàn bộ **400 người 9.600–9.999** nằm ngoài nghiên cứu routing. Mỗi người 10 ảnh, 3/3/2/2 theo bốn khối. Giao thức kiểm tra gồm 18.000 cặp thật và 7.980.000 cặp giả. Tập hiệu chỉnh có danh tính đã dùng trong nghiên cứu khác.
- Phụ, lặp lại trên phần 4, nhóm năm ảnh ban đầu và nhóm năm ảnh dự trữ theo các split cũ. Đây là những danh tính từng dùng để đo các phương pháp khác. Không dùng các tập này để đổi cấu hình.
- Chỉ tiêu chính là TAR tích phân đều theo log FMR từ 10⁻⁴ đến 10⁻³ trên ROC kiểm tra. Mỗi phương pháp có thêm TAR, FMR thực ở ngưỡng lấy từ val cho 10⁻³ và 10⁻⁴, cùng TAR khớp ngân sách tại hai điểm. Dùng tất cả cặp không thứ tự, tính trung bình bốn seed, 1.000 bootstrap ghép theo người, RNG 7811, hiệu chỉnh lại từng lượt. Báo khoảng đồng thời 95% dùng phân vị độ lệch tuyệt đối lớn nhất của bốn hiệu log-TAR chính (so A0, PCA, WCCN và đồ thị tráo) trên 400 người, có điều kiện trên bốn seed.
- Tiếp tục hướng nén nếu ở tập chính tăng ít nhất 0,30 điểm phần trăm log-TAR so với A0, cả bốn cận dưới đồng thời dương và cùng dấu trung bình trên phần 4. Kiểm tra riêng rủi ro đánh đổi trên nhóm năm ảnh. Chỉ coi mức giảm trên từng nhóm này được khống chế nếu cận dưới ghép 95% so với A0 lớn hơn −0,20 điểm. Các biên là lựa chọn nghiên cứu cho vòng này. Không kết luận vượt mọi cách học metric, không suy ra ưu thế của nhiều bước hay tác dụng trên ảnh thật.
