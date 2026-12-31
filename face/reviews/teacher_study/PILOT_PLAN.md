# Kế hoạch pilot được ghi trước khi tính điểm

Mốc tra cứu 31/12/2026 UTC. Mã nguồn đối chiếu 7741fb8. Đây là ghi chú cục bộ trước khi chấm, chưa đăng ký bên ngoài. Đã xem kích thước, trùng vector, phân bố góc ước lượng, số lượng ảnh và các báo cáo có sẵn. Đã biết kết quả CFP của repo và benchmark trước. Không dùng nhãn cá nhân ngoài ID số của bộ nghiên cứu. Chỉ đọc vector, góc ước lượng và chỉ số của cache CFP được cho phép. Chỉ ghi số tổng hợp. Không dùng LFW hoặc dữ liệu sản phẩm.

## H1. Khi nào D² có hại?

Kiểm chứng xem dấu của chênh lệch kỳ vọng D² giữa cặp đúng và sai ở lân cận ngưỡng S có dự đoán được dấu thay đổi TAR tại cùng số chấp nhận sai trên người khác. Không suy từ D² trung bình toàn miền. S = M − 0,1 C, F = S + D², theo đúng mã repo. Dùng dải ±0,01 ở tập hiệu chỉnh, so F, S + 0,5 D² và S + 0,1 D² với S trên tập đánh giá. Dải có dưới 20 mẫu mỗi phía chỉ có tính mô tả. Dấu đạo hàm cục bộ không bắt buộc dự báo đúng ở bước hữu hạn. Không điều chỉnh độ rộng dải dựa trên kết quả.

## H2. Thông tin hình học ngoài ba cosine

Thử trừ dịch chuyển theo góc ước lượng từ ảnh của các danh tính fit độc lập. So mean M, S, F, D² riêng, feature line, max, trọng số cố định 3 phần ảnh thẳng 1 phần nghiêng. So trừ trung bình chung, trừ riêng theo vai trò frontal/profile, trung bình theo ô yaw 15°, làm trơn bằng heat kernel thời gian 1 trên chuỗi ô yaw, cùng kernel trên đồ thị tráo vị trí, Gaussian một bước, và kiểm soát không dùng góc. Điểm sau phép trừ là M tính lại trên vector chuẩn hóa. Đối chiếu thêm F sau trừ trung bình theo vai trò. Giả thuyết đáng giữ về khuếch tán cần thắng M, trừ theo vai trò, làm trơn Euclid và đối chứng tráo ở cả hai encoder. Mục tiêu chính là probe nghiêng tại 10⁻⁴, probe thẳng và 10⁻³ là đối chứng. Kiểm tra số lần sửa đúng, làm sai, false accept (FA) và các nhóm C, không chọn siêu tham số theo test.

## Thiết kế

* CFP công khai, cache 2 encoder ký hiệu CNN và ViT. Theo metadata đi kèm lần lượt là ArcFace và LVFace-B. Chưa xác minh trọng số gốc hoặc trùng pretraining. Bỏ toàn bộ ID có vector trùng khớp trong bất kỳ encoder, từ 500 còn 474. Sắp theo ID và slot, hoán vị ID bằng NumPy default_rng(70261), lấy 100 fit / 204 hiệu chỉnh / 170 đánh giá. Các ảnh 1–10 thẳng, 11–14 nghiêng. Dùng 4 vòng, mỗi vòng lấy một ảnh thẳng và một nghiêng làm mẫu, mỗi vai trò có 3 probe khác ảnh. Đảo thứ tự riêng trong từng ID bằng cùng RNG. Mỗi ảnh profile làm mẫu một lần. Trong một vòng, cùng một probe không thể là mẫu. Có lặp lại người và ảnh qua vòng, đơn vị suy luận là ID.
* Với từng encoder, vai trò, phương pháp, gộp bốn vòng để tính ROC chẩn đoán tại floor(α × số cặp khác). Ngưỡng là điểm khác người đầu tiên bị loại, lấy dấu >. Tính thêm ngưỡng từ 204 ID hiệu chỉnh, giữ nguyên để kiểm tra trên 170 ID. Nếu ước lượng bất định, lấy mẫu lại cả ID ở cả hai phía có ghép phương pháp, loại bản sao cùng ID, báo khoảng điểm 95% thăm dò. Đây là giao thức riêng, không phải CFP-FP 7000 cặp hoặc lặp đúng các draw trên MobileFaceNet.
* H3 phụ. Trên tập cân đối hai ảnh ở mỗi dấu góc nghiêng, loại phần xuyên tâm tại ảnh thẳng, vận chuyển các tiếp tuyến tới cùng cực học từ tập fit. Tách phần chẵn và lẻ, so độ lặp lại giữa hai bộ ba khác ảnh với người khác, ảnh thẳng giả làm ảnh nghiêng và đảo dấu. Cùng người khác ảnh không đồng nghĩa với khác phiên máy ảnh.
* H4 phụ. Xếp hạng cặp kiểm tra trong hình chữ nhật gồm 102 hồ sơ hiệu chỉnh và 102 probe hiệu chỉnh khác người cộng thêm một cặp kiểm tra, mỗi ID có một vai trò. Kiểm tra quy tắc cực hạn ở 10⁻⁴, 10⁻³, khi thêm giới hạn một chấp nhận mỗi hàng/cột và khi không có giới hạn. So ngưỡng cố định cùng tập đối chứng. Không diễn giải bảo đảm biên như bảo đảm theo từng hồ sơ đã cố định hoặc khi dịch chuyển miền.

Các thử nghiệm mới sau khi đọc kết quả phải được ghi rõ là hậu kiểm. Phép tính trên CFP là pilot kiểm chứng cơ chế, mọi kết luận về cải thiện rộng hơn cần nguồn độc lập.

## Ghi chú trước lần tính điểm đầu tiên

Trong 100 ID fit có một ô yaw [15°, 30°) rỗng. Đối chứng bin thô dùng tâm của ô có dữ liệu gần nhất (hòa chọn chỉ số thấp). Kernel luôn lấy tổng vector chia tổng trọng số các ảnh sau làm trơn. Gaussian có phương sai 2 ô, cùng phương sai với bước nhiệt trên chuỗi vô hạn. Đồ thị tráo dùng seed 6621. Việc lọc trùng dùng cả hai encoder. Chia 5 nhóm C theo các mốc từ hiệu chỉnh.
