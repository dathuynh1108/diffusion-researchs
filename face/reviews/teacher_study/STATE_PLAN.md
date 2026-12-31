# Kiểm tra chuyển miền đã khóa từ CFP sang LFW

Đã xem kết quả phát triển trên CFP và kiểm kê số ảnh, số người, vector lặp của LFW. Chưa chấm xác minh LFW trong nghiên cứu này khi chốt kế hoạch. Đây là cam kết trong kho mã. Không coi CFP là tập xác nhận. Không xem LFW là tập danh tính chắc chắn chưa xuất hiện trong CFP hay trong tiền huấn luyện.

## Mô hình và giả thuyết

Giả thuyết chính là so sánh **trạng thái ngoài kho và vùng tham chiếu cụ thể cùng lúc** sẽ giảm FMR khi chuyển miền từ CFP với mức giảm TAR nhỏ, so với điểm chéo dùng đúng cùng kho. Ảnh đầu vào chỉ cần embedding, không tra cứu tên, mã người, tư thế hoặc độ phủ khi suy luận.

Chọn `diffuse_bounded` theo kết quả phát triển CFP. Học từ hai kho nửa bù nhau. Điểm bằng logit điểm chéo trừ khoảng cách Euclid bình phương của hai vector đơn vị $(\sqrt{1-p},\sqrt{p}z)$, với $p$ là logistic chung hai vai trò từ cosine cao thứ hai, $z$ là ánh xạ qua một bước khuếch tán lười trên kho. Độ phạt thuộc $[0,2]$. So với `cross`, `cosine`, `only_f` (chỉ phía thứ hai), `binary`, `binary_bounded`, `hard`, `unconditional`, `center_bounded`, `overlap_bounded`, `degree_bounded`, `shuffled_bounded`, `direct_bounded` và các biến thể cùng mã nguồn. `degree_bounded` giữ nguyên chuẩn hóa bậc, loại bước lan truyền. `link_bounded` là đối chứng học gán ảnh có lựa chọn ngoài kho. Không chọn lại ứng viên từ LFW.

Dùng thứ tự 474 người sau [lọc và hoán vị](REPRODUCE.md). Chia liên tiếp 118/118/119/119 người học, thay thế lúc học, hiệu chỉnh, thay thế lúc hiệu chỉnh. Hai ảnh F cuối làm mốc, 4P so với 4F đầu. Ngưỡng cổng theo 1% đuôi trên của cosine hạng hai khi kho hoàn toàn ngoài tập. Khóa ngưỡng quyết định riêng cho từng phương pháp bằng ngưỡng nghiêm nhất qua bốn kho hiệu chỉnh đủ, hai nửa, ngoài tập. Dùng dấu `>` và hai đích FMR $10^{-3},10^{-4}$. Tất cả hệ số, cổng và ngưỡng trong [tệp mô hình](results/state/heads.json). Không cập nhật trên LFW.

## Giao thức LFW riêng

- Chỉ đọc bốn mảng số của các khối `paired`, dùng [bộ nạp](analysis/lfw_panel.py) seed 17341. Lấy toàn bộ 610 người có bốn vị trí, lấy 610 người khác từ 779 người có hai vị trí. Thứ tự người và vị trí xáo độc lập với giá trị embedding. Cùng hoán vị cho cả hai encoder. Không sử dụng nhãn góc.
- Mỗi lượt dùng một cặp vị trí $i<j$ trong bốn ảnh làm hai đầu, hai vị trí còn lại làm mốc. Lặp cả sáu cách, mỗi cặp thật xuất hiện đúng một lần trên mỗi mặt nạ. Với từng lượt, chấm toàn bộ ma trận 610 × 610. Không trộn kho giữa các lượt.
- **Chính** dùng cả hai mặt nạ nửa kho bù nhau, 305 người có cả hai mốc, còn lại thay bằng hai ảnh của người ngoài tương ứng. Gộp 12 ma trận khi tính ROC. Có 7.320 lượt thật và 4.457.880 lượt khác người. Mỗi cặp thật một lần có hỗ trợ và một lần thiếu. Kho luôn có 1.220 ảnh.
- **Độ nhạy** dùng kho phủ đủ và kho ngoài tập riêng rẽ. Kiểm tra trường hợp chỉ có một mốc đúng trong các kho nửa và đủ, giữ vị trí đầu còn lại sau hoán vị, thay vị trí thứ hai bằng ảnh người ngoài. Số ảnh không đổi, số người trong kho có thể thay đổi. Các phép thử phụ không thay thế phép chính nếu kết quả chính âm.

## Tiêu chí đọc kết quả

1. Chính là ngưỡng chuyển khóa ở $10^{-3}$ trên hai nửa gộp. So với `cross` ở ngưỡng riêng, cần **giảm ít nhất 20% số FA và giảm TAR không quá 0,30 điểm phần trăm** trên từng encoder để qua sàng lọc ứng dụng. Biên mô tả chọn từ phát triển CFP, tương ứng tối đa 21 lượt đúng ròng trên 7.320 lượt thật. Đây không phải cam kết vận hành. Báo khoảng 95% ghép cặp cho hai chênh lệch, chỉ coi có hỗ trợ thống kê cho giảm FMR và giữ TAR trong biên khi cận trên chênh FMR dưới 0 và cận dưới chênh TAR trên −0,30 điểm phần trăm. Không suy từ điểm ước lượng sang độ tin cậy của mức 20%.
2. Hậu kiểm bằng nhãn LFW ở cùng ngân sách FA và cùng số lượt đúng. Tại cùng TA, lấy số TA thực của `cross` ở ngưỡng chuyển, mỗi phương pháp chọn ngưỡng cao nhất còn nhận ít nhất từng ấy lượt. Dùng chung một ngưỡng trên các vòng trong một điều kiện. Báo hòa điểm. Chỉ kết luận cải thiện thứ hạng khi so cùng ngân sách có bằng chứng riêng. Ở $10^{-4}$ chỉ báo độ nhạy.
3. Phân tách FA khi không người nào, đúng một, hay cả hai người có mặt. Đếm lượt thật được sửa và bị mất. Tách tác dụng của trạng thái so `binary_bounded` và của lan truyền so `degree_bounded`, `overlap_bounded`, `shuffled_bounded`. Không quy lợi ích cho khuếch tán nếu đối chứng tĩnh hoặc tráo cho kết quả tương tự.
4. Dùng 1.000 lần bootstrap người ghép cặp, seed 17309. Trọng số người $w_i$ dùng chung các vai và vòng. Trọng số cặp khác người là $w_i w_j$ cho $i\ne j$. Giữ nguyên kho và mô hình, tính lại ngưỡng ROC và ngưỡng cùng TA ở mỗi lần lấy mẫu. Các khoảng phụ mang tính thăm dò. Chỉ xuất số liệu tổng hợp.
