# Kế hoạch kiểm tra teacher khi chỉ triển khai một phép chiếu

Đã khảo sát trên nhóm giữa của CFP, chưa chạy các phép so dưới đây trên nhóm cuối trong nhánh này. Những người này đã xuất hiện ở các phân tích trước. Đây là khóa thiết kế trước lần kiểm tra lại trong cùng nghiên cứu, không phải đăng ký trước trên dữ liệu hoàn toàn mới.

## Thiết kế

- Chỉ học trên LFW gồm các nhóm có 2, 3 hoặc 4 ảnh trong cache. Có 779, 291, 610 người tương ứng, tổng 4.871 ảnh. CNN và ViT độc lập, mỗi bên dùng một encoder đóng băng. Không dùng góc hay nhãn tư thế để học. CFP sau lọc trùng như `analysis/cfp.py` có 474 người theo thứ tự seed 70261. Dùng 158 người đầu để khóa ngưỡng, 158 người giữa cho phát triển, 158 người cuối để kiểm tra. Chưa loại trừ trùng danh tính giữa nguồn hoặc với pretraining.
- Trên mỗi nhóm CFP, xét 40 cách ghép một ảnh thẳng và một ảnh nghiêng, cùng thứ tự người. Có 6.320 cặp cùng người và 992.240 cặp khác người. Mỗi lượt chỉ chấm cosine giữa hai vector tính độc lập bằng cùng hàm. Không dùng mẫu tham chiếu, truy vấn khác hay thống kê của nhóm kiểm tra khi mã hóa.
- Đo TAR trung bình trên log FMR từ $10^{-4}$ đến $10^{-3}$ làm chỉ tiêu chính. Với từng cặp thật, gọi $p$ là tỷ lệ cặp giả có điểm lớn hơn hoặc bằng. Đóng góp là $-\log_{10}(\mathrm{clip}(1000p,0.1,1))$. Báo thêm TAR tại hai đầu, số đúng và số sai khi chuyển ngưỡng từ nhóm đầu. Loại hòa ở ngưỡng. Dùng 2.000 lần bootstrap ghép cặp theo người, seed 7513, tính lại ROC, trọng số cặp thật là $w_i$, cặp giả là $w_iw_j$ khi $i\ne j$. Khoảng percentile 95% có điều kiện trên mô hình đã học.

## Can thiệp và tiêu chí

Trong từng người, lấy softmax cosine ở nhiệt độ 0,07 sau loại đường chéo. Xét $A=P^2$ hoặc trung bình $P^1,\ldots,P^4$. So với cùng $A$ khi chuyển khối lượng quay lại $A_{ii}$ đều sang các ảnh còn lại cùng người. Không bỏ hàng kể cả khi $A_{ii}=1$. Với ma trận ảnh $X$ theo hàng, $T=X^\top X$, lấy $k$ vector riêng tổng quát lớn nhất của

$$
X^\top(A+A^\top)X/2,\quad (1-a)\mathrm{tr}(T)I/512+aT.
$$

Chuẩn hóa theo ma trận thứ hai rồi chuẩn hóa L2 từng đầu ra. Không trừ trung bình ở nhánh này. So $a=0$ với $a=\max(0,1-k/r)$, $r=\mathrm{tr}(T)^2/\mathrm{tr}(T^2)$. Quy tắc này là giả thuyết chọn từ phát triển, không có bảo đảm tối ưu. Mô hình ứng viên dùng trung bình 4 bước, chuyển khối lượng và hệ số theo hạng. Đánh giá mô hình sau chuyển trọng số sang float32.

1. **Chính** trên ViT, $k=128$, $a=0$, chuyển khối lượng ở bước hai có tăng chỉ tiêu chính không? Chỉ kết luận có tín hiệu nếu cận dưới dương.
2. **Cơ chế** xét cùng chênh lệch khi dùng hệ số theo hạng. Báo khoảng cho hiệu giữa hai chênh lệch. Kiểm tra thêm thay đổi đồng đều $A=(I+U)/2$ với $U$ đi đều sang ảnh khác, so với $U$. Tách riêng phép bỏ đường chéo rồi chia lại hàng, dùng $U$ nếu hàng rỗng.
3. **Ứng dụng** so ứng viên với nguyên bản 512 chiều, cắt tọa độ, chiếu ngẫu nhiên, PCA có và không trừ trung bình, làm trắng PCA, LDA điều chuẩn, trung bình theo người, $U$, một bước cosine, trung bình bốn bước với và không hiệu chỉnh, hệ số cố định 0,5. Đối chiếu thêm PLS, CCA và hồi quy hạng thấp dùng encoder thứ hai lúc học. Báo cả khi thua. Chỉ gán lợi ích cho nhiều bước nếu vượt cả một bước và $U$ cùng điều chuẩn.
4. **Độ nhạy** CNN và ViT, 64, 128, 256 chiều. Đây là các so sánh phụ, khoảng không hiệu chỉnh cho nhiều kiểm định. Kiểm tra lại bằng các lần lấy mẫu người huấn luyện nếu thấy tín hiệu chính. Không suy rộng trực tiếp sang huấn luyện toàn bộ backbone A5v2.

Chỉ công bố tổng hợp, mã và thông số tái lập. Giữ ma trận học được cục bộ. Không thuê GPU cho phép thử này.
