# Kiểm tra bổ sung về mức đồng thuận giữa các encoder

Chốt trước khi xem điểm test DigiFace của [nghiên cứu 512 chiều](QUALITY_PLAN.md). Đã xem validation trên phần 4 cân bằng và năm ảnh cũ. Các nhóm hiệu chỉnh và test dùng chung với nghiên cứu đó. Đây là một câu hỏi bổ sung, tách khỏi tiêu chí chính của loss.

Mỗi ảnh cho bốn vector đơn vị Graph512, từ các seed 42–45. Căn trực giao theo 44.800 hàng huấn luyện tương ứng về seed 42. Đặt $c_x=\sum_i z_{ix}R_i/4$ và $r_x=\|c_x\|_2$. Độ dài $r_x$ chỉ phụ thuộc các tích vô hướng giữa encoder của cùng một ảnh. Gọi $S$ là trung bình bốn cosine gốc, $C=c_x c_y^\top$ và $R=r_x r_y$.

1. Kiểm tra chính của nhánh này là log-TAR của $C/R$ so với $S$ trên 2.000 danh tính test mới. $C/R$ là cosine của hai vector 512 sau gộp. Kỳ vọng cận dưới 95% dương. Giữ cả 4 encoder khi so sánh. Dùng thêm A0 trước Graph, căn theo tâm lớp, bỏ căn, thêm loss sau từng Graph và đổi mốc lần lượt qua bốn seed. Báo chi phí suy luận.
2. Để tách cơ chế, so $C$ với $S$, $C/R$ với $C$, $S/R$ với $S$ và $C/R$ với $S/R$. Đo xem chia cho mức đồng thuận có tạo được phần lớn chênh lệch. Kiểm tra riêng $C/R^2$ so $C/R$. Đây là điểm tích vô hướng của $c_x/r_x^2$ và $c_y/r_y^2$, có thể vượt 1. Không cắt ngọn điểm ngoài miền cosine. Đã xem các số mũ 0, 0,5, 1, 1,5 và 2 ở validation khi hình thành giả thuyết. Kiểm tra âm bằng tráo ngẫu nhiên $r_x$ giữa các ảnh với seed 1541.
3. Báo khoảng bootstrap ghép cùng cấu hình lấy mẫu với nghiên cứu loss cho cùng người, thêm dải đồng thời cho năm hiệu cơ chế ở mục 2. Mỗi ensemble chỉ là một bộ cố định. Ghi cả FMR khi chuyển ngưỡng và hai panel cũ. Chỉ tiêu về cơ chế là phân rã số học, không giải thích nhân quả chất lượng ảnh.
4. Kiểm tra bổ sung trên CFP khi ghép đúng hàng LFW được, dùng CNN và ViT gốc, so $S$, $C/R$, $C/R^2$ với cấu hình cố định. Không gộp với DigiFace. Không suy diễn tính mới từ một phép căn trực giao hay trung bình đã có tiền lệ.
