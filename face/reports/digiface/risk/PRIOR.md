# Khoảng trống thực nghiệm và quyết định về hướng nghiên cứu

## Các công trình gần nhất

Rà soát có mục tiêu trên bài báo toàn văn và hồ sơ arXiv. Các cụm truy vấn gồm *biometric zoo, predictability of subject difficulty, face recognizability, hard pairs, relation distillation* và *online batch diffusion*. Chọn theo sự gần nhau của câu hỏi, dữ liệu đầu vào và đại lượng đích. Phạm vi này chưa đủ để khẳng định quyền ưu tiên.

| Nguồn | Phần đã được nghiên cứu | Điểm cần kiểm tra thêm |
|---|---|---|
| [Teli và cộng sự, IJCB 2011, mục 4.2 và bảng 1](https://www.cs.colostate.edu/~draper/papers/teli_icb11.pdf#page=4) | Chia ảnh một người thành hai tập rời nhau. Dùng trung bình hoặc trung vị điểm cùng người để xem nhóm khó có ổn định qua lần chia. | So trực tiếp KL đa bước với thống kê cosine. Đích ở đây là quyết định bị từ chối trên từng cặp được giữ ngoài. |
| [CR-FIQA, Boutros và cộng sự](https://arxiv.org/abs/2112.06592) và [TransFIRA, Tu và cộng sự](https://arxiv.org/abs/2510.06353) | Ước lượng khả năng nhận diện hoặc chất lượng từng ảnh gắn với bộ mã hóa. | Đồ thị trong phép thử này cần nhãn của nhiều ảnh hỗ trợ. Không dùng ảnh đích làm đầu vào dự báo. Không xem đây là bộ đánh giá chất lượng một ảnh. |
| [Huang và cộng sự, ECCV 2020](https://arxiv.org/abs/2002.03662) | Chưng cất phân phối cho các mẫu khó trong nhận diện khuôn mặt. | Một nhóm có nhiều lỗi có thể chứa cả trường hợp được sửa lẫn trường hợp bị làm sai. Cần đo hiệu ròng. |
| [Huang và cộng sự, CVPR 2022, mục 3.1](https://openaccess.thecvf.com/content/CVPR2022/papers/Huang_Evaluation-Oriented_Knowledge_Distillation_for_Deep_Face_Recognition_CVPR_2022_paper.pdf#page=4) | Chọn các quan hệ trong lô gắn với chênh lệch TPR và FPR giữa teacher và student. | Ở đây teacher dùng chính embedding của student và nhãn. Cần tách tác dụng riêng của KL khỏi các phần mục tiêu còn lại. |
| [OBD-SD, Visual Intelligence 2024, mục 4.5](https://link.springer.com/article/10.1007/s44267-024-00051-0) | Tự chưng cất quan hệ qua khuếch tán trong lô và so sánh lịch thêm loss. | So sánh cặp nhánh cùng khởi điểm, giữ nguyên phần xác suất đi đúng người khi bỏ KL. |

## Luận điểm có thể bảo vệ

Xét một teacher xây từ cùng kernel với student bằng cách lọc cạnh khác người. Tách [hạng đúng danh tính và hạng khớp phân phối trong lớp](../../../reviews/teacher_study/notes/teacher.md). Đo xem hạng thứ hai thay đổi thế nào khi chỉ thay ảnh, sau đó thay riêng trọng số đi đúng người trong khi giữ hai phân phối có điều kiện cố định. Cuối cùng, kiểm tra liệu tín hiệu **trước can thiệp** có dự báo lợi ích **sau can thiệp** trên hai ảnh hoàn toàn khác.

Việc nối ba phép kiểm tra trên cùng họ mô hình giúp phân biệt độ nhạy của hàm mục tiêu, độ khó của ảnh và giá trị giám sát. Một đóng góp thực nghiệm có thể là chỉ ra điều kiện mà hai đại lượng sau tách rời nhau. Việc dùng khuếch tán, phát hiện người khó và thêm loss muộn đều có tiền lệ.

## Ranh giới suy luận

- Phần dư hồi quy chỉ loại quan hệ tuyến tính với tám biến đã định nghĩa. Không chứng minh độc lập thống kê.
- Nhóm rủi ro xác định ở cấp cặp. Một người có thể thuộc các nhóm khác nhau khi cặp được giữ ngoài thay đổi. Đây không phải kết luận về đặc tính cố hữu của người đó.
- Chỉ đo TAR ở ngưỡng toàn cục đã hiệu chỉnh. Không có kết quả về kiểm soát FMR riêng cho từng nhóm. Mỗi nhánh có một ngưỡng riêng.
- Các encoder được huấn luyện toàn cục trên cùng tập học. Kết quả đo lợi ích khác nhau trên các nhóm kiểm tra. Muốn phát biểu nhân quả về chọn mẫu huấn luyện cần thực sự thay đổi quy tắc lấy mẫu và đo lại.
- Mọi ảnh đều tổng hợp. Hai nhóm năm ảnh có người khác nhau nhưng cùng nguồn và cùng trọng số. Ảnh, số ảnh hỗ trợ và giao thức thay đổi đồng thời giữa phần 4 và hai nhóm này. Không thể gán khác biệt giữa các tập chỉ cho số ảnh.

[Kết quả thực nghiệm](README.md) · [Thiết kế gốc](../../../IMAGE_RISK_PLAN.md) · [Thay đổi xác suất chuyển tiếp](../../../IMAGE_RETENTION_PLAN.md)
