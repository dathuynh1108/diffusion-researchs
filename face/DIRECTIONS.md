# Trạng thái các hướng nghiên cứu xác minh khuôn mặt

**Ưu tiên một hướng chính và hai câu hỏi phụ.** Các khoảng trong ngoặc vuông là khoảng tin cậy 95%. Mục tiêu là cải thiện xác minh 1:1 trên người mới với embedding 512 chiều, mỗi ảnh qua encoder một lần, so cosine và không cần kho ảnh phụ. Cập nhật theo [kiểm tra phép trừ và phân chia dữ liệu](reports/digiface/transfer/centering/README.md). Các đề xuất kiểm tra tiếp theo là quyết định nghiên cứu, chưa phải kết quả.

## Đang mở

| Ưu tiên | Bằng chứng đã có | Câu hỏi còn phải trả lời |
|---|---|---|
| **1. Hiệu chỉnh biến thiên nội danh tính có chọn lọc** | [Trừ phần embedding dự đoán từ trung bình kênh](reports/digiface/transfer/README.md) hơn WCCN cùng 30 ảnh học mỗi người **+1,80 điểm log-TAR** [0,54 đến 2,95] trên MUCT, **+1,53** [0,28 đến 2,61] khi bỏ từng camera. Trên FEI là **−0,48** [−2,72 đến 1,28]. Sau khi loại các cặp mã nghi vấn, hiệu còn +1,70 và −0,70 điểm. Chưa đạt tiêu chí hai bộ. | Khi thay đổi điều kiện chụp, phần biến thiên nào giúp xếp cặp thật trên các cặp giả sát ngưỡng? Cần lặp trên dữ liệu thật có phiên chụp độc lập, đối chiếu WCCN và đầu kênh hiện tại với cùng ảnh, cùng encoder và cùng ngân sách nhận nhầm. |
| **2. Người dễ nhầm có lặp lại qua lần chụp khác?** | [Trên MUCT](reports/digiface/pose/README.md), tỷ lệ dự đoán đúng người khác đứng đầu ở đợt sau là 10,30% khi giữ cặp camera, 7,62% khi đổi cả hai, 0,99% khi đổi người truy vấn. Đây là xếp hạng trên danh sách cố định. | Dùng ảnh độc lập để kiểm tra liệu thông tin về biến thiên có dự báo nhầm lẫn tốt hơn cosine giữa các tâm người. Tâm năm ảnh đã đạt 11,78% khi giữ cặp camera. Chỉ mở nhánh loss nếu vượt đối chứng này. |
| **3. Ảnh mới của cùng người khi học quan hệ** | [Đổi nguồn ảnh dương](reports/digiface/quality/EVIDENCE.md) tăng 0,152 điểm log-TAR trên tập DigiFace mới. Chọn cặp khó so với dùng toàn bộ cặp dương chỉ hơn 0,023 điểm, khoảng 95% chứa 0. | Hoán đổi tập ảnh học backbone và tập ảnh học quan hệ, giữ người và tổng số ảnh cố định. Phân biệt tác dụng của ảnh mới với tác dụng của cách tính loss. |

Nhánh 2 kiểm tra cơ chế của nhánh 1. Nhánh 3 là phương án dự phòng về cách học. Chưa có phương pháp nào đạt đủ bằng chứng để tuyên bố tăng chất lượng trên nhiều miền.

## Đã có ích, giữ làm đối chứng hoặc phép đo

- **ArcFace A0, WCCN và đầu kênh 30 ảnh** là mốc so sánh. Với [50 ảnh cho cả hai đầu](reports/digiface/transfer/five/effects.csv), chênh lệch log-TAR trên MUCT là +1,09 điểm, khoảng 95% từ −0,24 đến +2,20. Tăng riêng đầu kênh từ 30 lên 50 ảnh chỉ thêm 0,09 điểm.
- **[Graph512](reports/digiface/camera/width/README.md)** hơn ArcFace gốc 0,547 và 0,405 điểm log-TAR trên hai phần DigiFace. [Chuyển thẳng sang MUCT](reports/digiface/camera/README.md) cho TAR 20,362% so với 20,688% của gốc. Giữ để so hình học lân cận trên dữ liệu tổng hợp.
- **[Điểm cặp thật và đuôi điểm cặp giả](reports/digiface/transfer/tail/README.md)** giải thích kết quả ở cùng số nhận nhầm. Đầu kênh nhận đúng thêm trung bình 63,5 cặp trên MUCT và mất 15 trên FEI. Khi [giữ lại từng camera](reports/digiface/transfer/muct/scores.csv), FMR giảm từ 0,1541% xuống 0,1333%, vẫn vượt đích 0,1%. Luôn đọc cả ROC và kết quả chuyển ngưỡng.
- **[Đồng thuận ảnh lật](reports/digiface/quality/README.md)** và [ensemble](reports/digiface/quality/EVIDENCE.md) hữu ích để kiểm tra phân bổ lỗi. Trên DigiFace năm ảnh, bản điều chỉnh không giới hạn tăng 1,067 điểm log-TAR nhưng FMR nhóm cả hai ảnh ít đồng thuận tăng từ 0,0751% lên 0,3657%.

## Đã đóng cho mục tiêu hiện tại

| Nhánh | Lý do dừng |
|---|---|
| [Giữ nguyên mọi tâm bằng ràng buộc tuyến tính chung](reports/digiface/transfer/centering/README.md) | Khi ma trận tâm có hạng 512, điều kiện $CB=0$ buộc $B=0$. Quan sát đủ hạng trên 640 mã DigiFace ở cả bốn seed. Trên validation FEI đã loại mã nghi vấn, giảm mất phương sai giữa tâm từ 13,02% xuống 3,67% vẫn cho log-TAR 84,03%, dưới WCCN 84,79%. |
| [Cộng lại 10% phần dự đoán](reports/digiface/transfer/centering/addback/summary.csv) | Trên mười lượt chia tập phát triển, cộng vào vector cho −0,163 điểm MUCT và +0,103 FEI. Trộn 10% cosine của phần dự đoán kém đầu kênh cả mười lượt ở mỗi bộ. Dừng hai cấu hình này. |
| [A7, tăng số bước](reports/digiface/pose/TEACHER.md), [tăng KL hoặc đổi lịch A5v2](reports/digiface/activation/README.md) | Sau 77 epoch, Cut tương ứng A7 kém SupCon 0,303 và 0,100 điểm TAR trên hai tập. Bật A5v2 muộn không qua tiêu chí trên ba tập. [KL cao](reports/digiface/risk/README.md) chưa dự báo ổn định cặp nào hưởng lợi. |
| [Trọng số positive](reports/digiface/positive77/README.md), [chọn cặp bằng H3](reviews/transfer/short/README.md), [giảm phương sai điểm âm](reports/digiface/pose/README.md) | Cả bốn cách đặt trọng số dương không qua kiểm tra 77 epoch. H3 đối xứng hòa chọn đều và centroid ở cùng số nhận nhầm. Loss phương sai giảm phương sai học nhưng tăng cosine âm trung bình. |
| [Đường cong pose và thêm bước diffusion](reviews/manifold/README.md) | Thứ tự góc nhìn có tín hiệu. Chưa vượt ổn định trung bình chuẩn hóa khi dùng cùng ảnh. Không suy từ hình học lặp lại sang tăng xác minh. |
| Lật ảnh như đóng góp riêng, khử pose hay ánh sáng đồng loạt | [Lật chưa vượt rõ zoom](reports/digiface/pose/README.md). [Giảm hơn 80% dịch chuyển chung](reports/digiface/transfer/variation/README.md) trên cả MUCT và FEI vẫn đi kèm kết quả xác minh trái chiều. [Làm tối có kiểm soát](reports/digiface/transfer/README.md) chưa cô lập được tác dụng riêng của độ sáng. |
| [Nén xuống 128 chiều](reports/digiface/camera/width/README.md), [suy luận với kho tham chiếu](reviews/routing/README.md), [điều chỉnh điểm từ nhiều ảnh đăng ký](reviews/robust/README.md) | Ngoài mục tiêu 512 chiều, một ảnh mỗi phía. Một số kết quả có lợi trong đúng giao thức đó. |

Quyết định dừng chỉ áp dụng cho cấu hình và mục tiêu đã nêu. Chỉ xem xét lại khi có bằng chứng mới giải quyết đúng lý do dừng. Các thí nghiệm thay seed, số ảnh, camera, loss của encoder hay mức sáng của cùng một đầu được tính là kiểm tra độ bền của nhánh đó.
