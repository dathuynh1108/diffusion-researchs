# Thử nghiệm CFP · Ảnh nghiêng giúp gì cho xác minh?

**Hai ảnh nghiêng của đúng người chỉ ra một hướng dịch chuyển hữu ích cho ảnh chính diện.** Tuy nhiên, khi chỉ có một ảnh đăng ký chính diện, các phương pháp đã thử chưa học được cách khai thác hướng đó để vượt cosine trên cả CNN và ViT ở cùng số lượt nhận nhầm. Khi được thu thêm hai ảnh thật, lợi ích rõ nhất đến từ tăng số ảnh đăng ký. Thay hai ảnh chính diện bổ sung bằng hai ảnh nghiêng chưa cải thiện nhất quán kết quả.

## Cách đọc số liệu

Theo [kế hoạch ban đầu](PILOT_PLAN.md) và [mã chọn ảnh](analysis/cfp.py), sau khi loại 26 người có vector trùng, 474 người được chia thành 100 để học, 204 để hiệu chỉnh ngưỡng và 170 để đánh giá. Ký hiệu F chỉ ảnh chính diện, P chỉ ảnh nghiêng. Bảng dưới dùng truy vấn nghiêng. Có 2.720 lượt cùng người và 459.680 lượt khác người. Ảnh và người lặp qua các lượt. Đây là giao thức riêng trên CFP.

**ROC** ghi số nhận đúng khi đặt ngưỡng ngay trên tập đánh giá để giữ 45 lượt nhận nhầm. **Chuyển ngưỡng** ghi số đúng / nhầm khi khóa ngưỡng riêng từng phương pháp từ tập hiệu chỉnh với FMR mục tiêu $10^{-4}$. Hai cách đo trả lời hai câu hỏi khác nhau về thứ hạng và khả năng dùng lại ngưỡng. Xem [quy tắc tính](analysis/benchmark.py), [phép thử thêm ảnh](results/v2/transfer.csv) và [mô hình gộp có học](results/screen/learn_fusion.csv).

| Ảnh đăng ký và phương pháp | CNN ROC | ViT ROC | CNN chuyển ngưỡng | ViT chuyển ngưỡng |
|---|---:|---:|---:|---:|
| 1F, cosine | 2.635 | 2.666 | 2.640 / 53 | 2.666 / 47 |
| 3F, trung bình chuẩn hóa | 2.670 | 2.689 | 2.672 / 64 | 2.689 / 36 |
| FPP, trung bình chuẩn hóa | 2.668 | 2.680 | 2.678 / 92 | 2.681 / 58 |
| 3F, học gộp theo góc | 2.671 | 2.690 | 2.672 / 60 | 2.688 / 22 |
| FPP, học gộp theo góc | 2.671 | 2.683 | 2.679 / 94 | 2.682 / 29 |

## Từ tín hiệu hình học đến quyết định

[Thí nghiệm hai ảnh](notes/cfp_core.md) đăng ký một ảnh thẳng và một ảnh nghiêng nên chỉ còn 2.040 lượt thật và 34 lỗi ở ROC. Cộng phần chiếu bình phương và trừ điểm đồng thuận giữa hai ảnh giúp thêm 2 lượt đúng trên CNN và hòa trên ViT so với tâm chuẩn hóa. Trong [nhóm đồng thuận thấp](results/v1/risk.csv), số lỗi lại tăng từ 8 lên 15 và từ 11 lên 22.

[Phép đo hướng cục bộ](analysis/witness.py) dùng 128 người có đủ hai ảnh mỗi phía quay, chia thành tám lô. Sau khi loại thành phần song song với hướng cập nhật A3 (loss khối lượng) của cả lô và chuẩn hóa lại độ lớn, kéo ảnh chính diện về hai ảnh nghiêng đúng người cho độ dốc biên cao hơn kéo về hai ảnh thẳng **0,1556 trên CNN và 0,1328 trên ViT**, nhất quán ở [cả tám lô](results/v2/witness.csv). Đích tráo người cho độ dốc âm. Phép đo cần ảnh bổ sung của chính người đang xét và chưa cập nhật tham số. [Phản biện về đầu tuyến tính chung](notes/critique.md) giải thích vì sao áp dụng cùng phép biến đổi lên cả hai phía có thể triệt tiêu một phần tác dụng.

Khi thực sự đăng ký FPP thay 3F, [biên trung bình tăng](notes/pose_transfer.md) nhưng ở 45 lỗi, CNN sửa 3 lượt và mất 5, ViT sửa 2 và mất 11. Trong [cả 16 lượt bị mất](results/v3/tail.csv), đúng người vẫn đứng đầu. Điểm cao hơn mọi đối thủ vẫn có thể thấp hơn ngưỡng xác minh. Xem [phân tích từng quyết định](notes/tail.md) và [thử nghiệm co phần dư theo đồng thuận](notes/policy.md).

## Những hướng học chưa vượt đối chứng

* [Thử nghiệm trên MPS](MPS_PLAN.md) giữ cố định bộ mã hóa, học ma trận chung và đầu phân loại. Trong [48 lượt học](results/mps/scores.csv), A5v2 thêm KL vào A3 nhưng tổng đúng và nhầm trùng A3 ở từng seed. [Can thiệp tăng độ lớn gradient](results/direction/scores.csv) làm thay đổi quyết định. Tại 45 lỗi, hướng 2P so với A3 mất trung bình 2 lượt đúng trên CNN và thêm 2 trên ViT. Xem [phân tích huấn luyện](notes/adapter.md) và [đối chứng tách tác dụng của KL](notes/causal.md).
* [Sàng lọc năm hướng](SCREEN.md) cho thấy với 1F, [teacher khác bộ mã hóa](results/screen/learn_teacher.csv) kém cosine 6 và 2 lượt đúng tại 45 lỗi. [Khuếch tán](results/screen/learn_diffusion.csv) kém 3 và hòa, cùng số đúng với đồ thị tráo. [Hồi quy tăng trọng số cặp dễ nhầm](notes/learn_cohort.md) đổi hệ số cosine từ dương sang âm, [nhận đúng 0/2.720](results/screen/learn_cohort.csv) trên cả hai. [Bảng đối chứng đầy đủ](notes/screen.md) tách từng cấu hình.

Các [phép thử bổ sung](POSTHOC.md) dùng lại người đã xem. Kết quả có giá trị chọn giả thuyết, chưa xác nhận hiệu quả trên tập độc lập. [Đổi kho](GALLERY.md)
