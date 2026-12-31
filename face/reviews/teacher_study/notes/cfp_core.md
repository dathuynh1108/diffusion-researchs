# CFP v1–v2 · Gộp hai ảnh và kiểm tra tín hiệu góc quay

**Kết quả chính.** Tư thế để lại tín hiệu lặp lại giữa những ảnh khác nhau của cùng người. Tín hiệu này giúp ghép đúng phía quay, nhưng chưa cho thấy lợi ích nhất quán khi xác minh ở mức nhận nhầm thấp. Với hai ảnh đăng ký, thay đổi đáng chú ý nhất của công thức $F$ là lỗi tập trung hơn vào những hồ sơ có hai ảnh ít giống nhau.

## 1. Hai ảnh đăng ký, một truy vấn

Theo [kế hoạch v1](../PILOT_PLAN.md) và [mã chia ảnh](../analysis/cfp.py), loại 26 trong 500 người có vector trùng ở ít nhất một bộ mã hóa. Dùng 100 người để ước lượng tâm, 204 để đặt ngưỡng và 170 để đánh giá. Mỗi vòng đăng ký một ảnh thẳng và một ảnh nghiêng, dùng ba ảnh nghiêng khác làm truy vấn. Bốn vòng cho 2.040 lượt cùng người và 344.760 lượt khác người, có lặp ảnh và người. Đây là giao thức riêng. Chưa xác minh trùng danh tính với dữ liệu huấn luyện trước.

Gọi $x,y$ là cosine của truy vấn với từng ảnh và $C$ là cosine giữa hai ảnh đăng ký. [Các điểm ở `cfp.py`, dòng 113–133](../analysis/cfp.py) đều có thể tính từ ba số này trước bước trừ tâm.

$$
M=\frac{x+y}{\sqrt{2+2C}},\qquad S=M-0{,}1C,\qquad
D^2=\frac{(x-y)^2}{2-2C},\qquad F=S+D^2.
$$

[Bảng điểm v1](../results/v1/scores.csv) tại $10^{-4}$. Cột chuyển ngưỡng ghi **nhận đúng / nhận nhầm** khi cố định ngưỡng từ 204 người. Cột ROC ghi số nhận đúng khi dùng nhãn đánh giá để giữ đúng 34 lượt nhận nhầm. Ngưỡng ROC chỉ dùng để chẩn đoán thứ hạng.

| Điểm | CNN chuyển | ViT chuyển | CNN ROC | ViT ROC |
|---|---:|---:|---:|---:|
| Tâm chuẩn hóa $M$ | 1.994 / 48 | 2.013 / 44 | 1.993 | 2.010 |
| $S$ | 1.998 / 54 | 2.013 / 49 | 1.991 | 2.008 |
| $F$ | 2.000 / 55 | 2.010 / 46 | 1.995 | 2.010 |
| $M+D^2$ | 1.997 / 49 | 2.012 / 41 | 1.995 | 2.011 |
| Trừ tâm theo vai trò thẳng hoặc nghiêng | 1.995 / 53 | 2.014 / 46 | 1.993 | 2.012 |
| Trừ tâm theo góc, kernel nhiệt | 1.995 / 55 | 2.014 / 49 | 1.992 | 2.009 |
| Trừ tâm theo góc, Gaussian | 1.995 / 52 | 2.014 / 49 | 1.992 | 2.009 |
| Kernel nhiệt trên thứ tự góc tráo | 1.996 / 47 | 2.013 / 44 | 1.994 | 2.008 |

**Hiệu ứng của $D^2$.** Ở 34 lỗi, thêm $D^2$ vào $S$ tăng 4 và 2 lượt đúng. So trực tiếp $F$ với $M$, chênh TAR theo điểm phần trăm chỉ còn +0,098 [−0,539, +0,490] và 0,000 [−0,294, +0,294]. Đây là [khoảng 95% thăm dò](../results/v1/intervals.csv) từ [2.000 lần lấy mẫu lại ghép theo người](../analysis/intervals.py). [Dải ±0,01 quanh ngưỡng $S$ hiệu chỉnh](../results/v1/bands.csv) chỉ có 7 cặp thật và 41 cặp khác người ở CNN, 4 và 66 ở ViT. Cả hai thiếu mức tối thiểu 20 mỗi phía đã đặt cho phép kiểm dấu tại ngưỡng. Với truy vấn thẳng, $M,S,F$ đều nhận đúng cả 2.040 lượt ở 34 lỗi.

**Khuếch tán theo góc.** Làm trơn tâm trên chuỗi 12 ô góc cách nhau 15° hòa Gaussian về số đúng và kém $M$ một lượt trên cả hai mô hình ở 34 lỗi. Tại 344 lỗi, cả ba cùng đạt 2.009 và 2.022. Chưa có bằng chứng rằng cấu trúc lân cận trên chuỗi góc giúp cải thiện thứ hạng.

## 2. Lỗi chuyển sang hồ sơ nào?

[Nhóm $C$ thấp](../results/v1/risk.csv) dùng mốc phân vị 20% từ tập hiệu chỉnh, chiếm 414/2.040 lượt hồ sơ ở CNN và 450/2.040 ở ViT. Khi giữ 34 lỗi, số lỗi trong nhóm theo thứ tự $M\to S\to F$ là **8 → 14 → 15** và **11 → 23 → 22**. Phần lớn thay đổi đã xuất hiện khi trừ $0{,}1C$. Với hai hồ sơ có cùng $M$, công thức này ưu tiên hồ sơ có $C$ thấp hơn.

Khi chuyển ngưỡng, tỷ trọng lỗi rơi vào nhóm tăng từ 13/48 lên 24/55 ở CNN và từ 13/44 lên 30/46 ở ViT. [Chênh tỷ trọng $F-M$](../results/v2/reallocation.csv) lần lượt là +16,55 [1,14, 35,04] và +35,67 [10,07, 72,91] điểm phần trăm. Ranh giới nhóm giữ cố định, có 1.996 và 1.989 lần lấy mẫu lại tính được tỷ trọng. Đây là tỷ trọng trong tổng lỗi, khác với xác suất nhận nhầm trong nhóm.

## 3. Tín hiệu góc quay có lặp lại và có giúp xác minh?

Trong 374 người ngoài tập học tâm, 130 người có hai ảnh nghiêng ở mỗi dấu yaw. [Phép đo tiếp tuyến](../analysis/geometry.py) chia thành hai bộ ba không trùng ảnh. Mỗi bộ có một ảnh thẳng làm mốc. Chiếu hai ảnh nghiêng lên không gian tiếp xúc, chuẩn hóa, vận chuyển về cùng cực rồi lấy nửa tổng (chẵn) và nửa hiệu (lẻ). Đo chênh tích vô hướng giữa cùng người và khác người, sau đó trừ kết quả khi thay ảnh nghiêng bằng ảnh thẳng.

| [Chênh sau đối chứng, khoảng 95%](../results/v1/geometry.csv) | CNN | ViT |
|---|---:|---:|
| Chẵn | 0,1234 [0,0958, 0,1502] | 0,0937 [0,0763, 0,1109] |
| Lẻ | 0,0325 [0,0217, 0,0434] | 0,0189 [0,0099, 0,0277] |

[Hậu kiểm v2](../POSTHOC.md) trên cùng người cho thấy phần lẻ vẫn dương [khi đổi mốc và giới hạn cả bốn góc trên 45° theo trị tuyệt đối](../results/v2/sensitivity.csv), còn 93 người. [Cosine cùng phía trừ đối phía](../results/v2/repeat.csv) trên cặp thật đạt +0,0421 [0,0310, 0,0533] và +0,0315 [0,0220, 0,0409]. Tỷ lệ ghép đúng thứ tự hai phía là 73,5% và 70,8%. Mỗi người chỉ có hai phép ghép phân biệt. Dấu yaw ước lượng, khả năng lật ảnh và ảnh cùng phiên chụp giới hạn diễn giải vật lý.

[Phép xác minh tương ứng](../results/v2/side.csv) có 1.040 lượt thật và 134.160 lượt khác người. Ở 13 lỗi, một ảnh thẳng cộng hai ảnh nghiêng đạt 1.020 và 1.030 lượt đúng. Nhân đôi trọng số ảnh nghiêng cùng phía đạt 1.022 và 1.030. [Ngưỡng chuyển](../analysis/side.py) chỉ dựa trên 7.936 lượt khác người, nên tại $10^{-4}$ ngưỡng là cực đại hiệu chỉnh. Số lỗi đánh giá lần lượt đổi từ 10 xuống 6 và từ 9 lên 14. Lợi ích ghép hướng chưa chuyển thành cải thiện xác minh nhất quán.

## 4. Giới hạn lỗi theo hồ sơ

[Hạng trên ma trận tăng cường](../results/v1/rectangle.csv) dùng 102 người mỗi phía, thêm một giao dịch thành $103\times103$. Ở $10^{-4}$ chỉ chọn tối đa một ô, nên trần một ô mỗi cột không tạo khác biệt. Tại $10^{-3}$, [giữ tối đa mười ô và chọn bù theo cực đại từng cột](../results/v2/caps.csv) với $M$ làm số đúng / sai đổi từ 2.009 / 379 thành 2.008 / 379 và từ 2.021 / 275 thành 2.020 / 273. [Mô phỏng có một cột lệch mạnh](../results/v2/stress.csv) tăng TAR từ 54,60% lên 78,68% khi chọn bù, còn khi không gây lệch thì giảm từ 81,65% xuống 81,15%. Đây là cơ chế có điều kiện. [Phân tích thay danh sách hiệu chuẩn](roster.md) giải thích vì sao một lần chia CFP chưa thể chứng nhận mức rủi ro vận hành.
