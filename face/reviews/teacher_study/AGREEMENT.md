# Khi chỉ một người có mặt trong kho, hai ảnh có thể là cùng người không?

Trong một kho cố định, nếu biết **chắc chắn** danh tính ở ảnh thứ nhất có mặt và danh tính ở ảnh thứ hai vắng mặt, cặp này phải khác người. Điều ngược lại sai. Hai người cùng có mặt hoặc cùng vắng mặt vẫn có thể khác nhau. Khó khăn là lúc xác minh không có nhãn để tra cứu trạng thái này.

**Kết quả đáng giữ.** Trên CFP khi kho phủ gần một nửa, cấu hình `cross_second` ở ngưỡng `worst_cal` nhắm FMR 0,1% giảm 42,1% số nhận nhầm với CNN và 50,1% với ViT so với cosine ở ngưỡng chuyển đã khóa. Tỷ lệ giảm tính trên tổng của 20 cấu hình mỗi encoder. Số lượt đúng trung bình tăng 0,1 trên 1.264, quá nhỏ để gọi là cải thiện TAR. Gần như toàn bộ mức giảm đến từ cặp chỉ có một người trong kho. Đổi đối chứng thành điểm chéo dùng cùng ảnh phụ thì trung bình mất 2,15 và 3,15 lượt đúng. Đây là một đánh đổi, không có bằng chứng thắng mọi đối chứng.

![Chênh số nhận nhầm theo tỷ lệ người có ảnh phụ, tách theo sự hiện diện thật trong kho](coverage.png)

Đường nối các trung bình quan sát, không phải đường dự báo. 0%, gần 25%, gần 50%, gần 75% và 100% lần lượt dùng 0, 20, 39 hoặc 40, 59 và 79 người trong 79. Mỗi loại kho có 10 lần phân vai, riêng 50% gộp hai nửa bù trong mỗi lần. Biểu đồ dùng [số đếm tại ngưỡng chuyển](results/gallery/agreement.csv), [thử thay độ phủ](results/gallery/paired.csv) và [mã vẽ](analysis/plot_coverage.py).

## 1. Teacher cho biết điều gì mà student chưa biết?

Ở [A5v2](README.md), nhãn chỉ xóa cạnh khác người trên ái lực của chính student. Ở đây supervision bổ sung là một biến có thể thay đổi khi giữ nguyên cặp đầu vào. Trong lúc học, nhãn thành viên kho cho biết mỗi ảnh có người tương ứng trong tập tham chiếu hay không. Tạo hai kho bù nhau, cho mỗi người một lượt có và một lượt vắng. Khi suy luận, student thấy hai ảnh và kho **không gắn nhãn**, chỉ cần embedding. Nó không nhận cờ hiện diện, mã người, encoder kia hay tỷ lệ phủ thực. Không thể bỏ kho khỏi đầu vào rồi đòi dự báo đúng trạng thái ở cả hai lần. Đây là học có giám sát phụ với đích từ nhãn, khác với chưng cất từ một mạng teacher lớn. Phép thử xác định giá trị của thông tin trước khi quyết định có nên học encoder đắt hơn.

Học logistic riêng cho ảnh nghiêng và ảnh chính diện từ cosine cao thứ hai với kho. Gọi hai đầu ra là $p,q$. Nếu hai đầu ra là hậu nghiệm đúng và mỗi trạng thái có xác suất ban đầu 1/2, dưới mô hình có điều kiện độc lập và quan sát chỉ phụ thuộc trạng thái, số hạng dưới đây so giả thuyết chung một trạng thái với hai trạng thái được lấy độc lập.

$$
A(p,q)=\log\{2[pq+(1-p)(1-q)]\}.
$$

Nếu một đầu không cung cấp thông tin ($p=1/2$), số hạng bằng 0. Đồng thuận làm tăng điểm kể cả khi hai người đều có vẻ vắng. Hai dự đoán mạnh ngược nhau làm giảm điểm. Giá trị bị chặn trên bởi $\log 2$ và có thể rất âm. Trên ảnh thật, điểm trực tiếp và xác suất hiện diện phụ thuộc cùng embedding. Công thức không bảo đảm xác suất xác minh đã được hiệu chỉnh. Tiền nghiệm 1/2 cũng không khớp mọi kho. [Tiền lệ công thức](notes/agreement_prior.md) gồm Kong và Schoenebeck, Breuel và Kumar. Không nhận biểu thức này là mới.

Gọi $u',v'$ là ảnh đã gộp tâm lân cận khi đủ hỗ trợ theo [giao thức điểm chéo](GALLERY.md). Mô hình `cross_second` cộng $A$ vào logit một biến của $(u^\top v'+{u'}^\top v)/2$. Đầu ra dùng chung một ngưỡng. Hệ số chuẩn hóa và logit được học riêng trong tập học. Cổng để tính điểm chéo lúc fit dùng kho ngoài của tập học. Khi hiệu chỉnh và đánh giá, cổng được đặt lại trên kho ngoài của tập hiệu chỉnh. [Mã](analysis/agreement.py) có thêm đối chứng tráo nhãn hiện diện theo người, cosine gốc cộng $A$, hiệu của cosine hạng 2 và 7, tương tác phi tuyến đơn giản, và chỉ báo thật có ghi rõ `oracle`. Oracle dùng cờ hiện diện thật để loại cặp trái trạng thái, chỉ là đối chứng cho quy tắc này.

## 2. Đối chiếu cùng cặp ở ngưỡng đã khóa

[Kế hoạch](AGREEMENT_PLAN.md) dùng lại [phép chia theo người của thử nghiệm bỏ người](MASK_PLAN.md). Sáu khối rời nhau, mỗi khối 79 người, tách học, hiệu chỉnh và đánh giá, mỗi phần có thêm người ngoài để thay thế. Mỗi kho có 474 ảnh chính diện. Mỗi cấu hình có 1.264 lượt thật, 98.592 lượt khác người, trong đó 49.920 lượt chỉ có một người trong kho ở mỗi nửa. Mỗi encoder có 20 cấu hình nửa kho. Mười lần phân vai dùng lại danh tính và ảnh. Đây là độ nhạy trên cùng benchmark đã được xem nhiều lần.

Với mỗi phương pháp, lấy ngưỡng nghiêm ngặt nhất trong bốn ngưỡng trên tập hiệu chỉnh ở FMR mục tiêu $10^{-3}$, rồi khóa trước khi chấm. Bảng ghi **TA / FA / FA₁** trung bình từng cấu hình, FA₁ là phần FA có đúng một người trong kho. Đơn vị là lượt, không phải người. Số FA mục tiêu theo kích thước tập là 98, chuyển ngưỡng sang người mới không bảo đảm đạt 98.

| Phương pháp | CNN | ViT |
|---|---:|---:|
| Cosine | 1.241,90 / 123,40 / 63,30 | 1.240,90 / 92,10 / 48,30 |
| Chỉ bổ sung phía đăng ký F | 1.245,00 / 118,15 / 62,00 | 1.244,30 / 88,80 / 51,75 |
| Điểm chéo | 1.244,15 / 119,00 / 62,15 | 1.244,15 / 87,10 / 47,00 |
| Điểm chéo + trạng thái tráo | 1.244,05 / 110,60 / 53,20 | 1.244,00 / 78,60 / 37,10 |
| Cosine + hai thống kê, hiệu tuyệt đối và tích | 1.240,50 / 63,75 / 24,25 | 1.238,55 / 35,40 / 11,15 |
| **Điểm chéo + đồng thuận** | **1.242,00 / 71,50 / 12,00** | **1.241,00 / 45,95 / 3,55** |

So cosine, tổng FA giảm trong **20/20 cấu hình trên mỗi encoder**, giảm ít nhất 24 trên CNN và 23 trên ViT. TA thay đổi từ −7 đến +8 và −8 đến +5. Chỉ 8/20 và 7/20 cấu hình tăng TA đồng thời không tăng FA. Gộp cả 20 cấu hình mới đạt tiêu chí sàng lọc so cosine, chưa đạt so điểm chéo. Từng nửa cho chênh TA trái dấu với cosine, +0,6 và −0,4 trên CNN, −0,1 và +0,3 trên ViT. Đối chứng phi tuyến còn ít FA hơn nhưng giảm TA. Không thể chọn cách tốt nhất khi chưa định nghĩa chi phí hai loại lỗi.

### Phần giảm có phải do đặt ngưỡng khắt khe hơn?

[Phép thử hậu kiểm](analysis/rethreshold.py) cho từng đối chứng biết nhãn đánh giá để đặt lại ngưỡng tại đúng số FA thực tế của mô hình đã khóa trong cùng cấu hình. Mọi lượt đều khớp ngân sách. Con số dương dưới đây là số TA trung bình mô hình giữ thêm được.

| Đối chứng được đặt lại ngưỡng | CNN | ViT |
|---|---:|---:|
| Cosine | **+2,15** | **+2,65** |
| Chỉ bổ sung phía F | −0,85 | −0,55 |
| Điểm chéo | −0,75 | −1,05 |
| Điểm chéo + trạng thái tráo | −1,00 | −1,10 |
| Tương tác phi tuyến đơn giản | +0,95 | +1,75 |

So cosine, 14/20 và 15/20 cấu hình còn tăng TA. Tổ hợp ảnh phụ và cách chấm có giá trị phân biệt so với cosine. Lợi ích riêng của dự báo hiện diện nằm ở **loại lỗi thay đổi**, chưa có bằng chứng tăng khả năng xếp hạng so với điểm chéo. Có thể đối chiếu cả chiều ngược lại, khớp số TA, trong [1.440 dòng số đếm](results/gallery/rethreshold.csv) và [chênh lệch ghép cặp](results/gallery/paired.csv). Trong 40 cấu hình chính, đặt lại ngưỡng của chính ứng viên ở cùng FA giữ nguyên TA. Tại mức nghiêm ngặt hơn, ngưỡng chuyển có thể nằm giữa hai điểm khác người, cho phép nhận thêm cặp thật nếu được đặt lại bằng nhãn đánh giá.

**Đối chứng trực tiếp với lời giải thích do siết ngưỡng.** Khi khớp đúng tổng FA thực của ứng viên trong từng cấu hình, số FA một phía của điểm chéo vẫn là 36,45 và 25,60, so với 12,00 và 3,55 của ứng viên. Đối chứng phi tuyến cho 26,60 và 13,75. Ở cả 40 cấu hình chính, số FA một phía của ứng viên thấp hơn từng đối chứng trong bảng. Đó là bằng chứng về khả năng thay đổi nhóm lỗi, không phải giảm tổng FA khi đã ép chúng bằng nhau. [Hai cột bổ sung trong bảng ghép](results/gallery/rethreshold.csv) cho phép kiểm tra ở cả ngân sách TA và FA.

### Lỗi đã chuyển sang đâu?

Tại ngưỡng chuyển, CNN giảm 51,90 FA, trong đó 51,30 từ nhóm một phía. ViT giảm 46,15 FA, trong đó 44,75 từ nhóm một phía. Tuy nhiên, nếu **cho cả hai phương pháp sử dụng hết 98 FA** trên ROC thì FA ở các nhóm còn lại buộc phải tăng. Trên CNN, số lỗi theo 0/1/2 người có mặt chuyển từ 23,55 / 50,90 / 23,55 thành 42,00 / 13,10 / 42,90. Trên ViT, từ cùng mốc thành 48,05 / 4,65 / 45,30. Số TA tăng 2,60 và 2,20 so cosine, giảm 0,10 và 1,30 so điểm chéo. Một tuyên bố về an toàn phải chỉ rõ ngưỡng và nhóm nào được bảo vệ.

## 3. Khi nào không dùng kết quả này?

* **Ngoài tỷ lệ đã học.** Giữ nguyên mô hình và ngưỡng, thử thêm 20 và 59 người trong kho. So cosine, FA giảm ở 10/10 lần cho từng mức và từng encoder, trung bình 42,2 và 33,8 trên CNN, 30,7 và 31,8 trên ViT. TA đổi 0 và +0,1 trên CNN, −0,5 và +0,6 trên ViT. Hai mức này giữ nguyên người, không tạo tập xác nhận mới. Khi độ phủ 0 hoặc 100%, không còn cặp trái trạng thái. Ở 100% CNN còn tăng trung bình 7 FA, tăng ở 8/10 lần.
* **Ngưỡng nghiêm hơn.** Tại $10^{-4}$ chỉ có 9 FA danh định ở hiệu chỉnh. Trên hai nửa, mô hình mất trung bình 3,55 và 35,90 TA so cosine, trường hợp xấu nhất −54 và −415. Ngưỡng rất nhạy với nhóm nhỏ cặp dễ nhầm. Không đề xuất dùng ở mức này.
* **Thiết lập khác.** Cần đánh giá riêng nếu kho không có khả năng trùng danh tính với cặp, nếu ảnh đến từ phiên khác, nếu số ảnh mỗi người không đều hoặc nếu kho là phần có nhãn của đăng ký. Chưa kiểm tra trùng người với pretraining. Gộp điểm theo tư thế cũng đang dùng vai trò F/P có sẵn. Mô hình này không áp dụng trực tiếp cho bài toán chỉ có hai ảnh và không có kho.

Một nghiên cứu xác nhận đáng làm là cố định danh tính và phiên chụp chưa thấy, đối chiếu mô hình với chỉ bổ sung phía F, điểm chéo, đối chứng phi tuyến, và ngưỡng cosine có cùng ngân sách. Đo FMR một phía và các nhóm còn lại, cùng mức giảm TAR lớn nhất chấp nhận được đặt trước. Nếu điểm chéo có ngưỡng tương ứng đạt cùng mức giảm một phía và cùng TAR thì giả thuyết về ích lợi riêng của supervision hiện diện thất bại.
