# Giá trị của tín hiệu teacher trong xác minh khuôn mặt bằng một ảnh

**Kết quả chính.** Với teacher đồ thị dựng từ cùng embedding, tín hiệu khớp quan hệ giữa các ảnh cùng người suy giảm mạnh trên tập học. Gradient vẫn khác đáng kể khi phần này chỉ còn khoảng 1% loss phụ. Từ cùng checkpoint ở epoch 30, giữ phần khớp này trong 47 epoch tiếp theo tăng TAR trung bình **0,163 điểm phần trăm** ở tập chính và **0,020 điểm** ở nhóm danh tính mới. Mức tăng nhỏ, chưa ổn định theo seed. Cả lịch A5v2 chưa vượt ArcFace. Thử nghiệm sửa đường quay về ảnh gốc cũng chưa vượt đích đều.

[Đồ thị theo epoch](MECHANISM.md) · [Hiệu ứng khi đổi loss](contrasts.png) · [Phép chiếu 128 chiều](COMPACT.md)

**Câu hỏi nghiên cứu.** Khi teacher và student cùng dùng embedding hiện tại, việc buộc student khớp quan hệ giữa từng ảnh cùng người còn giúp xác minh bao nhiêu, sau khi đã tối ưu xác suất đi đúng người? Xét cả quỹ đạo học và kết quả trên danh tính chưa từng dùng để cập nhật trọng số. Mỗi lần xác minh chỉ cần một encoder và cosine của hai ảnh. Đồ thị, nhãn và đầu phân loại chỉ dùng lúc học hoặc phân tích.

[Khoảng trống nghiên cứu](../../../reviews/teacher_study/notes/image_prior.md) · [Lệnh tái lập](../../../IMAGE_STATUS.md) · [Nghiên cứu nén trên CFP](../../../reviews/teacher_study/SINGLE.md)

## Thiết kế và mức bằng chứng

| Thử nghiệm | Thời điểm khóa thiết kế | Câu hỏi |
|---|---|---|
| [Năm nhánh chính](https://github.com/dathuynh1108/diffusion-researchs/blob/a4b8e96/face/IMAGE_PLAN.md) | Trước huấn luyện | Sau khi loại đường chéo, chia đều phần quay về có vượt ArcFace, Cut và SupCon không? |
| [Can thiệp từ epoch 31](https://github.com/dathuynh1108/diffusion-researchs/blob/0446c7b/face/IMAGE_LATE_PLAN.md) | Đã xem development của A0, trước khi huấn luyện A5v2 | Giữ cùng lịch sử 30 epoch, tắt riêng KL hoặc tắt toàn bộ loss phụ thay đổi kết quả ra sao? |
| [Nhóm năm ảnh](https://github.com/dathuynh1108/diffusion-researchs/blob/10b004c/face/IMAGE_FIVE_PLAN.md) | Đã xem development A0 và Move, trước khi chấm hai tập | Kết quả có lặp lại trên các danh tính khác và ít biến thiên phụ kiện hơn không? |
| [Đầu chiếu 128 chiều](https://github.com/dathuynh1108/diffusion-researchs/blob/f542ffe/face/IMAGE_COMPACT_PLAN.md) | Trong lúc học A0, trước checkpoint cuối | Có tái hiện hiệu ứng từng quan sát trên đặc trưng ViT khi dùng CNN mới không? |

iResNet-18 học từ đầu trên 1.400 danh tính × 32 ảnh thuộc phần 1 [DigiFace-1M](https://github.com/microsoft/DigiFace1M). Mỗi seed 42–45 có hai epoch ArcFace chung trước khi tách nhánh. Mỗi epoch dùng 150 lô × 16 người × 8 ảnh. RGB 112 × 112, lật ngang khi học. ArcFace scale 64, margin 0,5. Cùng SGD, lịch cosine 77 epoch, phép lấy lô và lật ảnh. Loss phụ tăng dần ở epoch 3–4 đến hệ số 0,05. Dùng đúng epoch 77, không chọn theo điểm cuối. Tập phát triển 300 người chỉ dùng theo dõi.

| Giao thức | Người hiệu chỉnh / kiểm tra | Cặp thật mỗi tập | Cặp giả mỗi tập | Phạm vi |
|---|---:|---:|---:|---|
| Chính, phần 4 | 1.000 / 1.000 | 45.000 | 49.950.000 | 10 ảnh/người, bốn khối phụ kiện. Nhóm ID từng có trong [E1–E2](../../../CONNECTIVITY.md). |
| Lặp, nhóm năm ảnh | 2.000 / 2.000 | 20.000 | 49.975.000 | 5 ảnh/người, một bộ phụ kiện. ID tách khỏi phần 4 và pilot. |

Tất cả cặp không thứ tự trong mỗi tập được chấm bằng cosine. Ngưỡng riêng cho từng mô hình lấy từ tập hiệu chỉnh tại FMR mục tiêu 0,1%. Điểm phải lớn hơn ngưỡng. TAR là tỷ lệ nhận đúng cặp cùng người. FMR là tỷ lệ chấp nhận nhầm cặp khác người. Báo thêm TAR khớp ngân sách lỗi trực tiếp trên ROC kiểm tra để đo thứ hạng. Ngưỡng của ROC không dùng để triển khai.

Mỗi khoảng 95% lấy từ 1.000 lần lấy mẫu lại theo người, hiệu chỉnh và kiểm tra độc lập, tính lại ngưỡng từng lần. Cùng trọng số cho mọi mô hình và hai đầu cặp giả. Trung bình hiệu ghép qua bốn seed trong từng lượt trước khi lấy phân vị. Khoảng này **có điều kiện trên bốn seed**. Số cặp không phải số quan sát độc lập. Các tập đều là ảnh tổng hợp, không đủ để kết luận hiệu quả trên người thật.

## 1. Phân phối lại phần quay về

Teacher chỉ nối ảnh cùng người, không tự nối ở bước một. Sau nhiều bước vẫn có thể quay lại ảnh gốc. Với từng độ sâu 2, 3, 4, **Cut** loại đường chéo và chia lại hàng. **Move** chia đều xác suất trên đường chéo cho bảy ảnh khác cùng người. **U** là SupCon, đích đều trên bảy ảnh đó. Cả ba dạy một student một bước. **A5v2** giữ cơ chế gốc khớp phân phối cùng số bước, 1–4. **A0** chỉ học ArcFace.

| Nhánh | TAR chính | FMR thực | TAR cùng số lỗi | TAR năm ảnh | FMR thực | TAR cùng số lỗi |
|---|---:|---:|---:|---:|---:|---:|
| A0 | 85,964% | 0,10189% | 85,884% | 95,723% | 0,09530% | 95,815% |
| Move | 86,170% | 0,10178% | 86,095% | 95,786% | 0,09548% | 95,859% |
| U | 86,214% | 0,10042% | 86,201% | 95,790% | 0,09596% | 95,860% |
| Cut | 85,912% | 0,10086% | 85,879% | 95,690% | 0,09509% | 95,800% |
| A5v2 | 85,947% | 0,10183% | 85,864% | 95,650% | 0,09518% | 95,716% |

**Move không đạt tiêu chí chính.** Chênh Move trừ A0 ở phần 4 là **+0,206 điểm phần trăm** [+0,002, +0,402]. Theo seed là −0,304, +0,178, +0,404 và +0,544. Dấu dương ở ba seed và chênh ROC +0,211 điểm đều đạt, nhưng ước lượng dưới biên 0,30 đã đặt trước. Cận dưới gần 0. Trên nhóm năm ảnh, chênh còn **+0,064** [−0,088, +0,214], hai seed dương. Không gộp hai tập.

Theo thứ tự đã khóa, dừng kết luận xác nhận ở phép so A0. Các so sánh sau mang tính mô tả. Move hơn Cut +0,258 điểm [+0,055, +0,431] trên phần 4 và +0,096 điểm [−0,056, +0,216] trên nhóm năm ảnh. So với U, Move chênh −0,044 [−0,243, +0,124] và −0,004 [−0,158, +0,140] điểm. **Chưa có ưu thế của quan hệ nhiều bước so với chia đều cho các ảnh cùng người.** Ngay cả U trừ A0 cũng giảm từ +0,250 xuống +0,068 điểm khi đổi tập.

[Từng seed phần 4](main/metrics.csv) · [Chênh lệch](main/contrasts.csv) · [Kiểm tra tiêu chí](main/decisions.csv) · [Số cặp](main/counts.csv) · [Từng seed năm ảnh](five/metrics.csv) · [Chênh lệch](five/contrasts.csv) · [Kiểm tra tiêu chí](five/decisions.csv) · [Số cặp](five/counts.csv)

## 2. Giá trị riêng của teacher sau 30 epoch

Tại mỗi seed, tách ba nhánh từ **cùng checkpoint A5v2 ở cuối epoch 30**. Giữ cả momentum, lịch học, lô và phép lật. Từ epoch 31 đến 77, A5v2 giữ cả hai thành phần. A3 chỉ khuyến khích xác suất đi đúng danh tính. Nhánh **tắt** bỏ cả hai, chỉ dùng ArcFace. Trong thư mục `late/` nhánh tắt mang mã A0, khác A0 của bảng trên. Chạy lại epoch 31 với A5v2 gốc trước khi tách cho sai lệch tuyệt đối bằng 0 trên 26 chỉ số ở cả bốn seed, không tính thời gian và bộ nhớ.

| Nhánh từ epoch 31 | TAR chính | FMR thực | TAR cùng số lỗi | TAR năm ảnh | FMR thực | TAR cùng số lỗi |
|---|---:|---:|---:|---:|---:|---:|
| A5v2 | 85,947% | 0,10183% | 85,864% | 95,650% | 0,09518% | 95,716% |
| A3 | 85,784% | 0,10121% | 85,740% | 95,630% | 0,09540% | 95,719% |
| Tắt | 85,716% | 0,10129% | 85,663% | 95,560% | 0,09497% | 95,659% |

Chênh lệch sau đây tính bằng điểm phần trăm. Tiêu chí đặt trước yêu cầu khoảng 95% của chênh TAR sau hiệu chỉnh nằm trọn trong (−0,30, +0,30) và ước lượng điểm trên ROC cũng ở trong biên. Biên này là lựa chọn thực nghiệm của nghiên cứu ở FMR mục tiêu 0,1%, không phải chuẩn ngành.

| Phép so | Phần 4 [95%] | ROC | Năm ảnh [95%] | ROC |
|---|---:|---:|---:|---:|
| A5v2 − A3, giữ KL trong lớp | **+0,163** [+0,027, +0,293] | +0,124 | **+0,020** [−0,089, +0,116] | −0,0025 |
| A3 − tắt, giữ xác suất về đúng người | +0,068 [−0,072, +0,201] | +0,077 | +0,070 [−0,054, +0,179] | +0,060 |
| A5v2 − tắt, giữ toàn bộ loss phụ | +0,231 [+0,110, +0,370] | +0,201 | +0,090 [−0,030, +0,180] | +0,058 |

**Giữ KL có lợi nhỏ trên phần 4.** Sau hiệu chỉnh, chênh lệch tương ứng trung bình 73,25 cặp thật được nhận thêm trên 45.000 cặp mỗi seed. Ở cùng 49.950 lượt nhận nhầm trên tập kiểm tra, còn 56 cặp. Trên nhóm năm ảnh, các số tương ứng là 4 và −0,5 cặp trên 20.000. Hiệu ứng dương chưa lặp lại rõ ràng. Theo 1.000 lượt lấy mẫu đã khóa, cả hai khoảng của A5v2 trừ A3 đều trong biên. Phép so tắt **toàn bộ** loss còn chưa phân giải trên phần 4.

![Chênh TAR và khoảng ghép theo danh tính tại 1.000 lượt lấy mẫu đã khóa](contrasts.png)

Ở FMR mục tiêu **0,01%**, giữ KL cho +0,088 điểm [−0,146, +0,317] trên phần 4 và −0,155 điểm [−0,355, +0,056] trên nhóm năm ảnh. Khi khớp số lỗi, chênh lệch lần lượt −0,112 và −0,066 điểm. Kết quả ở 0,1% chưa cho phép suy rộng sang ngưỡng nghiêm ngặt hơn.

[Từng seed phần 4](main/late/metrics.csv) · [Chênh lệch](main/late/contrasts.csv) · [Quyết định](main/late/decisions.csv) · [Số cặp](main/late/counts.csv) · [Từng seed năm ảnh](five/late/metrics.csv) · [Chênh lệch](five/late/contrasts.csv) · [Quyết định](five/late/decisions.csv) · [Số cặp](five/late/counts.csv)

### Độ nhạy của kết luận trong biên

Cận trên 0,29335 chỉ cách biên 0,00665 điểm. Vì vậy đã kiểm tra thêm **sau khi xem số liệu**, giữ nguyên mô hình, ngưỡng mục tiêu và dữ liệu. Tăng lên 10.000 lượt lấy mẫu lại, trong đó 1.000 lượt đầu tái lập đúng các khoảng đã công bố ở trên. Phép kiểm tra này giảm dao động số học của ước lượng phân vị, không bổ sung danh tính hay seed huấn luyện.

| Kiểm tra A5v2 − A3 | Phần 4 | Năm ảnh |
|---|---:|---:|
| Điểm theo seed 42, 43, 44, 45 | +0,382 / +0,236 / −0,127 / +0,160 | −0,135 / +0,020 / +0,110 / +0,085 |
| Khoảng 95% với 10.000 lượt theo người | **[+0,039, +0,302]** | [−0,090, +0,115] |
| Phạm vi trung bình khi lần lượt bỏ một seed | +0,090 đến +0,259 | −0,010 đến +0,072 |
| Khoảng mô tả nếu lấy mẫu lại cả người và cặp seed | [−0,092, +0,432] | [−0,165, +0,180] |

Cận trên phần 4 vượt nhẹ biên khi tăng số lượt. Bỏ seed 44 thì cận trên đạt +0,431 điểm. Chỉ có bốn cặp seed nên kết quả lấy mẫu lại cả seed cũng chỉ là kiểm tra độ nhạy. **Chưa đủ cơ sở xem hai lịch học tương đương ổn định**. Trên nhóm năm ảnh, ước lượng nhỏ hơn và ít nhạy với các phép kiểm tra này. Không thể quy chênh lệch hai tập riêng cho phụ kiện vì cả danh tính và điều kiện ảnh cùng thay đổi.

[Độ nhạy phần 4](main/late/sensitivity.csv) · [Độ nhạy năm ảnh](five/late/sensitivity.csv) · [Mã tính](../../../studies/image_sensitivity.py)

## 3. Vì sao giữ teacher muộn có thể có lợi mà học cả lịch vẫn không hơn ArcFace?

Đối chiếu bổ sung sau khi xem kết quả, dùng cùng người và lượt lấy mẫu lại. Lấy **ArcFace suốt 77 epoch** làm mốc chung cho mọi lịch. Hai epoch đầu luôn học ArcFace.

| Lịch sau hai epoch đầu | Phần 4 [95%] | Năm ảnh [95%] |
|---|---:|---:|
| A5v2 đến hết 30, sau đó tắt | −0,248 [−0,444, −0,050] | −0,163 [−0,311, +0,004] |
| A5v2 đến hết 30, sau đó A3 | −0,180 [−0,380, +0,008] | −0,093 [−0,248, +0,066] |
| A5v2 đến hết 77 | −0,017 [−0,231, +0,182] | −0,073 [−0,238, +0,069] |

Trên phần 4, lịch tắt muộn thấp hơn ArcFace 0,248 điểm. Giữ A3 bù được 0,068 điểm và giữ thêm KL bù tiếp 0,163 điểm, còn chênh −0,017. Đó là phép cộng các hiệu trung bình trên cùng thước đo. Khoảng tin cậy được tính trực tiếp từ các hiệu ghép. Không cộng các cận.

Nghiên cứu này chưa có nhánh bắt đầu từ ArcFace ở epoch 30 rồi chỉ bật teacher trong 47 epoch cuối. [Thí nghiệm tiếp theo](../activation/README.md) đã bổ sung nhánh đó cùng đối chứng A3 và U. Chưa có bằng chứng nhất quán về tương tác với lịch sử tối ưu trên hai tập, hoặc lợi ích thực dụng khi bật muộn trên cả ba tập.

[Đối chiếu lịch phần 4](main/late/schedule.csv) · [Đối chiếu lịch năm ảnh](five/late/schedule.csv) · [Mã tính](../../../studies/image_schedule.py)

## 4. Đóng góp và giới hạn

**Đề tài đề xuất cho luận án** là *Định lượng giá trị của tín hiệu tự chưng cất qua đồ thị trong xác minh khuôn mặt một ảnh*. [Đối chiếu tài liệu](../../../reviews/teacher_study/notes/image_prior.md) cho thấy khuếch tán trong lô, dừng chưng cất và giám sát cặp dương đều đã có tiền lệ. Phần có thể bảo vệ ở đây là phép kiểm tra trên teacher dựng từ chính embedding hiện tại và nhãn, với ba mức bằng chứng.

1. **Cấu trúc.** [Phân rã KL](MECHANISM.md) cho thấy khớp trong lớp ở một bước bằng 0 theo định nghĩa. Ở nhiều bước, việc giữ xác suất đúng người và việc khớp ảnh nào trong người đó trở thành hai mục tiêu có thể tách riêng.
2. **Quá trình học.** Ở epoch 30, tỷ trọng KL có trọng số chỉ khoảng 1,05% nhưng độ lệch tương đối giữa hai gradient phụ vẫn 34,26%. Đến epoch 77 các số còn 0,00576% và 3,37%. Trên tập hiệu chỉnh, KL bước bốn lớn hơn nhiều so với tập học ở cùng chế độ đánh giá. Dữ liệu không cho thấy embedding suy biến hoàn toàn.
3. **Giá trị xác minh.** Từ cùng trạng thái tối ưu, giữ KL có tác dụng nhỏ và phụ thuộc nhóm kiểm tra. Quan sát một loss gần 0 trên ảnh đã học là chưa đủ để chọn thời điểm dừng. Cả [sửa đích huấn luyện](../../../studies/image_walk.py) và [sửa phép chiếu 128 chiều](COMPACT.md) đều chưa chứng minh lợi thế ổn định trước đối chứng đơn giản hơn.

**Quyết định mô hình.** Giữ ArcFace làm chuẩn cho xác minh một ảnh. U là đối chứng mạnh để đánh giá mọi đề xuất thay đổi đồ thị. Không có cơ sở từ các số đo này để tăng tiếp số bước, tăng hệ số KL, hoặc thay ArcFace bằng Move. Chưa đo tiết kiệm thời gian khi dừng KL. Bằng chứng hiện tại giới hạn ở iResNet-18, một bộ sinh ảnh tổng hợp, lịch 77 epoch và bốn seed.

[Kiểm tra mô hình trên phần 4](main/audit.csv) · [Nhánh muộn](main/late/audit.csv) · [Kiểm tra trên nhóm năm ảnh](five/audit.csv) · [Nhánh muộn](five/late/audit.csv) · [Các epoch chính](curves.csv) · [Các epoch sau khi đổi loss](late_curves.csv)
