# Cấu trúc lân cận nội lớp và thành phần cặp trong xác minh khuôn mặt

**Đủ bằng chứng cho một nghiên cứu thực nghiệm về nén embedding và điều kiện áp dụng trên DigiFace.** Với cùng backbone, cùng 128 chiều và cùng mức co, phép chiếu dùng trung bình lân cận có trọng số tốt hơn WCCN trên cặp khác khối số tệp, kém hơn trên cặp cùng khối. Kết quả lặp ở hai nhóm người, kể cả khi mỗi ảnh đóng góp cùng tỷ trọng vào hai nhóm cặp. Trên phần 5, trọng số mềm còn tăng **0,165 điểm phần trăm** log-TAR so với trung bình đều trên số láng giềng được chọn bằng tập hiệu chỉnh. **Chưa có căn cứ khuyến nghị dùng đầu chiếu này trên ảnh thật.**

[Thiết kế phần 4](https://github.com/dathuynh1108/diffusion-researchs/blob/39d5f8d/face/BALANCED_PLAN.md) · [Thiết kế phần 5](https://github.com/dathuynh1108/diffusion-researchs/blob/7d13492/face/NEIGHBOR_PLAN.md) · [Thiết kế MUCT](https://github.com/dathuynh1108/diffusion-researchs/blob/d31896d/face/CAMERA_PLAN.md) · [Mã và tái lập](REPRODUCE.md) · [Đối chiếu nghiên cứu liên quan](PRIOR.md)

## 1. Câu hỏi và đóng góp

Khi nén một ảnh khuôn mặt từ 512 xuống 128 chiều, liệu phân tán giữa các trung bình lân cận của cùng một người có bổ sung thông tin ngoài hiệp phương sai nội lớp thông thường? Trong trường hợp nào chất lượng xác minh tăng hoặc giảm?

1. **Cơ chế.** [Phân rã loss](../image/MECHANISM.md) cho thấy teacher cứng được tính từ cùng embedding với student rồi loại các cạnh sai người. Ở một bước, phân phối có điều kiện trong lớp bằng nhau theo định nghĩa. Ở nhiều bước, tỷ trọng KL có điều kiện sau nhân 10 xuống dưới 1% từ epoch 32 khi gộp bốn seed, còn 0,00576% ở epoch 77. Xác suất đi bốn bước kết thúc sai người của student vẫn là 14,94%. Đây là dấu hiệu tín hiệu phụ suy yếu. Chưa thấy bằng chứng tất cả embedding co về một điểm hay hai phân phối đầy đủ trùng nhau.
2. **Mô hình.** Dùng cấu trúc lân cận để ước lượng hướng biến thiên cần giảm trọng số sau khi huấn luyện ArcFace. Mỗi ảnh chỉ qua encoder, phép chiếu cố định, chuẩn hóa L2 và so cosine. Không cần kho ảnh, nhãn khối hay nhãn danh tính lúc xác minh. Kích thước vector FP32 giảm từ 2.048 còn 512 byte. Chi phí backbone không giảm.
3. **Phép thử có kiểm soát.** Giữ nguyên từng ảnh, tần suất tương đối của ảnh ở hai nhóm, danh tính, cặp giả và ngưỡng mỗi mô hình. Thay đổi tỷ lệ hai loại cặp thật. Kiểm tra khả năng lặp lại trên nhóm người khác và phân biệt tác động của trọng số mềm với tác động của việc lấy trung bình.

## 2. Phép chiếu và đối chứng

Bốn bộ trọng số iResNet-18 ArcFace A0, seed 42–45, cùng lịch 77 epoch. Chỉ dùng 44.800 ảnh học, 32 ảnh mỗi người, để fit các đầu chiếu. Với ma trận hàng embedding đơn vị $X_c$ của người $c$, đặt $P_c$ bằng softmax từng hàng của cosine chia cho 0,07 sau khi loại chính ảnh đang xét. $H$ trừ trung bình theo hàng ảnh, $N(A)=A/\mathrm{tr}(A)$.

$$
W=\sum_c (HX_c)^\top(HX_c),\quad
G=\sum_c (HP_cX_c)^\top(HP_cX_c),\quad
S=\frac{2N(W)+N(G)}{3}.
$$

Trong [mã học phép chiếu](../../../studies/metric_head.py), $V$ gồm 128 trục PCA đầu và $\mu$ là trung bình toàn bộ ảnh học. Đầu ra là

$$
z(x)=\mathrm{norm}_2\!\left((x-\mu)V(I+0.1\cdot512\,V^\top SV)^{-1/2}\right).
$$

WCCN trong báo cáo này là biến thể có điều chuẩn trên cùng PCA, thay $S$ bằng $N(W)$. Đối chứng $k$ láng giềng chỉ thay $P_c$ bằng trọng số đều trên $k$ ảnh gần nhất khác ảnh mốc. Khi $k=31$, $HP_cX_c=-HX_c/31$, nên thu lại WCCN sau chuẩn hóa vết. Đây cũng là kiểm thử số. Phép lấy trung bình dùng một bước. Các đối chứng thay phương, hoán vị và giới hạn lân cận nằm trong [nghiên cứu nén gốc](../metric/README.md).

## 3. Thiết kế và chỉ tiêu

Hai phần DigiFace không trùng danh tính với nhau hoặc với tập học. Mỗi phần có 1.000 người hiệu chỉnh và 1.000 người kiểm tra, mỗi người tám ảnh rút từ bốn khối chỉ số tệp, hai ảnh mỗi khối. Bỏ toàn bộ ảnh đã dùng trong mẫu 10 ảnh của nghiên cứu nén tương ứng. Phần 4 dùng lại danh tính cũ. Phần 5 có 400 người từng kiểm tra nén và 600 người khác. Đây là phép lặp trên ảnh khác và hai nhóm danh tính tách nhau. Các nghiên cứu trước đã sử dụng một phần dữ liệu này.

Mỗi tập có 4.000 cặp thật cùng khối và 24.000 cặp thật khác khối. Một ảnh có một bạn ghép cùng khối và sáu bạn ghép khác khối, do đó tần suất sau chuẩn hóa bằng nhau. Có 31.968.000 cặp giả không thứ tự. [DigiFace-1M](https://github.com/microsoft/DigiFace1M) mô tả bốn bộ phụ kiện, mỗi bộ 18 ảnh. Chưa xác minh các khối chỉ số liên tiếp tương ứng một-một với các bộ đó. Không quy nguyên nhân cho phụ kiện, góc mặt hoặc camera.

- **Log-TAR** là trung bình tỷ lệ chấp nhận cặp thật theo log FMR trên ROC từ 0,01% đến 0,1%. Hai nhóm dùng chung phân phối điểm giả của từng mô hình. Đây là chỉ tiêu chính trên DigiFace.
- **TAR vận hành** dùng ngưỡng riêng mỗi mô hình, lấy từ cặp giả hiệu chỉnh ở FMR mục tiêu 0,1%, chấp nhận nếu lớn hơn ngưỡng. Báo FMR thực trên test. Đây là chỉ tiêu chính trên MUCT.
- Bootstrap ghép theo danh tính, lấy mẫu hiệu chỉnh và kiểm tra độc lập, trọng số cặp giả bằng tích số lần lấy hai người khác nhau. Trung bình bốn seed trước khi tính khoảng trong mỗi lượt. Khoảng có điều kiện trên các bộ trọng số đã học và lựa chọn từ tập hiệu chỉnh. Phần 4 dùng 1.000 lượt, phần 5 và MUCT 2.000 lượt. Đơn vị chênh lệch là điểm phần trăm.

## 4. Kết quả trên ảnh tổng hợp

| Dữ liệu | Log-TAR đồ thị | WCCN | Hiệu cùng khối | Hiệu khác khối | Hiệu chung |
|---|---:|---:|---:|---:|---:|
| [Phần 4](part4/contrasts.csv) | 80,163% | 79,678% | −0,226 [−0,361, −0,092] | +0,604 [+0,470, +0,739] | +0,486 |
| [Phần 5](part5/contrasts.csv) | 81,294% | 80,824% | −0,166 [−0,294, −0,038] | +0,576 [+0,449, +0,704] | +0,470 |

Dải 95% đồng thời cho hai hiệu trong từng phần. Cả bốn seed đều cho hai dấu trên ở cả hai phần. Chênh lệch giữa hai hiệu lần lượt là +0,831 và +0,743 điểm. Phần 4 đạt tiêu chí chính. Trên phần 5, đây là phân tích phụ đã định trước. Tỷ trọng tự nhiên của cặp khác khối là $24/28=6/7$.

**Đối chứng mạnh hơn.** Phần 4 cho +0,606 điểm so với A0 gốc 512, +1,494 so LDA1 và +0,170 so trung bình đều 7 láng giềng. Dải đồng thời cho ba hiệu lần lượt là [+0,268, +0,944], [+1,156, +1,832] và [−0,168, +0,508]. Phép thử thứ ba chưa đủ để kết luận. Thay trung bình cục bộ bằng phần dư quanh trung bình trong cùng công thức cũng cho điểm thấp hơn, chênh +0,569 với trọng số đều và +0,539 với trọng số mềm.

Trước khi tính điểm phần 5, chốt một so sánh chính với số láng giềng được chọn từ [tập hiệu chỉnh](part5/validation.csv). Log-TAR trung bình của $k=1,3,7,15,31$ lần lượt bằng 80,0673%, 80,2097%, 80,3379%, 80,3386% và 80,0342%. Hai lựa chọn 7 và 15 gần như hòa. Chọn 15 theo quy tắc đã định. Trên test, đồ thị đạt **81,294% so với 81,130%**, tăng **0,165 [+0,114, +0,217]**, cả bốn seed cùng dấu. Hiệu trên cặp cùng khối −0,085 và khác khối +0,206. Khoảng không bao gồm bất định do chọn lại $k$ trên một mẫu hiệu chỉnh mới.

| Tập và phương pháp | TAR tại ngưỡng đã chuyển | FMR thực |
|---|---:|---:|
| [Phần 4](part4/points.csv) · Gốc 512 | 85,357% | 0,10143% |
| Phần 4 · WCCN | 85,473% | 0,10027% |
| Phần 4 · Đồ thị | 85,987% | 0,10071% |
| [Phần 5](part5/points.csv) · WCCN | 86,176% | 0,09758% |
| Phần 5 · 15 láng giềng | 86,458% | 0,09729% |
| Phần 5 · Đồ thị | 86,625% | 0,09732% |

Trên phần 5, mức tăng vận hành so với 15 láng giềng tương đương khoảng 47 cặp thật được nhận đúng thêm trên 28.000 cặp, trung bình bốn seed. Độ lớn nhỏ hơn kết quả khi so với WCCN. FMR thực có chênh lệch nhỏ, nên kết luận chính dùng log-TAR ở cùng ngân sách lỗi.

![TAR vận hành của đồ thị trừ WCCN theo tỷ trọng cặp khác khối và theo camera](composition.png)

[Giữ đủ 512 chiều và kiểm tra từng cặp sau khi nén](width/README.md). Graph 512 tăng 0,547 và 0,405 điểm log-TAR so với gốc ở hai phần. Graph 128 tăng thêm 0,059 và 0,055 điểm. Vẫn có cặp nhận đúng ở 512 chiều bị từ chối tại 128 chiều.

## 5. Có thể dự báo lúc nào nên dùng đồ thị?

Đặt $p$ là tỷ lệ cặp thật khác khối. Nếu giữ cố định phân phối điểm giả và phân phối bên trong mỗi nhóm thật, chênh lệch log-TAR ở thành phần mới bằng

$$
\Delta(p)=(1-p)\Delta_{\mathrm{cùng}}+p\Delta_{\mathrm{khác}}.
$$

Điều này đúng cho từng ngưỡng và sau tích phân trên log FMR. Chỉ cần biết tỷ trọng mục tiêu để so hai đầu chiếu đã fit. Không cần suy ra loại của từng cặp ở thời điểm xác minh. Đổi phân phối cặp giả hoặc thay đổi độ khó bên trong từng nhóm sẽ làm mất điều kiện của phép tính.

| Điểm đổi dấu log-TAR | Ước lượng từ hiệu chỉnh | Quan sát trên test | Vùng test còn tương thích với hiệu bằng 0 |
|---|---:|---:|---:|
| [Phần 4](part4/crossings.csv) | 18,5% | 27,2% | 11,0% đến 43,4% |
| [Phần 5](part5/crossings.csv) | 25,2% | 22,4% | 5,2% đến 39,6% |

Dải đồng thời hai đầu dùng phân vị 95% của sai lệch tuyệt đối lớn nhất quanh hiệu quan sát. Do tuyến tính, cùng bán kính này bao phủ cả đoạn. Lấy những $p$ mà dải chứa 0 để mô tả bất định của điểm cắt. Hai vùng rộng, không đủ độ chính xác để dùng 25% làm ngưỡng triển khai.

Quy tắc chọn đồ thị khi hiệu từ val dương, ngược lại chọn WCCN. Ở [phần 4](part4/decisions.csv) và [phần 5](part5/decisions.csv), quy tắc đều chọn đúng phương pháp có điểm cao hơn tại 0%, 50%, 75%, 6/7 và 100%. Tại 25%, chọn sai ở cả hai tập theo hai hướng ngược nhau, thiệt 0,019 điểm mỗi tập sau làm tròn. Sáu tỷ trọng là các cách lấy trọng số trên cùng hai hiệu, không phải sáu thử nghiệm độc lập.

**Kiểm tra độ nhạy với WCCN trên phần 4.** Chọn riêng cường độ co của WCCN trên [chín mức](part4/wccn_val.csv), gồm PCA và làm trắng đầy đủ. Với tỷ lệ tự nhiên, chọn 0,01. [Hiệu chung](part4/wccn_test.csv) vẫn +0,476 [+0,360, +0,588]. Nếu giữ 0,01 khi chỉ xét cùng khối, hiệu là +0,055 [−0,011, +0,124]. Dấu âm không bền với mọi mức co.

Khi cho WCCN biết tỷ trọng mục tiêu và [chọn lại mức co trên val cho từng tỷ trọng](part4/adaptive.csv), kết quả như sau. Đây là kiểm tra bổ sung sau khi thấy độ nhạy của WCCN. Dải đồng thời chỉ áp dụng cho sáu tỷ trọng.

| Tỷ trọng khác khối | Mức co WCCN | Đồ thị trừ WCCN | Dải đồng thời 95% |
|---:|---:|---:|---:|
| 0% | 0,30 | −0,335 | [−0,468, −0,202] |
| 25% | 0,10 | −0,019 | [−0,152, +0,114] |
| 50% | 0,10 | +0,189 | [+0,056, +0,322] |
| 75% | 0,03 | +0,386 | [+0,253, +0,520] |
| 6/7 | 0,01 | +0,476 | [+0,343, +0,609] |
| 100% | 0,01 | +0,546 | [+0,413, +0,679] |

## 6. Kiểm định trên ảnh thật có nhãn camera

Theo [mô tả MUCT](https://www.milbo.org/muct/muct-details.html), mỗi người được chụp bằng năm camera và hai hoặc ba bộ ánh sáng. Từ 3.755 ảnh, giữ bộ ánh sáng đầu và cuối theo mã cho 276 người. [Cả 2.760 ảnh](metadata.json) qua bước phát hiện. Chia ngẫu nhiên 138 người hiệu chỉnh và 138 người kiểm tra. Với mỗi người, đối chiếu năm camera bên thứ nhất với năm bên thứ hai. Có 690 cặp thật cùng camera và 2.760 cặp khác camera. Cả hai nhóm đều thay ánh sáng, giữ cùng tần suất biên của ảnh. Vị trí và thiết bị có thể thay đổi cùng góc nhìn.

| [A0 trên MUCT](a0/points.csv) | TAR đồ thị | TAR WCCN | Hiệu | Khoảng 95% từng hiệu |
|---|---:|---:|---:|---:|
| Cùng camera | 30,906% | 31,957% | −1,051 | [−1,739, −0,435] |
| Khác camera | 17,572% | 17,980% | −0,408 | [−0,797, −0,172] |
| Gộp | 20,239% | 20,775% | −0,536 | [−0,906, −0,275] |

[Hiệu khác trừ cùng](a0/contrasts.csv) bằng +0,643 [+0,009, +1,223] điểm. [Tăng lên 10.000 lượt](a0/precision.csv) cho [+0,018, +1,214]. Chỉ đạt tiêu chí về hướng tương tác. Dải đồng thời của hai hiệu là [−1,703, −0,399] và [−1,060, +0,245]. Cả hai ước lượng điểm đều âm. Khi tính ở ngân sách lỗi bằng nhau trên ROC riêng nhóm khác camera, hiệu vẫn −0,534 điểm. Không có bằng chứng đồ thị giúp xác minh khác camera.

FMR gộp của đồ thị và WCCN là 0,07088% và 0,07030%, thấp hơn mục tiêu hiệu chỉnh. TAR gộp của gốc 512 là 20,688%, của đồ thị đủ 512 là 20,362% và của LDA1 là 21,007%. A0 học trên ảnh tổng hợp có chất lượng thấp khi chuyển miền. Chưa thể tách hết ảnh hưởng của backbone, căn chỉnh và dữ liệu học.

Với [MobileFaceNet](mobile/points.csv), tất cả phương pháp nhận đúng 3.450/3.450 cặp thật ở ngưỡng hiệu chỉnh. FMR của đồ thị 0,06897%, WCCN 0,07067%. Log-TAR lần lượt 99,9917% và 99,9964%. [Chênh lệch](mobile/contrasts.csv) rất nhỏ ở vùng bão hòa. Phép thử này không chứng minh tương đương. Trên [CFP](../metric/README.md), nén 128 chiều còn gây suy giảm so với gốc ở cả hai encoder. MUCT và CFP có giao thức khác nhau.

## 7. Quyết định cho luận án

**Đề tài đề xuất** *Ảnh hưởng của cấu trúc lân cận nội lớp đến xác minh khuôn mặt với embedding nén ở tỷ lệ nhận nhầm thấp*.

- **Giữ** mô hình một bước, đầu chiếu cố định, phép so sánh với WCCN và láng giềng đều đã hiệu chỉnh. Đóng góp thực nghiệm là chứng minh lợi ích phụ thuộc cách ghép cặp trên hai nhóm DigiFace, với phép kiểm soát tần suất ảnh và ngân sách lỗi, cùng kiểm tra chuyển miền có kết quả âm.
- **Dừng** tối ưu KL có điều kiện, lịch bật muộn, tăng số bước và phụ thuộc kho ảnh. Xem [loss theo epoch](../image/MECHANISM.md), [bật muộn](../activation/README.md), [dự báo lợi ích KL](../risk/README.md), [độ nhạy với ảnh tham chiếu](../../../reviews/distance/decisions/README.md) và [lựa chọn số bước](../metric/validation.csv). Dừng áp dụng trực tiếp đầu chiếu cho ảnh thật và mở rộng huấn luyện tốn phí theo cấu hình này.
- **Giới hạn** gồm chênh lệch nhỏ, bốn seed cùng kiến trúc, chỉ số khối chưa có nhãn nguyên nhân và chưa lặp lợi ích trên ảnh thật. Đề tài có cơ sở cho luận án thực nghiệm về cơ chế và điều kiện áp dụng. Nếu mục tiêu là cải thiện xác minh ảnh thật hoặc vượt hệ thống tốt nhất hiện hành, kết quả hiện có chưa đáp ứng.
