# Khi nào teacher đồ thị giúp xác minh khuôn mặt?

**[Cập nhật từ 28 encoder DigiFace học đủ 77 epoch](../../reports/digiface/image/README.md)** · [Đo lại tín hiệu theo epoch](../../reports/digiface/image/MECHANISM.md). Thử nghiệm mới đã tách riêng KL trong lớp sau 30 epoch chung. Phần dưới ghi lại đánh giá trước can thiệp trên ảnh.

**Tổng quan, kiểm tra mã và thí nghiệm bổ sung · 31/12/2026 UTC**

**Tín hiệu riêng của teacher A5v2 gần như biến mất cuối lịch, trong khi embedding vẫn phân biệt được người.** Nó chiếm 59,70% loss phụ ở epoch 3 và chỉ 0,00639% ở epoch 77. Với phép chuyển một bước, phần KL bên trong đúng lớp bằng 0 ngay từ đầu do cách dựng teacher. Với nhiều bước, quá trình học khiến hướng cập nhật ngày càng giống A3. Chưa thấy lợi ích xác minh ổn định trên người mới từ các cách khuếch đại tín hiệu này.

**[Hướng chính với một ảnh mỗi phía](SINGLE.md).** Teacher và đồ thị chỉ dùng lúc học. Với ViT 128 chiều, chuyển xác suất quay về sang các ảnh khác cùng người nâng TAR trung bình từ 91,79% lên 94,56% ở FMR 0,01–0,1%. Sau 6 epoch học đầu chiếu bằng A5v2, chênh lệch giữa hai khởi tạo còn +1,17 điểm. CNN không lặp lại kết quả này. Chuyển đều giữa các ảnh cùng người và LDA điều chuẩn vẫn cạnh tranh được. [Bảng số liệu](results/compact/) · [Mã xác minh không dùng kho](analysis/compact_head.py) · [Tái lập](REPRODUCE.md#compact)

**Nhánh cũ cần kho phụ khi suy luận.** Học độ tin cậy của lân cận khi kho phụ không có nhãn và chỉ phủ một phần danh tính. Ở ngưỡng khóa từ CFP, trên hai nửa LFW bù nhau, số nhận nhầm giảm 72,87% và 72,31% so với điểm chéo dùng cùng kho. Hai phương pháp cùng giữ 7.308/7.320 lượt đúng. Khi khớp số nhận nhầm, TAR trên LFW bằng nhau. Trên CFP chính diện–nghiêng, giữ độ tin cậy liên tục có lợi so với cắt cứng. Mã lân cận tĩnh cạnh tranh được với bản khuếch tán.

[**Mô hình, đối chứng và phạm vi đóng góp**](STATE.md) · [Hệ số đã khóa](results/state/heads.json) · [Chấm một cặp](REPRODUCE.md#state) · [Thử nghiệm nhị phân trước đó](AGREEMENT.md) · [Tổng quan bài báo](SOURCES.md) · [Kết quả huấn luyện thử](PILOT.md)

## 1. Phạm vi và cách đọc bằng chứng

Đã đồng bộ [kho diffusion-researchs](https://github.com/dathuynh1108/diffusion-researchs/tree/7741fb8ec7dd2406cbb14daf4178d6f85c94385b/face) đến `7741fb8`. So với mốc `6703722` của lần đọc trước có thêm 48 commit. Phân tích tập trung vào thư mục `face`, gồm cả [kết quả huấn luyện](https://github.com/dathuynh1108/diffusion-researchs/blob/7741fb8/face/reports/digiface/README.md) và [các kiểm tra tiếp theo](https://github.com/dathuynh1108/diffusion-researchs/blob/7741fb8/face/reviews/README.md). Tám nhánh đọc độc lập đã trao đổi phản biện về dấu hiệu dư thừa, hình học, kho tham chiếu, giao thức và tính mới.

| Loại bằng chứng | Nguồn | Giới hạn |
|---|---|---|
| Lịch sử huấn luyện và xác minh | Mã, cấu hình, CSV, JSON, README và kiểm thử tại commit trên | Kiểm lại các phép tính có đầu vào công khai. Không có đầy đủ checkpoint, trạng thái optimizer và dữ liệu gốc để tái huấn luyện các nhánh 77 epoch. |
| Phép tính mới trên người thật | Cache số của hai benchmark CFP và LFW được phép nghiên cứu, hai encoder đóng băng, chỉ giữ số tổng hợp | [Pilot](PILOT.md) có giao thức riêng. Có dùng lại người giữa các phân tích. Chưa loại trừ trùng danh tính với pretraining. |
| Mệnh đề và phản ví dụ | Chứng minh dưới giả thiết chỉ rõ, kiểm thử CPU và mô phỏng đối chứng | Có thể bác bỏ một cách giải thích quá rộng. Chưa đủ xác lập tính mới học thuật hay hiệu quả thực địa. |
| Tổng quan có mục tiêu | Tài liệu gốc, kỷ yếu, trang nhà xuất bản và bản thảo đến cuối tháng 12/2026 | Ưu tiên bài gần nhất với cơ chế và đối chứng. Không phải tổng quan hệ thống có bảo đảm thu đủ mọi bài. |

Trong báo cáo, TA và TP đều đếm lượt nhận đúng trên cặp thật. TAR là tỷ lệ chấp nhận cặp thật. FMR là tỷ lệ khớp nhầm trên các phép so khác người, nhiều bảng gốc gọi là FAR. FA là số lượt nhầm. “Điểm phần trăm” viết tắt là đpt. Cần phân biệt **ngưỡng lấy từ tập hiệu chỉnh** với **ROC chẩn đoán trên tập đánh giá**. Cách sau dùng nhãn đánh giá để khớp ngân sách FA, chỉ trả lời câu hỏi về thứ hạng. Trên cùng tập đánh giá, ngưỡng lấy từ tập khác có thể vượt ngân sách.

## 2. Phần nào của teacher suy giảm và từ lúc nào?

Trong A5v2, student chuẩn hóa từng hàng của ái lực giữa các ảnh trong lô. Teacher lấy đúng ái lực đó, xóa cạnh khác người và chuẩn hóa lại. [Mã dựng đồ thị](https://github.com/dathuynh1108/diffusion-researchs/blob/7741fb8/face/graph.py#L11-L64) và [mã loss](https://github.com/dathuynh1108/diffusion-researchs/blob/7741fb8/face/losses.py#L94-L151) cho thấy `detach` chỉ chặn đạo hàm qua nhánh đích. Teacher quan sát cùng embedding với student.

Gọi $m_t$ là xác suất student kết thúc tại đúng danh tính sau $t$ bước. Chuẩn hóa phân phối điểm cuối của student trong lớp để được $S_t$. Ký hiệu $T$ là chuyển tiếp của teacher. Với từng ảnh mốc, bỏ qua sàn log số học, ta có

$$
\operatorname{KL}(T^t_i\Vert P^t_i)=-\log m_t+
\underbrace{\operatorname{KL}(T^t_i\Vert S_{t,i})}_{C_t},\qquad
L_{\mathrm{A5v2}}=L_{\mathrm{A3}}+10\overline C .
$$

**A3 hỏi đã về đúng người chưa. Phần còn lại hỏi trong những ảnh của người đó, xác suất rơi vào từng ảnh có khác teacher không.** Với $t=1$, hai phân phối có điều kiện bằng nhau chính xác từ lô đầu tiên. Với nhiều bước, phần phân biệt chỉ xuất hiện khi xác suất sống sót khác nhau theo đường đi hoặc có đường rời lớp rồi quay về với phân bố điểm cuối khác.

| Epoch | 3 | 10 | 30 | 77 |
|---|---:|---:|---:|---:|
| Loss phụ | 6,5160 | 1,7517 | 0,3262 | 0,09934 |
| Phần $10\overline C$ | 3,8903 | 0,19299 | 0,003295 | 0,000006347 |
| Tỷ trọng trong loss phụ | 59,70% | 11,02% | 1,01% | **0,00639%** |
| Xác suất kết thúc sai lớp, bước 4 | 91,64% | 84,47% | 35,74% | 14,53% |

![Diễn biến tín hiệu teacher qua 75 epoch sử dụng đồ thị](../../reports/digiface/teacher_signal.png)

Nguồn là [75 epoch có đồ thị, ba seed](https://github.com/dathuynh1108/diffusion-researchs/blob/7741fb8/face/reports/digiface/teacher_signal.csv). Từ epoch **31**, tỷ trọng ở dưới 1% cho đến hết lịch, từ **47** dưới 0,1%, từ **65** dưới 0,01%. Đây là các mốc mô tả liên tục. Không có một epoch mà toàn bộ ma trận bỗng trùng nhau. Ở epoch 77 vẫn còn 14,53% xác suất sai ở bước 4. Khi nhân thêm $\beta=0{,}05$, phần riêng còn khoảng $3{,}17\cdot10^{-7}$ trong tổng loss, còn A3 đóng góp khoảng 0,00497.

Một kết quả suy ra trong đợt rà soát cho biết vì sao điều này có thể xảy ra. Đặt $p$ là xác suất một bước giữ đúng người, $q_t$ là xác suất chưa từng rời lớp, và $\mathrm{osc}_y$ là chênh cực đại–cực tiểu trong người $y$. Khi dùng đúng mặt nạ cứng của repo,

$$
0\le C_{it}\le\log(m_{it}/q_{it})+
\frac{(t-1)^2}{8}\big[\mathrm{osc}_{y_i}(\log p)\big]^2.
$$

Khi khả năng giữ lớp tương đối đồng đều giữa ảnh của cùng người và phần rời rồi quay về nhỏ, việc điều kiện hóa xóa phần lớn khác biệt. Cận này đủ để giải thích một cơ chế, có thể lỏng. Dữ liệu tổng hợp hiện tại không cho phép tính đúng cận theo từng ảnh mốc của DigiFace. [Phụ lục teacher](notes/teacher.md) chứng minh bằng phân phối trên đường đi, thêm cận hai phía ở điểm cuối, mã kiểm số và điều kiện áp dụng.

**Đối chứng quan trọng nhất là A0.** Tại epoch 77, cosine giữa gradient phụ A5v2 và A3 trên embedding A5v2 là 0,999251. Chuẩn chênh sau hệ số $\beta$ bằng 0,02012% gradient ArcFace. Đo thử cùng hai loss trên A0, vốn chưa dùng đồ thị, cũng cho 0,999318 và 0,01806%. Hạng hiệu dụng development của A5v2 là 75,92, của A0 là 76,54, so với 5,43 ở epoch 2. Các quan sát phù hợp với dư thừa của đích có điều kiện. Chưa có dấu hiệu toàn bộ embedding co về một điểm. [Đo gradient](https://github.com/dathuynh1108/diffusion-researchs/blob/7741fb8/face/reports/digiface/gradient_metrics.csv) và [hình học](https://github.com/dathuynh1108/diffusion-researchs/blob/7741fb8/face/reports/digiface/geometry_metrics.csv).

**Điều còn chưa biết** là ảnh hưởng tích lũy. Đến hết epoch 10, ước tính 93,48–95,33% tổng giá trị $\beta\,10\overline C$ trên quỹ đạo cũ đã xuất hiện. Khoảng này do chỉ có trung bình theo epoch lúc tăng $\beta$. Không được xem tỷ trọng đó như tỷ trọng thay đổi trọng số. Learning rate, cắt gradient, momentum và hướng gradient đều can thiệp.

## 3. Các đối chứng đã loại được lời giải thích nào?

| Giả thuyết | Đối chứng thực tế | Đánh giá hiện tại |
|---|---|---|
| Đồ thị làm verifier một ảnh tốt hơn khi học đủ lâu | Ba seed DigiFace, TAR tại FMR danh định 0,1%, A0 86,216%, A5v2 86,276%, A6 86,295%, A7 86,268% | Chênh A5v2−A0 +0,059 đpt, khoảng 95% [−0,276, +0,324]. So với A3 +0,154 [−0,138, +0,413]. Chưa xác nhận lợi ích. Cũng chưa chứng minh tương đương. |
| Tăng KL, làm mềm teacher hoặc đổi đích là đủ | A6 tiến gần hướng A3. A7 còn khác A1 nhưng đích cuối có 6,904 láng giềng hiệu dụng trên 7 ảnh | A7 cần A1 cùng lịch dài. Tăng băng thông chỉ cho thấy có thể tăng KL. |
| Chọn ảnh khó nhờ đường dài tạo ra gradient tốt hơn | Residual, Degree, Cosine, Pooled, Uniform và Positive77 | Residual−A0 trên phần xác nhận riêng +0,071 đpt [−0,413, +0,556], seed 43. Sửa 1.396, làm mất 1.364 cặp thật. Hai tập FA chỉ có Jaccard 24,40%. |
| Teacher xếp hạng tốt thì student học tốt | H3 chọn bộ ba đúng cả hai lần trên 100% bộ ba ở snapshot 77 | So chọn đều trong tập khó, chênh biên development sau một bước là −0,8 phần triệu cosine [−11,3, +9,2]. Chọn bằng H3 không tạo lợi thế rõ. |
| Có thể dạy student chỉ nhìn ảnh gốc bắt chước mọi quyết định phụ thuộc kho tham chiếu | Giữ nguyên đầu vào student, thay người có mặt trong kho | Trên tập giao chéo đặc thù, trần khớp quyết định H3 chỉ 58,42–58,93% nếu cho hai bối cảnh trọng số bằng nhau. Đây là trần bắt chước, không phải trần xác minh. |

Nguồn và đối chiếu từng dòng tại [phụ lục teacher, mục 4–5](notes/teacher.md), [Positive77](https://github.com/dathuynh1108/diffusion-researchs/tree/7741fb8/face/reports/digiface/positive77) và [thử chuyển tín hiệu](https://github.com/dathuynh1108/diffusion-researchs/tree/7741fb8/face/reviews/transfer). Các mức 30 và 77 epoch có lịch học khác. Không tách riêng tác động học dài bằng cách trừ hai hàng này. EER tốt hơn cũng không bảo đảm TAR cao hơn ở điểm vận hành nghiêm ngặt.

### Can thiệp để đóng câu hỏi teacher

Từ cùng trạng thái A5v2 cuối epoch 30 **của lịch 77**, rẽ ba nhánh tiếp tục A5v2, chuyển A3, và chỉ ArcFace. Giữ nguyên optimizer, scaler, scheduler, trạng thái lấy mẫu, augmentation và thứ tự lô. Tương phản chính A5v2−A3 đo riêng giá trị muộn của teacher khi vẫn có thành phần khối lượng. A3−ArcFace đo giá trị khối lượng với cùng tiền sử. Nếu chỉ làm được một can thiệp về **lợi ích** thay vì xác nhận dư thừa, ưu tiên tiền tố A0 chung đến epoch 2, cho A5v2 hoặc A3 ở epoch 3–10 rồi dùng cùng A3 từ epoch 11. Hai câu hỏi khác nhau.

[Lịch Dynamic](https://github.com/dathuynh1108/diffusion-researchs/blob/7741fb8/face/dynamic_study.py) đã có nhánh khớp tổng learning rate nhân $\beta$. Giảm $\beta$ của toàn đồ thị đồng thời thay đổi A3 và KL, nên vẫn chưa cô lập phần riêng. Đo hiệu ứng cục bộ sau bước optimizer thật và hiệu ứng cuối lịch. Khi muốn tuyên bố tương đương phải đặt trước biên nhỏ nhất đáng quan tâm, làm kiểm định tương đương và ước lượng bất định theo cả seed lẫn người.


## 4. Đa tạp góc nhìn và khuếch tán đang giải quyết hai việc khác nhau

Trước hết cần phân biệt đồ thị học trong minibatch và đồ thị dựng lại với một kho bên ngoài. Ở đồ thị thứ nhất, nhãn cá nhân cung cấp cạnh cùng lớp nhưng ảnh trong lô chưa chắc xếp theo góc. Ở đồ thị thứ hai, người đúng có thể hoàn toàn vắng mặt và những người khác có thể làm đổi điểm. Việc kiểm tra tên tệp của DigiFace chưa xác lập thứ tự góc quay thật. Không thể lấy trục chỉ số ảnh làm nhãn đường trắc địa.

Có ba kết quả quan trọng từ hướng này.

1. **Có cấu trúc góc nhìn.** Ở Pointing’04, dấu hiệu chẵn theo hai hướng quay mạnh hơn dấu hiệu lẻ, nhưng bộ này nhỏ. Trên [CFP](notes/cfp_core.md), sau đối chứng vẫn thấy phần lặp lại cùng bên. Ghép đúng hướng quay đạt 73,46% và 70,77% trên nhóm có đủ ảnh hai phía. Khi gấp đôi trọng số phía khớp trong mẫu ba ảnh, ở cùng 13 FA chỉ có thêm 2 và 0 lượt đúng. Dự đoán thuộc tính góc nhìn dễ hơn dùng nó để tách hai người sát ngưỡng. [Chi tiết hình học](notes/manifold.md).
2. **Khoảng cách khuếch tán khác điểm đường đi.** $H_2$ đo hai ảnh có dùng chung điểm tham chiếu, $H_3$ thêm liên kết giữa các điểm tham chiếu. Khoảng cách khuếch tán so toàn bộ phân phối ở thời điểm $t$, với chuẩn có trọng số theo phân phối dừng. Sự khác nhau về mật độ, bậc và các vòng quay về có thể thay đổi xếp hạng. Trong [đối chứng khoảng cách](../distance/README.md), không có cơ sở thay H2 bằng một quy tắc nhiều bước. Trong [bộ lọc học từ 100 người](notes/screen.md), đồ thị đúng và một đồ thị tráo cho cùng 2.632 và 2.666 TA tại 45 FA trên CNN và ViT. Cùng số đếm chưa chứng minh tương đương. [Phân tích phổ](notes/distance.md) · [Đối chứng nhận diện đường dài](notes/novelty.md).
3. **Phần tăng từ kho lớn hơn phần tăng của bước thứ ba.** Ở [1.600 danh tính DigiFace](../routing/README.md), tại 9.336 FA, cosine đạt 88,485% TAR, H2 và H3 có cổng đạt 92,201% và 92,316% với kho đủ, 90,333% và 90,383% với kho nửa. H2 đã có khoảng 97% phần tăng so cosine. H3 so tâm có trọng số là so sánh đã đặt trước. H3 so H2 được bổ sung sau. Trên [dữ liệu thật dùng encoder học từ ảnh tổng hợp](../distance/real/README.md), thứ tự có thể đảo. Cần đối chứng cùng thông tin rồi mới quy tác dụng cho khuếch tán.

Đối với hai ảnh đăng ký $a,b$ và một truy vấn $q$, nhiều điểm tưởng cần hình học phức tạp chỉ là hàm của ba cosine. Trên [32.000 lượt mới](../robust/README.md), thêm hiệu chỉnh vô hướng theo $a^\top b$ đem lại 53 trong 79 lượt đúng tăng thêm. Số FA của một phần năm hồ sơ có hai ảnh kém giống nhau nhất tăng từ 2.223 lên 4.649. Khi khóa ngân sách mỗi hồ sơ, mức tăng còn 21 lượt với khoảng bất định chứa 0. Trên CFP, thay đổi cùng chiều của lỗi xuất hiện ở cả hai encoder, mức tăng TA chưa rõ. [Công thức](notes/templates.md) · [Đối chiếu theo nhóm](notes/frontier.md) · [Giả thuyết thay đổi phân vị](notes/independent.md).

## 5. Từ một hướng gradient tốt đến quyết định trên người khác

Ở [thử nghiệm cục bộ](results/v2/witness.csv), so đích hai ảnh nghiêng với hai ảnh thẳng cùng người, cả tám lô trên mỗi encoder có độ dốc biên tốt hơn sau khi loại hướng A3 và chuẩn hóa độ dài. Có thông tin cục bộ vượt A3. Nhưng phép đo được phép di chuyển riêng từng ảnh mốc của chính những người này. Một mạng triển khai phải áp dụng cùng hàm cho mọi người, kể cả người mới.

[90 lượt học trên MPS](notes/adapter.md) kiểm tra bước chuyển đó bằng ma trận chung 512 × 512, đầu ArcFace và embedding cố định. A3, A5v2 và chuyển A5v2 sang A3 từ epoch 7 cho cùng **số đếm** TA và FA trong từng cấu hình. Ép phần cập nhật riêng lên 25% chuẩn gradient nền cũng chưa cho KL thắng A3 trên cả hai encoder. Có thể loại lời giải thích đơn giản rằng chỉ cần khuếch đại KL của đúng mô hình nhỏ này. Không thể lấy 12 epoch của ma trận tuyến tính để thay cho 77 epoch backbone. [Phản ví dụ về giới hạn mô hình](notes/critique.md) · [Vai trò hướng gradient](notes/causal.md).

Trên người mới, thêm **ảnh thật khi xác minh** thay vì chỉ đổi đích học tạo khác biệt rõ hơn. Ở cùng 45 FA, chuyển từ một ảnh thẳng sang ba ảnh thẳng tăng 35 và 23 TA. Thay hai ảnh bổ sung bằng hai ảnh nghiêng làm biên trung bình tăng thêm, nhưng TA lại giảm 2 và 9 so ba ảnh thẳng. Mọi ca vừa mất vẫn đứng hạng nhất. Xác minh 1:1 hỏi liệu có vượt ngưỡng, tìm kiếm hạng nhất chỉ hỏi ai đứng đầu. [Pilot, thiết kế và kết quả âm](PILOT.md) · [Phân rã từng loại lỗi](notes/tail.md).

## 6. Một bài toán có tín hiệu thực nghiệm

**Có thể học khi nào bằng chứng từ kho tham chiếu làm tăng nguy cơ nhận nhầm, dù lúc chấm không có nhãn kho?** Câu hỏi gắn teacher với một nguồn thông tin thực sự khác. Khi huấn luyện, chủ động đổi người có mặt trong kho rồi dạy dự đoán trạng thái của từng đầu. Khi chấm, mô hình dùng thống kê lân cận để ước lượng trạng thái. Đích này có thể thay đổi trong khi cặp kiểm tra và nhãn cùng người giữ nguyên.

### Hai lỗi khác nhau của cơ chế dùng kho

* **Bỏ qua đúng ca cần sửa.** Trên 118 người CFP, ở 220 FA với kho đủ, cổng hai đầu cho qua gần 98% cặp thật, nhưng chỉ cho sửa 8/34 và 2/30 lỗi thật của cosine. H2, H3 và tâm có trọng số đều sửa hết phần này. Hòa điểm tại trần không đủ chọn độ dài đường đi. [Phân tích trần](notes/gate.md).
* **Hai đầu đều tự tin nhưng chỉ một người có mặt.** Với kho nửa trên CNN, tại 22 FA, cả 22 lỗi của phương pháp gộp từng đầu đều có đúng một người trong kho. Có 17 lỗi thuộc một cặp danh tính khi bỏ hướng. Ngưỡng ROC tăng từ 0,308 lên 0,664, làm mất 712 lượt đúng ở những cặp giữ nguyên điểm cosine. Đây là hiện tượng chuyển ngưỡng do phần đuôi, không phải 712 embedding bị làm xấu. [Kiểm tra kho và 10 cách chia lại](GALLERY.md).

### Học tín hiệu về sự hiện diện

[Can thiệp khi học](MASKING.md) giữ nguyên tần suất xuất hiện của từng người, thay cách họ cùng xuất hiện. Đầu học thấy hai nửa bù nhau tốt hơn chính nó khi chỉ thấy kho đủ và kho ngoài, nhưng chưa vượt được phương pháp bổ sung ảnh phía đăng ký. Vì vậy thử dạy riêng xác suất hiện diện cho mỗi đầu, sau đó đo mức đồng thuận. Công thức tích xác suất và điểm chéo đều có tiền lệ. Cái cần kiểm chứng là giá trị của thông tin về **hai trạng thái hiện diện trong cùng một kho không nhãn**.

![Độ phủ của kho và số lượt nhận nhầm trên CFP](coverage.png)

[Phép thử chính](AGREEMENT.md) dùng 10 lần phân vai, mỗi lần hai nửa kho và hai encoder, mỗi cấu hình 1.264 cặp thật và 98.592 cặp khác người. Mỗi phương pháp dùng ngưỡng nghiêm nhất lấy từ bốn kho hiệu chỉnh với mục tiêu FMR 0,1%. Giữ nguyên ngưỡng đó khi chấm. Các ô là **trung bình TA / FA**, chưa khớp FA giữa phương pháp.

| Điểm | CNN | ViT |
|---|---:|---:|
| Cosine | 1.241,90 / 123,40 | 1.240,90 / 92,10 |
| Mở rộng phía đăng ký | 1.245,00 / 118,15 | 1.244,30 / 88,80 |
| Điểm chéo | 1.244,15 / 119,00 | 1.244,15 / 87,10 |
| Điểm chéo + đồng thuận | **1.242,00 / 71,50** | **1.241,00 / 45,95** |

Mức giảm FA so cosine lặp ở từng cấu hình, nhưng TA có cả tăng lẫn giảm. Khi khớp FA thực của ứng viên bằng cách đặt lại ngưỡng cho đối chứng, ứng viên hơn cosine 2,15 / 2,65 TA và kém điểm chéo 0,75 / 1,05 TA. Kết quả đáng chú ý nhất là **phân bố lỗi**. Khi cùng ngân sách, ứng viên giảm nhầm ở cặp chỉ một người có mặt, đồng thời dồn lỗi sang các nhóm khác. Ở $10^{-4}$ có trường hợp sụt mạnh, với kho đủ thì lợi ích giảm FA không nhất quán. Mười lần chia lại có người trùng nhau. Các kết quả này chưa chứng minh hiệu quả trên quần thể mới.

## 7. Hướng luận án và điều kiện đầu tư

**Tên đề tài làm việc** — *Học tín hiệu từ kho tham chiếu khuyết danh tính cho xác minh khuôn mặt ở tỷ lệ khớp nhầm thấp*.

Một đề tài nhất quán có thể đi từ phân rã teacher tự sinh, qua chẩn đoán giới hạn của cổng và rủi ro lân cận, tới mô hình học đích phụ từ can thiệp vào kho. Các kết quả cùng trả lời một câu hỏi về thông tin nào bổ sung cho cosine và liệu student có quan sát được nó khi triển khai. [Tổng quan và tiền lệ gần nhất](SOURCES.md) chỉ ra đâu là đóng góp có thể kiểm tra. Không nên đặt tiêu đề khẳng định trước ưu thế của diffusion maps.

| Phần có thể đóng góp | Bằng chứng hiện có | Điều sẽ bác bỏ hoặc thu hẹp |
|---|---|---|
| Định lượng tín hiệu học riêng của teacher | Đẳng thức, cận, lịch epoch, gradient trên A0 và A5v2, nhánh tắt KL trên đầu nhỏ | Can thiệp trên backbone cho hiệu ứng có ý nghĩa thực tế ở giai đoạn muộn dù KL nhỏ sẽ bác bỏ suy luận về hiệu ứng huấn luyện muộn. |
| Giao thức thay độ phủ trong khi giữ nguyên cặp | Đã đo trần do cổng, thay đổi loạt lỗi do ngưỡng và lỗi một phía, nhiều phép chia, hai encoder | Nếu mất hiệu ứng sau loại ảnh gần trùng và tách phiên thì phạm vi chỉ còn là tính chất của bộ dữ liệu. |
| Dạy ước lượng trạng thái kho làm tín hiệu phụ | Tín hiệu giảm lỗi một phía ở ngưỡng chuyển và khi ghép FA, có đối chứng tráo | Nếu điểm chéo hoặc đối chứng phi tuyến đạt cùng phân bố lỗi và TAR dưới cùng điều kiện, không có lợi ích phương pháp riêng. Nếu ứng dụng coi mọi FA ngang nhau thì giảm riêng một nhóm khi tổng cố định không tự tạo lợi ích. |

**Quyết định sau thử nghiệm nhị phân.** Giữ A0 cho bài toán một ảnh không có kho. Giữ H2 và bổ sung phía đăng ký làm mốc khi có kho. Chưa có lý do chạy lại 77 epoch chỉ để đổi $\beta$, thời gian khuếch tán hoặc băng thông. Phần tính toán cần tiếp theo là xác nhận trên người và phiên độc lập, vẫn có thể làm với encoder đóng băng. Cần tách chi phí truy vấn kho và yêu cầu giữ ảnh phụ khi so với phương án chỉ cần hai ảnh.

* Khóa trước một cấu hình và một mốc vận hành. So với cosine, bổ sung phía F, điểm chéo, tương tác phi tuyến, H2 và H3 ở cùng thông tin. Báo số nhận nhầm theo 0/1/2 người có mặt và theo hồ sơ, số TA mất, mức bất định theo người và trường hợp xấu nhất. Tách cặp do một danh tính tạo ra khỏi độ phủ toàn kho. Đổi phiên, số ảnh và số người ngoài. Không chọn tiếp hệ số trên CFP này.
* Chỉ mở **nhánh đồ thị nhiều bước** khi thay H2 bằng H3 cải thiện so với cả tâm và đối chứng tráo cạnh bảo toàn bậc dưới ngân sách và ngưỡng chuyển. Nếu tương đương, giữ giải pháp đơn giản. Khoảng cách khuếch tán sẽ là một đối chứng riêng.
* Chỉ mở **nhánh teacher một ảnh** khi lợi ích còn sau khi bỏ kho ở suy luận, vượt A3 và đối chứng thấy cùng ảnh, không chỉ tăng biên trên người học. Nếu ứng dụng không có kho, kết quả hiện diện ở trên chỉ có giá trị chẩn đoán cho bài toán đó.
* Chỉ đáng thuê GPU cho backbone sau khi các kiểm tra độc lập vượt mốc tương ứng, khoảng bất định ghép cặp phù hợp với lợi ích tối thiểu đã chọn và chi phí chạy ngắn đo được cho thấy MPS không đáp ứng. Không có bằng chứng đó trong lượt này. Không thuê GPU và không tải dữ liệu lên dịch vụ ngoài.

**Cập nhật sau lần khóa chuyển miền.** [Thí nghiệm trạng thái tham chiếu](STATE.md) đã hoàn thành phần so sánh chuyển miền CFP sang LFW, cùng phép thử ngược và đối chứng tách hiện diện, vùng tham chiếu và khuếch tán. Hai benchmark vẫn có thể trùng danh tính. Phần xác nhận khác phiên trên người không trùng và mục tiêu một ảnh không có kho vẫn để mở.

## 8. Bản đồ tài liệu

- [Tài liệu liên quan và tìm kiếm](SOURCES.md) · [Các lệnh tái lập](REPRODUCE.md) · [Kiểm tra đầu học](PILOT.md)
- [Cơ chế teacher](notes/teacher.md) · [Phân rã nhân quả](notes/causal.md) · [Giới hạn đầu tuyến tính](notes/critique.md) · [Tiền lệ các đầu học](notes/ai_prior.md) · [Trọng số cặp âm](notes/learn_cohort.md) · [Năm nhóm mô hình](notes/screen.md) · [90 nhánh MPS](notes/adapter.md)
- [Kho tham chiếu](notes/cohort.md) · [Khuếch tán](notes/distance.md) · [Đường dài](notes/novelty.md) · [Đổi độ phủ](GALLERY.md) · [Học trên hai nửa](MASKING.md) · [Đồng thuận](AGREEMENT.md)
- [Hình học góc nhìn](notes/manifold.md) · [Hai ảnh](notes/templates.md) · [Tách thông tin góc](notes/cfp_core.md) · [Biên và ngưỡng](notes/pose_transfer.md) · [Các cặp bị mất](notes/tail.md) · [Co theo mức đồng thuận ảnh nghiêng](notes/policy.md)
- [Thống kê](notes/statistics.md) · [Đổi người đối chứng](notes/roster.md) · [Rủi ro theo nhóm](notes/frontier.md) · [Thiết kế xác nhận bổ sung](notes/protocol.md)
- [Phụ lục toán về danh sách cố định](RISK.md) và [phép thử nhiều hạng](notes/limits_refill.md). Phần này hỗ trợ đánh giá ở đuôi, không cần làm trục chính của luận án AI.
