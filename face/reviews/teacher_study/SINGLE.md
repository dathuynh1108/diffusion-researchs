# Khi nào đường quay về ảnh gốc làm giảm chất lượng xác minh khuôn mặt?

**[Kiểm chứng tiếp trên ảnh DigiFace](../../reports/digiface/image/COMPACT.md).** Mức tăng 2,77 điểm của ViT trên CFP không lặp lại trên bốn iResNet-18 mới. [Thử nghiệm toàn encoder](../../reports/digiface/image/README.md) đánh giá trực tiếp giá trị của teacher. Báo cáo dưới đây giới hạn ở thí nghiệm đầu chiếu trước đó.

**Câu hỏi luận án.** Khi dùng đồ thị các ảnh cùng người để dạy một bộ mã hóa gọn, bao nhiêu tín hiệu đến từ quan hệ giữa các ảnh khác nhau, bao nhiêu đến từ việc quay lại cùng ảnh? Có thể phát hiện và sửa hiện tượng này trong giai đoạn học, rồi bỏ hẳn đồ thị khi triển khai hay không?

**Kết quả chính.** Với LVFace-B (ViT) 128 chiều, chuyển xác suất quay về ở bước hai sang các ảnh khác cùng người tăng TAR trung bình từ **91,79% lên 94,56%**. Chênh lệch **+2,77 điểm phần trăm**, khoảng 95% **[+1,89, +3,72]**. Ở cùng 99 lượt nhận nhầm, số cặp thật được nhận đúng tăng từ 5.614 lên 5.877. Trên CNN, chênh lệch trung bình là −0,17 điểm [−0,42, +0,04]. Cùng một cơ chế đồ thị có tác động khác nhau tùy bộ đặc trưng.

**Đóng góp có bằng chứng** là xác định điều kiện gây hại, tách phần có thể sửa bằng chuẩn hóa và đo xem hiệu ứng có còn sau khi học bằng ArcFace. Kết quả chưa đủ để nhận ưu thế của khuếch tán nhiều bước so với học đều trên các cặp cùng người. Nếu mục tiêu duy nhất là độ chính xác, hai encoder nguyên bản 512 chiều vẫn tốt hơn các đầu 128 chiều đã thử.

[Thiết kế khóa trước khi chấm nhóm cuối](https://github.com/dathuynh1108/diffusion-researchs/commit/c792597885c0384d03cd6567e81e842608f7b83c) · [Học phép chiếu](analysis/compact_teacher.py) · [Suy luận độc lập](analysis/compact_head.py) · [Kết quả](results/compact/) · [Tái lập](REPRODUCE.md#compact)

![Hiệu ứng của chuyển khối lượng quay về theo số chiều, encoder và cách chuẩn hóa](compact.png)

## 1. Liên hệ với A5v2 và khoảng trống nghiên cứu

Trong [DigiFace](../../reports/digiface/README.md), từ epoch 31, phần KL có điều kiện của A5v2 sau nhân 10 chiếm dưới 1% loss phụ. Đến epoch 77 còn 0,00639%, cosine giữa hai gradient phụ A5v2 và A3 là 0,99925. Đây là dấu hiệu **hai mục tiêu dần cho cùng hướng cập nhật**. Các embedding vẫn phân biệt được người. Không có bằng chứng quy toàn bộ diễn biến này cho đường quay về.

Thí nghiệm mới tách một vấn đề đo được ngay trong teacher. Với hai ảnh cùng người, cấm cạnh tự nối khiến bước một luôn sang ảnh kia và bước hai luôn về chính ảnh gốc. [A7 trong repo](../../losses.py) bỏ đường chéo và bỏ qua hàng hết khối lượng khi dạy student một bước. Với nhiều ảnh, hàng có thể vẫn còn nhưng phần tự quay về thay đổi theo ảnh. Để kiểm tra tác động, cố định encoder, tập ảnh, số chiều và mọi xác suất ngoài đường chéo trước khi phân phối lại phần quay về. Phép chiếu tuyến tính giúp thay đúng một thành phần của đích trước khi xét thêm tối ưu bằng gradient.

Các phần riêng lẻ đều có tiền lệ. [OBD-SD](https://link.springer.com/article/10.1007/s44267-024-00051-0) dùng khuếch tán trong lô để tự chưng cất. [SeHGNN](https://arxiv.org/pdf/2207.02547#page=5) xóa đường chéo sau khi nhân các ma trận kề để ngăn thông tin nhãn quay về. [SupCon](https://proceedings.neurips.cc/paper_files/paper/2020/file/d89a66c7c80a29b1bdbab0f2a1a94af8-Paper.pdf#page=4) có đích dương đều ngoài mốc. [CorrCA](https://arxiv.org/pdf/1801.08881) đã học phép chiếu chung từ các lần đo lặp với điều chuẩn. Điểm cần phân biệt trong xác minh khuôn mặt là **độ nhạy với đường quay về khi thay số ảnh có thể tiếp cận, số chiều và chuẩn hóa, ở FMR thấp với một ảnh mỗi phía**. Tra cứu có mục tiêu chưa xác lập tính mới tuyệt đối.

Đối chiếu chi tiết về [đích quay về](notes/return_prior.md), [CorrCA và Fisher](notes/spectral_prior.md), [giảm chiều giữa hai encoder](notes/compact_prior.md), [teacher nhiều ảnh](notes/view_kd.md), [whitening](notes/single_prior.md) và [điểm có điều chỉnh chất lượng](notes/quality_cosine.md).

## 2. Thiết kế và mô hình

Theo [metadata của cache](PILOT_PLAN.md), hai encoder là ArcFace (CNN) và LVFace-B (ViT). Chưa xác minh độc lập trọng số gốc. Học riêng cho từng encoder trên 4.871 ảnh thuộc 1.680 người LFW có từ hai đến bốn ảnh. Các nhóm 2, 3, 4 ảnh có 779, 291, 610 người. CFP sau lọc trùng có 474 người. Theo thứ tự cố định, 158 người đầu dùng hiệu chỉnh ngưỡng, 158 người giữa để phát triển, 158 người cuối để kiểm tra. Mỗi nhóm tạo 6.320 cặp thật và 992.240 cặp giả từ 40 tổ hợp một ảnh chính diện và một ảnh nghiêng. Mỗi cặp chỉ dùng hai ảnh. Đây là giao thức riêng trên đặc trưng công khai, khác phép chấm CFP-FP chính thức. Các nghiên cứu cũ đã dùng lại người trong hai nguồn.

Với mỗi người, đặt $P_{ii}=0$ và lấy softmax trên các cosine còn lại ở nhiệt độ 0,07. Teacher là $A=P^2$ hoặc trung bình $P,P^2,P^3,P^4$. Gọi $U$ là chuyển đều sang các ảnh khác cùng người. Với $r_i=A_{ii}$, can thiệp là

$$
A'_{ii}=0,\qquad A'_{ij}=A_{ij}+r_i U_{ij}\quad (j\ne i).
$$

Mỗi hàng vẫn có tổng bằng 1. Khi $r_i=1$, đích chuyển thành $U_i$. Khi $r_i<1$, đây là hỗn hợp giữa đích đã bỏ đường chéo rồi chuẩn hóa và $U_i$. Nhánh `cut` chỉ chia lại hàng, dùng $U_i$ cho hàng rỗng. Ở mức hai ảnh, cả hai nhánh trùng $U$. Chuyển đích này vào student một bước hoặc phép chiếu tĩnh là khả thi. Nếu buộc một student đi đúng hai bước trong cùng khối hai ảnh và cấm tự nối, nó chỉ có thể quay về. Không áp trực tiếp đích mới vào KL hai bước của A5v2.

Gọi $X$ là ma trận đặc trưng đơn vị theo hàng, $T=X^\top X$, $d=512$. Chọn $k$ vector riêng lớn nhất theo giá trị đại số của cặp

$$
C=X^\top(A'+{A'}^\top)X/2,\qquad B=(1-a)\operatorname{tr}(T)I/d+aT.
$$

Phép chiếu $W$ cực đại hóa $\operatorname{tr}(W^\top C W)$ với $W^\top B W=I$. Đây là mục tiêu tích vô hướng trước chuẩn hóa đầu ra. Nhánh `plain` đặt $a=0$ và bỏ hệ số chung của ma trận đơn vị vì L2 triệt tiêu hệ số này. Nhánh `rank` đặt $a=\max(0,1-k/r)$ với $r=\operatorname{tr}(T)^2/\operatorname{tr}(T^2)$, đo được 186,78 trên CNN và 394,82 trên ViT. Hệ số theo hạng là lựa chọn thực nghiệm sau phát triển. Có đối chứng cố định $a=0,5$.

**Tại sao chuẩn hóa lại quan trọng?** Với mức quay về đồng đều $A_\rho=(1-\rho)U+\rho I$, $C_\rho=(1-\rho)C_U+\rho T$. Nếu $B=T$ khả nghịch, sau làm trắng, số hạng thứ hai chỉ cộng $\rho I$. Thứ tự hướng giữ nguyên khi $\rho<1$, với điều kiện xử lý nhất quán các trị riêng trùng tại ranh giới. Ngược lại, khi $B$ tỷ lệ với $I$, thêm $\rho T$ sẽ ưu tiên hướng có phương sai lớn, kể cả khi hướng đó ít lặp lại giữa hai ảnh cùng người. Với xác suất quay về không đều, đẳng thức trên chỉ là đối chứng. [Kiểm thử số](tests/test_compact_pipeline.py) kiểm tra trường hợp đồng đều.

**Triển khai.** Một ảnh qua encoder đã đóng băng, sau đó lấy $z=\mathrm{unit}((\mathrm{unit}(x)-\mu)W)$. Với mô hình đồ thị, $\mu=0$. Hai phía dùng cùng hàm, điểm bằng $z_1^\top z_2$. Tệp 128 chiều chỉ chứa ma trận $512\times128$ và vector dịch 512 phần tử float32, tổng 258 KiB dữ liệu số, cố định theo số người học. Một mẫu còn 512 byte thay cho 2.048 byte float32. Chi phí chạy backbone giữ nguyên và có thêm phép chiếu. Không cần kho tham chiếu, nhãn, góc mặt, encoder thứ hai hay các truy vấn khác.

## 3. Kết quả đã khóa

Chỉ tiêu chính là tích phân TAR theo $\log_{10}\mathrm{FMR}$ từ −4 đến −3. [Cách tính](analysis/single_stats.py) xử lý hòa điểm và tương đương diện tích dưới đường bậc thang trong khoảng này. Dùng 2.000 lần bootstrap ghép theo người, cùng trọng số cho mọi phương pháp và cả hai đầu cặp giả. Mỗi lượt tính lại ngưỡng ROC. Khoảng 95% có điều kiện trên đầu chiếu đã học. Chỉ phép so hai bước trên ViT 128 chiều, $a=0$, là chính. Các khoảng khác mang tính mô tả, chưa hiệu chỉnh đa kiểm định.

| Phương pháp | ViT, TAR trung bình | CNN, TAR trung bình |
|---|---:|---:|
| Gốc 512 chiều | 98,22% | 97,52% |
| PCA 128 chiều | 81,82% | 96,01% |
| LDA điều chuẩn, hệ số 1 | 95,56% | 95,35% |
| Hai bước nguyên bản | 91,79% | 96,09% |
| Hai bước chuyển xác suất quay về | 94,56% | 95,91% |
| Hai bước bỏ đường chéo và chia lại | 94,58% | 95,89% |
| Chuyển đều, chuẩn hóa theo hạng | 95,36% | 95,99% |
| Một bước cosine, chuẩn hóa theo hạng | 95,22% | 95,93% |
| Trung bình 1–4 bước, chuyển xác suất và chuẩn hóa theo hạng | 95,34% | 95,91% |

[Toàn bộ 34 phương pháp và đối chứng cho mỗi cấu hình](results/compact/scores.csv) · [Chênh lệch ghép cặp](results/compact/contrasts.csv) · [Xác suất quay lại theo nhóm](results/compact/walk.csv)

- **Cùng ngân sách lỗi.** Trên ViT 128 chiều, hai bước sau sửa tăng 94 lượt đúng ở 992 FA và 263 lượt ở 99 FA. Khi dùng trung bình 1–4 bước, mức tăng trung bình giảm còn 0,58 điểm [0,24, 0,98].
- **Chuyển ngưỡng.** Khi khóa ngưỡng riêng mỗi phương pháp từ nhóm đầu tại FMR mục tiêu $10^{-4}$, số đúng tăng từ 5.589 lên 5.892 nhưng số nhận nhầm tăng từ 84 lên 118. Ở $10^{-3}$ số nhận nhầm tăng từ 959 lên 1.129. Không thể hứa giữ nguyên FMR sau khi chuyển ngưỡng.
- **Tương tác với chuẩn hóa.** Chênh lệch hai bước giảm từ +2,77 còn +0,37 [−0,41, +1,16] điểm khi chuẩn hóa theo hạng. Hiệu giữa hai chênh lệch là +2,40 [1,38, 3,46] điểm. Với $A=(I+U)/2$ so với $U$, bỏ phần tự quay về cải thiện 1,47 điểm khi $a=0$.
- **Giới hạn của ứng viên.** Trên ViT, ứng viên trung bình bốn bước đã sửa và chuẩn hóa đạt 95,34%. Chênh lệch so với chuyển đều là −0,03 [−0,26, +0,20] điểm, so với một bước là +0,12 [−0,04, +0,30] và so với cùng cách dùng $a=0,5$ là +0,01 [−0,33, +0,38]. Chưa đủ bằng chứng về lợi ích riêng của cấu trúc nhiều bước hay công thức chọn hệ số.


## 4. Điều gì thay đổi khi đổi tập học?

[Hai mươi lần chọn lại khoảng 80% người học](results/compact/resampling.csv) theo từng nhóm số ảnh cho mức tăng 2,27 đến 3,06 điểm trên ViT, dương 20/20 lần. CNN dương 9/20 lần, trung vị −0,008 điểm. Những lần học này dùng chung tập kiểm tra và chồng lấn dữ liệu học, nên không phải 20 lần lặp độc lập. Các kiểm tra tiếp theo là hậu kiểm.

**Tín hiệu có thể đo chỉ với tập học.** Chia LFW thành bốn phần theo người, học trên ba phần rồi chấm phần còn lại. Trên ViT 128 chiều, [trung bình qua bốn phần](results/compact/diagnostic.csv) cho thấy cosine cùng người tăng từ 0,5684 lên 0,6732 khi sửa bước hai. Căn trung bình bình phương cosine khác người thay đổi ít, từ 0,0899 xuống 0,0895. Trên CNN, cosine cùng người chỉ từ 0,7495 lên 0,7543. Đây là dấu hiệu để sàng lọc trước khi học lâu, chưa phải bộ dự báo đã kiểm định trên nhiều encoder độc lập.

**Vai trò số ảnh.** Khi chỉ chuyển phần quay về cho nhóm hai ảnh, trên ViT mức tăng là 2,36 điểm. Chỉ sửa nhóm ba và bốn ảnh cho 2,14 điểm. [Tương tác](results/compact/factorial.csv) là −1,74 điểm. Hai can thiệp có phần tác động trùng nhau. Cả hai dùng cùng ma trận học từ mọi người.

**Trùng người giữa nguồn.** Trong một phép thử độ nhạy riêng, loại người LFW có bất kỳ ảnh nào đạt cosine từ 0,4 trở lên với bất kỳ ảnh CFP trên một trong hai encoder. Sau lọc còn 1.515 người với 4.306 ảnh. Chênh lệch ViT là [3,18 điểm](results/compact/exclusion.csv). Cách lọc này dùng cả đặc trưng CFP nên chỉ có giá trị hậu kiểm. Ngưỡng 0,4 không chứng minh danh tính trùng hay khác.

**Đối chứng chỉ dùng CFP.** Học lại trên 316 người đầu và chấm 158 người cuối, tách người theo nhãn CFP. Cố định đúng 2.528 ảnh học, mỗi người bốn ảnh chính diện xen kẽ bốn ảnh nghiêng. Chỉ thay cách chia tám ảnh thành các khối không nối nhau. Với hai bước ở 128 chiều, không chuẩn hóa theo hạng, kết quả [theo kích thước khối](results/compact/degree.csv) như sau.

| Số ảnh mỗi khối | Xác suất quay về trung bình trên ViT | Mức tăng ViT, điểm phần trăm | Mức tăng CNN |
|---:|---:|---:|---:|
| 2 | 100% | +4,20 [3,05, 5,45] | −0,25 |
| 4 | 44,8% | +0,66 [0,27, 1,12] | −0,17 |
| 8 | 22,9% | +0,41 [0,15, 0,69] | −0,08 |

Mỗi hàng so trước và sau sửa trong cùng đồ thị. Giữa các hàng, số cạnh khả dụng và phân bố đích ngoài đường chéo cũng đổi. Không thể coi ba hàng là ước lượng riêng tác động nhân quả của một đơn vị xác suất. Khi có hai ảnh, đích sau sửa chính xác là ảnh kia. Ở bốn và tám ảnh cũng chưa thấy vượt đích đều.

## 5. Hiệu ứng sau khi huấn luyện

Dùng các phương án khởi tạo cho lớp 512 → 128, sau đó học lại lớp này và bộ phân loại trên LFW với [ArcFaceHead](../../models.py) và [loss của repo](../../losses.py). Bộ mã hóa ảnh giữ cố định. Có 48 lượt gồm hai encoder, ba seed 42–44 và tám tổ hợp. Mỗi epoch dùng đủ ảnh, tráo người theo seed, lô 32 người trừ lô cuối. SGD momentum 0,9, cắt chuẩn 5, LR 0,01 trong bốn epoch rồi 0,001 trong hai epoch. Hai epoch đầu dùng ArcFace, bốn epoch sau dùng tiếp ArcFace (A0) hoặc thêm 0,05 lần A3 hay A5v2. Đồ thị trong loss động dùng cấu hình repo, $\epsilon=0,25$, bước 1–4 và hệ số KL riêng 10 cho A5v2. Can thiệp vào teacher tĩnh chỉ đặt **trọng số ban đầu**. Không đổi loss A5v2. Đánh giá epoch 6 cho mọi nhánh.

| Phép so ViT 128 chiều | TAR trung bình qua ba seed | Chênh lệch ghép theo người, điểm phần trăm |
|---|---:|---:|
| Sửa hai bước so với giữ nguyên, sau A5v2 | 94,25% so với 93,08% | +1,17 [0,41, 1,98] |
| Sửa hai bước so với giữ nguyên, sau A0 | 94,25% so với 93,06% | +1,19 [0,42, 1,99] |
| Sửa hai bước so với chuyển đều, sau A5v2 | 94,25% so với 93,89% | +0,37 [−0,13, 0,93] |
| Sửa hai bước so với LDA điều chuẩn, sau A5v2 | 94,25% so với 94,46% | −0,21 [−0,81, 0,42] |

Với cùng khởi tạo đã sửa, A5v2 hơn A3 khoảng 0,00015 điểm và hơn A0 khoảng 0,0024 điểm. Mức tăng 1,17 điểm gắn với khởi tạo. CNN có chênh lệch −0,08 [−0,47, +0,31] điểm khi sửa rồi học A5v2. Các khoảng lấy mẫu lại cùng người trên cả ba seed rồi trung bình chênh lệch, không ước lượng bất định của quần thể seed. Trọng số khởi tạo bộ phân loại giữ cùng seed trong hệ tọa độ đầu ra của từng phép chiếu. Chưa kiểm tra mọi phép xoay cơ sở tương đương của ma trận khởi tạo.

[Lịch sử từng epoch](results/compact/epochs.csv) · [Đánh giá theo seed](results/compact/finetune.csv) · [So sánh sau nạp lại trọng số](results/compact/finetune_contrasts.csv)

## 6. Phạm vi luận án

Tên đề tài gợi ý là **Ảnh hưởng của xác suất quay về trong chưng cất qua đồ thị cho xác minh khuôn mặt một ảnh**. Mạch thực nghiệm gồm phân rã tín hiệu A5v2, can thiệp vào đích tĩnh, kiểm soát số ảnh và số chiều rồi kiểm tra hiệu ứng sau tối ưu. Kết quả có thể dùng để viết phần nghiên cứu cơ chế và đánh giá một cách khởi tạo không cần kho phụ khi suy luận.

Đánh giá hiện tại giới hạn ở hai checkpoint, một giao thức CFP và các đầu chiếu. Không thể đồng nhất khác biệt hai checkpoint với đặc tính mọi CNN và ViT. Chưa loại trừ người từng xuất hiện trong pretraining. Các phép đo trong bài này được thực hiện trước thí nghiệm toàn encoder trên DigiFace. Một tuyên bố cải thiện thuật toán tổng quát còn cần vượt chuyển đều và LDA điều chuẩn cùng số chiều trên dữ liệu độc lập.
