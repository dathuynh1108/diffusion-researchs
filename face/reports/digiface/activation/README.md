# Tín hiệu diffusion trên ảnh mới và hiệu quả khi bật teacher muộn

[Phân tích tiếp theo](../risk/README.md) kiểm tra liệu KL đo trước khi bật teacher có dự báo được cặp bị từ chối nhầm và cặp được lợi từ việc thêm KL hay không.

**Bật A5v2 từ epoch 31 chưa cải thiện xác minh đủ để thay ArcFace.** Trên tập mới dành riêng, TAR tại FMR mục tiêu 0,1% đạt 95,4400% so với 95,4475% của ArcFace. Cả ba khoảng ghép 95% của phép so chính đều chứa 0 và có cận trên dưới mức tăng cần thiết 0,30 điểm phần trăm.

**Kết quả có thể dùng cho luận án nằm ở cách đo tín hiệu teacher.** Ở epoch 77, trên cùng encoder và cùng 288 danh tính, thay bằng ảnh chưa dùng làm KL có điều kiện bước bốn tăng 129,91 lần về trung bình, 22,68 lần về trung vị. Sang 288 người học khác, giữ nguyên ảnh mốc và 120 ảnh khác người, chỉ thay bảy ảnh cùng người làm KL của chính hàng giữ nguyên tăng 32,95 lần. Vì vậy KL nhỏ trên ảnh học chưa đủ để kết luận teacher hết thông tin trên ảnh mới. Độ lệch lớn trên ảnh mới cũng chưa dự báo được mức tăng TAR.

[Đổi ảnh và cơ chế](PHOTOS.md) · [Kế hoạch trước khi huấn luyện](https://github.com/dathuynh1108/diffusion-researchs/blob/8b681a2/face/IMAGE_ON_PLAN.md) · [Lệnh tái lập](REPRODUCE.md) · [Nghiên cứu gốc](../image/README.md)

## 1. Vì sao cần bật muộn?

Trong thí nghiệm trước, giữ A5v2 sau 30 epoch đã dùng teacher tốt hơn tắt toàn bộ loss phụ **0,231 điểm** trên phần 4. Tuy nhiên, dùng A5v2 suốt giai đoạn 3–77 lại kém ArcFace 0,017 điểm. Việc giữ một loss đã có và việc lần đầu thêm nó vào ArcFace trả lời hai câu hỏi khác nhau.

Thí nghiệm mới học iResNet-18 từ đầu trên 1.400 người × 32 ảnh tổng hợp DigiFace. Tại mỗi seed 42–45, 30 epoch đầu chỉ dùng ArcFace. Cùng một checkpoint gồm encoder, classifier, momentum và lịch tốc độ học được dùng cho bốn nhánh 31–77. Giữ thứ tự lô và phép lật, dùng hệ số phụ 0,05 ngay khi bật. Mỗi epoch có 150 lô × 16 người × 8 ảnh. Chấm checkpoint epoch 77 theo thiết kế đã khóa.

| Nhánh cuối | Thành phần thêm vào ArcFace |
|---|---|
| A0 | Không thêm |
| A3 | Âm log xác suất student kết thúc đúng người |
| A5v2 | A3 cộng mười lần KL giữa teacher và student đã điều kiện hóa trên đúng người |
| U | SupCon, đích đều trên bảy ảnh khác cùng người |

A3 và A5v2 lấy trung bình các bước 1–4. Teacher là đồ thị lọc theo nhãn từ cùng embedding, dừng gradient qua đích. Khi xác minh chỉ dùng **một ảnh mỗi bên, một encoder và cosine**. Không cần kho tham chiếu.

## 2. Kết quả trên danh tính chưa học

Ngưỡng được hiệu chỉnh riêng theo mô hình trên tập hiệu chỉnh độc lập, chấp nhận khi cosine lớn hơn ngưỡng. Phần 4 có 1.000 người × 10 ảnh trên mỗi tập hiệu chỉnh và kiểm tra, 45.000 cặp thật và 49.950.000 cặp giả mỗi tập. Hai nhóm năm ảnh có 2.000 người × 5 ảnh mỗi tập, 20.000 cặp thật và 49.975.000 cặp giả. Nhóm 2 lấy 4.000 người chưa dùng từ cùng hoán vị seed 2030 và kiểm tra trùng ID cùng pixel RGB với các tập trước. Hai tập cũ đã được xem khi đặt giả thuyết. Nhóm 2 là phép kiểm tra mới trên cùng nguồn tổng hợp.

| Giao thức | TAR A0 | TAR A5v2 | Chênh lệch điểm phần trăm [95%] | Seed dương | ΔTAR trên ROC cùng số lỗi |
|---|---:|---:|---:|---:|---:|
| Phần 4 | 85,9644% | 86,0433% | +0,0789 [−0,0612, +0,2095] | 3/4 | +0,0900 |
| 5 ảnh, nhóm 1 | 95,7225% | 95,7450% | +0,0225 [−0,0913, +0,1375] | 2/4 | +0,0100 |
| **5 ảnh, nhóm 2** | **95,4475%** | **95,4400%** | **−0,0075 [−0,1150, +0,0987]** | **2/4** | **−0,0238** |

Chênh lệch số cặp thật được nhận trung bình mỗi seed lần lượt là +35,5, +4,5 và −1,5. FMR kiểm tra thực tế của A0 và A5v2 lần lượt là 0,10189% và 0,10154% trên phần 4, 0,09530% và 0,09548% trên nhóm 1, 0,10134% và 0,10211% trên nhóm 2. ROC dùng ngân sách nhận nhầm ngay trên tập kiểm tra để đo thứ hạng. Ngưỡng đó không dùng khi triển khai.

![Chênh lệch TAR của A5v2 với ba đối chứng sau 30 epoch ArcFace](verification.png)

Bootstrap ghép 1.000 lượt, seed 7811, lấy mẫu lại theo người độc lập giữa hiệu chỉnh và kiểm tra. Mỗi lượt tính lại ngưỡng và lấy trung bình hiệu ghép qua bốn seed trước khi tính phân vị. Khoảng 95% có điều kiện trên bốn seed, từng khoảng riêng lẻ. Cặp ảnh chia sẻ người và các tập dùng cùng trọng số mô hình. Không gộp người, cặp hoặc seed giữa các tập.

Theo [kế hoạch](../../../IMAGE_ON_PLAN.md), so A5v2 với A0 trước, sau đó mới đến U và A3. Cần tăng ít nhất 0,30 điểm, cận dưới dương, ít nhất ba seed dương và chênh ROC dương. **Cả ba tập đều dừng ở bước đầu.** Các phép so tiếp theo chỉ mang tính mô tả. Khoảng chứa 0 không chứng minh hai mô hình tương đương.

| Chênh lệch, điểm phần trăm | Phần 4 | 5 ảnh, nhóm 1 | 5 ảnh, nhóm 2 |
|---|---:|---:|---:|
| A5v2 − U, cùng bật muộn | −0,0056 | +0,0438 | −0,0200 |
| A5v2 − A3, phần riêng của KL | −0,0117 | +0,0200 | −0,0238 |
| A3 − A0, phần xác suất đúng người | +0,0906 | +0,0025 | +0,0163 |
| U − A0 | +0,0844 | −0,0213 | +0,0125 |
| A5v2 bật muộn − U từ epoch 3 | −0,1711 | −0,0450 | Không chấm |
| A5v2 − A0 tại FMR 0,01% | −0,0956 | −0,1175 | +0,0263 |
| A5v2 − A0, TAR trung bình trên log FMR từ 0,01% đến 0,1% | +0,1167 | −0,0236 | −0,0174 |

## 3. Kết quả có phụ thuộc 30 epoch đầu?

Trên hai tập cũ, lấy hiệu ứng cuối lịch sau tiền sử A5v2 trừ hiệu ứng tương ứng sau tiền sử A0. Ước lượng trực tiếp trong từng lượt ghép. Hiệu dương nghĩa là giữ thành phần đó sau A5v2 có lợi hơn thêm nó sau ArcFace. Tập mới chỉ có tiền sử A0 nên không dùng để kiểm tra tương tác.

| Tương tác | Phần 4 [95%] | 5 ảnh, nhóm 1 [95%] |
|---|---:|---:|
| A5v2 − A0 | +0,1522 [−0,0267, +0,3589] | +0,0675 [−0,0963, +0,1950] |
| A5v2 − A3 | +0,1744 [−0,0200, +0,3741] | 0,0000 [−0,1588, +0,1500] |
| A3 − A0 | −0,0222 [−0,2106, +0,1601] | +0,0675 [−0,1063, +0,2225] |

Tương tác dòng đầu bằng tổng hai dòng sau. Cả sáu khoảng đều chứa 0. Chưa đủ bằng chứng để nói việc giữ teacher chỉ bù lại tổn thất từ giai đoạn đầu, hoặc hiệu quả phụ thuộc chắc chắn vào tiền sử. Đặc biệt, kết quả +0,163 điểm của KL sau A5v2 trên phần 4 không lặp lại khi bắt đầu từ ArcFace.

## 4. Quan sát theo epoch

Trên bốn lô đầu mỗi epoch của nhánh bật A5v2, lấy trung bình $10C$ qua seed chia cho trung bình loss phụ. Tính độ lệch gradient $\|g_5-g_3\|_2/\|g_5\|_2$ trên cùng đầu ra encoder, trước hệ số phụ. Đây là các probe trong lúc huấn luyện, khác [phép đổi ảnh ở chế độ đánh giá](PHOTOS.md).

| Epoch | Tỷ trọng KL | Cosine gradient A5v2 và A3 | Độ lệch gradient | Student sai người bước 4 |
|---:|---:|---:|---:|---:|
| 30, trước khi bật | 1,1929% | 0,91272 | 37,21% | 37,94% |
| 31 | 1,2279% | 0,93940 | 29,77% | 35,88% |
| 50 | 0,1273% | 0,99175 | 11,34% | 22,06% |
| 77 | 0,00590% | 0,99936 | 3,51% | 14,74% |

Đến cuối lịch, hai gradient gần cùng hướng. Xác suất kết thúc sai người của student vẫn đáng kể. Mốc 1% không phải chỉ báo tự động để tắt teacher. Thí nghiệm cũng không xác định thời điểm bật tối ưu.

## 5. Khoảng trống và giới hạn đóng góp

Một câu hỏi phù hợp cho luận án là **khi nào sự đồng thuận có điều kiện giữa teacher và student trên đồ thị đa bước còn đúng khi thay ảnh, và thành phần đó có giá trị riêng bao nhiêu đối với xác minh khuôn mặt?**

- [Galanti và cộng sự, ICLR 2022, hình 1](https://arxiv.org/pdf/2112.15121#page=9) đã tách ảnh học, ảnh mới của lớp đã học và lớp mới khi đo CDNV. [Öztürk và Marcel](https://arxiv.org/pdf/2607.15084#page=5) đối chiếu hình học các danh tính có và không tham gia huấn luyện ngay trong WebFace4M. Do đó chỉ chia ba nhóm hoặc quan sát phân tán nội lớp giảm chưa đủ để nhận tính mới.
- [OBD-SD, 2024, bảng 9](https://link.springer.com/article/10.1007/s44267-024-00051-0) đã thử thêm loss tự chưng cất sau một số epoch chỉ học metric. [Snapshot Distillation, CVPR 2019](https://openaccess.thecvf.com/content_CVPR_2019/papers/Yang_Snapshot_Distillation_Teacher-Student_Optimization_in_One_Generation_CVPR_2019_paper.pdf#page=5) nghiên cứu thời điểm dùng teacher từ trạng thái trước. [Huang và cộng sự, CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/papers/Huang_Evaluation-Oriented_Knowledge_Distillation_for_Deep_Face_Recognition_CVPR_2022_paper.pdf#page=4) dùng các cặp ảnh liên quan đến sai khác TPR ở FPR mục tiêu để chưng cất cho nhận diện khuôn mặt.
- Điểm cụ thể của thí nghiệm này là tách **xác suất về đúng danh tính** khỏi **phân phối điểm cuối giữa các ảnh cùng người**, thay ảnh có kiểm soát trên đồ thị tính lại hoàn toàn và kiểm tra riêng giá trị huấn luyện của KL dưới hai tiền sử. Phép giữ nguyên ảnh mốc còn cho phép đo ảnh hưởng của bảy ảnh cùng người lên một embedding không đổi. Trong nhóm tài liệu đã đối chiếu, chưa thấy cùng tổ hợp phép đo và can thiệp. Đây là định vị cho một nghiên cứu thực nghiệm, chưa xác nhận tính mới tuyệt đối. Xem thêm [các đối chứng đã có](../../../reviews/teacher_study/notes/image_prior.md).

Với kết quả hiện tại, phần có bằng chứng rõ là cơ chế phụ thuộc ảnh và giới hạn của việc dùng KL huấn luyện làm chỉ báo. Chưa có phương pháp nâng TAR đủ mạnh. Không có căn cứ để tiếp tục quét các epoch bật muộn với cùng loss. Nghiên cứu giới hạn ở một nguồn ảnh tổng hợp, một kiến trúc, một cách lấy lô và bốn seed. Cần chứng cứ riêng để suy rộng sang ảnh thật, kiến trúc khác hoặc dùng độ lệch trên ảnh mới để điều khiển huấn luyện.

## 6. Số liệu và kiểm tra

- [Lịch sử 872 dòng](audit/training.csv) tính một lần cho 30 epoch chung mỗi seed. Tổng cộng 130.800 cập nhật và 16.742.400 lượt ảnh, ngoài lượt chạy lại epoch 31. Bốn A0 tái lập mô hình cũ, 12 checkpoint thuộc các nhánh mới.
- [Kiểm tra lịch sử](audit/history_audit.csv) cho thấy hai lần A0 khớp trạng thái epoch 2, lịch sử 77 epoch sau khi loại chỉ số tài nguyên và tensor encoder cuối. Chạy lại epoch 31 từ checkpoint của từng seed khớp 26 chỉ số. Mảng embedding A0 của cả hai tập cũ khớp từng byte. [Đối chiếu mô hình](audit/encoder_audit.csv) trên 48 tổ hợp checkpoint và giao thức cho sai số L2 lớn nhất 0,000648 và sai số cosine lớn nhất 0,000183 giữa CPU và GPU trên mẫu. Bốn bản xuất seed 42 trùng đầu ra CPU trên các mẫu này.
- Đã kiểm tra lại SHA-256 của 112 tệp chuyển về. Đếm lại mọi cặp độc lập cho bốn nhánh mới trên từng tập, đối chiếu cả chín chỉ tiêu và trung bình seed với sai số cho phép $10^{-12}$. [Mã kiểm tra](check.py) còn so 270 dòng tương phản sau tiền sử A5v2 với lần chạy trước. Dữ liệu gốc, trọng số và vector được giữ ngoài Git.

| Giao thức | Chỉ tiêu | Hiệu ghép và khoảng 95% | Số cặp và ngưỡng |
|---|---|---|---|
| Phần 4 | [metrics](main/metrics.csv) | [contrasts](main/contrasts.csv) | [counts](main/counts.csv) |
| 5 ảnh, nhóm 1 | [metrics](five/metrics.csv) | [contrasts](five/contrasts.csv) | [counts](five/counts.csv) |
| 5 ảnh, nhóm 2 | [metrics](reserve/metrics.csv) | [contrasts](reserve/contrasts.csv) | [counts](reserve/counts.csv) |

Trong CSV, `on` bắt đầu từ ArcFace ở cuối epoch 30, `original` là lịch gốc, `late` bắt đầu từ A5v2 ở cuối epoch 30. `on_graph` là phép so chính, `on_kl` so A5v2 với A3. `interaction_*` lấy hiệu sau A5v2 trừ hiệu sau A0.
