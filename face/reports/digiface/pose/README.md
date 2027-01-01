# Biến thiên trong cùng người và nhầm lẫn khi đổi camera

**Câu hỏi nghiên cứu** là liệu có thể học từ những thay đổi khi chụp cùng người để giảm số lần người khác vượt điểm của người đúng khi đổi camera. Mô hình thử nghiệm dùng một encoder đã học, một ma trận đủ hạng 512 × 512 và cosine. Không cần ảnh tham chiếu bổ sung để tạo embedding.

**Kết quả chính trên MUCT.** Khi chỉ lật ảnh trong lúc ước lượng phân tán nội lớp, log-TAR tăng 2,18 điểm phần trăm so với WCCN, cùng một lần mã hóa mỗi ảnh khi xác minh. Kết quả lặp trên một bộ ảnh ánh sáng khác của một phần số người đó. Lợi ích giảm khi đổi cách chia tập và chưa vượt rõ phép cắt phóng to. Trên DigiFace, dùng đầu đã hiệu chỉnh tại miền đó còn kém dùng thẳng ArcFace. Bằng chứng hiện tại ủng hộ nghiên cứu thích nghi với điều kiện chụp. Chưa xác nhận một loss mới hoặc một cơ chế riêng cho pose.

[Đối chiếu A7, gradient và pose](TEACHER.md) · [Kế hoạch trước khi chấm](https://github.com/dathuynh1108/diffusion-researchs/blob/0af267c/face/POSE_TRANSFER.md) · [Mã và tái lập](REPRODUCE.md) · [Thử nghiệm khác về độ ổn định ảnh lật](../quality/README.md)

## 1. Từ cấu trúc nội lớp tới lỗi xác minh

ArcFace giám sát ảnh qua các prototype lớp. Hai người có thể tách biệt ở tư thế chính diện nhưng các ảnh của họ lại giống nhau hơn khi đổi góc. Cần đo cả sự lặp lại của đối thủ và ảnh hưởng lên quyết định. Các phép đo dưới đây quan sát mẫu hữu hạn của phân bố ảnh. Chưa ước lượng trực tiếp giao của hai đa tạp liên tục.

- **Nhóm góc nhìn.** Trên 474 người CFP, mỗi lượt 4 ảnh chính diện và 4 ảnh nghiêng, A7 tăng khối lượng đích chéo nhóm của CNN từ 41,85% lên 55,47%. Đích đều là 57,14%. ViT cho kết quả tương tự. [Công thức và kiểm chứng](TEACHER.md) cho thấy A7 có thể nối hai nhóm ảnh. Với cùng logits, đạo hàm của A7 trên mỗi cạnh âm bằng SNN và SupCon. Chưa thấy ưu thế ổn định sau 77 epoch.
- **Đối thủ lặp lại.** Trên [MUCT](overlap/summary.csv), dùng bộ ánh sáng đầu dự đoán người khác có cosine cao nhất ở bộ cuối. Trên 138 người kiểm tra, trung bình 20 tổ hợp khác camera, dự đoán đúng 10,30% khi giữ hai camera, 7,62% khi thay cả hai và 6,45% khi đảo vị trí. Đổi người truy vấn khi giữ camera chỉ đạt 0,99%. Trung bình năm ảnh để dự đoán đạt 11,78%. Có cả thành phần gắn với cặp người lẫn điều kiện chụp. Đây là thống kê thứ hạng trên danh sách cố định.
- **Can thiệp bị loại.** [Loss thử nghiệm](../../../studies/pose_dispersion.py) xét tám người gần mỗi người nhất theo trung tâm từ 32 ảnh học. Với tám ảnh bổ sung mỗi người, tính phương sai của 64 cosine trong mỗi cặp người. Cập nhật một bước chuẩn phổ 0,1 để giảm trung bình phương sai đó trên Graph512. [Phương sai học](dispersion/training.csv) giảm 3,60% và 3,52% nhưng cosine âm trung bình tăng. [Log-TAR validation](dispersion/validation.csv) thay đổi −0,121 và −0,105 điểm trên bộ cân bằng, +0,086 và +0,070 trên bộ năm ảnh. Dừng trước test.

## 2. Dùng biến thiên để học ma trận khoảng cách

Bốn A0 iResNet-18, seed 42–45, học ArcFace 77 epoch trên 1.400 người DigiFace. [MUCT](https://www.milbo.org/muct/muct-details.html) dùng năm camera và hai hoặc ba mã ánh sáng mỗi người. Thiết kế thiếu camera bên trái. Vai trò camera có thể gồm tư thế, vị trí và thiết bị. Mã ánh sáng đầu, giữa, cuối theo thứ tự ký tự của từng người. Chưa đo cường độ hay kiểm tra qua phiên độc lập.

Học ma trận trên 69 người MUCT, chọn hệ số và ngưỡng trên 69 người khác, giữ lại 138 người để chấm. Với mỗi người học có 10 ảnh gốc. WCCN dùng 10 vector đơn vị $x$. Biến thể tăng cường dùng cả 10 vector $x'$ từ ảnh lật ngang. Đặt $W$ là tổng tích ngoài của sai lệch quanh trung bình riêng mỗi người. Đầu ra một lượt là

$$
z(x)=\mathrm{norm}\left((x-\mu)\left[I+\lambda\,512\,W/\mathrm{tr}(W)\right]^{-1/2}\right).
$$

Trong hai nhánh một lượt, $\mu$ là trung bình ảnh gốc của 69 người học. Mỗi phương pháp có ngưỡng riêng. Hai nhánh hai lượt dùng hướng trung bình của ảnh gốc và ảnh lật làm đầu vào và để ước lượng $\mu$. WCCN hai lượt fit trên các hướng đó. Đầu tăng cường hai lượt vẫn dùng 20 vector riêng.

**Sàng lọc.** [Giảm các hướng thay đổi trung bình theo camera và ánh sáng](shared/validation.csv) đạt 35,59% so với 28,94% sau trừ tâm chung. [Mở rộng lưới hệ số](diffuse/best.csv) đưa WCCN lên 52,23%, cao hơn đồ thị 51,93% và gần bằng phần dư đồ thị 52,26%. [Tách camera, ánh sáng và tương tác](components/validation.csv) cho tối đa 52,52% khi nhân đôi tương tác. [Thêm ảnh lật](parity/best.csv) đạt 55,34%. Hai phương pháp chính cùng chọn $\lambda=100$. Mô hình gốc chưa qua thích nghi chỉ đạt 19,04% trên validation. Phần lớn chênh lệch với ArcFace gốc đến từ việc fit trên miền đích.

## 3. Kiểm tra trên người mới

Log-TAR là diện tích dưới TAR theo $\log_{10}\mathrm{FMR}$ từ −4 tới −3, khoảng rộng một đơn vị. TAR và FMR thực dùng ngưỡng hiệu chỉnh ở FMR đích 0,1%. Ở nhóm có bộ thứ ba, giữ nguyên ngưỡng. [Điểm](transfer/scores.csv) · [Hiệu ghép](transfer/effects.csv) · [Theo seed](transfer/points.csv) · [Kiểm tra ảnh](middle/audit.csv)

| So sánh, một lượt | WCCN | Thêm ảnh lật | Hiệu log-TAR và khoảng 95%, điểm % | FMR thực WCCN → thêm ảnh lật |
|---|---:|---:|---:|---:|
| Đầu với cuối, 138 người | 55,483% | 57,658% | +2,175 [0,659 đến 3,703] | 0,1195% → 0,1240% |
| Đầu và cuối với giữa, 100 người | 58,548% | 60,965% | +2,417 [0,802 đến 4,192] | 0,1818% → 0,1941% |

Cả bốn seed tăng ở cả hai phép thử. Cận dưới đồng thời một phía cho bốn hiệu theo kế hoạch lần lượt +0,355 và +0,616 điểm ở một lượt, −0,458 và −0,642 điểm ở hai lượt. Chỉ nhánh một lượt qua tiêu chí. Mỗi lần dùng 2.000 bootstrap ghép theo danh tính test, trọng số cặp giả bằng tích trọng số hai người, trung bình bốn seed trong mỗi lượt. Khoảng phụ thuộc mẫu fit, mô hình và ngưỡng. Hai tập kiểm tra có chung 100 người. Nhóm giữa có 995 ảnh mới từ 199 người, chỉ 500 ảnh của 100 người test đi vào phép chấm này.

![Hiệu log-TAR của bổ sung ảnh lật so với WCCN trong từng giao thức](effects.png)

**Lợi ích và giới hạn vận hành.** Tại đúng 472 nhận nhầm trong 472.650 cặp giả, [số nhận đúng](mechanism/points.csv) tăng từ 2.289,5 lên 2.352,25 trên 3.450 cặp thật, trung bình bốn seed. Với bộ thứ ba ở đúng 495 nhận nhầm trong 495.000 cặp giả, số nhận đúng tăng từ 3.371,75 lên 3.448 trên 5.000. Chuyển thẳng ngưỡng cho FMR thực vượt mục tiêu ở cả hai phương pháp. Khoảng 95% cho thay đổi FMR đều chứa 0 trong hai phép thử này.

## 4. Giải thích cơ chế và phản chứng

**Khác biệt ở đuôi điểm.** Trên 138 người, trung bình 20% cosine thật thấp nhất giảm từ 0,1839 xuống 0,1788. Trung bình 0,1% cosine giả cao nhất giảm từ 0,3296 xuống 0,3105. Ngưỡng ở cùng số nhận nhầm hạ từ 0,2990 xuống 0,2819. Các đuôi được chọn lại sau biến đổi. Kết quả xếp hạng tốt hơn dù nhóm dương khó có điểm thấp hơn.

**Đối thủ xem trước qua ảnh khác.** Dùng duy nhất bộ giữa của 100 người để chọn năm người khác có điểm A0 cao nhất, theo từng tổ hợp camera. Chấm ảnh ở hai đầu trên cùng danh sách. Tính tỷ lệ có ít nhất một đối thủ bằng hoặc vượt điểm thật. [Khác camera](intrusions/effects.csv) giảm từ 10,55% xuống 9,01%, cùng camera từ 4,15% xuống 4,00%. Khi dùng toàn bộ 99 người khác, hai mức giảm là 2,575 và 0,800 điểm. [Chênh lệch mức giảm](intrusions/contrasts.csv) là 1,775 điểm [0,775 đến 2,775]. Tuy nhiên, với năm đối thủ, chênh lệch mức giảm so với chọn ngẫu nhiên khi khác camera chỉ đạt 0,488 điểm [−0,025 đến 1,000]. Chưa tách được tác dụng riêng lên nhóm dễ nhầm. Khoảng ghép theo người truy vấn trên danh sách cố định. Đây là xếp hạng, khác với FMR của xác minh 1:1.

**Thành phần nào hữu ích?** Gọi $m=(x+x')/2$ và $h=(x-x')/2$. Trước khi chia trace, khi lấy trung bình mỗi ảnh, có đẳng thức

$$
W_{\rm aug}=W_{\rm within}(m)+\mathbb E[hh^\top].
$$

Hạng chéo mất đi khi cộng hai bản. [Tách hai thành phần và chọn lại hệ số](mechanism/effects.csv) cho thấy bổ sung hạng thứ hai hơn chỉ dùng trung bình chưa chuẩn hóa 2,916 và 2,357 điểm log-TAR. [Tráo trục của $h$](transfer/effects.csv) giữ phổ của riêng hạng đó nhưng làm mất 3,844 và 2,970 điểm. Tuy vậy, trừ tâm riêng cho bản gốc và bản lật rồi lấy trung bình hai phân tán chỉ kém 0,058 và 0,069 điểm, cả hai khoảng chứa 0. Tráo thứ tự các ảnh lật trong cùng người giữ nguyên $W_{\rm aug}$ theo định nghĩa. Không thể quy lợi ích cho việc ghép đúng từng cặp ảnh gốc và lật.

**Tính ổn định.** Khi [chia lại 138 người phát triển thành hai nhóm 69](resplit/validation.csv) mười lần, thêm ảnh lật thắng WCCN 9/10 lần về log-TAR, trung bình +0,846 điểm, khoảng quan sát −0,169 đến +2,372. Đây là các lần chia có chung người. [So cùng ngân sách](augment/effects.csv) với cắt giữa 106 rồi nội suy về 112, được chọn trên [validation](augment/validation.csv) trong ba cách bổ sung khác, chênh chỉ +0,366 điểm [−0,911 đến 1,740].

## 5. Điều kiện chuyển sang dữ liệu khác

**Giữ lại từng camera.** Bổ sung sau phân tích chính. Lần lượt bỏ một trong năm camera khỏi bước học, chọn phương pháp và hiệu chỉnh ngưỡng. Dùng 12 tổ hợp có thứ tự giữa bốn camera còn lại để chọn, tám tổ hợp chứa đúng một đầu ở camera giữ lại để chấm. Mỗi lượt có 1.104 cặp thật và 151.248 cặp giả trên 138 người kiểm tra. [Mỗi lần chọn riêng](nested/selection.csv) đều cho $\lambda=100$ và cắt phóng to là đối chứng bổ sung tốt nhất. Đối chiếu [hệ số cố định](unseen/effects.csv) cho cùng kết luận.

| [Trung bình năm camera](nested/scores.csv) | Log-TAR | TAR tại ngưỡng chuyển | FMR thực |
|---|---:|---:|---:|
| WCCN | 47,923% | 60,426% | 0,1284% |
| WCCN với ảnh cắt phóng to | 50,823% | 65,236% | 0,1550% |
| WCCN với ảnh lật | 51,195% | 64,601% | 0,1444% |

[Hiệu log-TAR ghép](nested/effects.csv) so với WCCN là +3,272 điểm [1,828 đến 4,807], so với cắt phóng to +0,372 [−0,960 đến 1,706]. So với WCCN, **FMR thực tăng** 0,0159 điểm [0,0016 đến 0,0325]. Mỗi mẫu bootstrap dùng chung trọng số người qua năm lượt trước khi lấy trung bình. Camera đã xuất hiện ở các nghiên cứu trước. Phép thử này đánh giá đầu học lại khi thiếu một camera, chưa xác nhận chuyển sang bộ dữ liệu hoàn toàn mới.

**MobileFaceNet.** Trên [ảnh sạch MUCT](mobile/scores.csv), ba phương pháp đều đạt trần log-TAR 100%. Sau căn chỉnh, [chọn trên validation](mobile/validation.csv) phép giảm kích thước xuống 16 × 16 rồi đưa về 112 × 112 để kiểm tra độ nhạy. Dùng cùng mức suy giảm nhân tạo cho cả học và đánh giá. Gốc đạt 73,45%, WCCN 78,24%, thêm ảnh lật 80,59%. [Chênh lệch](mobile/effects.csv) +2,35 điểm [0,22 đến 4,64]. FMR chuyển ngưỡng lần lượt 0,0942%, 0,1659% và 0,1583%. Không suy rộng sang camera độ phân giải thấp thật. Chưa rõ người MUCT có từng xuất hiện trong tập huấn luyện của MobileFaceNet hay không.

**DigiFace phần 5.** Học lại riêng trong miền trên 69 người, chọn trên 931 và chấm trên 1.000 người. [Kết quả](digiface/scores.csv) với $\lambda=100$ chỉ đạt 65,67% khi thêm ảnh lật, thấp hơn tráo hướng 66,23%. [Chọn lại hệ số](digiface/validation.csv) cho cả hai được 0,1 ở biên dưới lưới. Đạt 80,11% với ảnh lật, 80,06% với WCCN, **80,83% ở A0 gốc**. [Hiệu so A0](digiface/effects.csv) là −0,726 điểm [−1,012 đến −0,463]. Chưa tối ưu hệ số dưới 0,1. Không áp dụng mặc định ma trận thích nghi này cho mọi miền.

## 6. Đóng góp có thể bảo vệ

[View-object manifolds](https://arxiv.org/abs/1503.06813) đã dùng cấu trúc biến thiên góc nhìn để tách thông tin về đối tượng và tư thế. [Manifold Tangent Classifier](https://papers.neurips.cc/paper_files/paper/2011/file/d1f44e2f09dc172978a4d3151d11d63e-Paper.pdf#page=5) dùng tiếp tuyến để kiểm soát độ nhạy. [PoseFace](https://arxiv.org/abs/2107.11721) đưa pose vào học nhận diện. [ISDA](https://proceedings.neurips.cc/paper_files/paper/2019/file/15f99f2165aa8c86c9dface16fefd281-Paper.pdf#page=4) đã xét hiệp phương sai nội lớp theo hướng phân biệt với lớp đối thủ. Việc quan tâm tới hướng biến thiên có tiền lệ rõ.

[WCCN](https://www.isca-archive.org/interspeech_2006/hatch06_interspeech.pdf) có nguồn gốc trong nhận diện người nói. [Lu và cộng sự](https://www.comm.toronto.edu/~kostas/Publications2008/pub/proceed/113.pdf#page=3) đã bổ sung ảnh lật khi học R-LDA cho khuôn mặt. [Dao và cộng sự](https://proceedings.mlr.press/v97/dao19b/dao19b.pdf#page=5) phân tích vai trò trung bình và phương sai khi tăng cường dữ liệu. Đối chiếu theo cơ chế này chưa xác lập quyền ưu tiên cho công thức.

Phần có bằng chứng là **đo khi nào hướng biến thiên nội lớp giúp tách người ở camera không dùng để fit**, với đối chứng cùng số lượt, phổ giữ nguyên, đổi người, giữ riêng camera và kiểm tra cả thứ hạng lẫn ngưỡng chuyển. Một giả thuyết còn mở là chọn các biến thiên theo khả năng giảm xâm nhập của đối thủ trên ảnh độc lập trong khi giữ FMR chuyển ngưỡng. Chỉ có cơ sở nhận đóng góp phương pháp riêng khi vượt WCCN với tăng cường thông thường trên một miền ảnh thật khác và không đánh đổi FMR ở mức vận hành đã định. Các thí nghiệm trên chưa đạt bước này.

[Mô hình đã xuất và kiểm tra](export/audit.json) dùng A0 seed 42, đầu một lượt fit trên 69 người MUCT. Đầu vào RGB đã căn chỉnh 112 × 112. Tệp lớn và dữ liệu theo người chỉ lưu cục bộ.
