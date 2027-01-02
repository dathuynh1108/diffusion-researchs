# Khi nào trừ biến thiên dự đoán từ kênh giúp xác minh khuôn mặt?

**[Thí nghiệm tiếp theo trên bản đồ không gian](readout/README.md)** vượt hai đối chứng WCCN trên MUCT và FEI sau khi học riêng từng bộ. Chuyển thẳng sang Pgu-Face không vượt WCCN. Các số liệu bên dưới thuộc đầu kênh ban đầu.

**Kết quả chính.** Trên MUCT, dùng trung bình các kênh tích chập để dự đoán và trừ một phần biến thiên của embedding giúp nhận đúng thêm trung bình **63,5 trong 3.450 cặp thật** ở cùng 472 lần nhận nhầm. Trên FEI, phép đó làm mất 15 trong 2.500 cặp thật ở cùng 247 lần nhận nhầm. Tiêu chí tăng log-TAR trên cả hai bộ đã **không đạt**. Bằng chứng mạnh nhất thuộc về thích nghi giữa các đợt chụp trên MUCT. Chưa đủ bằng chứng cho khả năng khử pose tổng quát.

[Thiết kế đã khóa](https://github.com/dathuynh1108/diffusion-researchs/blob/658601a/face/CHANNEL_TRANSFER.md) · [Công thức và mã](../../../studies/channel_transfer.py) · [Tái lập và xuất mô hình](REPRODUCE.md) · [Đối chiếu với A7](../pose/TEACHER.md)

**[Kiểm tra bổ sung về tâm người và nhãn](centering/README.md).** Mỗi bộ có một cặp mã rất giống nhau nằm ở hai tập khác nhau. Chưa xác nhận trùng người. Khi loại cả hai mã rồi học và hiệu chỉnh lại, chênh lệch log-TAR vẫn là +1,70 điểm trên MUCT và −0,70 trên FEI. Phần bị trừ còn tín hiệu phân biệt. Giữ nguyên mọi tâm khi học bằng một ràng buộc tuyến tính chung buộc phép trừ về 0 nếu ma trận tâm có hạng đầy đủ.

![Hiệu log-TAR ghép theo người trên MUCT và FEI](effects.png)

## 1. Vấn đề còn lại sau ArcFace

[ArcFace](https://openaccess.thecvf.com/content_CVPR_2019/papers/Deng_ArcFace_Additive_Angular_Margin_Loss_for_Deep_Face_Recognition_CVPR_2019_paper.pdf#page=3) cộng margin vào góc của lớp đúng. Xác suất các lớp sai thay đổi qua mẫu số softmax. Đạo hàm không trực tiếp điều khiển thứ hạng của người dễ nhầm trên hai camera mới. Trong [A7](../pose/TEACHER.md), phần đạo hàm khác SNN và SupCon ở cùng logits chỉ phân bố lại lực trên các cạnh dương. Kết quả sau 77 epoch không ủng hộ tiếp tục tăng số bước diffusion.

**Phần nào của thay đổi embedding giữa hai ảnh cùng người có thể dự đoán được từ một ảnh ở người mới, và việc trừ phần đó có giảm nhầm lẫn ở đuôi phân bố không?** [Trên nhóm phát triển MUCT](overlap/README.md), tám trục phương sai nội lớp lớn nhất học từ 69 người giữ 29,47% phương sai trong người và 18,71% phương sai giữa tâm người trên 69 người khác. Chỉ dựa vào độ trùng không gian riêng dễ nhầm hiệu ứng này với tính bất đẳng hướng chung của encoder.

## 2. Ước lượng từ các thay đổi trong cùng người

Bốn iResNet-18 A0 đã học ArcFace trên 1.400 người DigiFace trong 77 epoch. Giữ nguyên encoder. Gọi $u$ là vector trung bình không gian của 512 kênh trên lưới 7 × 7 ngay trước khi trải phẳng, $z$ là embedding 512 chiều đã chuẩn hóa L2. Mỗi người có mười ảnh gốc, mười ảnh lật và mười ảnh cắt giữa 106 rồi đưa về 112. Trừ tâm riêng của mỗi nhóm người × phép biến đổi khỏi $u$ và $z$ để thu được hai ma trận hàng $U,Z$. Học bằng bình phương tối thiểu có điều chuẩn

$$
B=\arg\min_D\|Z-UD\|_F^2+\tau\|D\|_F^2,\quad
\tau=\|U\|_F^2/512.
$$

Khi các nhóm có cùng số ảnh, hạng đầu tỷ lệ với tổng sai số dự đoán $z_i-z_j$ từ $u_i-u_j$ trên mọi cặp cùng nhóm. Bước này không yêu cầu chỉ định hard positive hay học lại một phân phối láng giềng. Hệ số $B$ được học trên thay đổi, nhưng khi suy luận chỉ có một ảnh. Dùng tâm chung $\mu$ từ ảnh gốc của người học và tính

$$
r=(z-\mu_z)-(u-\mu_u)B,\qquad
e=\mathrm{norm}\left(r[I+\lambda\,512\,W/\mathrm{tr}(W)]^{-1/2}\right).
$$

$W$ là phân tán của $r$ quanh trung bình từng người, gộp cả ba phép biến đổi. Đối chứng WCCN cùng ảnh đặt $B=0$ rồi ước lượng lại $W$. Cả hai chỉ mã hóa một lần và so cosine. Không cần nhãn, ảnh lật, mã camera hoặc kho tham chiếu khi tạo embedding. **Rủi ro** là $u-\mu_u$ còn chứa khác biệt giữa người. Một dự đoán tốt trong tập học vẫn có thể xóa thông tin phân biệt cần cho xác minh.

[Metadata Normalization](https://openaccess.thecvf.com/content/CVPR2021/papers/Lu_Metadata_Normalization_CVPR_2021_paper.pdf#page=4) đã dùng hồi quy kiểm soát nhãn để trừ thành phần do biến phụ. Với biến chỉ báo nhóm, khử hệ số nhóm dẫn tới bước trừ tâm ở trên. [DAL](https://openaccess.thecvf.com/content_CVPR_2019/papers/Wang_Decorrelated_Adversarial_Learning_for_Age-Invariant_Face_Recognition_CVPR_2019_paper.pdf#page=3) đã có nhánh trừ thành phần tuổi. [WCCN](https://www.isca-archive.org/interspeech_2006/hatch06_interspeech.pdf) cũng có trước. Phần được kiểm chứng ở đây là việc dùng tín hiệu nội tại cùng lượt suy luận thay cho metadata quan sát được, đo riêng tác dụng của khớp cặp và điều kiện chuyển. Chưa xác lập tính mới của công thức hồi quy.

## 3. Kiểm định chính và giữ lại điều kiện chụp

[MUCT](https://milbo.org/muct/muct-details.html) có năm camera và nhiều bộ ánh sáng, chia 69 người học, 69 người hiệu chỉnh và 138 người kiểm tra. So năm camera ở bộ đầu với năm camera ở bộ cuối của mỗi người, theo thứ tự mã ánh sáng. Trên [FEI](https://fei.edu.br/~cet/facedatabase.html), chia 50/50/100, so ảnh 1–5 với 6–10. Đây là vị trí trong chuỗi xoay, không có số đo góc. Học lại đầu trên từng bộ. Cả hai bộ từng được nghiên cứu trong repo. FEI không dùng để chọn lớp lấy đặc trưng.

Log-TAR là diện tích dưới TAR theo $\log_{10}\mathrm{FMR}$ từ −4 tới −3. Từng phương pháp chọn $\lambda$ theo trung bình bốn seed trên validation. Mỗi seed có ngưỡng riêng. Các khoảng 95% dùng 2.000 bootstrap theo người kiểm tra, trọng số cặp giả bằng tích trọng số hai người, ghép seed, phương pháp và lượt giữ camera. Các khoảng có điều kiện trên encoder, nhóm học và ngưỡng đã chọn.

| Giao thức | WCCN → hiệu chỉnh kênh, log-TAR | Hiệu và khoảng 95%, điểm % | TAR chuyển | FMR chuyển |
|---|---:|---:|---:|---:|
| [MUCT chính](muct/scores.csv) | 58,17 → 59,97% | +1,80 [0,54 đến 2,95] | 71,03 → 72,46% | 0,1342 → 0,1252% |
| [FEI chính](fei/scores.csv) | 79,47 → 78,98% | −0,48 [−2,72 đến 1,28] | 87,46 → 86,52% | 0,1288 → 0,1206% |
| [MUCT bỏ từng camera](muct/effects.csv) | 51,96 → 53,48% | +1,53 [0,28 đến 2,61] | 65,96 → 66,20% | 0,1541 → 0,1333% |
| [FEI bỏ ảnh 1 và 10](fei/effects.csv) | 45,66 → 43,71% | −1,94 [−4,83 đến 0,33] | 55,03 → 52,58% | 0,0600 → 0,0553% |

Hai dòng đầu là kiểm định chính. Tiêu chí định trước đòi phân vị 2,5% của hiệu ở cả hai bộ đều dương. Trên MUCT thắng bốn seed, trên FEI thắng một. Hai dòng sau loại hẳn điều kiện khỏi bước học, chọn hệ số và hiệu chỉnh ngưỡng. Chênh lệch FMR khi bỏ từng camera là −0,0208 điểm [−0,0387 đến −0,0075]. Tại ngưỡng hiệu chỉnh đích **0,1%**, FMR thực vẫn vượt đích trên MUCT. Hạ đích hiệu chỉnh xuống 0,05% cho FMR trung bình 0,0685% ở MUCT chính và 0,0754% khi giữ camera, TAR còn 66,66% và 60,17%. Các mức trung bình này không bảo đảm giới hạn trên từng camera.

## 4. Điều gì đã thay đổi?

**Phân bố điểm.** [Ở cùng ngân sách nhận nhầm](tail/README.md) trên MUCT, đầu mới lấy lại 122,25 cặp thật nhưng mất 58,75 cặp, trung bình mỗi seed. Trong 472 nhận nhầm, 346 cặp trùng nhau. Trung bình cosine của 20% cặp thật thấp nhất giảm 0,00663 nhưng trung bình 472 cặp giả cao nhất giảm 0,01539. Trên FEI, trung bình điểm thật giảm 0,06424, lớn hơn mức giảm ngưỡng 0,05756. Các đuôi được chọn lại sau biến đổi. Kết quả là thay đổi tương đối giữa hai phân bố. Không suy ra lực đẩy trên một cặp âm cụ thể.

**Biến thiên được lấy đi.** [Phân rã trước WCCN](variation/README.md) cho thấy giảm 82,41% và 83,09% phần dịch chuyển trung bình theo điều kiện ở MUCT và FEI. Đồng thời mất 17,98% và 14,24% phương sai giữa các tâm người. Phần tương tác người × điều kiện và sai số chỉ giảm 15,54% và 5,48%. Xóa được dịch chuyển chung không đủ để dự báo log-TAR. Tỷ lệ phương sai giảm cũng không đo trực tiếp lượng thông tin nhận dạng đã mất.

**Tách đợt chụp và camera.** [Trên cùng 138 người MUCT](conditions/README.md), lợi ích khi giữ camera và đổi đợt là +2,19 điểm, so với +0,28 khi đổi camera trong cùng đợt. Chênh +1,91 điểm có dải đồng thời [0,09 đến 3,73] cho ba tương phản. Nhóm cùng đợt đã đạt 97% trước hiệu chỉnh. Góc, thiết bị, thời điểm và biểu cảm còn lẫn nhau. Với [bộ ánh sáng thứ ba](middle/effects.csv) trên 100 người trong số đó, lợi ích là +0,51 điểm [−0,76 đến 1,92], chưa xác nhận được.

**Phản chứng về độ sáng.** [Ảnh 13–14 FEI](extra/README.md) có cường độ trung bình thấp hơn chuỗi 1–10. Trên 91 người có đủ ảnh, lợi ích +2,60 điểm [−0,86 đến 5,63] chưa chắc chắn. [Can thiệp sau căn chỉnh](../../../CHANNEL_EXPOSURE.md) nhân pixel của một đầu cặp với 0,55. So với ảnh gốc, lợi ích thay đổi +0,16 điểm [−1,26 đến 1,53] trên [MUCT](exposure/muct.csv) và +1,15 [−0,52 đến 2,63] trên [FEI](exposure/fei.csv). Trên FEI, giảm độ nét một phía cho thay đổi +1,94 điểm, cũng chưa rõ. Không quy lợi ích cho riêng độ sáng.

## 5. Các đối chứng và giới hạn đóng góp

- [Khớp cặp khi học](muct/effects.csv). Trên MUCT, đầu kênh vượt hồi quy toàn cục +3,90 điểm, tráo ảnh trong từng nhóm +1,40 [0,16 đến 2,66], chỉ học từ phép biến đổi của cùng ảnh +1,82. Gộp ba biến đổi rồi trừ tâm người chỉ kém 0,11 [−0,14 đến 0,39]. [FEI](fei/effects.csv) không xác nhận ưu thế so với tráo ảnh. Chưa chứng minh cần tách từng biến đổi.
- [Các nguồn dự đoán](sources/best.csv), chỉ trên validation. Dùng chính $z$ thay $u$ đạt 56,24% trên MUCT so với 58,12% của đầu kênh. Chỉ dùng chênh lệch hai bộ ánh sáng cùng camera đạt 57,91%, còn chênh giữa camera cùng bộ đạt 56,50%. Phạt thêm thay đổi giữa các tâm hoặc chỉ dùng cặp liền kề trên FEI chưa vượt WCCN. Thay số mũ làm trắng bằng 0,25, 0,75 hoặc 1 cũng không cải thiện hai nhánh chính trên lưới đã xét.
- [Ngân sách](budget/effects.csv). Tăng ảnh học WCCN từ 30 lên 50 bằng dịch ngang và giảm sáng, chênh còn +1,00 điểm [−0,38 đến 2,25]. Khi [cả hai cùng dùng 50](five/effects.csv), log-TAR là 58,97% và 60,06%, chênh +1,09 [−0,24 đến 2,20] trên bốn seed đều dương. TAR chuyển tăng +1,15 [0,50 đến 1,80]. Lợi ích log-TAR của đầu 50 so với đầu 30 chỉ +0,09 điểm. Giữ cấu hình 30 đã khóa.
- [Độ nhạy với cách chia](resplit/summary.csv). Chia lại người phát triển mười lần, cùng $\lambda=100$ trên MUCT cho +2,21 điểm và 9/10 lần dương. Trên FEI, cùng $\lambda=10$ hoặc 30 đều cho +0,76 và 6/10 lần dương. Các lượt chia có người trùng nhau.
- [Đổi loss của encoder](backbones/effects.csv). Giữ $\lambda=100$ trên MUCT. Cải thiện so với WCCN trên chính encoder đó là +1,63 [−0,03 đến 3,06] với U (SupCon), +1,85 [0,65 đến 3,04] với Cut (A7). FMR chuyển tăng nhẹ ở hai nhánh. [Điểm tuyệt đối](backbones/scores.csv) sau hiệu chỉnh là 60,42% với U và 59,89% với Cut. Không có cơ sở cho rằng cần teacher.
- [MobileFaceNet](mobile/best.csv) trên validation MUCT sạch đạt trần. Khi giảm xuống 16 × 16 rồi phóng lại, mở rộng lưới WCCN đến $\lambda=1$ cho 86,89%, so với 86,57% khi học thêm lật và cắt. [DigiFace phần 5](synthetic/best.csv) cho lợi ích dưới 0,02 điểm khi giảm hệ số và không trừ tâm. Hai phép thử này chỉ kiểm tra WCCN và tăng cường ảnh. Chưa thử đầu kênh trên MobileFaceNet.

## 6. Phạm vi có thể bảo vệ

Đóng góp thực nghiệm là phép kiểm tra một giả thuyết về hình học nội danh tính bằng mô hình một lượt, đối chứng cùng lượng ảnh, thay đổi camera, kiểm tra cặp nhầm và phân rã biến thiên. Trên MUCT có lợi ích so với đối chứng cùng 30 ảnh, kể cả camera giữ lại. Trên FEI, giảm dịch chuyển chung mạnh nhưng xác minh giữa hai nửa chuỗi xoay không cải thiện. Chưa có bằng chứng về một phương pháp bất biến tư thế phổ quát, chuyển trực tiếp giữa hai miền hay ưu thế trên mô hình mạnh huấn luyện quy mô lớn. Không sử dụng kết quả này để đặt ngưỡng triển khai.
