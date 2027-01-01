# Khi teacher và student gần trùng trên ảnh học, điều gì xảy ra nếu thay ảnh?

Ở cuối lịch A5v2, chỉ thay bằng ảnh mới **của đúng những người đã học** làm KL có điều kiện bước bốn tăng từ $1{,}10\times10^{-6}$ lên $1{,}43\times10^{-4}$ nat. Đây là tỷ số hai trung bình bằng **129,91**. Trung vị tăng **22,68 lần**. Với encoder chỉ học ArcFace, hai tỷ số là 119,16 và 21,97. Như vậy hiện tượng vẫn xuất hiện khi chưa từng dùng loss teacher để cập nhật trọng số.

[Thiết kế theo nhóm](https://github.com/dathuynh1108/diffusion-researchs/blob/83a9ad3/face/IMAGE_NOVELTY_PLAN.md) · [Đổi khối cùng người](https://github.com/dathuynh1108/diffusion-researchs/blob/3ab5bf2/face/IMAGE_NOVELTY_PLAN.md) · [Đổi một ảnh](https://github.com/dathuynh1108/diffusion-researchs/blob/4d8297a/face/IMAGE_NOVELTY_PLAN.md) · [Tái lập](REPRODUCE.md)

## 1. Đo phần nào của teacher?

Với ma trận chuyển tiếp $P$ từ embedding, teacher $T$ bỏ các cạnh sai danh tính rồi chuẩn hóa từng hàng. Cả hai dùng cùng encoder. Tại bước bốn, $m_4$ là xác suất student kết thúc đúng người, $S_4$ là phân phối điểm cuối sau khi điều kiện hóa trên người đó. Tính trên từng hàng rồi lấy trung bình

$$
D_{\rm KL}(T^4_i\Vert P^4_i)=-\log m_{i4}+\underbrace{D_{\rm KL}(T^4_i\Vert S_{i4})}_{C_{i4}}.
$$

A3 tối ưu hạng đầu. A5v2 thêm mười lần hạng thứ hai. Cả hai lấy trung bình các bước 1–4. Ở bước một, KL có điều kiện bằng 0 theo định nghĩa. $C_4$ gần 0 chỉ cho biết hai phân phối **sau khi đã biết đúng người** gần nhau. Ví dụ trên ảnh học ở epoch 77, student vẫn kết thúc sai người trong 18,93% xác suất, trong khi teacher luôn kết thúc đúng người. [Định nghĩa và các probe trong vòng học](../image/MECHANISM.md) dùng lô và chế độ khác.

## 2. Khớp nguồn, danh tính và vị trí trong lô

Từ cùng ZIP phần 1 của DigiFace, chọn 288 trong 1.400 người học. Tạo hai nhóm, mỗi nhóm dùng tám ảnh mỗi người. Nhóm thứ nhất lấy từ 32 ảnh học. Nhóm thứ hai lấy từ 40 ảnh chưa sử dụng. Mỗi nhóm lấy hai ảnh trong từng khối 18 số tệp. Quy tắc này cân bằng số ảnh theo khối, chưa bảo đảm góc mặt hay độ khó khớp từng ảnh. Nhóm thứ ba gồm 288 trong 300 người phát triển, có theo dõi khi huấn luyện nhưng không cập nhật tham số. Pilot test chỉ tham gia rà trùng RGB. Không ảnh giữ lại nào bị loại vì trùng, cũng không tìm thấy ảnh trùng sau lật ngang ở nhóm thứ hai. Chưa kiểm tra các trường hợp gần trùng khác.

Mỗi nhóm có 18 lô rời nhau, 16 người × 8 ảnh, tổng 2.304 hàng mỗi seed. Hai nhóm đầu giữ nguyên cả danh tính và 15 người cùng lô ở đúng vị trí. Nhóm thứ ba thay cả người và bạn cùng lô. Các checkpoint gốc dùng cùng lượt chọn ảnh, cùng chế độ eval FP32, không lật. Tính đồ thị và KL ở FP64. Trung bình bốn thống kê riêng của seed 42–45, kể cả với trung vị. Tỷ số lấy sau khi trung bình.

| A5v2, epoch 77 | Ảnh học | Ảnh mới cùng người | Người phát triển |
|---|---:|---:|---:|
| $C_4$ trung bình, nat | 0,000001104 | 0,000143454 | 0,003783735 |
| $C_4$ trung vị, nat | 0,000000743 | 0,000016861 | 0,000076561 |
| Tỷ trọng KL của 1% hàng lớn nhất | 8,29% | 47,71% | 71,38% |
| $m_4$ | 81,07% | 64,55% | 53,96% |
| Tỷ trọng $10C$ trong loss phụ, bốn bước | 0,00692% | 0,34948% | 3,98515% |
| Độ lệch gradient A5v2 với A3 | 3,05% | 14,11% | 51,38% |

Độ lệch là $\lVert g_5-g_3\rVert_2/\lVert g_5\rVert_2$ trên **embedding đơn vị** trong mỗi lô. Các gradient được tính lại trên cùng vector, trước hệ số phụ. Giá trị này không đo dịch chuyển tham số. Cả hai bước tăng trung bình $C_4$ của A5v2 đều xảy ra ở 18/18 lô trong từng seed. Nhóm phát triển cao hơn ảnh mới cùng người 26,38 lần về trung bình và 4,54 lần về trung vị. Mẫu số nhỏ và phần đuôi có ảnh hưởng lớn.

## 3. Thời điểm hình thành chênh lệch

Phân tích bổ sung sau khi quan sát chênh lệch cuối lịch. Nạp lại ba checkpoint trên cùng quỹ đạo. Epoch 2 chỉ dùng ArcFace, từ epoch 3 dùng A5v2. CDNV là trung bình trên 41.328 cặp người của $(V_i+V_j)/(2\|\mu_i-\mu_j\|^2)$, với $V_i$ là trung bình bình phương khoảng cách đến tâm của tám ảnh. Thống kê này đo mức phân tán nội lớp so với khoảng cách giữa các lớp.

| Epoch | $C_4$ ảnh học | $C_4$ ảnh mới | $C_4$ người phát triển | CDNV tương ứng |
|---:|---:|---:|---:|---|
| 2 | 0,452847 | 0,444626 | 0,461452 | 3,311 / 3,276 / 3,373 |
| 30 | 0,0007370 | 0,0015247 | 0,0051542 | 0,272 / 0,309 / 0,349 |
| 77 | 0,000001104 | 0,000143454 | 0,003783735 | 0,125 / 0,226 / 0,301 |

$C_4$ giảm trong cả ba nhóm. Tỷ số giữa ảnh mới và ảnh học lần lượt là 0,98, 2,07 và 129,91. Riêng từ epoch 30 đến 77, $C_4$ giảm khoảng 667 lần trên ảnh học và 10,6 lần trên ảnh mới. CDNV vẫn giảm trên ảnh mới. Tỷ số CDNV ở cuối lịch chỉ khoảng 1,81 lần. Hai thống kê đo hai khía cạnh khác nhau. Ba checkpoint không xác định được epoch đầu tiên xuất hiện chênh lệch.

![KL trung bình ở ba thời điểm và khi thay ảnh trong lô](photos.png)

## 4. Khối ảnh nào làm thay đổi KL?

Cố định cả 16 danh tính và trọng số encoder. Lần lượt chọn một người làm mốc, thay tám ảnh của người đó hoặc 120 ảnh của 15 người còn lại. Tính lại toàn đồ thị và chỉ đọc tám hàng của người mốc. Đơn vị dưới đây là **một phần triệu nat**. Cột cuối loại đường đi rời người mốc rồi quay về trước khi chuẩn hóa student.

| Ảnh thay | $C_4$ A0 | $C_4$ A5v2 | Trung vị A5v2 | $C_{\rm stay}$ A5v2 |
|---|---:|---:|---:|---:|
| Không thay | 1,130 | 1,104 | 0,743 | 0,875 |
| Chỉ người mốc | 111,275 | 120,083 | 13,289 | 105,142 |
| Chỉ 15 người khác | 1,400 | 1,373 | 0,858 | 0,832 |
| Cả lô | 134,675 | 143,454 | 16,861 | 109,661 |

Ở A5v2, thay riêng ảnh người mốc làm trung bình tăng 108,74 lần. Thay toàn bộ ảnh của 15 người khác chỉ tăng 1,24 lần. Đặt $a,b,c,d$ là bốn giá trị theo thứ tự trên. Trong mức tăng $d-a$, phần $b-a$ chiếm 83,58%, $c-a$ chiếm 0,19% và phần tương tác $d-b-c+a$ chiếm 16,23%. Tương tác dương ở cả bốn seed. Đây là phân rã thay đổi trung bình ở cấu hình cụ thể này. Ngay khi chỉ giữ các đường không rời lớp, hiệu ứng khi thay riêng người mốc vẫn lớn.

## 5. Thay một ảnh, bảy hàng giữ nguyên có đổi không?

Chọn **288 người học khác** từ vị trí [288, 576) trong cùng hoán vị. Các trọng số đã học trên những danh tính này, nhưng không ai trong nhóm tham gia mục 4. Mỗi người có tám vị trí. Lần lượt thay một ảnh, giữ nguyên bảy ảnh còn lại cùng người và mọi ảnh khác người. Với mỗi phép thay, đọc riêng hàng của ảnh vừa thay và trung bình của bảy hàng cũ. Ghép từng số với đúng hàng hoặc trung bình bảy hàng tương ứng trước khi thay. Làm tiếp phép đối xứng khi thay bảy ảnh.

| Số ảnh mới cùng người | Hàng quan sát | $C_4$ A0 | $C_4$ A5v2 | Trung vị chênh lệch ghép A5v2 | $C_{\rm stay}$ A5v2 | $m_4$ A5v2 |
|---:|---|---:|---:|---:|---:|---:|
| 0 | Từng ảnh học | 1,167 | 1,109 | 0 | 0,900 | 81,43% |
| 1 | Một ảnh mới | 14,180 | 13,039 | +0,321 | 1,671 | 76,86% |
| 1 | Trung bình bảy ảnh cũ | 2,326 | 2,253 | +0,343 | 1,813 | 80,25% |
| 7 | Một ảnh cũ | 35,866 | 36,557 | +8,305 | 38,049 | 70,41% |
| 7 | Trung bình bảy ảnh mới | 65,843 | 61,802 | +9,705 | 53,704 | 67,43% |
| 8 | Từng ảnh mới | 79,180 | 79,851 | +11,685 | 73,013 | 65,42% |

Các cột KL vẫn dùng một phần triệu nat. Với một ảnh mới, **bảy ảnh cũ có KL trung bình tăng 2,03 lần**, ở 18/18 lô trong mỗi seed. Ngay khi giữ nguyên một ảnh và thay bảy ảnh khác cùng người, KL trung bình trên hàng của chính ảnh giữ nguyên tăng 32,95 lần. Phép đổi đủ tám ảnh của người mốc tăng 71,98 lần trên nhóm này, thấp hơn 108,74 lần của nhóm đầu. Cả hai nhóm cùng chiều nhưng tỷ số cụ thể nhạy với mẫu.

Riêng hàng mới khi đổi một ảnh có $C_4$ trung bình 13,039 và trung vị 1,242. Khi chỉ giữ các đường đi trong lớp, trung bình giảm còn 1,671. Trên bảy hàng cũ, hai trung bình tương ứng là 2,253 và 1,813. Hiệu giữa hai KL phản ánh tác động của điều kiện hóa lại đường đi, không phải một hạng KL cộng độc lập. Bảy hàng dùng chung đồ thị, các seed dùng lại cùng ảnh. Số lô cùng chiều chỉ là thống kê mô tả.

## Kiểm tra và phạm vi

- [24 phép đo chính](novelty.csv) và [32 ô đổi khối](swap.csv) khớp trung bình, trung vị và $m_4$ ở hai biên chung trong $10^{-13}$. [48 ô đổi một hoặc bảy ảnh](single.csv) dùng nhóm thứ hai, mỗi ô có 2.304 vị trí thay hoặc giữ. Có 0 ứng viên ảnh mới bị loại do trùng RGB trong cả hai lần lấy mẫu.
- [36 phép đo theo epoch](history.csv) khớp các trường chung ở epoch 77 với A5v2 gốc. [Đối chiếu CPU và MPS](replay.csv) trên 6.912 ảnh seed 42 cho sai số L2 lớn nhất giữa hai embedding là $1{,}35\times10^{-5}$ và sai số tương đối lớn nhất của KL trung bình lô dưới $5{,}1\times10^{-6}$.
- Mọi phép đo thay ảnh giữ trọng số cố định. Chúng cho thấy tính phụ thuộc vào **các ảnh cùng người được đưa vào đồ thị**. KL cao hơn chưa nói được gradient mới sẽ cải thiện xác minh. [Thử nghiệm huấn luyện](README.md) đo riêng tác dụng của việc bật loss ở epoch 31.
