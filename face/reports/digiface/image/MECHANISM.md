# Teacher mất tín hiệu ở epoch nào?

[Phép đổi ảnh tiếp theo](../activation/PHOTOS.md) giữ cố định danh tính và chế độ đánh giá để tách tác động của ảnh mới cùng người, ảnh của 15 người khác và từng ảnh trong khối cùng người.

**Trong lần huấn luyện mới, tỷ trọng KL có điều kiện của A5v2 giảm xuống dưới 1% liên tục từ epoch 32 khi gộp bốn seed.** Nếu xét riêng từng seed, mốc này nằm từ epoch 30 đến 43. Hai ma trận chuyển vẫn khác nhau. Ở epoch 77 student còn 14,94% xác suất kết thúc sai người sau bốn bước, trong khi teacher luôn kết thúc đúng người.

## 1. Phần thông tin bị mất

Với $P$ là chuyển tiếp student, $M$ là mặt nạ cùng người, $p_i=\sum_j M_{ij}P_{ij}$, teacher cứng được tính lại từ cùng embedding qua $T_{ij}=M_{ij}P_{ij}/p_i$. Nhãn cho teacher biết cạnh nào nối nhầm người. Dừng gradient không tạo ra một encoder thứ hai.

Tại độ sâu $t$, ký hiệu $m_{it}$ là tổng xác suất của $P^t$ trên các ảnh đúng người và $S_{it}$ là phân phối điểm cuối của student sau khi điều kiện hóa trên tập này. Khi đó

$$
D_{\rm KL}(T^t_i\Vert P^t_i)=-\log m_{it}+C_{it},\qquad
C_{it}=D_{\rm KL}(T^t_i\Vert S_{it}).
$$

A3 tối ưu phần khối lượng $-\log m$. A5v2 tối ưu cùng phần đó cộng $10C$. Các trung bình lấy đều trên lô và bốn độ sâu. Ngay từ bước một, $S_{i1}=T_i$ với mọi trạng thái mạng. Sau nhiều bước, phần khác biệt trong lớp phụ thuộc sự không đồng đều của xác suất ở lại và các đường đi rời lớp rồi quay về. [Phụ lục](../../../reviews/teacher_study/notes/teacher.md) trình bày phép phân rã và cận.

## 2. Dữ liệu huấn luyện mới

Các [probe](../../../studies/image_train.py) tính trên **bốn lô đầu của mỗi epoch**, trước hệ số phụ, ngay trên đầu ra encoder. Mỗi lô có 16 người × 8 ảnh. So các gradient trên cùng đầu ra. Tỷ trọng lấy trung bình $10C$ trên seed rồi chia cho trung bình loss phụ A5v2. Độ lệch tương đối là trung bình $\|g_{\rm A5v2}-g_{\rm A3}\|_2/\|g_{\rm A5v2}\|_2$ theo lô và seed. Đây là hai đại lượng khác nhau.

Tỷ trọng là ước lượng từ probe FP32. Ở bước một, [loss dùng cho cập nhật](../../../losses.py) đặt trực tiếp hạng khớp trong lớp bằng 0 theo đẳng thức. Probe lưu hiệu hai số FP32 ở cả bốn bước nên có thể bao gồm sai số triệt tiêu tại bước một. Lịch sử không lưu riêng phần dư này. Các gradient được tính theo đúng loss dùng để cập nhật. Mục 4 đo lại KL độc lập ở FP64 trên các embedding cuối.

| Epoch | Tỷ trọng $10C$ | Cosine gradient A5v2 với A3 | Độ lệch tương đối | Kết thúc sai người, bước 4 |
|---:|---:|---:|---:|---:|
| 3 | 62,255% | 0,47578 | 94,60% | 91,51% |
| 10 | 14,198% | 0,85148 | 63,79% | 86,43% |
| 30 | 1,054% | 0,92917 | 34,26% | 38,17% |
| 31 | 1,540% | 0,92353 | 30,14% | 35,93% |
| 50 | 0,1019% | 0,99386 | 10,31% | 21,96% |
| 65 | 0,0117% | 0,99867 | 4,92% | 16,43% |
| 77 | 0,00576% | 0,99942 | 3,37% | 14,94% |

Đặc biệt, ở epoch 30 tỷ trọng chỉ còn xấp xỉ 1% nhưng độ lệch gradient vẫn trên 34%. Giá trị KL gần cực tiểu có thể giảm bậc hai theo sai lệch phân phối, trong khi gradient theo logits có thể giảm bậc nhất. Mức 1% trong loss không phải quy tắc tự động dừng teacher. Cosine cũng bỏ qua độ lớn gradient.

| Seed | Bắt đầu dưới 1% | Dưới 0,1% | Dưới 0,01% | Tỷ trọng tại epoch 77 |
|---:|---:|---:|---:|---:|
| 42 | 43 | 54 | 72 | 0,00594% |
| 43 | 37 | 50 | 73 | 0,00521% |
| 44 | 30 | 50 | 66 | 0,00641% |
| 45 | 34 | 51 | 70 | 0,00548% |
| Gộp | **32** | **54** | **70** | **0,00576%** |

Mỗi mốc là epoch đầu tiên mà tỷ trọng duy trì dưới mức tương ứng đến hết lịch. Tỷ số gộp không phải trung bình các mốc. [Kết quả cũ](../teacher_signal.csv) có các mốc 31, 47 và 65 với ba seed và phép tổng hợp khác. Trên bốn A0 mới, chỉ dùng ArcFace để cập nhật, probe ở epoch 77 vẫn cho tỷ trọng 0,00588%. Như vậy, riêng việc học phân biệt danh tính bằng ArcFace đã đủ để quan sát phần khớp phân phối trong lớp suy giảm trong cấu hình này.

![Các probe đầu ra encoder theo epoch](curves.png)

## 3. Khi thay cách xử lý đường quay về

A5v2 so phân phối cùng số bước. Move, Cut và U dùng một student một bước. Move chia đều xác suất quay về ảnh mốc cho bảy ảnh khác cùng người. Cut xóa đường chéo và chuẩn hóa lại ở từng bước. U chia đều từ đầu. [Đẳng thức hỗn hợp và đối chiếu tài liệu](../../../reviews/teacher_study/notes/image_prior.md) giải thích vì sao tỷ lệ quay về lớn chưa đảm bảo can thiệp mạnh.

Trên quỹ đạo Move, ở epoch 3 xác suất teacher quay về sau hai bước là 47,61%. Đến epoch 77, nó còn 15,28%, gần mức $1/7$ của đồ thị đều. Ở cuối lịch, khoảng cách biến phân toàn phần giữa đích Move và Cut là 0,00886, cosine gradient 0,99510 và độ lệch tương đối 9,83%. So Move với U, các số tương ứng là 0,05742, 0,88260 và 61,33%. Do đó ba cách dạy vẫn tạo ra các gradient khác nhau. Cần phân biệt điều này với việc chúng có dẫn đến TAR khác nhau hay không.

[Lịch sử theo seed](curves.csv) · [Thiết kế can thiệp muộn](../../../IMAGE_LATE_PLAN.md) · [Kết quả xác minh](README.md)

## 4. Từ danh tính đã học sang danh tính mới

Để tách ảnh hưởng của chế độ train và eval, nạp lại encoder cuối và chạy **cùng chế độ đánh giá, không lật** trên hai nguồn. Chọn 100 lô mỗi nguồn theo cùng quy tắc 16 người × 8 ảnh. Lấy không hoàn lại trong lô, cho phép lặp giữa lô. Giữ cùng các lượt lấy mẫu giữa A0 và A5v2 và giữa bốn seed, RNG 7812. Có 12.800 lượt mốc mỗi tổ hợp seed, nhánh và nguồn. Tập mới ở đây là **1.000 người hiệu chỉnh của phần 4**. Không dùng điểm test để tính probe. Thống kê này khác probe bốn lô trong vòng học do BatchNorm, ảnh vào và cách lấy mẫu.

| Encoder và tập | $p$, đúng người bước 1 | $m_4$, đúng người bước 4 | Trung bình $C_4$ | Trung vị $C_4$ | Tỷ trọng KL của 1% lượt mốc cao nhất |
|---|---:|---:|---:|---:|---:|
| A5v2, tập học | 94,87% | 81,66% | 0,000001132 | 0,000000697 | 10,88% |
| A5v2, hiệu chỉnh | 81,09% | 53,69% | 0,002081 | 0,00007635 | 65,27% |
| A0, tập học | 94,88% | 81,68% | 0,000001138 | 0,000000702 | 11,31% |
| A0, hiệu chỉnh | 81,02% | 53,60% | 0,001987 | 0,00007749 | 63,10% |

Mỗi ô lấy trung bình của thống kê theo seed. $C_4$ là KL ở riêng bước bốn, đo bằng nat, trước nhân 10. Trên A5v2, tỷ số hai trung bình là **1.838 lần** và tỷ số hai trung vị đã lấy trung bình theo seed là **109,5 lần**. Tỷ số trung bình theo từng seed từ 1.600 đến 1.963. Mẫu số trên tập học rất nhỏ. Trung vị và tỷ trọng 1% là kiểm tra bổ sung sau khi xem số trung bình. Chênh lệch hiện diện cả ở giữa phân phối, nhưng đuôi trên khuếch đại mạnh trung bình. Đơn vị là lượt mốc trong lô, không thể diễn giải thành tỷ lệ người. Không có can thiệp ngẫu nhiên về người từng xuất hiện khi học. Hai nhóm cũng khác số ảnh khả dụng và nguồn ZIP.

**Kiểm tra cận trên embedding DigiFace.** Với $q$ là xác suất chưa từng rời người gốc, $C_{\rm stay}$ tính KL sau khi chỉ giữ các đường đi như vậy. Phân phối điểm cuối có điều kiện chứa thành phần này với trọng số $q/m$. Do đó $C\le C_{\rm stay}+\log(m/q)$. [Mã FP64](../../../studies/image_bound.py) kiểm tra bất đẳng thức này, cận trên đường đi và hai cận theo điểm cuối trên từng lượt mốc. Tổng cộng 819.200 lượt mốc theo độ sâu, có lặp. Với A5v2 trên tập học, trung bình cận dưới và trên theo điểm cuối tại bước bốn lần lượt là $1,1225\times10^{-6}$ và $1,1409\times10^{-6}$. Giá trị đo là $1,1320\times10^{-6}$. Cận theo đường đi là 0,002536, quá lỏng để dự báo trị số. Trên tập hiệu chỉnh, cặp cận điểm cuối nới thành [0,000581, 0,03291]. Đây là các cận đại số, không phải khoảng tin cậy.

**Loại các đường rời lớp rồi quay lại.** Trên A5v2, KL bước bốn của tập học chuyển từ $1,1320\times10^{-6}$ xuống $9,1083\times10^{-7}$. Trên tập hiệu chỉnh, nó lại tăng từ 0,002081 lên 0,002481. Đường rời lớp rồi quay lại có thể làm phân phối điểm cuối gần teacher hơn hoặc xa hơn. Phép tính này thay quy tắc chuẩn hóa trên các embedding đã đóng băng. Nó không đo hiệu quả huấn luyện nếu loại đường đó.

## 5. Biểu diễn có suy biến không?

Trên 10.000 ảnh hiệu chỉnh của phần 4, lấy hiệp phương sai của embedding đơn vị sau khi trừ trung bình chung. Hạng hiệu dụng là hàm mũ entropy của các trị riêng đã chuẩn hóa tổng bằng 1. Tỷ lệ nội lớp là tỷ số giữa tổng phương sai quanh tâm từng người và tổng phương sai quanh tâm chung.

| Nhánh | Hạng hiệu dụng trên 512 | Phương sai nội lớp | Cosine cùng người | Cosine khác người |
|---|---:|---:|---:|---:|
| A0 | 79,50 | 37,53% | 0,58457 | 0,00307 |
| A5v2 | 79,16 | 37,53% | 0,58450 | 0,00299 |
| U | 79,35 | 37,25% | 0,58766 | 0,00299 |
| Cut | 79,35 | 37,41% | 0,58579 | 0,00298 |
| Move | 79,39 | 37,39% | 0,58607 | 0,00298 |

Không có người nào với mười vector trùng hẳn trong nhóm này. Phổ có tập trung theo một số hướng, nhưng A5v2 gần A0 về hạng hiệu dụng lẫn phương sai nội lớp tại điểm cuối. Các số này loại trừ suy biến hoàn toàn trên mẫu đo. Chúng không chứng minh bảo toàn mọi thuộc tính trong lớp hay mọi chiều trong quá trình học.

[Phép đo KL, cận và phân vị](bounds.csv) · [Phổ và phương sai](spectrum.csv)
