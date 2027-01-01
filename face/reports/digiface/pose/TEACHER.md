# Phần nào của A7 khác tín hiệu danh tính?

[ArcFace, phương trình 3](https://openaccess.thecvf.com/content_CVPR_2019/papers/Deng_ArcFace_Additive_Angular_Margin_Loss_for_Deep_Face_Recognition_CVPR_2019_paper.pdf#page=3) thay logit lớp đúng bằng $s\cos(\theta_y+m)$ trên nhánh chính. Gradient của CE theo logit lớp sai bằng xác suất lớp đó. Margin ở lớp đúng làm thay đổi phân phối softmax. Hai ảnh cùng người có thể ở hai phía của prototype mà cùng phân loại đúng. Loss không áp ràng buộc trực tiếp lên độ ổn định của điểm giữa hai người mới khi đổi camera.

[OBD-SD](https://link.springer.com/article/10.1007/s44267-024-00051-0) quan tâm tới nguy cơ phân cụm quá chặt trong học metric, dùng trạng thái trước để lập mục tiêu mềm. Bài báo đánh giá truy hồi đối tượng. [A7](../../../losses.py#L94) dùng embedding hiện tại, ngắt gradient nhánh đích và chặn cạnh khác danh tính. Hai cơ chế cho phép các quan hệ khác nhau. Ở A7, khớp nhiều bước có thể làm tăng liên kết giữa hai nhóm ảnh xa nhau trong một lớp.

## Đồng nhất thức theo từng hàng

Với [cấu hình A7 được kiểm tra](../../../studies/pose_teacher.py), đặt $P$ là softmax bỏ đường chéo của $l_{ij}=2(z_i^\top z_j-1)/0.25$. Gọi $S_i$ là các ảnh cùng người khác ảnh gốc, $\pi_i=\sum_{j\in S_i}p_{ij}$ và $\rho_{ij}=p_{ij}/\pi_i$ trên $S_i$, bằng 0 ở ngoài. Teacher một bước đúng bằng $\rho$. Lấy từng lũy thừa $t=2,3,4$ của teacher, loại đường chéo rồi chuẩn hóa lại từng hàng để có $q^{(t)}$. Student **một bước** so với ba đích, mỗi đích trọng số $1/3$. Với hàng hoạt động và không chạm sàn log,

$$
\frac13\sum_t D_{\mathrm{KL}}(q_i^{(t)}\parallel p_i)
=-\log\pi_i+\frac13\sum_t D_{\mathrm{KL}}(q_i^{(t)}\parallel\rho_i).
$$

Số hạng đầu là SNN một bước. Với $\bar q_i$ là trung bình các đích, đạo hàm theo logit có hướng trước nhân hệ số và lấy trung bình batch là

$$
p_{ij}-\bar q_{ij}=(p_{ij}-\rho_{ij})+(\rho_{ij}-\bar q_{ij}).
$$

- Với cạnh âm, đạo hàm là $p_{ij}$ cho cả A7, SNN và SupCon khi cùng logits, mặt nạ và nhiệt độ. Các đích chỉ phân bố lại lực trên tập dương. Trên tập này, tổng số hạng thứ hai bằng 0. Đích đều cho cùng gradient như SupCon. Chênh A7 trừ SupCon là $U_i-\bar q_i$.
- Với cạnh dương, dấu phụ thuộc xác suất tương đối. Ở mức cosine đối xứng, hai hàng $i,j$ cùng đóng góp với hệ số $2/\epsilon$. Chuẩn hóa và tham số chung của mạng tiếp tục biến đổi gradient. Không suy ra khoảng cách của từng cặp sau cập nhật chỉ từ một hệ số.
- A5v2 so hai phân phối nhiều bước nên có phép đạo hàm khác. [Ở epoch 77](../image/MECHANISM.md), tỷ trọng gộp của $10C$ trong loss phụ còn 0,00576% và cosine gradient với A3 là 0,99942. Xác suất kết thúc sai người ở bước 4 của student vẫn là 14,94%. Quan sát này giới hạn ở A5v2.

## Hai phép đo riêng

**CFP.** [Vai trò ảnh](teacher/roles.csv) khớp xu hướng góc yaw ước lượng, trung vị trị tuyệt đối 2,69° và 59,35°. Sau loại trùng còn 474 người. Với 4 chính diện và 4 nghiêng, lấy 15 tập con cân bằng cho 10 vị trí chính diện. Mỗi hàng lấy tổng khối lượng tới nhóm góc kia của cùng người. Lấy trung bình theo người sau khi gộp các tập con.

| Bố trí | Mạng | Một bước có điều kiện | A7 | Đều | A7 trừ một bước, điểm % |
|---|---|---:|---:|---:|---:|
| 4 + 4 | CNN | 41,85% | 55,47% | 57,14% | +13,63 [13,21 đến 14,05] |
| 4 + 4 | ViT | 43,61% | 56,49% | 57,14% | +12,88 [12,50 đến 13,28] |
| 10 + 4 | CNN | 29,66% | 35,54% | 43,96% | +5,88 |
| 10 + 4 | ViT | 32,09% | 38,74% | 43,96% | +6,65 |

[Bảng đầy đủ](teacher/mass.csv). Khoảng 95% từ 2.000 bootstrap theo người, cố định bố trí batch. Với 4 + 4, hệ số tổng hai chiều trên cạnh chéo góc có dấu âm ở 91,47% cặp của CNN và 94,69% của ViT. Hai hướng có thể khác đáng kể. Với CNN, so với đều, từ chính diện sang nghiêng giảm 17,76 điểm, chiều ngược lại tăng 14,42 điểm. Các vector có sẵn cho biết A7 tái phân bổ trọng số ra sao. Chưa đo tác động nhân quả lên pose sau huấn luyện.

**DigiFace.** [Gradient](gradients/pairs.csv) tại đầu ra encoder trước chuẩn hóa của A0 epoch 30, dùng classifier của checkpoint, tám batch 16 × 8 mỗi seed, tổng 4.096 lượt ảnh. Mạng ở chế độ đánh giá. Với $\beta=0.05$, chuẩn gradient phụ A7 bằng 0,226% của ArcFace. Cosine A7 với ArcFace bằng 0,466, với A1 bằng 0,848. Phần dư A7 trừ A2 có chuẩn xấp xỉ A2 và cosine −0,036 với A2. Tuy vậy, thay A2 bằng A7 làm đổi gradient tổng một lượng bằng 0,163% chuẩn tổng ban đầu. Đây là phép đo tại một checkpoint, trước optimizer, chưa đo gradient trên trọng số trong suốt quá trình học.

[Ở 30 epoch](../attribution_short.csv), A7 hơn A1 0,470 điểm TAR khi chuyển ngưỡng đích 0,1%. Trong [thí nghiệm 77 epoch trên phần 4](../image/main/metrics.csv) và [trên năm ảnh](../image/five/metrics.csv), Cut trừ U lần lượt là −0,303 và −0,100 điểm. [Kiểm tra tương ứng gradient](../../../tests/test_image_walk.py) nối Cut với A7 và U với A1. Giao thức và tập người cũng thay đổi. Không thể quy việc đổi dấu riêng cho thời lượng học. Không có lý do thực nghiệm đủ mạnh để tăng số bước chỉ vì muốn tăng độ chặt nội lớp.
