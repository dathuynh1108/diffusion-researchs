# Co phần dư theo mức đồng thuận của hai ảnh nghiêng

**Thử nghiệm không ủng hộ quy tắc co theo hồ sơ.** Ở ngưỡng chuyển nhắm FMR $10^{-4}$, phương pháp này nhận đúng ít hơn ba ảnh chính diện (3F) 9 lượt trên CNN và 12 lượt trên ViT, đồng thời nhận nhầm nhiều hơn 10 và 9 lượt. So với trung bình trọng số 2:1:1 trên **cùng ba ảnh**, số nhận đúng giảm 7 và 6, số nhận nhầm cũng giảm 2 và 5. Giữ đúng 45 lượt nhận nhầm cho mọi phương pháp, phép co vẫn thua cả hai đối chứng. Đây là phát hiện hậu kiểm trên 170 người đã được dùng nhiều lần. Chưa thể kết luận về tác hại trên quần thể.

## Giả thuyết và phép thử

Nếu hai ảnh nghiêng có chung một phần biến thiên hữu ích ngoài hướng ảnh chính diện, độ đồng thuận giữa hai phần dư có thể cho biết nên tin ảnh nghiêng đến đâu. Đặt $x$ là vectơ đơn vị ảnh chính diện, $a,b$ là hai ảnh nghiêng đã chuẩn hóa, $P_x=I-xx^\top$, $r_1=P_xa$, $r_2=P_xb$, $\bar r=(r_1+r_2)/2$. Quy tắc kiểm tra là

$$
\lambda=\max\left(0,1-\frac{\|r_1-r_2\|^2}{\|r_1+r_2\|^2}\right),\qquad
u=\operatorname{unit}(x+\lambda\bar r).
$$

Khi tổng phần dư bằng 0, đặt $\lambda=0$. Tính điểm bằng cosine giữa $u$ và từng ảnh nghiêng truy vấn. Nếu $r_i$ bằng cùng một tín hiệu cộng nhiễu độc lập có trung bình 0 khi biết $x$ và danh tính, năng lượng trung bình của nửa hiệu chính là năng lượng nhiễu kỳ vọng trong nửa tổng. Tỷ số quan sát dùng đúng hai mẫu nên sai số có thể lớn. Không có giả định nào trong lập luận này đảm bảo tối ưu TAR tại FMR thấp.

Đặt $\bar p=(a+b)/2$ và $c=x^\top\bar p$. Khi đó $x+\lambda\bar r=(1-\lambda c)x+\lambda\bar p$. **Phép co này tương đương gán trọng số thích nghi cho ba ảnh.** Điểm số chỉ cần các cosine, không cần đo góc hay khôi phục đa tạp. Một mô hình không có hiệu ứng tư thế cũng tạo đồng thuận. Nếu $a,b$ độc lập có cùng kỳ vọng $\mu$ khi biết danh tính và $x$, thì $E[\langle P_xa,P_xb\rangle\mid x,\text{danh tính}]=\|P_x\mu\|^2$. Chỉ cần ảnh mốc lệch khỏi hướng trung bình, giá trị này đã dương. Ngược lại, phần dư trái và phải đối dấu có thể triệt nhau dù mỗi phía hữu ích với truy vấn cùng phía.

Thiết kế được ghi trong [mã chấm điểm](../analysis/pose_policy.py) trước lần chạy nhánh này, sau khi đã xem [thử nghiệm thêm ảnh](pose_transfer.md). CNN và ViT dùng cùng phân chia 100 người để ước lượng hệ số chung, 204 người để hiệu chuẩn và 170 người để đánh giá. Có bốn ảnh mốc chính diện, mỗi mốc ghép với bốn truy vấn nghiêng. Hai ảnh nghiêng vị trí 10–11 đăng ký khi truy vấn là 12–13 và ngược lại, tính từ vị trí 0. Nhánh 3F thay hai ảnh nghiêng bằng hai ảnh chính diện vị trí 8–9. Cách chia không yêu cầu hai ảnh nghiêng trái và phải. Tổng cộng có 2.720 lượt cùng người và 459.680 lượt khác người. Đơn vị lặp độc lập cần xét là người. Xem `analysis/cfp.py:35–61`, `analysis/transfer.py:42–53` và `analysis/pose_policy.py:1–14,26–75`.

## So sánh ở ngưỡng chuyển và ở cùng số lượt nhận nhầm

Mỗi cặp số ở hai cột giữa là **số nhận đúng / số nhận nhầm** trên tập đánh giá. Ngưỡng chuyển lấy từ tập hiệu chuẩn, với ngân sách 66 trên 662.592 lượt khác người. Hai cột cuối là phép đo ROC dùng nhãn đánh giá để đặt ngưỡng riêng, cùng 45 lượt nhận nhầm, tương ứng 97,89 lượt trên một triệu. Mọi ngưỡng dùng so sánh nghiêm ngặt $>$ theo `analysis/benchmark.py:20–43`.

| Cách gộp trước chuẩn hóa | CNN chuyển | ViT chuyển | CNN ROC, số đúng | ViT ROC, số đúng |
|---|---:|---:|---:|---:|
| 1F, chỉ $x$ | 2.640 / 53 | 2.666 / 47 | 2.635 | 2.666 |
| 3F, ba ảnh chính diện bằng nhau | 2.672 / 64 | 2.689 / 36 | **2.670** | **2.689** |
| FPP, $x+a+b$ | 2.678 / 92 | 2.681 / 58 | 2.668 | 2.680 |
| Trọng số 2:1:1, $x+\bar p$ | 2.670 / 76 | 2.683 / 50 | 2.666 | 2.683 |
| Phần dư giữ nguyên, $\lambda=1$ | 2.677 / 79 | 2.681 / 59 | 2.666 | 2.680 |
| Co với $\lambda$ chung | 2.667 / 71 | 2.683 / 46 | 2.660 | 2.683 |
| Co riêng theo hồ sơ | 2.663 / 74 | 2.677 / 45 | 2.651 | 2.677 |

Nguồn [`results/v3/pose_policy.csv`](../results/v3/pose_policy.csv), dòng 2–8, 16–22, 30–36, 44–50. Hệ số chung lấy tỷ số tổng năng lượng trên tập 100 người trước khi chặn dưới ở 0. Giá trị CNN và ViT lần lượt là 0,4984 và 0,5085. Trung bình hệ số riêng ở tập đánh giá là 0,5120 và 0,5223. Hai trị trung bình gần nhau không có nghĩa các hệ số riêng gần như hằng. Ở cùng 45 lượt nhận nhầm, chuyển từ hệ số chung sang riêng mất 9 và 6 lượt đúng. Khi nới lên 459 lượt nhận nhầm, phép co riêng còn kém 3F lần lượt 1 và 7 lượt đúng (`pose_policy.csv:23–29,51–57`).

Ở ngưỡng chuyển nghiêm ngặt, tỷ lệ nhận nhầm trên một triệu của 3F, 2:1:1 và co riêng lần lượt là **139,23 / 165,33 / 160,98** trên CNN và **78,32 / 108,77 / 97,89** trên ViT. Không nhánh CNN nào trong bảng đạt mục tiêu 100 trên một triệu theo ước lượng điểm. Với 3F làm mốc, nhánh co riêng sửa 3 và mất 12 lượt đúng trên CNN, sửa 0 và mất 12 trên ViT. Nó thay 27 lượt nhận nhầm cũ bằng 37 lượt mới trên CNN, thay 17 bằng 26 trên ViT. Các số mới và cũ đếm lượt so sánh, có thể tập trung ở ít người.

## Điểm trung bình tăng ở đâu?

Khi chuyển từ 3F sang co riêng, chênh giữa điểm đúng và đối thủ gần nhất tăng trung bình 0,02059 trên CNN và 0,01652 trên ViT. Phần lớn lượt đúng đã vượt ngưỡng 3F. Cần xem riêng phần còn thiếu. Nếu $n=2720$, $k$ là số lượt cùng người đã vượt ngưỡng 3F, $\Delta g$ là thay đổi điểm cùng người, thì

$$
\overline{\Delta g}_{\text{bỏ sót}}
=\frac{n\,\overline{\Delta g}-k\,\overline{\Delta g}_{\text{đã nhận}}}{n-k}.
$$

Ở `denom=10000`, cột `delta_genuine` chứa trung bình trên các lượt 3F đã nhận. Ở `denom=1000` cột này chỉ xét điểm 3F nằm giữa hai ngưỡng. Cả hai đều chọn theo điểm nền, nên không bao trùm các lượt mới vào đuôi sai của phương pháp khác (`analysis/pose_policy.py:73–114`). Bảng dưới tính từ ngưỡng chuyển $10^{-4}$ với phép co riêng so với 3F.

| Bộ mã hóa | Lượt 3F bỏ sót | $\Delta g$ toàn bộ | $\Delta g$ đã nhận | $\Delta g$ bỏ sót | Tăng ngưỡng | $\Delta(g-\tau)$ bỏ sót |
|---|---:|---:|---:|---:|---:|---:|
| CNN | 48 | +0,02675 | +0,02712 | +0,00654 | +0,01008 | **−0,00354** |
| ViT | 31 | +0,02037 | +0,02067 | −0,00640 | +0,00861 | **−0,01501** |

Khi xét riêng các lượt bị bỏ sót, thay đổi điểm trung bình không bù được mức dời ngưỡng trên cả hai bộ mã hóa. Ở ROC cùng 45 lượt sai, độ dư trung bình trên phần 3F bỏ sót giảm 0,01407 và 0,01780. Ngay cả FPP đồng trọng số cũng giảm 0,00161 và 0,01491 trên phần này. Đây là phân rã mô tả theo ngưỡng nền, không chứng minh nguyên nhân vật lý của lỗi hay dự báo số lượt đổi quyết định chỉ từ trung bình.

## Công suất kiểm định và giới hạn của bảng tổng hợp

Khoảng bootstrap ghép theo người hiện có trong [`results/v2/transfer_ci.csv`](../results/v2/transfer_ci.csv), dòng 6–9 và 14–17, áp dụng cho **FPP so với 3F**. Ở ngưỡng chuyển $10^{-4}$, chênh TAR lần lượt +0,221 điểm phần trăm, khoảng 95% [−0,846, +0,735] trên CNN và −0,294, khoảng [−0,699, +0,257] trên ViT. Không thể chuyển các khoảng này sang co riêng hoặc 2:1:1. Bảng mới chỉ chứa số thay đổi gộp so với 3F. Chẳng hạn 12 lượt mất trên ViT có thể cùng rơi vào một người hoặc trải trên 12 người.

**Độ nhạy của quy hoạch cỡ mẫu.** Giả sử giữ nguyên ngưỡng đã hiệu chuẩn và mỗi người có 16 lượt. Gọi $d_i$ là số lượt đúng tăng ròng của co riêng so với đối chứng trên người $i$, $D=\sum_i d_i$ và $n=170$. Phương sai mẫu của hiệu TAR theo người là

$$
s^2=\frac{\sum_i d_i^2-D^2/n}{16^2(n-1)}.
$$

CSV xác định $D$ nhưng không xác định $\sum_i d_i^2$. Vì $d_i$ nguyên, tổng bình phương ít nhất là $|D|$. Nếu có nhiều nhất $A$ lượt sửa và $B$ lượt mất, tổng bình phương không quá $A^2+B^2$. Với 3F, $A,B$ đọc trực tiếp từ `fixed,lost`. Với 2:1:1, lấy $A$ bằng số sửa của co riêng cộng số mất của 2:1:1 so với 3F, và $B$ theo chiều ngược lại. Đây là chặn đại số, không cần giả định các ảnh độc lập.

| Co riêng so với | $D$ | $A,B$ tối đa | Chặn $\sum_i d_i^2$ | Mức chênh phát hiện được xấp xỉ ở 170 người, điểm phần trăm |
|---|---:|---:|---:|---:|
| CNN, 3F | −9 | 3, 12 | 9–153 | 0,36–1,52 |
| CNN, 2:1:1 | −7 | 7, 14 | 7–245 | 0,32–1,93 |
| ViT, 3F | −12 | 0, 12 | 12–144 | 0,41–1,47 |
| ViT, 2:1:1 | −6 | 8, 14 | 6–260 | 0,30–1,98 |

Cột cuối là **kịch bản quy hoạch**, dùng xấp xỉ chuẩn $100(z_{1-0{,}05/8}+z_{0{,}8})s/\sqrt{170}$, tức hệ số 3,3393 cho công suất 80% mỗi so sánh, kiểm định hai phía và Bonferroni cho bốn tương phản. Đây không phải khoảng tin cậy, công suất đã đo hay xác suất cả bốn phép thử cùng đạt. Với ít người đổi quyết định, xấp xỉ chuẩn có thể kém. Ngay đầu thấp nhất của các kịch bản cũng vượt mục tiêu minh họa 0,20 điểm phần trăm. Vì vậy chưa có căn cứ cho rằng mẫu này đủ phân biệt các lợi ích nhỏ ở mức đó. Điều này cũng không biến kết quả âm thành bằng chứng có lợi.

Một xác nhận mới cần mô phỏng và lấy mẫu lại ghép theo người trên cả tập hiệu chuẩn và tập đánh giá. Mỗi lần lặp phải tính lại ngưỡng, mang theo tất cả lượt của một người, loại mọi cặp bản sao cùng người và tính đồng thời TAR lẫn FMR. Cần thử nhiều mức tập trung lỗi theo người và giữ chỉ tiêu FMR riêng. Mức chênh TAR ở bảng trên bỏ qua nguồn bất định do hiệu chuẩn và không giải quyết công suất cho FMR. Đối chứng ưu tiên là 3F khi được chọn ảnh và 2:1:1 khi chỉ có một chính diện, hai nghiêng. Đối chứng cơ chế có thể thay cặp nghiêng bằng hai ảnh chính diện khác để đo đồng thuận do chung ảnh mốc, rồi kiểm tra riêng hai ảnh nghiêng cùng phía và khác phía.

## Đối chiếu số liệu

- Đã kiểm tra 56 dòng [kết quả](../results/v3/pose_policy.csv) về mẫu số, TAR, FMR, chênh điểm, hai chiều thay đổi quyết định, số lượt trong từng dải và ngân sách ROC.
- Cả 24 dòng có mặt ở [`results/v2/transfer.csv`](../results/v2/transfer.csv), dòng 26–37 và 62–73, khớp tuyệt đối về ngưỡng, số đúng, số sai, hai tỷ lệ, điểm thật trung bình, điểm đối thủ trung bình và biên. Cột sửa và mất ở phiên bản trước lấy 1F làm mốc, bản mới lấy 3F.
- Tám dòng FPP so với 3F khớp số đúng, sai, sửa, mất, nhận nhầm mới và nhận nhầm được loại ở [`results/v3/tail.csv`](../results/v3/tail.csv), dòng 10–13 và 22–25. [Ba kiểm thử tổng hợp](../tests/test_pose_policy.py) kiểm tra đối chứng, ảnh giữ lại và trường hợp suy biến. Phần rà soát này chỉ dùng mã và số liệu gộp, không truy cập bộ nhớ đệm riêng.
