# Cổng hai đầu giới hạn bao nhiêu lỗi có thể sửa?

**Khi kho phủ đủ và cho phép 220 lần nhận nhầm, H2, H3 và tâm có trọng số đều sửa hết số lỗi mà cổng cho phép.** Cổng mở cho 97,7% cặp thật trên CNN và 97,9% trên ViT, nhưng chỉ mở cho 8/34 và 2/30 cặp thật bị cosine từ chối. Bởi vậy, kết quả ngang nhau ở điểm này cung cấp rất ít thông tin để chọn độ dài đường đi.

## Trần do giữ nguyên quyết định ngoài cổng

Mỗi cấu hình có 1.888 cặp thật và 220.896 cặp khác người từ cùng 118 người, mỗi người có 16 cách ghép ảnh nghiêng với ảnh thẳng. Gọi $Y$ là chỉ báo cặp thật, $B$ là quyết định nhận của cosine, $G$ là chỉ báo **cả hai** ảnh đều có cosine lớn thứ hai với kho vượt ngưỡng hỗ trợ, và $A$ là quyết định của điểm dùng kho. [Quy tắc định tuyến](../analysis/gallery.py#L76-L102) trả về $D=GA+(1-G)B$. Lấy tổng trên các cặp,

$$
\Delta TA=\sum YG(1-B)A-\sum YGB(1-A)
\leq \underbrace{\sum YG(1-B)}_{U}.
$$

Hai tổng lần lượt là số sửa được và số làm mất. Trần $U$ chỉ phụ thuộc cổng và quyết định gốc. Phần $\sum Y(1-G)(1-B)$ bị giữ nguyên dù điểm trong kho tốt đến đâu. Tại ROC chẩn đoán, [thuật toán khớp ngân sách](../analysis/gallery.py#L40-L51) còn giới hạn FA trong cổng ở $V=\sum(1-Y)GB$. Nó giữ nguyên từng quyết định ngoài cổng và cách phân bổ FA của cosine giữa hai miền. Vì các cặp khó tập trung ngoài cổng, chỉ nhìn mức tăng sau định tuyến dễ đánh giá thấp lợi ích tiềm năng của kho khi phủ đủ. Cũng không thể suy rộng kết quả trong cổng ra toàn bộ cặp.

## Số nhận đúng tăng hoặc giảm tại cùng FA

Từ [sides.csv](../results/gallery/sides.csv), chọn `rule=roc`, `side=both`. Với cặp thật, $U=$ `n − before`. Với cặp khác người, $V=$ `before`. Hai cột `gate_pos` và `gate_neg` trong [rates.csv](../results/gallery/rates.csv) khớp với `n` tương ứng. Ba số cuối mỗi dòng là chênh lệch TA của **H2, H3, tâm có trọng số** sau định tuyến so với cosine. Hai nửa dùng hai nhóm 59 người bù nhau trên cùng các cặp.

| FA toàn bộ | Mô hình | Kho | Trần U | FA trong cổng V | ΔTA H2 | ΔTA H3 | ΔTA tâm |
|---:|---|---|---:|---:|---:|---:|---:|
| 220 | CNN | Đủ | 8 | 216 | +8 | +8 | +8 |
| 220 | CNN | Nửa đầu | 4 | 75 | 0 | 0 | 0 |
| 220 | CNN | Nửa bù | 8 | 64 | +8 | +8 | +8 |
| 220 | ViT | Đủ | 2 | 217 | +2 | +2 | +2 |
| 220 | ViT | Nửa đầu | 4 | 67 | 0 | 0 | 0 |
| 220 | ViT | Nửa bù | 2 | 60 | +1 | +1 | +2 |
| 22 | CNN | Đủ | 24 | 22 | +23 | +20 | +24 |
| 22 | CNN | Nửa đầu | 6 | 10 | −103 | −89 | −53 |
| 22 | CNN | Nửa bù | 22 | 8 | +21 | +16 | −239 |
| 22 | ViT | Đủ | 9 | 22 | +9 | +9 | +9 |
| 22 | ViT | Nửa đầu | 8 | 13 | +4 | +4 | +4 |
| 22 | ViT | Nửa bù | 5 | 2 | +4 | +4 | +5 |

Các mức 220 và 22 FA tương ứng mục tiêu $10^{-3}$ và $10^{-4}$. Cosine nhận đúng lần lượt 1.854 và 1.827 lượt trên CNN, 1.858 và 1.845 lượt trên ViT. Khi kho chỉ có người ngoài, ở cả hai mức $V=0$. CNN có $U=0$ và cả ba phương pháp giữ nguyên TA. ViT có $U=1$, H3 mất một TA, hai phương pháp còn lại giữ nguyên.

Với kho đủ ở 220 FA, trong 44 cặp thật ngoài cổng CNN có 26 lỗi, còn ViT có 28 lỗi trên 40 cặp. Tâm dùng vô điều kiện tăng 30 và 14 TA, không làm mất lượt nào. Do đó **ít nhất 22 và 12 lượt được sửa nằm ngoài cổng**. Đổi sang nửa đầu, cùng phương án vô điều kiện mất ròng 843 và 867 TA. Ở 22 FA, ngay cả khi áp cổng, CNN nửa đầu mất 89 TA với H3, trong khi nửa bù tăng 16 TA. Kết quả phụ thuộc mạnh vào nhóm người có mặt.

## Khi chuyển ngưỡng từ kho hiệu chỉnh phủ đủ

Công thức $U$ vẫn đúng nếu tính lại $B$ bằng ngưỡng chuyển. Lúc này $V$ chỉ mô tả cosine. Mỗi phương pháp dùng ngưỡng riêng đã cố định. Bảng ghi **TA/FA thực** khi kho đánh giá cũng phủ đủ, trích [rates.csv](../results/gallery/rates.csv) với `rule=transfer`.

| Mục tiêu | Mô hình | Cosine | U | H2 qua cổng | H3 qua cổng | Tâm qua cổng |
|---|---|---:|---:|---:|---:|---:|
| $10^{-3}$ | CNN | 1855/250 | 7 | 1862/181 | 1862/174 | 1862/139 |
| $10^{-3}$ | ViT | 1858/233 | 2 | 1860/46 | 1860/34 | 1860/66 |
| $10^{-4}$ | CNN | 1839/40 | 17 | 1854/7 | 1852/20 | 1856/6 |
| $10^{-4}$ | ViT | 1845/23 | 9 | 1853/1 | 1854/1 | 1854/0 |

Cùng chạm trần ở $10^{-3}$ vẫn cho số FA khác nhau. Ở $10^{-4}$ trên CNN nửa đầu, H3 qua cổng mất 6 TA và tăng 7 FA so với cosine. Với nửa bù, H3 tăng 12 TA và giảm 2 FA. So sánh này chưa ủng hộ ưu tiên H3 theo [tiêu chí ban đầu](../GALLERY_PLAN.md).

**Giữ điểm và giữ quyết định là hai can thiệp khác nhau.** [Thử nghiệm hỗ trợ từng đầu](../analysis/support.py#L39-L55) giữ điểm cosine khi cả hai ảnh đều thiếu hỗ trợ, nhưng [dùng một ngưỡng chung cho từng phương pháp](../analysis/support.py#L74-L85). Trên CNN nửa đầu ở 22 FA, [ngưỡng ROC](../results/gallery/support.csv) tăng từ 0,30823 lên 0,66373. Số TA giảm từ 1.827 xuống 1.082, gồm 2 lượt sửa và 747 lượt mất. Trong đó [712 lượt mất](../results/gallery/sides.csv) nằm đúng ở nhóm có điểm giữ nguyên. Cả 22 FA chuyển vào nhóm hai đầu có hỗ trợ, so với 10 FA ban đầu. Trần $U$ ở trên chỉ áp dụng khi khóa quyết định ngoài cổng.
