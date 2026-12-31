# Xác minh khuôn mặt với kho ảnh không nhãn có độ phủ không đầy đủ

**Kết quả chính.** Khi một nửa số người cần xác minh có thêm hai ảnh trong kho, dùng độ bất đồng giữa hai phân bố tham chiếu để điều chỉnh điểm chéo giảm **72,87% và 72,31% số nhận nhầm** trên LFW ở ngưỡng đã khóa từ CFP. Cả hai bộ mã hóa giữ nguyên từng quyết định trên cặp thật. Kết quả này xác nhận tác dụng ở **ngưỡng chuyển**. Tại cùng ngân sách nhận nhầm, TAR trên LFW bằng nhau. Bỏ bước khuếch tán vẫn thu được mức giảm tương tự.

**Đề tài có thể bảo vệ** là học cách sử dụng bằng chứng từ kho tham chiếu khi không biết ai trong cặp có mặt. Đóng góp thực nghiệm nằm ở việc tách lỗi theo độ phủ và đo ảnh hưởng của từng thành phần khi đổi miền, tư thế và số ảnh. Giả thuyết khuếch tán nhiều bước là nguyên nhân chính của mức tăng chưa được dữ liệu ủng hộ.

[Kế hoạch và trọng số khóa trước lần chấm LFW](https://github.com/dathuynh1108/diffusion-researchs/commit/9737b7017825d4a45f772f5a3564e9defb02da42) · [Mã mô hình](analysis/state_model.py) · [Hệ số và ngưỡng](results/state/heads.json) · [Tái lập](REPRODUCE.md#state)

## 1. Câu hỏi và khoảng trống nghiên cứu

Ở [A5v2](README.md), teacher tạo đích bằng cách che cạnh khác người của chính student. Thành phần phân biệt phân bố **bên trong** danh tính xuống dưới 1% loss phụ từ epoch 31 và còn 0,00639% ở epoch 77. Các embedding vẫn có khả năng phân biệt. [Thử nghiệm đầu học](notes/adapter.md) chưa cho thấy tăng riêng phần KL đem lại lợi ích ổn định trên người mới.

Một nguồn giám sát khác có thể tạo ra bằng cách **giữ nguyên hai ảnh và thay người có mặt trong kho**. Cặp thật vẫn là cặp thật dù cả hai cùng có hay cùng thiếu ảnh phụ. Với cặp khác người có ba tình huống. Nếu chỉ một người có mặt, hai ảnh có thể bị kéo về cùng một láng giềng. Nếu cả hai có mặt, hai đầu đều được hỗ trợ mạnh nhưng có thể bởi hai nhóm ảnh khác nhau. Quy tắc [đồng thuận nhị phân](AGREEMENT.md) bỏ qua tình huống thứ hai. Nếu cả hai vắng mặt, điểm chéo vẫn phải dựa vào bằng chứng từ hai ảnh gốc.

Các tiền lệ hạn chế phạm vi tuyên bố mới.

- [Wen và cộng sự, `3](https://arxiv.org/pdf/1807.04834#page=4) xét biến ẩn chung trong xác minh. [Jebara, Kondor và Howard, `2.1](https://www.jmlr.org/papers/volume5/jebara04a/jebara04a.pdf#page=4) trình bày nhân Bhattacharyya và khoảng cách Hellinger. Đây là nền tảng toán học đã biết.
- [Liu và cộng sự, `2.2](https://icml.cc/2011/papers/6_icmlpaper.pdf#page=3) dùng tích các mã gán mềm lên điểm neo, có chuẩn hóa. [Guo và cộng sự](https://rpwang.net/publications/Face%20Verification%20Using%20Sparse%20Representations_CVPRW2012.pdf) so hai mã trên từ điển mặt. Vì vậy phải so với mã tĩnh trên cùng ảnh.
- [Bhatta và cộng sự](https://openaccess.thecvf.com/content/ICCV2025W/CV4BIOM/papers/Bhatta_Are_you_In_or_Out_of_gallery_Wisdom_from_the_ICCVW_2025_paper.pdf) nghiên cứu người trong và ngoài kho trong nhận dạng. [Zhang và cộng sự](https://doi.org/10.1016/j.cviu.2015.03.003) đã xét loại cứng và điều chỉnh mềm theo thuộc tính khi xác minh.

Câu hỏi hẹp hơn là **với cùng cặp, cùng kho không nhãn và cùng số ảnh, việc học mức hiện diện ở từng đầu rồi so vị trí tham chiếu thay đổi những lỗi nào ở ngưỡng đã chuyển từ miền khác?** Phép thay kho bù nhau và đối chứng không lan truyền phân biệt ba tác động của tín hiệu hiện diện, sự trùng vùng và bước khuếch tán. Xem [tiền lệ và tương đương đại số](notes/state_prior.md), [bằng chứng chống ghép cặp](notes/conflict_prior.md), [giới hạn dữ liệu](notes/transfer_validity.md). Tra cứu có mục tiêu chưa đủ để tuyên bố đầu tiên trên thế giới.

## 2. Mô hình đã học

Mỗi lần gọi nhận hai vector đơn vị $u,v$ và ma trận vector tham chiếu $R$. Bộ mã hóa đóng băng. Kho tại thời điểm chấm không có nhãn người. Không dùng các truy vấn khác để tạo cạnh.

1. Lấy 30 ảnh gần nhất theo cosine, đặt $W_{ij}=\exp(s_{ij}/0{,}07)$ trên các cạnh đó và 0 ở nơi khác. Với $l_2$ là cosine cao thứ hai, khi $l_2$ vượt ngưỡng hỗ trợ, cập nhật $u'$ bằng chuẩn hóa tổng $u$ và tâm có trọng số đã chuẩn hóa. Nếu không, giữ $u'=u$. Tương tự với $v$. Học logit $s=b+w(u^\top v'+{u'}^\top v)/2$ từ nhãn cặp.
2. Trên hai kho bù nhau lúc học, nhãn từng ảnh cho biết chủ ảnh có mặt hay vắng. Học logistic chung hai vai $p=\sigma(a+t l_2(u))$, $q=\sigma(a+t l_2(v))$. Nhãn này thay đổi được ngay cả khi cặp đầu vào giữ nguyên. Đây là **giám sát phụ**. Không có mạng teacher lớn. Không giả định $p$ là xác suất đã hiệu chuẩn trên miền khác.
3. Trên kho tham chiếu, dựng đồ thị 30 láng giềng, loại cạnh tự nối, đối xứng bằng cực đại hai chiều. Gọi $D$ là ma trận bậc và $S=D^{-1/2}GD^{-1/2}$. Mã đầu vào $B$ là chuẩn hóa hàng của $WD^{-1/2}$. Bản tĩnh dùng $z=B$. Bản chính dùng $z=\mathrm{unit}(B(I+S)/2)$.

Với $h=z_u^\top z_v$, mỗi đầu có một vector trạng thái đơn vị $e_u=(\sqrt{1-p},\sqrt p\,z_u)$. Dùng một ngưỡng cho điểm

$$
s^*=s-\lVert e_u-e_v\rVert_2^2
=s-\underbrace{2(1-\sqrt{(1-p)(1-q)}-\sqrt{pq})}_{\text{khác mức hiện diện}}
-\underbrace{2\sqrt{pq}(1-h)}_{\text{khác vùng tham chiếu}}.
$$

Phạt từ 0 đến 2 đơn vị logit. Nó bằng hai lần bình phương khoảng cách Hellinger theo quy ước $H^2=1-\mathrm{BC}$ trên phân bố $(1-p,pz_1^2,\ldots,pz_m^2)$. Các tọa độ đại diện **ảnh**, nhiều ảnh có thể cùng người. Việc cả hai vắng không tạo thưởng so với $s$. Tại **cùng một trị số ngưỡng**, chỉ có thể bớt nhận. Thí nghiệm hiệu chỉnh ngưỡng riêng cho mỗi cách chấm và đo thêm hai cách khớp ngân sách.

| Đối chứng | Giữ gì và bỏ gì |
|---|---|
| `cross`, `only_f`, `cosine` | Cùng phép gộp chéo, chỉ gộp phía đăng ký hoặc chỉ dùng cặp gốc |
| `binary_bounded` | Đặt $h=1$, giữ đúng hạng thứ nhất. `binary` dùng công thức log của nghiên cứu trước với logistic chung hai vai |
| `degree_bounded`, `overlap_bounded` | Bỏ bước lan truyền, lần lượt giữ hoặc bỏ chuẩn hóa bậc |
| `shuffled_bounded`, `center_bounded` | Tráo chỉ số của $S$ nhưng giữ mã vào, hoặc dùng cosine hai tâm chặn dưới tại 0 |
| `hard`, `unconditional` | Thay xác suất bằng cờ mở cổng, hoặc đặt cả hai xác suất bằng 1 |
| `link_bounded` | [Học phân phối chung](analysis/link_teacher.py) trên các ảnh và lựa chọn vắng, đích đều trên mọi mốc đúng khi có mặt |
| `separate`, `top_match` | Hai đối chứng **hậu kiểm** đặt $h=0$ hoặc chỉ cho $h=1$ khi hai đầu chọn cùng vector gần nhất |

## 3. Chuyển ngưỡng CFP sang LFW

Giữ thứ tự CFP sau loại trùng và xáo ảnh. Tách 118 người học, 118 thay thế, 119 hiệu chỉnh và 119 thay thế cho hiệu chỉnh. Dùng 4 ảnh nghiêng × 4 ảnh thẳng, hai ảnh thẳng khác làm mốc. Cổng lấy theo đuôi trên 1% của kho ngoài. Tại FMR mục tiêu 0,1%, chọn ngưỡng nghiêm nhất trong bốn kho hiệu chỉnh. [Kế hoạch](STATE_PLAN.md) khóa trước ngưỡng và tiêu chí giảm ít nhất 20% FA, mất tối đa 0,30 điểm phần trăm TAR so với `cross` trên mỗi encoder. Biên này chọn từ phát triển CFP, chưa đại diện một yêu cầu nghiệp vụ.

LFW dùng 610 người có đủ bốn vị trí và 610 người khác có hai vị trí để thay thế. Mỗi người có sáu cách chọn cặp thật, hai ảnh còn lại làm mốc. Hai nửa bù nhau đảm bảo **từng cặp thật có một lượt được hỗ trợ và một lượt thiếu hỗ trợ**. Mỗi kho gồm 1.220 ảnh, so với 238 khi hiệu chỉnh. Có 7.320 lượt thật và 4.457.880 lượt khác người. Đây là giao thức riêng, kết quả khác bài toán LFW 6.000 cặp chuẩn.

![Số nhận nhầm trên hai encoder và ba nhóm độ phủ](state.png)

| Kết quả chính | CNN | ViT |
|---|---:|---:|
| FA của điểm chéo → mô hình đã khóa | 5.301 → 1.438 | 4.056 → 1.123 |
| FMR quan sát | 0,1189% → 0,0323% | 0,0910% → 0,0252% |
| Chênh FMR trên một triệu lượt, khoảng 95% | −866,6 [−999,1, −748,2] | −657,9 [−749,6, −573,1] |
| TA của cả hai cách, số sửa / số mất | 7.308, 0 / 0 | 7.308, 0 / 0 |
| Cùng ngân sách 4.457 FA, chênh TA | 0 | 0 |
| Đặt lại ngưỡng cùng 7.308 TA, FA của điểm chéo → mô hình | 2.103 → 705 | 120 → 64 |
| Khi cùng TA, chênh FMR trên một triệu lượt, khoảng 95% | −313,6 [−377,0, −11,7] | −12,6 [−22,0, 0] |

[Bảng CNN](results/state/transfer_cnn.csv) · [ViT](results/state/transfer_vit.csv) · [Khoảng ghép CNN](results/state/paired_cnn.csv) · [ViT](results/state/paired_vit.csv) · [Cùng TA trên CNN](results/state/equal_cnn.csv) · [ViT](results/state/equal_vit.csv)

Chỉ tiêu ngưỡng chuyển đạt trên cả hai encoder. Bootstrap ghép theo người 1.000 lần cho chênh TAR [0, 0] vì hai phương pháp quyết định giống nhau trên **mọi cặp thật đã quan sát**. Cả 12 lượt trượt chỉ thuộc hai người trong từng encoder. Khoảng suy biến này không bảo đảm hai phương pháp bằng nhau trên người mới. Đặt lại ngưỡng ở cùng TA dùng nhãn thật của tập đánh giá. Khi ấy cosine ViT chỉ còn 42 FA, ít hơn 64 của mô hình. Không có cơ sở tuyên bố thắng chung về thứ hạng.

**Điều giải thích kết quả.** So với `binary_bounded`, số FA khi cả hai có mặt giảm từ 1.230 xuống 30 trên CNN và 609 xuống 7 trên ViT. Tuy nhiên, khi đặt $h=0$ cho mọi cặp, tổng FA còn 1.252 và 1.096, vẫn giữ 7.308 TA. Trên LFW rất dễ, chỉ cần phạt mạnh các cặp có hỗ trợ cũng có thể đạt kết quả tốt. Chưa thể dùng riêng LFW để chứng minh cần biết đúng vùng tham chiếu.

**Độ nhạy.** [Mười seed 17341–17350](results/state/repeat.csv) thay thứ tự người, vị trí ảnh và mẫu người thay thế. Mức giảm FA so với điểm chéo nằm trong 70,61–73,15% và 68,49–72,31%. Cùng người được dùng lại. Bản tĩnh chuẩn hóa bậc có ít FA hơn bản lan truyền trong cả mười lần trên mỗi encoder. Cổng vốn đặt ở 1% trên CFP lại mở cho 7,58–8,28% và 4,23–6,04% lượt ngoài kho trên LFW. Cả miền và kích thước kho đã đổi, không thể tách hai tác động từ phép chuyển này.

Với một mốc thật và một ảnh thay thế, mức giảm FA còn 31,44% và 21,44% ở seed chính. Số người khác nhau trong kho nửa tăng từ 610 lên 915. Ở đích FMR 0,01% với hai mốc, CNN **tăng** từ 202 lên 254 FA và thêm 5 TA. ViT giảm từ 571 xuống 201 FA, giữ TA. Không ngoại suy kết quả chính xuống mọi ngưỡng.

## 4. Khi cặp thật khó hơn

### Phát triển trên CFP trước khi khóa

[Mười lần chia theo người](results/state/development.csv) dùng lại các danh tính. Từng lần chia sáu khối 79 người, gồm học, hiệu chỉnh, đánh giá và ba khối thay thế. Giao thức giống [nghiên cứu trước](AGREEMENT.md) nhưng giảm từ sáu xuống hai mốc và dùng chung logistic hai vai. Mỗi mặt nạ có 1.264 lượt thật và 98.592 lượt khác người. Trên 20 cấu hình nửa kho với truy vấn nghiêng, tại cùng 98 FA, số TA trung bình tăng từ 1.242,95 lên 1.244,75 và từ 1.243,55 lên 1.244,40 so với điểm chéo. Khi chuyển ngưỡng, FA giảm từ 112,50 xuống 49,60 và từ 84,70 xuống 29,05. Đổi lại, TA giảm 2,20 và 3,10. Với kho hoàn toàn ngoài tập, FA **tăng** 14,10 và 4,30. Bảng phát triển có cả truy vấn thẳng làm đối chứng.

### Thử ngược LFW sang CFP sau khi đã xem kết quả chính

Giữ cách học, đổi miền học. Lấy 237 người đầu LFW cho học, 237 người tiếp cho hiệu chỉnh, mỗi phần có nhóm thay thế riêng. Lúc học dùng vị trí 0 và 1 làm hai đầu, hai ảnh còn lại làm mốc. Hiệu chỉnh dùng sáu cách chia vị trí. Không đổi [hệ số](results/state/reverse_heads.json) giữa kho hai mốc và sáu mốc của CFP. 237 người đầu CFP làm cặp, 237 người sau làm người thay thế. Dùng 4P × 4F, kho hai mốc dùng hai ảnh cuối trong sáu ảnh F còn lại. Với hai nửa gộp, có 7.584 lượt thật và 1.789.824 lượt khác người. Các phép đo này **thăm dò** vì cả hai bộ đã được xem. Không trộn với kết quả khóa trước.

**Số TA tại cùng 1.789 FA.** Các cột đều dùng một ngưỡng ROC riêng trên toàn bộ hai nửa của điều kiện tương ứng.

| Cách tính | CNN, 2 mốc | ViT, 2 mốc | CNN, 6 mốc | ViT, 6 mốc |
|---|---:|---:|---:|---:|
| Cosine | 7.452 | 7.422 | 7.452 | 7.422 |
| Điểm chéo | 7.465 | 7.444 | 7.470 | 7.443 |
| Chỉ bổ sung phía đăng ký | 7.467 | 7.446 | 7.470 | 7.430 |
| Chỉ trạng thái nhị phân | 7.463 | 7.438 | 7.468 | 7.451 |
| Cổng cứng theo đuôi 1% | 7.446 | 7.430 | 7.455 | 7.444 |
| Cắt xác suất đã học ở 0,5 | 7.454 | 7.435 | 7.462 | 7.460 |
| Không xét hiện diện, luôn so vùng | 7.476 | 7.457 | 7.468 | 7.439 |
| Đặt độ trùng vùng bằng 0 | 7.462 | 7.440 | 7.466 | 7.463 |
| Cùng mốc gần nhất | 7.463 | 7.446 | 7.469 | 7.463 |
| Mã tĩnh chuẩn hóa bậc | 7.464 | 7.447 | 7.475 | 7.463 |
| **Trạng thái mềm có khuếch tán** | **7.465** | **7.449** | **7.478** | **7.464** |

- Với sáu mốc, chênh TAR so với chỉ trạng thái nhị phân là **+0,132** [0,040, 0,264] và **+0,171** [0,066, 0,277] điểm phần trăm. So với điểm chéo là +0,105 [0,000, 0,198] và +0,277 [0,105, 0,422]. So với mã tĩnh chuẩn hóa bậc chỉ thêm 3 và 1 TA, cả hai khoảng chứa 0.
- Khi chỉ thay xác suất bằng cờ vượt 0,5 trên cùng mô hình (đối chứng hậu kiểm `hard_half`), giữ mức tin cậy liên tục cho thêm 11 và 14 TA ở hai mốc, 16 và 4 TA ở sáu mốc. Ba trong bốn khoảng chênh TAR nằm hoàn toàn trên 0, ngoại lệ là ViT sáu mốc. So với cắt cứng theo đuôi 1%, cả bốn khoảng nằm trên 0. Các khoảng phụ chưa hiệu chỉnh cho việc so nhiều phương pháp.
- Việc luôn so vùng cho nhiều TA hơn mô hình chính khi có hai mốc. Trên ViT, từ hai lên sáu mốc, số FA một phía của cách luôn so vùng tăng từ 1.391 lên 1.583, còn của mô hình chính tăng từ 258 lên 388. Khi cùng tổng FA, lỗi chuyển sang nhóm khác, đặc biệt nhóm không người nào có mặt. Không thể suy ra tổng rủi ro giảm từ một nhóm duy nhất.
- Ở **ngưỡng chuyển**, với sáu mốc, FA của điểm chéo và mô hình lần lượt là 1.446 và 522 trên CNN, 2.298 và 593 trên ViT. TA giảm 17 và 12. Với hai mốc, FA lần lượt từ 1.303 xuống 480 và từ 1.548 xuống 472, TA giảm 20 và 21. Các khoảng cho chênh TAR còn bao gồm mức mất quá 0,30 điểm phần trăm. Không suy rộng điều kiện giữ TAR trên LFW.
- Với **kho đủ** hai mốc, ở cùng 894 FA trên 894.912 lượt khác người, mô hình có 3.749 và 3.754 TA, điểm chéo có 3.738 và 3.733. Khi đó luôn so vùng có 3.756 và 3.759. Khi biết kho phủ đủ, cố ước lượng vắng mặt có thể làm mất cặp thật.

[Bảng đầy đủ và đối chứng sau khóa](results/state/reverse.csv) · [Khoảng ghép theo người](results/state/reverse_ci.csv) · [Cùng TA](results/state/reverse_equal.csv) · [Mã](analysis/state_reverse.py)

## 5. Phạm vi đóng góp

**Tên đề tài đề xuất** là *Học độ tin cậy của lân cận tham chiếu cho xác minh khuôn mặt khi kho ảnh không nhãn có độ phủ không đầy đủ*.

1. **Chẩn đoán học.** Định lượng phần tín hiệu riêng đang suy giảm của teacher tạo từ chính student. Lịch loss là bằng chứng về mức dư thừa của đích học. Cần can thiệp đối chứng trên cùng checkpoint nếu muốn suy ra tác dụng nhân quả của 47 epoch cuối.
2. **Phương pháp.** Học mức hiện diện bằng cách thay ảnh trong kho, giữ nguyên nhãn cặp. Phân rã điểm thành bất đồng về hiện diện và bất đồng về vùng. Trên CFP, giữ độ tin cậy liên tục giúp giảm tổn thất của cổng cứng. Khi tăng số ảnh, phạt đồng thời hai dạng bất đồng có thể giữ thêm cặp thật ở cùng ngân sách so với chỉ dựa vào hiện diện. Đối chứng đặt $h=0$ và đối chứng luôn so vùng cho thấy giá trị của từng phần phụ thuộc điều kiện.
3. **Thực nghiệm.** Khóa mô hình và tiêu chí trước khi chuyển miền. Đo riêng số nhận nhầm theo 0/1/2 người có mặt, độ nhạy với số ảnh, hoán vị kho và điểm vận hành. Bản tĩnh là mốc cạnh tranh cần có trong mọi so sánh tiếp theo. Chưa xác nhận lợi ích ổn định từ bước lan truyền.

**Giới hạn.** Kết quả đòi hỏi truy cập kho phụ khi xác minh. Không suy ra cải thiện cho encoder chỉ nhận một ảnh hay cho A5v2. Hai bộ mã hóa chạy trên cùng người. Hai miền có thể trùng người với nhau hoặc với tiền huấn luyện. Các bảng dùng vector số đã có, không xác minh lại bằng pixel. Chưa kiểm tra tình huống khác phiên có danh tính hoàn toàn tách biệt. Hệ số học, cổng và kho được giữ cố định khi bootstrap. Vì vậy không diễn giải các khoảng như bảo đảm vận hành hay bằng chứng ngang mức một nghiên cứu xác nhận độc lập về danh tính.

Mức bằng chứng hiện tại đủ cho một luận án thực nghiệm về **khi nào và vì sao dùng kho tham chiếu thay đổi lỗi xác minh**. Một tuyên bố rộng về mô hình khuếch tán vượt mọi đối chứng hoặc một kỹ thuật distillation mới sẽ vượt quá kết quả đo được. Thí nghiệm có giá trị xác nhận tiếp theo là trên người khác phiên, kiểm soát trùng với tiền huấn luyện và giữ nguyên hai phương pháp mạnh nhất từ trước, gồm bản tĩnh và bản có lan truyền.
