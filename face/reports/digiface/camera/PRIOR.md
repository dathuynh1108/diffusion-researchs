# Khoảng trống thực nghiệm và ranh giới đóng góp

[Phương pháp và kết quả](README.md) · [Phép chiếu gốc](../metric/README.md)

Rà soát có mục tiêu theo bốn nhóm từ khóa tiếng Anh về chuẩn hóa hiệp phương sai nội lớp, học phép chiếu từ lân cận, thiết kế tập xác minh có kiểm soát và ROC hỗn hợp. Đối chiếu các công trình gốc dưới đây với biến được thay đổi, đối chứng và chỉ tiêu của thí nghiệm. Phạm vi này chưa đủ cho tuyên bố ưu tiên tuyệt đối về thuật toán.

## Phần đã có tiền lệ

| Công trình | Điểm đã biết | Hệ quả cho thiết kế |
|---|---|---|
| [Barkan và cộng sự, ICCV 2013](https://openaccess.thecvf.com/content_iccv_2013/papers/Barkan_Fast_High_Dimensional_2013_ICCV_paper.pdf#page=3) | Chuẩn hóa hiệp phương sai nội lớp và cosine trong xác minh khuôn mặt. | Rút gọn rồi chuẩn hóa tự nó chưa đủ để tuyên bố mới. So trực tiếp với WCCN trên cùng PCA, thêm đối chứng hiệu chỉnh cường độ. |
| [Sugiyama, JMLR 2007](https://www.jmlr.org/papers/volume8/sugiyama07b/sugiyama07b.pdf#page=7) | Local Fisher Discriminant Analysis gán trọng số cục bộ cho các hiệu cặp và xét cấu trúc nhiều cụm trong lớp. | So sánh hiệu cặp với độ phân tán giữa các trung bình lân cận trong [nghiên cứu nén](../metric/README.md). Chưa đối chiếu toàn bộ thuật toán LFDA. |
| [Sadjadi và cộng sự, INTERSPEECH 2014](https://www.isca-archive.org/interspeech_2014/sadjadi14_interspeech.pdf#page=2) | Phân tích phân biệt dựa trên láng giềng trong nhận dạng người nói dùng khoảng cách từ mẫu đến trung bình cục bộ. | Thử phần dư $X-QX$ và $X-PX$ so với $HPX$. $Q$ lấy đều bảy láng giềng. Giữ nguyên PCA và thành phần $W$. Đây là kiểm tra thành phần, chưa tái lập NDA đầy đủ. |
| [Campbell, Odyssey 2010](https://www.isca-archive.org/odyssey_2010/campbell10_odyssey.pdf) | Chiếu trực giao để bỏ không gian con chứa biến thiên ngoài mục tiêu. | Đối chứng NAP trong [mã](../../../studies/camera_controls.py) bỏ bảy phương lớn nhất của $W$ trước khi áp dụng trục PCA đã cố định. Đây là biến thể đơn giản. |
| [Lui và cộng sự, GBU, Bảng 2](https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=911435#page=6) | Tại FAR 0,1%, V1-like hơn Kernel GDA trên Good nhưng kém trên Bad. | Đảo thứ hạng giữa các tập có độ khó khác nhau đã được quan sát. Cần cố định ảnh và cặp giả để cô lập tác động của ghép cặp thật. |
| [Wu và cộng sự, CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/papers/Wu_Goldilocks_Test_Sets_for_Face_Verification_CVPR_2026_paper.pdf#page=3) | Xây dựng tập xác minh theo râu và độ phơi sáng, kiểm soát thành phần cặp cùng và khác người, so sánh accuracy qua 10 fold. | Ở đây đánh giá log-TAR tại FMR thấp, giữ nguyên tất cả cặp khác người khi đổi tỷ trọng cặp cùng người. |
| [Gönen, Academic Radiology 2013](https://pmc.ncbi.nlm.nih.gov/articles/PMC3928669/) | Mô hình ROC khi phân phối dương là hỗn hợp và phân phối âm cố định. | Công thức tỷ trọng tuyến tính là hệ quả trực tiếp của phép lấy trung bình. Điểm đổi dấu được ước lượng từ hiệu chỉnh và kiểm tra ở người khác. |

## Phần được kiểm tra trực tiếp

Một phản biện đơn giản là mọi cách giảm trọng số biến thiên nội lớp đều cho kết quả tương tự. [Phần 4](part4/contrasts.csv) bác bỏ cách giải thích này trong phạm vi các đối chứng đã thử. Cùng trục PCA, trộn độ phân tán của trung bình lân cận cho chất lượng khác với dùng trực tiếp phần dư, tráo quan hệ hoặc dùng duy nhất $W$. [Hiệu chỉnh riêng hệ số WCCN](part4/adaptive.csv) cho thấy lợi thế vẫn còn ở thành phần tự nhiên và suy giảm khi phần lớn cặp thật cùng khối.

Phản biện thứ hai là chỉ cần lấy trung bình cục bộ đều. [Phần 5](part5/contrasts.csv) kiểm tra điều này với một đối chứng đã được chọn trên val. Phần tăng thêm so với 15 láng giềng nhỏ hơn phần tăng so WCCN. Hai phương pháp còn khác nhau về số cạnh khác 0 và độ tập trung trọng số. Không thể quy toàn bộ hiệu cho riêng hàm mũ của softmax.

**Đóng góp có thể bảo vệ** là kết hợp phép chiếu dùng độ phân tán giữa các trung bình lân cận với một kiểm định thay cách ghép cặp thật, giữ nguyên tần suất từng ảnh và cặp giả. Bằng chứng gồm hai nhóm danh tính tổng hợp, đối chứng được hiệu chỉnh độc lập, kiểm tra dự báo và phép thử chuyển miền âm. Chưa tìm thấy trong các tài liệu đã rà một phép thử trùng đủ các điều kiện trên. Kết quả không xác lập lợi thế của khuếch tán nhiều bước, ưu thế trên mọi benchmark hoặc tác dụng nhân quả của một phụ kiện cụ thể.
