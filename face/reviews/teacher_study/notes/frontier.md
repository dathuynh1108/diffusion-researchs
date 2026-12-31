# Hai ảnh đăng ký, một ảnh truy vấn và chi phí của việc tập trung lỗi

**Kết luận.** Hướng nên ưu tiên là xác minh 1:1 với giới hạn chấp nhận nhầm ở cả mức toàn bộ và từng mẫu đăng ký. Câu hỏi về đa tạp trở thành một phép thử cụ thể. Khi hai ảnh đăng ký không giống nhau, liệu thông tin độc lập về góc nhìn và chất lượng có giúp xếp hạng đúng người ở cùng mức rủi ro, và việc khuếch tán trên các điều kiện chụp có giúp ước lượng thông tin đó với ít dữ liệu hơn? Một kết quả tốt chỉ nhờ hạ ngưỡng cho những mẫu khó chưa giải quyết câu hỏi này.

Các mệnh đề toán học dưới đây là suy luận cho một giao thức **đề xuất**, chưa qua phản biện độc lập. Chưa có bằng chứng rằng bộ so khớp mới hay khuếch tán cải thiện nhận dạng trên người thật. Giới hạn đếm, bài toán tối ưu và thuật toán trên đồ thị là ba phần có thể kiểm tra độc lập. Một định lý đếm đơn lẻ khó đủ cho luận án.

## 1. Vì sao chuyển từ học biểu diễn sang quy tắc quyết định?

Đọc tại phiên bản `7741fb8` của `diffusion-researchs`. Các con số sau lấy từ báo cáo tổng hợp công khai trong thư mục làm việc, chưa tái tạo từ ảnh hoặc vector riêng.

| Quan sát trong kho | Điều được phép suy ra | Câu hỏi còn mở |
|---|---|---|
| [Kiểm tra 4.000 nhãn](../../robust/README.md) ghi nhận +79 chấp nhận đúng trên 32.000 phép thử cùng người khi giữ 12.796 chấp nhận nhầm. Ở nhóm một phần năm có cosine đăng ký $C$ thấp nhất, số nhận đúng tăng 102 nhưng số nhận nhầm tăng từ 2.223 lên 4.649. | Có lợi ích gộp nhỏ và thay đổi lớn trong phân bố lỗi ở bộ mã hóa, nguồn ảnh và cách chọn hai ảnh cụ thể. | Mức tăng có còn khi hạn chế mức tập trung lỗi? Giá trị của $C$ chưa xác định một biến vật lý duy nhất. |
| [Giữ số lỗi của từng nhóm](../../robust/budget/README.md) còn +46 nhận đúng. Khi chuyển năm ngưỡng từ bộ hiệu chuẩn riêng, kết quả là +55 đúng và +134 nhầm. | Giải thích toàn bộ mức tăng bằng dịch chuyển giữa năm nhóm cũng thiếu căn cứ. Trong mỗi nhóm còn có thể phân bổ lại lỗi. | Phân nhóm được đề xuất sau khi xem dữ liệu. Đặt lại ngưỡng bằng nhãn kiểm tra chỉ có giá trị chẩn đoán. |
| [Giữ ba lỗi cho mỗi mẫu](../../robust/README.md) ghi nhận +21 đúng, khoảng 95% cho chênh TAR là −0,019 đến +0,144 điểm phần trăm. Hạng tử $-0,1C$ riêng lẻ không đổi thứ tự ở một mẫu đăng ký cố định. | Có tín hiệu yếu cho thay đổi thứ tự nhờ $D^2$. Ngưỡng được tính từ ba lỗi trên từng mẫu rất nhiễu. | Khoảng chứa 0 chưa xác nhận lợi ích, cũng chưa chứng minh tương đương. Cần đánh giá độc lập với giới hạn đặt trước. |
| [CFP với ảnh nghiêng](../../robust/profile/README.md) ghi nhận −151 đúng khi thêm $D^2$ vào $M-0,1C$ ở 19 lỗi mỗi lượt. Ở dải quanh ngưỡng, trung bình $D^2$ là 0,00977 cho cùng người và 0,01409 cho khác người. | Độ chênh giữa hai đầu mút đôi khi có lợi cho người khác giống một góc. Trung bình toàn phân bố không đại diện cho đuôi. | Hai mươi lượt dùng lại người và ảnh. Không có 20 quần thể độc lập để xác nhận tác động của góc nghiêng. |
| [Chuyển qua ngày ghi hình](../../motion/days/README.md) có 15 người. Dự đoán hướng thay đổi đúng 56,81% khi lấy trung bình đều trên người, nhận dạng theo trung bình đạt 100%. | Có thể dùng để kiểm tra cách đo hướng. | Không đủ để định lượng xác minh ở FMR thấp hoặc khẳng định có đặc trưng chuyển động riêng cho từng người. |

Ký hiệu trong kho là $M=q^\top\operatorname{unit}(a+b)$, $C=a^\top b$, $D^2=(q^\top(a-b))^2/[2(1-C)]$. Với hai ảnh đăng ký hoán đổi được, ở miền không suy biến, ba đại lượng này xác định ba cosine thông thường đến phép đổi chỗ hai ảnh. Một hàm phức tạp hơn của chúng có thể tạo đường biên tốt hơn. [Đồng nhất thức Gram](../../robust/GEOMETRY.md) ngăn việc dùng riêng kết quả đó để kết luận đã khôi phục góc quay hay đường chuyển động thật. Nếu có góc nhìn gắn với từng ảnh, cần giữ liên kết giữa góc và độ tương đồng của chính ảnh đó.

## 2. Các đối thủ gần nhất và phạm vi đã được giải quyết

Các cột dưới đây phân biệt đóng góp được công bố với hệ quả cho nghiên cứu hiện tại. Kết quả số của bài báo là kết quả tác giả báo cáo trên giao thức riêng. Không xếp hạng giữa các bảng khác dữ liệu, độ phủ, số ảnh, tỷ lệ nền hay cách chọn ngưỡng.

### 2.1. Hiệu chuẩn, xác minh và bất bình đẳng về lỗi

| Nguồn chính và tình trạng | Kết quả hoặc cơ chế liên quan | Điều phải vượt qua |
|---|---|---|
| [Arandjelović, *A framework for improving the performance of verification algorithms with a low false positive rate requirement and limited training data*, IJCB 2014](https://arxiv.org/abs/1406.7360) | Ước lượng ngưỡng riêng từng lớp khi ít mẫu ở đuôi, mô hình khoảng cách theo chi bình phương không trung tâm, thử trên xác minh tập ảnh video chuyển động đầu. | Ý tưởng điều khiển FPR riêng theo người trong xác minh đa ảnh đã có từ lâu. Điểm khác khả dĩ là bỏ giả định dạng đuôi và mô tả cái giá phải trả về số danh tính. |
| [Mandasari và cộng sự, *Score calibration in face recognition*, IET Biometrics 2014](https://doi.org/10.1049/iet-bmt.2013.0066) | Hiệu chuẩn tuyến tính và theo loại điều kiện trên MOBIO, SCface. Hiệu chuẩn theo loại có thể thay đổi thứ tự liên nhóm và hiệu quả xác minh. | Phải so với hiệu chuẩn phân nhóm, ngoài biến đổi đơn điệu toàn cục. |
| [Dutta và cộng sự, *A Bayesian model for predicting face recognition performance using image quality*, IJCB 2014](https://www.robots.ox.ac.uk/~adutta/data/phd/dutta2014ijcb.pdf) | Phân bố đồng thời của chất lượng và hiệu năng, xét đặc tính như tư thế và chiếu sáng. | Dự đoán ảnh khó là đóng góp riêng với cải thiện xác minh tại FMR cố định. |
| [McCurrie và cộng sự, *Modeling Score Distributions and Continuous Covariates*, arXiv 2020](https://arxiv.org/abs/2009.09583) | Mô hình hỗn hợp Bayes và cơ sở cục bộ cho phân bố điểm cùng và khác người theo biến liên tục. Thí nghiệm khuôn mặt xét tuổi và tiền xử lý, phần ngưỡng biến thiên còn áp dụng cho theo dõi người đi bộ. | Đồ thị trên góc và chất lượng cần so với hàm trơn đa biến và ước lượng tỷ số mật độ dùng đúng các biến đó. |
| [Terhörst và cộng sự, *Post-comparison mitigation of demographic bias in face recognition using fair score normalization*, Pattern Recognition Letters 2020](https://www.sciencedirect.com/science/article/pii/S0167865520304128), [bản tác giả năm 2020](https://arxiv.org/abs/2002.03592) | Chuẩn hóa theo nhóm có đặc trưng tương tự nhằm giảm sai khác trong quyết định. | Gom cụm rồi hiệu chỉnh ngưỡng theo cụm là đối chứng cần thiết. |
| [Salvador và cộng sự, *FairCal: Fairness Calibration for Face Verification*, ICLR 2022](https://openreview.net/pdf?id=nRj0NcmSuxb) | Hiệu chuẩn xác suất dựa trên cụm đặc trưng của mô hình có sẵn, không đòi nhãn thuộc tính nhạy cảm để triển khai. | Một phương pháp hậu xử lý phải được so cùng bộ mã hóa. Hiệu chuẩn xác suất trên dữ liệu cân bằng không tự cho giới hạn chấp nhận nhầm ở đuôi. |
| [*From facial images of different quality to score based LR*, Forensic Science International 2022](https://www.sciencedirect.com/science/article/abs/pii/S0379073822000317) | Tỷ số khả dĩ của so sánh ảnh vết chất lượng thấp với ảnh tham chiếu tốt dựa trên chất lượng ảnh vết. | So sánh hai phía không đồng nhất và áp dụng tỷ số khả dĩ đã có tiền lệ. |
| [Linghu và cộng sự, *Score Normalization for Demographic Fairness in Face Recognition*, IJCB 2024](https://arxiv.org/abs/2407.14087) | Đánh giá Z/T-norm ở điểm an ninh cao, phát triển chuẩn hóa có thông tin nhóm và điểm của quần thể tham chiếu. Thử trên hai bộ dữ liệu, năm mạng. | Z chuẩn hóa đơn lẻ yếu cho kết luận về công bằng. Nhóm theo $C$ mô tả điều kiện đăng ký, chưa phải đánh giá công bằng nhân khẩu học. |
| [Li và cộng sự, *Instance-Consistent Fair Face Recognition*, IEEE TPAMI 47(7), 2025](https://doi.org/10.1109/TPAMI.2025.3545781) | Liên hệ phạt FPR và TPR từng mẫu với hàm mất mát phân lớp, biên theo mẫu và đánh giá NFW, RFW, BFW. | Không nên tuyên bố lần đầu xem rủi ro từng mẫu. Có thể nghiên cứu kiểm soát hữu hạn tại suy luận cho mô hình đóng băng và đăng ký nhiều ảnh. |
| [Apila, *On the Use of Synthetic Data for Threshold Calibration in Face Recognition*, IJCB 2026 theo bản tác giả](https://arxiv.org/abs/2607.25990) | Đánh giá chuyển ngưỡng từ ảnh tổng hợp sang xác minh ảnh giấy tờ với ảnh trực tiếp. Kết quả nhấn mạnh nhu cầu kiểm tra trên dữ liệu thật cùng môi trường. | DigiFace phù hợp cho kiểm tra điều khiển. Ngưỡng trên DigiFace chưa đại diện cho máy ảnh thật. |
| [*Decision-Threshold Transferability and Robustness in Masked Face Verification*, Sensors 2026](https://www.mdpi.com/1424-8220/26/22/7234) | Chuyển ngưỡng từ LFW có khẩu trang tổng hợp sang hai bộ ngoài. Phân biệt sụt điểm cùng người và tăng điểm khác người, xét độ bất định nguồn và đích. | Cần báo cả FMR đạt được và TMR khi chuyển quy trình, tách đóng góp từ ngưỡng và từ thay đổi thứ tự. |

### 2.2. Chất lượng, độ bất định và mục tiêu huấn luyện

| Nguồn chính và tình trạng | Điều đã làm | Vai trò đối chứng |
|---|---|---|
| [Shi và Jain, *Probabilistic Face Embeddings*, ICCV 2019](https://openaccess.thecvf.com/content_ICCV_2019/papers/Shi_Probabilistic_Face_Embeddings_ICCV_2019_paper.pdf) | Biểu diễn Gaussian, độ bất định từng chiều, điểm khả dĩ tương hỗ và hợp nhất nhiều ảnh theo độ chính xác của phân bố. | So với hợp nhất có thông tin độ bất định nếu có đầu dự đoán phương sai. MLS là điểm tương đồng, chưa phải tỷ số giữa hai giả thuyết. |
| [Li và cộng sự, *Spherical Confidence Learning for Face Recognition*, CVPR 2021](https://openaccess.thecvf.com/content/CVPR2021/papers/Li_Spherical_Confidence_Learning_for_Face_Recognition_CVPR_2021_paper.pdf) | Mô hình xác suất trên mặt cầu, học độ tập trung và đánh giá hợp nhất đặc trưng, lọc ảnh. | Cần phân biệt độ tập trung riêng từng ảnh với PSDA đồng nhất một $\kappa$ trong kho. Lọc ảnh làm thay đổi độ phủ. |
| [Meng và cộng sự, *MagFace*, CVPR 2021](https://openaccess.thecvf.com/content/CVPR2021/papers/Meng_MagFace_A_Universal_Representation_for_Face_Recognition_and_Quality_Assessment_CVPR_2021_paper.pdf) và [Kim và cộng sự, *AdaFace*, CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/papers/Kim_AdaFace_Quality_Adaptive_Margin_for_Face_Recognition_CVPR_2022_paper.pdf) | Chuẩn vector trước chuẩn hóa đóng vai trò về chất lượng trong các cơ chế huấn luyện khác nhau. | Không thể lấy chuẩn của vector đơn vị đã lưu làm ước lượng chất lượng. Chuẩn của backbone khác cũng cần xác nhận giá trị dự báo. |
| [Xu và cộng sự, *Consistent Instance False Positive Improves Fairness in Face Recognition*, CVPR 2021](https://arxiv.org/abs/2106.05519) | Phạt theo tỷ lệ FPR từng mẫu so với FPR chung tại ngưỡng chung khi huấn luyện. | Đối thủ trực tiếp nếu thay đổi mất mát để giảm tập trung lỗi. Không cần huấn luyện lại để thử quy tắc quyết định dưới đây. |
| [Huang và cộng sự, *Evaluation-Oriented Knowledge Distillation for Deep Face Recognition*, CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/papers/Huang_Evaluation-Oriented_Knowledge_Distillation_for_Deep_Face_Recognition_CVPR_2022_paper.pdf) | Chọn quan hệ gây chênh TPR/FPR giữa thầy và trò tại các phân vị điểm âm, rồi ràng buộc thứ hạng. | Nếu mở lại học thầy–trò, cần chứng minh tín hiệu gần ngưỡng vượt đối chứng này và thầy cung cấp dữ kiện riêng. |
| [Huber và cộng sự, *Stating Comparison Score Uncertainty and Verification Decision Confidence*, BMVC 2022](https://bmvc2022.mpi-inf.mpg.de/0506.pdf) | Lan truyền độ bất định của mô hình tới điểm và độ tin cậy quyết định trên ba mạng, hai bộ dữ liệu. | Độ tin cậy dự đoán cho một lần so sánh và xác suất nhận nhầm điều kiện theo mẫu đăng ký là hai đại lượng khác nhau. |
| [Terhörst và cộng sự, *QMagFace*, WACV 2023](https://openaccess.thecvf.com/content/WACV2023/papers/Terhorst_QMagFace_Simple_and_Accurate_Quality-Aware_Face_Recognition_WACV_2023_paper.pdf) | Điều chỉnh điểm bằng chất lượng do mạng MagFace cung cấp, xét chênh góc, tuổi và chất lượng. | Dùng mô hình phù hợp nếu gọi là QMagFace. Cách xấp xỉ trên MobileFaceNet phải mang tên đối chứng công thức. |
| [Saadabadi và cộng sự, *A Quality Aware Sample-to-Sample Comparison for Face Recognition*, WACV 2023](https://arxiv.org/abs/2306.04000) và [Li và cộng sự, *UniTSFace*, NeurIPS 2023](https://arxiv.org/abs/2311.02523) | QAFace điều chỉnh cập nhật tâm lớp dựa trên khả năng nhận ra ảnh chất lượng thấp. UniTSFace đưa ngưỡng thống nhất vào mất mát mẫu–mẫu. | Huấn luyện bằng cặp, chất lượng hoặc ngưỡng thống nhất chưa đủ cho nhận định mới. |
| [Dan và cộng sự, *TopoFR*, NeurIPS 2024](https://proceedings.nips.cc/paper_files/paper/2024/hash/419b6c974712adb884bfbbeea8e94d1b-Abstract-Conference.html) | Căn chỉnh tô pô bằng đồng điều bền vững, khai thác mẫu gây biến dạng cấu trúc. | Là đối chứng khi đề xuất bảo toàn cấu trúc lúc huấn luyện. Cơ chế khác bước đi Markov và khác suy biến tín hiệu KL có điều kiện trong kho. |
| [Doan-Ngo và cộng sự, *QCFace*, WACV 2026](https://openaccess.thecvf.com/content/WACV2026/papers/Doan-Ngo_QCFace_Image_Quality_Control_for_boosting_Face_Representation__Recognition_WACV_2026_paper.pdf) | Tách hướng đặc trưng và cường độ biểu thị khả năng nhận diện bằng cơ chế biên cứng. | Đối thủ về học chất lượng, cần phân biệt tăng chất lượng bộ mã hóa và tăng do quy tắc so khớp. |
| [*RCF-Face*, Electronics 2026](https://www.mdpi.com/2079-9292/15/12/2497) | Tác giả báo cáo độ chính xác trung bình 89,05 trên bốn giao thức có nhiễu, hơn AdaFace-Lite 4,67 điểm phần trăm. | Trung bình accuracy không cho biết thứ tự ở FMR $10^{-4}$. Biến đổi giả lập không xác định tác động nhân quả của góc quay. |
| [Rajarapu và cộng sự, *MU-FIQA*, BIOSIG 2026 theo tác giả](https://arxiv.org/abs/2612.04166) | Biên xác minh dùng tâm bỏ một ảnh và năm tâm khác người gần nhất. Đánh giá loại mẫu theo chất lượng, gồm kết quả loại 30% phép so sánh cùng người. | Nếu trả về yêu cầu chụp lại, phải báo tỷ lệ sử dụng được và FNMR toàn luồng. Không thể đối chiếu đường loại mẫu với xác minh bắt buộc ra quyết định. |
| [Dai, *A two-level quantile-gap loss on sample pairs*, bản thảo 22/12/2026](https://arxiv.org/abs/2612.37919) | QGap dùng bộ nhớ vector và hai phần đuôi. Với 200.000 danh tính một ảnh bổ sung, tác giả báo FNMR 10,65% cho softmax và 9,67% với QGap ở FMR $10^{-6}$ trên cấu hình nêu trong bài. Kết quả ở $10^{-7}$ thiếu nhất quán giữa cấu hình. | Đối chứng cho hướng mở lại huấn luyện đuôi hiếm. Mức cải thiện trên giao thức của tác giả không thể chuyển sang dữ liệu hiện có. |

### 2.3. Đơn vị thống kê, suy luận theo phép hoán vị và đối chứng lý thuyết

| Nguồn chính và tình trạng | Phần có thể kế thừa | Giới hạn khi áp dụng |
|---|---|---|
| [Hemerik và Goeman, *Exact testing with random permutations*, TEST 2018](https://doi.org/10.1007/s11749-017-0571-1) | Kiểm định dưới tác động của nhóm hoán vị và kiểm soát sai số bằng hạng. | Lập luận chọn đúng số phần tử trên quỹ đạo hoán vị là toán học đã biết. |
| [Sadinle, *Bayesian Estimation of Bipartite Matchings for Record Linkage*, JASA 2017](https://doi.org/10.1080/01621459.2016.1148612) | Tối ưu quyết định Bayes khi liên kết hai tập bản ghi có ràng buộc và độ bất định. | Tối ưu ghép cặp xác suất đã có tiền lệ. Phép xác minh đề xuất chỉ gài một cặp cùng người, còn các cạnh được chọn là các vị trí sẽ chấp nhận khi hoán đổi vai trò kiểm tra. |
| [Shao và Zhang, *Distribution-Free Matrix Prediction Under Arbitrary Missing Pattern*, arXiv 2023](https://arxiv.org/abs/2305.11640) | Dự đoán ô trên ma trận có tính hoán đổi ở hàng và cột, giới hạn về tính khả thi. | Ma trận điểm trong xác minh được tính đầy đủ. Biến chưa biết là tình trạng cùng người của cặp kiểm tra. |
| [Conti và Clémençon, *Assessing Uncertainty in Similarity Scoring*, ICLR 2024](https://arxiv.org/abs/2211.07245) | ROC từ thống kê U và vấn đề bootstrap ngây thơ, đề xuất tái định tâm cho mô hình lấy mẫu của bài. | Ma trận hai tập người, ảnh lặp và ngưỡng biến thiên cần lý thuyết lấy mẫu riêng. Không thể coi mọi ô là phép Bernoulli độc lập. |
| [Dobriban và Yu, *SymmPI*, JRSS Series B 2025](https://doi.org/10.1093/jrsssb/qkaf022) | Tính bất biến của phân phối, phép biến đổi tương thích tác động nhóm và suy luận trên dữ liệu có cấu trúc. | Đổi từ ma trận đối xứng sang hình chữ nhật tự nó chỉ là chuyên biệt hóa. |
| [Shen và Yu, *Conditional Predictive Inference for General Structured Data with Group Symmetries*, arXiv v2 tháng 12/2026](https://arxiv.org/abs/2605.17934) | Kiểm soát sai số độ phủ có trọng số theo lớp hàm, gồm dịch chuyển phân phối với giả thiết. | Muốn tuyên bố mới về bảo đảm có điều kiện phải phân biệt lớp hàm, đại lượng đích và điều kiện hữu hạn mẫu. |
| [Lunde và cộng sự, *Conformal Prediction for Dyadic Regression Under Complex Missingness*, arXiv v4 tháng 9/2026](https://arxiv.org/abs/2606.11136) | Ma trận có hai chỉ số, thủ tục hàng–cột, tính đúng dưới bất biến và cơ chế thiếu dữ liệu. | Việc tận dụng hàng và cột cũng đã có tiền lệ ở bài toán hồi quy. |
| **[Khazem, *Identities, Not Pairs: Distribution-Free False-Accept Control for Embedding-Based Verification*, arXiv tháng 10/2026](https://arxiv.org/html/2610.35277v1)** | COVE xếp hạng cặp kiểm tra trong tất cả $\binom{m+2}{2}$ cặp của tập tăng cường. Bài cho giới hạn FAR biên, giới hạn yếu hơn khi cố định truy vấn và công thức với cohort độc lập. Tác giả quan sát phân vị ngây thơ đạt tới $2,87\alpha$. | [Mục 3 và 8](https://arxiv.org/html/2610.35277v1#S8) yêu cầu cùng cơ chế lấy mẫu cho hai đầu trong định lý đó. Sáu benchmark không có xác minh khuôn mặt hoặc con người. Bài đã bàn về rủi ro theo truy vấn. Điểm khác cần thử là thiết kế bất đối xứng, mức trần tự chọn cho từng phía và tối ưu công suất dưới nhiều mức trần. |
| [Wu và cộng sự, *Goldilocks Test Sets for Face Verification*, CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/papers/Wu_Goldilocks_Test_Sets_for_Face_Verification_CVPR_2026_paper.pdf) | Kiểm tra biến thiên tự nhiên về râu, phơi sáng và cặp song sinh, hạn chế tái sử dụng ảnh khó và chia theo danh tính. | Bộ kiểm tra chọn trường hợp khó hữu ích để tìm lỗi. Xác suất có điều kiện trên cặp được tuyển chọn không phải FMR trên người khác chọn ngẫu nhiên. |
| [Dai và cộng sự, *Contamination at the Operating Point*, arXiv 22/11/2026](https://arxiv.org/abs/2611.29629) | Tác giả báo cáo FNMR tăng 3,6 lần ở FMR $10^{-4}$ khi loại danh tính nghi trùng huấn luyện trên cấu hình của bài. Phát hiện trùng bằng thuật toán còn có sai số. | Không nhân kết quả kho với hệ số này. Cần kiểm tra tập huấn luyện của từng trọng số, tên thay thế, ảnh gần trùng và trùng người. Đặc biệt lưu ý khi đánh giá trên nguồn họ MS1M. |
| [Ahmed và Imtiaz, *Beyond ROC-AUC*, arXiv tháng 6/2026](https://arxiv.org/abs/2606.20680) | FaceNet và ArcFace đảo thứ hạng theo AUC toàn cục và TMR tại FMR $10^{-3}$ trong thử nghiệm của tác giả. | Báo đường DET, TMR và FMR đạt được, khoảng bất định và số đếm. AUC hoặc EER làm thông tin phụ. |

**Hai ranh giới gần.** [HolUE](https://arxiv.org/abs/2408.14229) tách mơ hồ do thư viện danh tính với độ bất định từng ảnh. [MPRisk](https://arxiv.org/abs/2609.35043) đánh giá rủi ro của quyết định nhận dạng mở, gồm cả gán sai danh tính. Cả hai có ích cho đối chứng khi dùng hàng xóm, nhưng giả thuyết nhận dạng 1:N có thêm lựa chọn danh tính và từ chối người lạ. Trong đề xuất dưới đây chỉ có một danh tính được khai nhận và không suy từ PRR của bộ lọc sang FMR của xác minh.

## 3. Quy tắc hình chữ nhật và giới hạn số nhận nhầm

### 3.1. Mô hình lấy mẫu

Xét một giao dịch cùng một cặp nhóm điều kiện xác định trước. Để tránh nhầm với cosine $M$, dùng $N$ cho số mẫu đăng ký và $P$ cho số ảnh truy vấn **đã bao gồm giao dịch đang xét**.

* Tập thứ nhất gồm $N-1$ danh tính hiệu chuẩn, mỗi người cung cấp một mẫu $E_i=(a_i,b_i)$ theo đúng quy trình đăng ký, cộng mẫu $E_N$ của giao dịch.
* Tập thứ hai gồm $P-1$ danh tính hiệu chuẩn khác, mỗi người cung cấp một ảnh $Q_j$ theo đúng quy trình truy vấn, cộng $Q_P$ của giao dịch.
* Dưới $H_0$, tất cả chủ sở hữu ở hai phía khác nhau. Dưới $H_1$, chỉ cặp giao dịch cùng người. Huấn luyện, chọn siêu tham số, bộ tham chiếu phụ và thiết lập nhóm tách khỏi hai tập trên. Người ở hai phía có thể được chụp bởi quy trình khác nhau.
* Điều kiện cốt lõi dưới $H_0$ là luật của $X=(E_{1:N},Q_{1:P})$ bất biến khi hoán vị riêng hai phía, sau khi cố định các thông tin phụ độc lập và cặp nhóm. Lấy mẫu độc lập cùng phân phối trong từng phía là một cách đủ. Chỉ biết các nhãn khác nhau chưa suy ra bất biến.
* Đơn vị có thể hoán đổi là **một chủ sở hữu cho mỗi vai trò**. Lặp 8 ảnh của một người thành 8 cột phá vỡ giả thiết chung. Nếu quy trình thực tế dùng nhiều ảnh, phải thiết kế biến truy vấn theo người hoặc chứng minh bất biến phân tầng riêng. Chia cả hai phía từ cùng danh sách người, bỏ đường chéo rồi áp dụng phép hoán vị độc lập cũng sai.

Gọi $A(X)\in\{0,1\}^{N\times P}$ là ma trận quyết định giả định tại mọi vị trí. Kết luận cho giao dịch là $A_{NP}$. Đổi chỗ hàng hoặc cột đầu vào phải đổi chỗ tương ứng trên ma trận kết quả. Áp dụng mô hình điểm cố định cho từng ô rồi chọn theo hạng là ví dụ. Phép xử lý chung của cả ma trận cũng hợp lệ nếu giữ tính tương thích với hoán vị. Không ưu tiên ô cuối trong xử lý hòa, chọn láng giềng hoặc tính thống kê. Mọi phép tính phụ thuộc dữ liệu phải cho kết quả tương đương khi coi bất kỳ ô nào là giao dịch.

### 3.2. Điều kiện cần và đủ trong lớp luật trên

Chọn trước ba mục tiêu là $\alpha$ cho FMR biên, $\beta$ cho FMR khi biết mẫu đăng ký và $\gamma$ cho FMR khi biết ảnh truy vấn. Đặt

$$
 k=\lfloor\alpha NP\rfloor,\qquad r=\lfloor\beta P\rfloor,\qquad c=\lfloor\gamma N\rfloor.
$$

**Mệnh đề đề xuất.** Với quy tắc tất định tương thích hoán vị, các điều kiện sau đủ để có cả ba giới hạn. Chúng cũng cần nếu yêu cầu đạt giới hạn với **mọi** luật dưới $H_0$ bất biến theo hoán vị riêng hai phía, bao gồm các luật đều trên từng quỹ đạo đầu vào được phép.

$$
 \sum_{ij} A_{ij}\le k,\qquad
 \sum_{j} A_{ij}\le r\ \text{với mọi }i,\qquad
 \sum_{i} A_{ij}\le c\ \text{với mọi }j .
$$

**Chiều đủ.** Mọi vị trí có cùng xác suất được chọn do tính bất biến của đầu vào và tính tương thích của quy tắc. Khi giữ $E_N$, các cột vẫn có thể hoán đổi. Khi giữ $Q_P$, các hàng vẫn có thể hoán đổi. Do đó, dưới $H_0$,

$$
\begin{aligned}
 \Pr(A_{NP}=1)&=\mathbb E\left[\frac{\sum_{ij}A_{ij}}{NP}\right]\le k/(NP),\\
 \Pr(A_{NP}=1\mid E_N)&=\mathbb E\left[\frac{\sum_j A_{Nj}}{P}\,\middle|\,E_N\right]\le r/P,\\
 \Pr(A_{NP}=1\mid Q_P)&=\mathbb E\left[\frac{\sum_i A_{iP}}{N}\,\middle|\,Q_P\right]\le c/N .
\end{aligned}
$$

Hai bất đẳng thức có điều kiện đúng gần như chắc chắn. Giới hạn theo hàng còn đúng khi giữ toàn bộ phía đăng ký nếu các cột vẫn hoán đổi được theo điều kiện đó. Các phép so sánh trong ma trận có thể phụ thuộc mạnh vào nhau.

**Chiều cần.** Chọn bất kỳ đầu vào hợp lệ, hoán vị ngẫu nhiên đều và độc lập các hàng và các cột. Luật này thuộc lớp giả thiết. Xác suất nhận nhầm bằng tỷ phần ô được chọn trên đầu vào đó. Khi giữ giá trị mẫu đăng ký $e_i$, xác suất bằng số lựa chọn của hàng $i$ chia $P$. Nếu có các hàng đầu vào giống hệt nhau, tính tương thích buộc chúng có số lựa chọn bằng nhau. Lập luận tương tự cho cột. Vượt trần ở một đầu vào sẽ vi phạm ít nhất một yêu cầu cho luật vừa dựng. Nếu thu hẹp lớp luật, chẳng hạn chỉ cho phép mô hình tham số cụ thể, chiều cần không tự động còn đúng.

**Hệ quả.** Với quy tắc tất định và các trần trên, số ô có thể được chọn không vượt $\min(k,Nr,Pc)$. Nếu $r=0$ thì mọi ô đều bị loại, dù $NP$ rất lớn. Với đầu vào ngẫu nhiên bổ sung, chỉ cần trần cho số ô kỳ vọng trên từng quỹ đạo, không cần làm tròn xuống nếu cho phép xác suất chấp nhận phân số. Phá hòa bằng khóa ngẫu nhiên độc lập cùng phân phối cho từng ô giữ tính tương thích theo phân phối. Phiên bản tất định nên loại cả khối đồng hạng làm vượt trần, hoặc dùng khóa phụ nội tại giữ được tính tương thích. Chọn theo số thứ tự đọc tệp có thể làm hỏng chứng minh.

### 3.3. Cái giá của việc kiểm soát từng phía

| $N,P$ kể cả giao dịch | Mục tiêu và phép tính | Điều có thể nói |
|---|---|---|
| 103, 103 | $\alpha=10^{-4}$, $k=1$. Giới hạn biên $1/10.609\approx9,43\times10^{-5}$. | Thêm trần một ô mỗi hàng/cột sau chọn một ô toàn cục không đổi kết quả. Trần riêng mỗi phía chỉ là $1/103\approx0,971\%$, cao gấp khoảng 97 lần mục tiêu biên. |
| 103, 103 | $\alpha=10^{-3}$, $k=10$. Trần một ô mỗi phía có thể bắt đầu ảnh hưởng. | Giao các điều kiện hạng có thể làm mất số ô được chọn. Phải báo FMR đạt được, phần trần dùng hết, TAR và chi phí. |
| 400, 2.000 | $\alpha=10^{-4}$, $k=80$. Nếu $r=1$, $\beta=5\times10^{-4}$. | Giới hạn riêng mỗi mẫu đăng ký lỏng gấp năm lần giới hạn chung. Đặt $\beta=10^{-4}$ buộc $r=0$. |
| 400, 10.000 | $\alpha=\beta=10^{-4}$, $k=400$, $r=1$. Không yêu cầu trần cột. | Chọn một ô cao nhất mỗi hàng đã đủ điều kiện tổng. So sánh khác hàng hết tác dụng, mọi phép biến đổi tăng nghiêm ngặt riêng từng hàng đều cho cùng quyết định khi không có hòa. |
| 10.000, 10.000 | $\alpha=\beta=\gamma=10^{-4}$, $k=10.000$, $r=c=1$. | Xuất hiện bài toán ghép có giới hạn hai phía. Cần ít nhất 20.000 chủ sở hữu khác nhau trong thiết kế $H_0$ này, chưa kể tập học, kiểm tra lặp và nguồn ngoài. |

Kích thước trên là độ phân giải toán học của một thủ tục cụ thể. Chúng chưa cho biết cần bao nhiêu người để ước lượng chênh lệch TAR với độ chính xác mong muốn. Nếu chỉ yêu cầu trần theo mẫu đăng ký ngang trần biên, một phép xếp hạng trong hàng có thể đủ và không cần bộ đối chứng đăng ký. Cấu trúc hình chữ nhật hữu ích hơn khi chấp nhận một mức trần cục bộ lỏng hơn mức chung hoặc khi cả hai phía có ràng buộc.

Trong [mã thử nghiệm hình chữ nhật](../analysis/rectangle.py), truy vấn nằm theo hàng và đăng ký theo cột, là chuyển vị so với ký hiệu ở đây. Quy tắc giao các hạng cực đại với hạng toàn cục có thể để trống hạn mức. Kết quả của phép giao chưa phải kết quả của bài toán tối ưu bên dưới.

### 3.4. Ba loại bảo đảm dễ bị đánh đồng

**Theo nhóm và tỷ trọng.** Xét ô điều kiện $b$, chẳng hạn nhóm $C$ của đăng ký và khoảng chất lượng của truy vấn. Cần xác định biên nhóm từ nguồn độc lập và tạo hai tập đối chứng phù hợp với chính nhóm của giao dịch, hoặc chứng minh tính hoán đổi có điều kiện trong từng khối. Dưới $H_0$, đặt $\pi_b=\Pr(B=b\mid H_0)$. Nếu mỗi khối có trần $\alpha_b$, thì

$$
 \mathrm{FMR}\le\sum_b\pi_b\alpha_b .
$$

Giới hạn $\alpha_b\le\alpha$ cho mọi khối cho phép thay đổi tỷ trọng $\pi_b$ khi tính hoán đổi trong khối vẫn đúng. Nếu chỉ đặt $\sum_b\pi_b^{\mathrm{dev}}\alpha_b\le\alpha$, thay đổi tỷ trọng có thể làm vượt trần. Với tập tỷ trọng khả dĩ $\Pi$, điều kiện đủ là $\sup_{\pi\in\Pi}\sum_b\pi_b\alpha_b\le\alpha$. Mức trần cho từng mẫu đăng ký đi qua các nhóm truy vấn cũng phải được gộp theo xác suất điều kiện đúng, hoặc khống chế đều ở từng nhóm truy vấn. Trung bình trên các mẫu khác nhau không bảo vệ riêng một mẫu có nhiều lượt khai nhận.

**Theo một đầu của giao dịch.** Giới hạn $r/P$ áp dụng khi đã biết mẫu đăng ký, còn lấy trung bình trên các truy vấn và tập đối chứng ngẫu nhiên thích hợp. Tương tự cho $c/N$. Không thể dùng hai phát biểu này để kết luận xác suất nhỏ sau khi biết cả hai đầu hoặc khi đối tượng cố ý chọn cặp giống nhất.

**Theo tập hiệu chuẩn đã cố định.** Tất cả giới hạn trên có thể đúng dù một số tập hiệu chuẩn cụ thể sinh nhiều lỗi. Cố định cả hai danh sách đối chứng sau khi rút mẫu thường phá tính hoán đổi giữa giao dịch và đối chứng. Đây là khoảng trống khác với giới hạn theo mẫu đăng ký, cũng là hạn chế được nêu trong [COVE, mục 8](https://arxiv.org/html/2610.35277v1#S8). Cần báo phân bố FMR qua nhiều lần rút độc lập, độ biến thiên giữa danh sách và thử nghiệm chuyển miền. Việc đạt trần trung bình không cho chứng chỉ an toàn cho một danh sách vận hành cụ thể.

## 4. Quy tắc có công suất cao trong mô hình đặt một cặp cùng người

**Giả thiết bổ sung cho tối ưu, tách khỏi điều kiện kiểm soát FMR.** Giả sử phân phối nền của toàn cấu hình là $P_0=P_E^{\otimes N}\otimes P_Q^{\otimes P}$, các bên độc lập dưới $H_0$. Đây là mô hình siêu quần thể lý tưởng, không mặc nhiên đúng khi lấy mẫu không hoàn lại từ kho hữu hạn. Dưới $H_1$, chọn đều một vị trí $J=(i,j)$ trong $NP$ ô. Sinh riêng $(E_i,Q_j)$ theo luật cùng người $P_G$, độc lập với các vị trí còn lại vẫn theo luật nền. Giả sử $P_G\ll P_E\otimes P_Q$. Khi đó

$$
 L_{ij}=\frac{dP_G}{d(P_E\otimes P_Q)}(E_i,Q_j),\qquad
 \Pr(J=(i,j)\mid X,H_1)=\frac{L_{ij}}{\sum_{uv}L_{uv}} .
$$

Công thức được xét trên tập có xác suất dương dưới $H_1$. Không nhân các mật độ của $NP$ ô như thể từng điểm so khớp độc lập. Tỷ số ở trên chỉ thay đúng **một cặp quan sát đầu vào** trong luật tích. Vì mọi vị trí tương đương theo hoán vị, công suất trung bình khi vị trí $J$ được chọn đều cũng là công suất tại vị trí kiểm tra cố định.

Với cấu hình đã quan sát, xác suất chọn được vị trí cùng người bằng $\sum A_{ij}L_{ij}/\sum L_{uv}$. Do đó trong lớp quy tắc chịu các trần cho từng ma trận, bài toán tối đa hóa xác suất này là

$$
 \underset{A\in\{0,1\}^{N\times P}}{\operatorname{maximize}}\ \sum_{ij}A_{ij}L_{ij}
 \quad\text{với}\quad
 \sum_{ij}A_{ij}\le k,\quad
 \sum_jA_{ij}\le r,\quad \sum_i A_{ij}\le c .
$$

Phát biểu tối ưu áp dụng khi chọn được nghiệm tương thích hoán vị, chẳng hạn nghiệm duy nhất gần như chắc chắn. Khi hòa và cho phép ngẫu nhiên, có thể lấy mẫu đều trên các nghiệm tối ưu. Loại bảo thủ những ô hòa có thể mất công suất. Tối ưu chỉ đúng cho giả thuyết cùng người và lớp quy tắc đã cho, chưa là tối ưu cho mọi phương thức kiểm soát FMR theo kỳ vọng dưới một phân phối biết trước.

* **Chỉ có trần chung.** Chọn $k$ tỷ số lớn nhất. Áp dụng biến đổi tăng nghiêm ngặt cho từng tỷ số vẫn giữ thứ tự.
* **Trần chung và trần đăng ký.** Giữ $r$ ô tốt nhất của mỗi hàng, sau đó chọn $k$ ô tốt nhất còn lại. Một nghiệm chứa ô xếp dưới hạng $r$ khi một ô tốt hơn trong cùng hàng chưa dùng luôn có thể cải thiện bằng thay thế. Khi điểm từng cặp cố định, có thể lưu trước $r$ giá trị lớn nhất của từng hàng đối chứng, cập nhật với cột mới và tính riêng hàng mới. Không cần tính lại $NP$ điểm mỗi giao dịch. Nếu chỉ lấy giao của hạng toàn bộ và hạng từng hàng, các ô bị loại không được bù lại.
* **Cả hai trần.** Đây là ghép cặp hai phía có giới hạn bậc, giải được bằng luồng chi phí cực tiểu trên mạng nguồn–hàng–cột–đích với dung lượng nguyên $r,1,c$, tổng luồng không quá $k$, chi phí cạnh giữa là $-L_{ij}$. Cho phép luồng bỏ qua các cạnh ghép với chi phí 0 để giữ đúng bài toán bất đẳng thức. Ép luôn lấp đầy cả hai phía có thể phải bỏ cạnh có trọng số lớn. Ví dụ $L=\left(\begin{smallmatrix}10&9\\8&1\end{smallmatrix}\right)$, $r=c=1,k=2$. Tham lam chọn $10+1=11$, trong khi $9+8=17$. Tối đa tổng $\log L$ tương ứng tối đa tích, có thể cho một nghiệm khác tổng $L$. Thí dụ $9+1>4+4$ nhưng $9\cdot1<4\cdot4$.

**Độ bền của kết luận.** Ngay cả khi thay $L$ bằng điểm gần đúng, các trần vẫn đúng dưới điều kiện của mục 3. Phần mất đi là tính tối ưu công suất. Nếu mô hình huấn luyện chỉ có các đặc trưng từng cặp $Z_{ij}$, tỷ số mật độ của $Z_{ij}$ không nhất thiết là hậu nghiệm chính xác của vị trí $J$ khi biết toàn bộ ma trận $Z$, vì các ô chia sẻ đầu vào. Chỉ gọi đó là ước lượng thay thế, trừ khi chứng minh tính đủ. Với danh sách hữu hạn phụ thuộc, tỷ số đúng nói chung có dạng $dP_{ij}/dP_0(X)$, có thể phụ thuộc cả cấu hình.

Một chặn hữu ích để tách sai số bộ chấm khỏi bộ chọn là đặt $H=\min(k,Nr,Pc)$. Nếu $\max_{ij}|\widehat L_{ij}-L_{ij}|\le\epsilon$, mất mát xác suất chọn đúng có điều kiện không vượt $2H\epsilon/\sum L_{uv}$, có thể chặn thêm bởi 1. Thật vậy, cộng và trừ tổng trọng số theo $\widehat L$ của hai nghiệm. Hạng chênh lệch do tối ưu theo $\widehat L$ không dương và hai hạng xấp xỉ còn lại mỗi hạng không quá $H\epsilon$. Đây là chặn đại số, có thể rất lỏng ở đuôi và không xác lập tốc độ hội tụ của ước lượng trên đồ thị.

**Kiểm tra nhỏ đã chạy bằng Python 3.** Liệt kê toàn bộ 720 hoán vị các trọng số 1 đến 6 trên ma trận $2\times3$, $k=2,r=c=1$. Chọn cực đại từng hàng luôn đạt tối ưu nếu bỏ trần cột. Giao hai ô cao nhất toàn ma trận với cực đại hàng và cột để trống một vị trí trong 432 trường hợp. Duyệt trọng số từ cao xuống rồi nhận nếu còn dung lượng cho tổng thấp hơn tối ưu trong 48 trường hợp. Đây là phép kiểm tra số học trên ma trận nhỏ, không phải đo TMR, và 720 thứ tự được duyệt đều không đại diện cho phân phối điểm sinh trắc.

<details>
<summary>Mã tái tạo phép liệt kê bằng Python 3</summary>

~~~python
from itertools import combinations, permutations

pairs = list(combinations(range(6), 2))
different_rows = [a for a in pairs if a[0] // 3 != a[1] // 3]
feasible = [a for a in different_rows if a[0] % 3 != a[1] % 3]
underfilled = suboptimal = 0
for w in permutations(range(1, 7)):
    order = sorted(range(6), key=w.__getitem__, reverse=True)
    row_best = {max(range(i, i + 3), key=w.__getitem__) for i in (0, 3)}
    col_best = {max((i, i + 3), key=w.__getitem__) for i in range(3)}
    def total(a):
        return sum(w[i] for i in a)
    assert total(row_best) == max(map(total, different_rows))
    underfilled += len(set(order[:2]) & row_best & col_best) < 2
    first = order[0]
    greedy = next(i for i in order if tuple(sorted((first, i))) in feasible)
    suboptimal += w[first] + w[greedy] < max(map(total, feasible))
assert (underfilled, suboptimal) == (432, 48)
~~~

</details>

## 5. Chỗ có thể đóng góp về khuếch tán

### 5.1. Bài toán ước lượng sát với xác minh

Không cần cho ảnh của người lạ bỏ phiếu về danh tính. Có thể đặt đồ thị lên **điều kiện thu nhận** đã được đo hoặc ước lượng độc lập với điểm so khớp. Ví dụ nút gồm khoảng góc quay có dấu của từng ảnh, mức chất lượng và vai trò chụp. Với hai ảnh có vai trò giống nhau, đổi vị trí hai ảnh và đổi cả thông tin đi kèm phải giữ nguyên kết quả. Nếu vai trò đã định trước như thẳng và nghiêng, giữ vai trò theo giao thức. Sai số ước lượng góc, ảnh lật và thay đổi camera cần kiểm tra riêng.

Đặt $Z=(M,C,D^2)$, $V$ là điều kiện chụp bổ sung, $G,I$ lần lượt chỉ cùng và khác người. Tỷ số khả dĩ của đặc trưng có thể phân rã theo quy tắc dây chuyền

$$
 \log\frac{p_G(Z,V)}{p_I(Z,V)}
 =\log\frac{p_G(Z)}{p_I(Z)}
 +\log\frac{p_G(V\mid Z)}{p_I(V\mid Z)}.
$$

Hạng thứ hai là bằng chứng bổ sung cần kiểm tra. Nếu giao thức làm $p_G(V)\ne p_I(V)$ do cách sinh cặp, sai khác đó có thể chỉ tiết lộ bộ sinh dữ liệu. Cần thêm giao thức ghép cùng điều kiện hoặc tái trọng số. Nếu chủ ý kiểm định trong khối $V=v$, đại lượng cần so là $p_G(Z\mid v)/p_I(Z\mid v)$. Dùng tỷ số theo khối để xếp hạng chung đòi thêm hệ số $p_G(v)/p_I(v)$. Nếu huấn luyện phân lớp với lấy mẫu âm khó, tỷ lệ chọn phải biết và được hiệu chỉnh để gọi đầu ra là ước lượng tỷ số của quần thể đích.

Nhiều cơ sở đã được công bố. [Kondor và Lafferty, ICML 2002](https://www.ml.cmu.edu/research/dap-papers/kondor-diffusion-kernels.pdf) xây dựng kernel khuếch tán trên đồ thị. [Kpotufe, AISTATS 2017](https://proceedings.mlr.press/v54/kpotufe17a.html) nghiên cứu tốc độ ước lượng tỷ số mật độ với dữ liệu có cấu trúc và chiều nội tại thấp. Đặc biệt, [de la Concha, Vayatis và Kalogeratos, *Collaborative likelihood-ratio estimation over graphs*, JMLR 2025](https://www.jmlr.org/papers/v26/24-0565.html) đã đưa ra GRULSIF và điều kiện có lợi khi ước lượng đồng thời tỷ số ở từng nút có mẫu i.i.d. từ hai phân bố. Bất kỳ đề xuất nào chỉ làm trơn tỷ số qua các nút đều gặp đối thủ này. Phần đáng nghiên cứu sâu hơn là **rủi ro mất nhận đúng của quyết định chịu trần khi ước lượng từ các cặp phụ thuộc theo danh tính**, nhất là nơi điểm khác người cực hiếm.

### 5.2. Một phép tính khả thi cho bộ ước lượng đơn giản

Phần này nhằm chỉ ra chính xác cách khuếch tán có thể làm tăng hoặc giảm sai số. Đây là dẫn xuất sơ bộ, chưa có kết quả thực nghiệm ủng hộ giả thiết trơn của tỷ số.

Rời rạc hóa đặc trưng điểm thành ô $b$ và điều kiện thành nút $v$. Đặt $h=(b,v)$, khối lượng xác suất $p_{y,h}$, $y\in\{G,I\}$, và $L_h=p_{G,h}/p_{I,h}$ trên miền có $p_{I,h}>0$. Nếu dùng tỷ số chung, $p$ ở đây là xác suất đồng thời, cần phản ánh đúng cơ cấu điều kiện. Chọn trước đồ thị vô hướng trọng số không âm $W$ trên nguồn riêng và đặt $H_t=\exp[-t(\operatorname{diag}(W\mathbf1)-W)]$. Mỗi hàng $H_t$ là một phân phối. Không ghép các ô điểm khác nhau trong phép tính này.

$$
 K_{h,t}(b',v')=\mathbf1\{b'=b\}H_t(v,v'),\qquad
 \mu_{y,h,t}=\mathbb E_y K_{h,t},\qquad
 \widehat L_{h,t}=\frac{\widehat\mu_{G,h,t}}{\widehat\mu_{I,h,t}}.
$$

Xét mẫu học khác bộ hiệu chuẩn và kiểm tra. Phía cùng người có $n_G$ cặp độc lập theo người. Phía khác người lấy toàn bộ $u\times v_0$ cặp từ hai danh sách không trùng nhau gồm $u$ mẫu đăng ký i.i.d. và $v_0$ truy vấn i.i.d. độc lập với phía đăng ký. Đặt $n_I=\min(u,v_0)$. Số này chỉ xuất hiện trong một chặn bảo thủ, chưa phải số cặp độc lập hiệu dụng của mọi bộ dữ liệu.

**Bước 1. Sai số ngẫu nhiên với cặp dùng lại người.** Chọn ngẫu nhiên một ghép không lặp gồm $n_I$ cặp giữa hai danh sách. Kỳ vọng trung bình trên ghép khi biết hai danh sách bằng trung bình toàn bộ cặp. Áp dụng Jensen cho hàm mũ, hàm sinh moment của trung bình toàn bộ đã trừ kỳ vọng không lớn hơn của trung bình ghép. Không điều kiện trên hai danh sách, các cặp của một ghép cố định là độc lập. Vì vậy có thể dùng bất đẳng thức Bernstein với $n_I$ cho trung bình toàn bộ. Đây là phiên bản hai mẫu của kỹ thuật hoán vị cho thống kê U trong [Hoeffding, JASA 1963](https://doi.org/10.1080/01621459.1963.10500830). Lập luận không áp dụng nguyên trạng nếu một người xuất hiện ở cả hai danh sách.

Với $J$ tổ hợp $(h,t)$ đặt trước, $\ell=\log(4J/\delta)$, $w_{h,t}=\max_{v'}H_t(v,v')$ và $s^2_{y,h,t}=\mathbb E_y K_{h,t}^2$ là chặn trên phương sai, đồng thời cho cả hai lớp và mọi tổ hợp với xác suất ít nhất $1-\delta$,

$$
 \bigl|\widehat\mu_{y,h,t}-\mu_{y,h,t}\bigr|
 \le e_{y,h,t}
 =\sqrt{2s^2_{y,h,t}\ell/n_y}
   +\frac{2w_{h,t}\ell}{3n_y}.
$$

Chặn dùng moment quần thể chưa biết. Muốn dùng để chọn tham số từ dữ liệu cần chặn trên hợp lệ hoặc tập ước lượng riêng. Thay trực tiếp phương sai mẫu vào vế phải chưa được chứng minh trong lập luận này.

**Bước 2. Sai lệch do láng giềng và sai số tỷ số.** Rút gọn chỉ số $h,t$, đặt $L_t=\mu_G/\mu_I$. Nếu $\mu_I>e_I$, từ phép trừ hai phân số và cộng trừ $L_t$ thu được

$$
 |\widehat L_{h,t}-L_h|
 \le
 \underbrace{\frac{\sum_{v'} H_t(v,v')p_{I,(b,v')}|L_{(b,v')}-L_h|}{\mu_I}}_{\text{sai lệch do chia sẻ giữa các điều kiện}}
 +
 \underbrace{\frac{e_G+L_t e_I}{\mu_I-e_I}}_{\text{sai số ngẫu nhiên}}.
$$

Giả sử phân phối cùng người liên tục tuyệt đối theo phân phối khác người, các nút có khối lượng 0 ở cả hai lớp được bỏ qua. Chặn đầu càng lớn khi nối hai góc có cơ chế khác biệt. Trong trường hợp đơn giản $p_{y,(b,v')}$ không đổi theo $v'$ ở cả hai lớp, sai lệch bằng 0 và $s_y^2=p_{y,(b,v)}\sum_{v'} H_t(v,v')^2$. Khuếch tán giảm hạng phương sai khi khối lượng lan ra nhiều nút. Khi đó gộp hoàn toàn cũng là đối chứng mạnh. Muốn biện minh cho hình học phải tìm được chế độ **trơn cục bộ nhưng khác biệt toàn cục**, trong đó đồ thị thật tốt hơn cả gộp toàn bộ lẫn đồ thị tráo cạnh. Nếu $\mu_I\le e_I$, chặn không cho kết luận. Đây chính là khó khăn ở đuôi hiếm.

**Bước 3. Chuyển sang mất mát TAR.** Trong mô hình mục 4, ký hiệu $A^*$ là nghiệm với tỷ số thật, $\widehat A$ là nghiệm theo ước lượng trên cùng tập khả thi và cùng quy tắc tương thích hoán vị. Nếu $L_{ij}$ không phải hàm của ô $h$, cộng thêm sai số rời rạc hóa và mất thông tin $\epsilon_{\mathrm{repr}}=\operatorname{ess\,sup}|L(E,Q)-L_{h(E,Q)}|$. Gọi $\epsilon$ là tổng sai số này và chặn lớn nhất ở bước 2 trên **toàn bộ** miền cần xét. Khi có chặn đều hữu hạn, điều kiện theo mẫu học tốt độc lập với thử nghiệm, đổi độ đo từ cặp cùng người sang $P_0$ cho

$$
 \mathrm{TAR}(A^*)-\mathrm{TAR}(\widehat A)
 =\frac1{NP}\mathbb E_0\sum_{ij}(A^*_{ij}-\widehat A_{ij})L_{ij}
 \le \frac{2\min(k,Nr,Pc)}{NP}\epsilon.
$$

Có thể thay hệ số $2\min(k,Nr,Pc)$ bằng kỳ vọng số ô quyết định khác nhau nhờ trừ tổng theo $\widehat L$ trước rồi chỉ đếm các ô thay đổi. Khi lấy trung bình cả các mẫu học, cộng thêm tối đa $\delta$ cho sự kiện chặn thất bại. Nếu chỉ so với bộ chọn tối ưu dùng bảng rời rạc $L_h$, phải giữ hạng mất thông tin hoặc chứng minh tính đủ cho luật toàn ma trận. Chặn rất lỏng nếu mật độ đuôi nhỏ, tỷ số không bị chặn hoặc biểu diễn mất nhiều thông tin. Một hướng lý thuyết sâu hơn là chặn cục bộ ở các cạnh có thể đổi kết quả, tính đến độ chênh giữa hai nghiệm tốt nhất và phương sai thành phần theo từng chủ sở hữu.

**Kết luận có giới hạn.** Phép tính chỉ ra điều kiện để khuếch tán đáng thử và một tình huống nó giảm chặn phương sai. Nó chưa chứng minh lợi ích TAR trên dữ liệu thật, tính tối ưu của kernel nhiệt, tốc độ tốt nhất có thể hay tính mới của từng bất đẳng thức. Việc cố định danh sách hiệu chuẩn hoặc đổi miền cũng không được giải quyết bằng chặn trên.

### 5.3. Hai kiểm tra phản ví dụ trong dữ liệu của đợt rà soát

[Kết quả thử hình chữ nhật](../results/v1/rectangle.csv) cho CNN, truy vấn nghiêng, điểm $M$, mục tiêu $10^{-4}$, ghi 42 chấp nhận nhầm trên 344.760 cặp khác người, tức khoảng 122 trên một triệu. Cả quy tắc hạng chung và quy tắc kèm hai trần cho cùng 1.980 chấp nhận đúng, theo đúng đồng nhất thức $k=1$. Tỷ lệ quan sát vượt $1/10.609$ không trực tiếp bác bỏ giới hạn biên vì phép thử giữ một phân hoạch hiệu chuẩn, có ảnh và danh tính lặp. Kết quả đó cũng không xác nhận giả thiết hoán đổi trong triển khai.

[Thử nghiệm hậu kiểm với trần đăng ký](../results/v2/caps.csv) ở $10^{-3}$, cùng cấu hình CNN và $M$, ghi 2.009 đúng và 379 nhầm khi chỉ xếp hạng chung, 2.008 đúng và 358 nhầm khi giao với giới hạn cục bộ, 2.008 đúng và 379 nhầm khi chọn tiếp cho đủ mức toàn bộ. Khi chỉ áp dụng trần cục bộ, số nhầm tới 3.010. Đọc [mã xử lý](../analysis/caps.py) cho thấy phiên bản chọn tiếp xếp hạng cực đại mỗi cột và loại trường hợp cực đại hòa. Thuật toán dùng điểm gốc, chưa học tỷ số khả dĩ. Ở phép thử này chưa có lợi ích số nhận đúng từ phép chọn tiếp.

Trong [mô phỏng 4.000 ma trận mỗi cấu hình](../results/v2/stress.csv), khi một cột ngẫu nhiên được cộng 2,5 đơn vị vào điểm khác người, việc chọn tiếp sau giới hạn cục bộ giảm FMR trên cột đó từ 9,01% còn 0,971% và tăng TAR mô phỏng từ 54,60% lên 78,675%. Khi không có dịch chuyển, TAR lại giảm từ 81,65% xuống 81,15%. Tác động phụ thuộc cơ chế sinh dữ liệu. Điểm thật trong mô phỏng được thay riêng ở một ô, quy luật đó không đồng nhất với mô hình sinh vector đầu vào trong mục 4. Kết quả không cho biết mức độ phổ biến của mẫu dễ nhận nhầm ngoài thực tế.

## 6. Hướng luận án và điều kiện dừng

**Câu hỏi chính.** Ở xác minh hai ảnh đăng ký và một truy vấn, kết hợp giới hạn FMR biên với giới hạn theo mẫu đăng ký làm thay đổi đường đánh đổi giữa số nhận đúng, mức tập trung lỗi và số danh tính cần cho hiệu chuẩn như thế nào? Việc chia sẻ thống kê theo điều kiện chụp có giúp tiến gần đường tốt nhất đó khi chỉ có ít danh tính học?

1. **Đóng góp nền tảng cần kiểm tra độc lập.** Đặc trưng hóa lớp quyết định tương thích hoán vị ở giao thức hai phía khác nhau. So sánh chi phí của giới hạn gộp, giới hạn riêng từng nhóm, giới hạn một đầu và cả hai đầu. Xác minh bằng liệt kê nhỏ, thử hoán vị, hòa điểm, lỗi nhãn và quần thể mô phỏng. Tách lập luận cần và đủ trong lớp luật rộng khỏi mô hình lý tưởng dùng để tối ưu công suất.
2. **Đóng góp về khuếch tán phải có đối chứng phủ định.** Khóa trước đồ thị từ góc, vai trò và chất lượng, tránh nối theo khả năng khớp danh tính của chính truy vấn. So cùng tập đặc trưng, cùng số danh tính và cùng ngân sách chọn siêu tham số với hồi quy logistic có tương tác, spline hoặc GAM, ước lượng theo nút độc lập, gộp toàn bộ, Gaussian một bước, GRULSIF và đồ thị tráo cạnh giữ bậc. Trên một chuỗi góc đều, kernel nhiệt có thể rất gần Gaussian. Chênh lệch so với trung bình thô không xác nhận lợi ích nhiều bước.
3. **Đóng góp thực nghiệm phải tách hai yếu tố.** Cố định bộ chọn rồi đổi điểm và cố định điểm rồi đổi bộ chọn. Các điểm tối thiểu gồm $M$, $M-0,1C$, $M+D^2$, $M-0,1C+D^2$, đường đặc trưng gần nhất, PSDA, mô hình linh hoạt trên ba cosine, hiệu chuẩn theo nhóm, mô hình thêm chất lượng, mô hình thêm góc và mô hình thêm khuếch tán. Với trần cả hai phía, phân biệt nghiệm đúng theo trọng số với thuật toán tham lam. Nếu đánh giá một bộ mã hóa mới, chạy lại các đối chứng trên chính nó.
4. **Giao thức khả thi.** Tách nguồn học đồ thị, nguồn học điểm, chọn tham số, hai danh sách hiệu chuẩn và tập đánh giá theo danh tính. Có thể gộp hai bước học nếu cố định đồ thị trước hoặc chia chéo theo danh tính và phân tích lại sai số. Dùng ảnh thật có thông tin phiên, thiết bị và tư thế khi có quyền sử dụng. Kiểm tra ít nhất một nguồn ngoài độc lập, hai bộ mã hóa có nguồn gốc trọng số rõ, cả truy vấn thẳng và nghiêng. Trước khi chốt trần phải đếm người hợp lệ trong từng ô điều kiện. Khi thiếu người chỉ nghiên cứu chế độ trần lỏng hơn hoặc trần nhóm có ý nghĩa, không tái sử dụng ảnh như danh tính mới.
5. **Báo cáo kết quả.** Công bố TAR, FMR quan sát, độ phủ, số quyết định được sửa và bị mất, số lỗi theo nhóm đã khóa, số người duy nhất, số danh sách hiệu chuẩn, phân bố kết quả qua các lần rút, thời gian xử lý và dung lượng lưu. Giữ các probe của cùng người cùng nhau trong suy luận, dùng ghép phương pháp trên cùng giao dịch. Quy tắc chuyển ngưỡng và quy tắc tính hạng có thêm cặp đang xét là hai cơ chế vận hành khác nhau. Không dùng ngưỡng lấy từ nhãn đánh giá để mô tả chuyển giao.
6. **Điểm dừng.** Nếu chỉ có lợi khi chọn lại ngưỡng trên tập kiểm tra hoặc đẩy lỗi sang nhóm $C$ thấp, chỉ báo cáo tác động phân bổ. Nếu đồ thị thật không vượt mô hình trơn cùng biến và đồ thị tráo, bỏ tuyên bố lợi ích khuếch tán. Nếu điều kiện chụp không thêm thông tin trên phép thử độc lập, giữ phần giới hạn quyết định và dừng hướng hình học. Nếu lợi thế chỉ có trong mô phỏng có một cột bất thường, cần chứng minh loại cột đó xảy ra đủ thường trên người thật trước khi đầu tư huấn luyện.

**Rủi ro mới lạ khoa học.** Các định lý hoán vị, ước lượng tỷ số trên đồ thị, ghép cặp có ràng buộc, học FPR từng mẫu và kiểm soát FAR bằng hạng đều có tiền lệ. Không có căn cứ tuyên bố là công trình đầu tiên. Một luận án đáng theo đuổi cần kết quả sâu hơn phép ghép các thành phần, chẳng hạn cận dưới về số người cần thiết trong mô hình khả dụng, chặn sai số sát đuôi theo thành phần phương sai từng người, và minh chứng độc lập rằng một quy tắc đánh đổi tốt hơn các đối chứng mạnh trên dữ liệu thật. Tới thời điểm rà soát, đây là chương trình nghiên cứu có thể bị bác bỏ, chưa là xác nhận thành công.

## 7. Phạm vi tra cứu và độ chắc chắn

Mốc tra cứu **31/12/2026 UTC**. Dùng tìm kiếm web và tìm kiếm văn liệu toàn văn arXiv. Ưu tiên bản hội nghị CVF, NeurIPS, OpenReview, bài báo JMLR, JRSS B, JASA, TPAMI, trang nhà xuất bản và bản tác giả. Các nhãn arXiv chỉ tình trạng xác minh được từ nguồn đã truy cập. Ghi rõ khi trạng thái chấp nhận do tác giả khai báo. Mốc thời gian này không bảo đảm đã lập chỉ mục đầy đủ mọi công trình cuối năm. Một số nguồn chỉ kiểm tra được tóm tắt hoặc đoạn liên quan do hạn chế truy cập. Đã xem trực tiếp giả thiết, cơ chế và hạn chế ở toàn văn COVE. Không có tái lập độc lập các bài bên ngoài.

Các cụm truy vấn chính được giữ bằng tiếng Anh để tra lại.

* `face verification quality uncertainty score model probability matching IJB-C low false accept template aggregation risk calibration`
* `face recognition verification partial AUC very low false accept loss`, `face recognition FPR fairness instance imbalance penalty` và `face verification low FMR quantile loss negative pairs`
* `face verification likelihood ratio calibration score quality attributes pose conditional likelihood model` và `face recognition individual FMR cohort normalization demographic fairness`
* `embedding verification exact distribution free false accept control exchangeable verification`, `separately exchangeable matrix conformal prediction row column group invariance` và `bipartite matching group equivariance false positive control verification constrained risk posterior likelihood ratio`
* `collaborative likelihood ratio estimation over graphs`, `density ratio structured data manifold kernels` và `two sample U statistic Bernstein complete bipartite matching Jensen Hoeffding`
* Truy vấn đích danh từng bài gần, kiểm tra phiên bản, năm và tình trạng công bố. Tìm riêng các kết quả 2025–2026 và đối chiếu công trình cũ được viện dẫn.

Phạm vi là xác minh 1:1, kể cả khi một đầu có nhiều ảnh. Nhận dạng 1:N, liên kết bản ghi và dự đoán ma trận được dùng khi có cơ chế chuyển giao xác định được. Mô hình khuếch tán sinh ảnh nằm ngoài câu hỏi. Đây là rà soát định hướng nghiên cứu có truy vết nguồn, chưa phải tổng quan hệ thống có sàng lọc kép, dữ liệu tìm kiếm cố định và kiểm kê toàn bộ cơ sở thư mục.
