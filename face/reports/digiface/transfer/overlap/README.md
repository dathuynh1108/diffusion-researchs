# Mức lặp lại của không gian riêng trên MUCT

**Các hướng có phương sai lớn trong cùng người ưu tiên loại biến thiên này trên người mới.** Tuy nhiên, phần lớn độ trùng không gian cũng xuất hiện khi bỏ nhãn danh tính. Thêm ảnh lật làm tăng độ trùng ở 32 chiều nhưng chưa cho thấy khả năng tách biến thiên trong người khỏi biến thiên giữa người tốt hơn trên ảnh gốc.

## Thiết kế

Bốn encoder A0, seed 42–45, mỗi ảnh cho một vector đơn vị 512 chiều. Theo [phân hoạch MUCT](../../../../POSE_TRANSFER.md), chỉ lấy 69 người học và 69 người validation. Mỗi người có 5 camera × 2 mã ánh sáng. Chế độ `original` dùng 10 ảnh gốc, `augmented` thêm 10 bản lật dưới dạng quan sát riêng. Các phép đo đều dùng cùng encoder ở hai nhóm người.

Gọi T là ma trận tổng tích ngoài sau khi trừ tâm chung, W là ma trận tương ứng sau khi trừ tâm từng người, B = T − W là ma trận giữa các tâm người có nhân số quan sát mỗi người. R là phần còn lại của W sau khi trừ tiếp trung bình theo từng tổ hợp camera, mã ánh sáng và trạng thái lật trên mỗi nhóm. R vẫn có thể chứa tương tác giữa người và điều kiện.

Ở mỗi bậc k, P và Q lần lượt chiếu lên k hướng riêng lớn nhất của cùng loại ma trận ở nhóm học và nhóm validation. Độ trùng là tr(PQ)/k. Đối chứng tráo người độc lập trong mỗi tổ hợp camera và ánh sáng ở mỗi nhóm, giữ bản lật cùng ảnh gốc, rồi tính lại W. Cách này giữ T và phân bố từng điều kiện. Đối chứng đẳng hướng k/512 chỉ đạt 0,0156 và 0,0625 nên dễ phóng đại vai trò của danh tính.

## Kết quả trung bình bốn seed

| Ảnh | k | Độ trùng W | Độ trùng T | W tráo người, trung bình [2,5%–97,5%] | Tỷ lệ W giữ lại | Tỷ lệ B giữ lại |
|---|---:|---:|---:|---:|---:|---:|
| Gốc | 8 | 0,5452 | 0,5164 | 0,5139 [0,5058–0,5224] | 29,47% | 18,71% |
| Gốc | 32 | 0,6425 | 0,6393 | 0,6360 [0,6326–0,6397] | 59,37% | 52,08% |
| Gốc và lật | 8 | 0,5451 | 0,5216 | 0,5210 [0,5128–0,5309] | 28,42% | 19,42% |
| Gốc và lật | 32 | 0,6818 | 0,6579 | 0,6559 [0,6521–0,6599] | 59,31% | 53,55% |

Hai cột cuối dùng P học từ W, đo tr(PS)/tr(S) trên S = W hoặc B của validation với nhãn thật. Ở k = 8 trên ảnh gốc, chênh lệch W − B dương ở cả bốn seed, từ 9,57 đến 11,56 điểm phần trăm. Với P học từ T, chênh lệch trung bình là −6,82 điểm, với W tráo người là −6,67 điểm. Riêng seed 44, độ trùng W thấp hơn cả T và W tráo ở cả hai bậc. Vì thế, tỷ lệ phương sai giữ lại bổ sung thông tin cho độ trùng.

Sau khi trừ dịch chuyển chung của từng điều kiện, 8 hướng từ R giữ 22,60% phương sai R trên ảnh gốc của người mới, so với 19,37% khi học từ T. Chênh lệch dương ở bốn seed. Kết quả chưa tách được góc nhìn, camera, ánh sáng và các hiệu ứng riêng từng người.

Khi cố định validation chỉ gồm ảnh gốc, học W có thêm ảnh lật làm độ trùng với W gốc ở k = 32 tăng từ 0,6425 lên 0,6532. Tỷ lệ W giữ lại tăng từ 59,37% lên 59,91%, còn tỷ lệ B tăng từ 52,08% lên 53,11%. Vì vậy, chênh lệch giảm từ 7,29 xuống 6,80 điểm. Ở k = 8, chênh lệch giảm từ 10,76 xuống 10,17 điểm. Hai tỷ lệ có mẫu số riêng. Đây là phép đo hình học trên tập phát triển, chưa xác định tác động lên TAR hay FMR khi giảm trọng số các hướng này.

## Dữ liệu và tái lập

Trong [validation.csv](validation.csv), `basis` chỉ ma trận dùng để học P và Q cho `overlap`. Các cột `within`, `between`, `residual` luôn đo phần phương sai thật của validation mà P giữ lại. Các cột `original_*` cố định validation ở ảnh gốc, trong đó `original_overlap` luôn so với Q của W gốc. Với `seed=mean`, lấy trung bình bốn seed ở từng lượt tráo trước khi tính phân vị riêng từng cột. Khoảng phân vị của 99 lượt tráo mô tả đối chứng có điều kiện trên chính mẫu này. Bốn seed dùng chung người, nên các phân vị này không ước lượng bất định khi đổi tập người.

Từ thư mục dự án, với các vector đã lưu trong `runs/multiview/a0/seed-{42..45}.npy` và `runs/quality/muct-flip-{42..45}.npy`, dùng thư mục đầu ra mới.

```sh
python -B -m face.studies.transfer_overlap --runs runs --out runs/quality/overlap
python -B -m pytest -p no:cacheprovider -q face/tests/test_transfer_overlap.py
```
