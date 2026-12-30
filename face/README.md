# ArcFace với diffusion trên đồ thị ảnh

Mục tiêu là đo xem quan hệ giữa các ảnh trong batch có giúp encoder xác minh **người chưa gặp khi train** bằng cosine tốt hơn không. Diffusion ở đây là bước đi Markov trên đồ thị embedding. Teacher dùng embedding hiện tại đã tách gradient và nhãn train. Không có mạng teacher riêng.

**Trạng thái** — Đã viết mã cho A0–A7. Chưa chạy test, training hay benchmark. Các lệnh dưới đây dành cho giai đoạn thực nghiệm. Các thông số mặc định là điểm khởi đầu.

## Tám thí nghiệm

Mọi nhánh dùng cùng encoder, ArcFace head, bộ lấy mẫu P×K và quy trình đánh giá. Loss tổng là `ArcFace + beta × auxiliary`. Ở A0 hoặc khi `beta=0`, trainer bỏ hẳn phần đồ thị.

| ID | Loss phụ | So sánh cần xem |
| --- | --- | --- |
| A0 | Không có | Mốc ArcFace |
| A1 | SupCon với cosine và nhiệt độ ε/2 | Hiệu quả khi kéo từng positive lại gần |
| A2 | Soft Nearest Neighbor, −log m₁ | Tối ưu tổng xác suất cùng người ở một bước |
| A3 | Trung bình có trọng số của −log mₜ | A3 so với A2 đo tác động của nhiều bước |
| A4 | KL(Uᵗ ‖ Pₓᵗ), U chọn đều ảnh cùng người | A4 so với A5 tách ảnh hưởng của trọng số theo embedding |
| A5 | KL(Pᵧᵗ ‖ Pₓᵗ), γ = 0 | A5 so với A3 kiểm tra giá trị của phân phối nội lớp |
| A6 | KL(Pᵧᵗ ‖ Pₓᵗ), 0 < γ < 1 | A6 so với A5 kiểm tra tác động của cạnh khác người |
| A7 | KL(normalize(offdiag(Pᵧᵗ)) ‖ Pₓ), γ = 0 | Đo khả năng chuyển quan hệ nhiều bước sang cosine trực tiếp |

Với embedding đã chuẩn hoá, trọng số cạnh là `exp(-(2 - 2*cosine)/epsilon)`. Đồ thị student Pₓ chỉ dùng đặc trưng. Teacher Pᵧ nhân trọng số cạnh khác người với γ trước khi tính lại bậc và chuẩn hoá từng hàng. Hai đồ thị dùng chung quy tắc đường chéo. Mặc định bỏ self-loop, α = 0 và không dùng lazy walk. Tất cả phép tính trên đồ thị dùng FP32, trừ test tham chiếu FP64.

Ở bước t, mₜ là tổng xác suất student kết thúc đúng danh tính, kể cả quay về ảnh gốc. Với hard teacher, KL tách thành −log mₜ cộng KL có điều kiện trong cùng danh tính. Hai số hạng này giúp phân biệt tác dụng của việc chọn đúng người với tác dụng của phân bố giữa các ảnh của người đó. Ở t = 1 và cấu hình mặc định, số hạng thứ hai bằng 0.

A3–A6 mặc định lấy trung bình các bước 1, 2, 3, 4. A7 bỏ t = 1 và chuẩn hoá lại trọng số còn lại. Nếu teacher chỉ quay về chính ảnh gốc, A7 loại hàng đó và ghi số lượng. Để so sánh A5 với A7 ở đúng cùng độ dài, đặt `--set 'graph.steps=[2,3,4]'` cho cả hai. Với K = 2 và chỉ dùng bước chẵn, hard teacher không self-loop luôn quay về điểm xuất phát, nên A7 từ chối cấu hình đó.

## Chuẩn bị

Các lệnh PowerShell chạy từ thư mục gốc repo. Dùng Python 3.11+ và bản PyTorch phù hợp thiết bị. Mã không tự tải dữ liệu hay trọng số.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r face/requirements.txt
python -m face list
python -m pytest -q face/tests
```

### Kiểm tra luồng bằng dữ liệu synthetic

[synthetic.json](configs/synthetic.json) tạo các mẫu màu theo ID kèm nhiễu, dùng backbone nhỏ. Kết quả chỉ phục vụ kiểm tra kỹ thuật.

```powershell
python -m face train --config face/configs/synthetic.json --experiments all --seeds 42 --device cpu --output runs/synthetic
$models = (Get-ChildItem runs/synthetic -Recurse -Filter best.pt).FullName
python -m face evaluate @models --test --device cpu --output runs/synthetic/check.json
```

### Ảnh thật đã căn chỉnh

Chỉ dùng dữ liệu được phép. Mỗi thư mục con mang một ID duy nhất toàn bộ dataset. Lưu ảnh RGB 112×112 đã căn chỉnh theo cấu trúc sau.

```text
data/face/
  train/
    person_0001/001.jpg
    person_0001/002.jpg
    ...
  val/
    person_1001/001.jpg
    ...
  test/
    person_2001/001.jpg
    ...
```

- Các tập không được trùng người. Loader kiểm tra tên ID và hash của pixel RGB sau giải mã. Cần kiểm tra riêng trường hợp cùng người mang nhiều ID, ảnh gần trùng hoặc ảnh đã nén lại.
- Mỗi ảnh được chuyển sang CHW và chuẩn hoá bằng `(pixel - 127.5) / 127.5`. Chỉ train có thể lật ngang ngẫu nhiên. `data.resize=true` chỉ thay đổi kích thước, không phát hiện hay căn chỉnh khuôn mặt.
- [pilot.json](configs/pilot.json) mặc định P = 16, K = 8 ảnh khác nhau trên mỗi rank. Train cần ít nhất 16 ID có từ 8 ảnh trở lên. Các ID thiếu ảnh bị loại khỏi cả sampler và classifier, có thống kê trong `run.json`. Có thể giảm P, K cho tập nhỏ. Mỗi tập đánh giá cần cả cặp cùng người lẫn cặp khác người.
- Training chỉ đọc train và val. Khi đánh giá với `--test`, loader kiểm tra cả ba tập. Giữ nguyên đường dẫn dữ liệu và nội dung train/val khi tiếp tục hoặc đánh giá.

## Huấn luyện và tiếp tục

```powershell
python -m face train --config face/configs/pilot.json --experiments all --seeds 42 43 44 --output runs/pilot
python -m face train --config face/configs/pilot.json --experiments A5 A7 --seeds 42 --set 'graph.steps=[2,3,4]' --set graph.epsilon=0.1 --output runs/matched
python -m face train --config face/configs/pilot.json --experiments A6 --set graph.gamma=0.1 --set graph.beta=0.05 --set 'data.root=D:\datasets\aligned' --output runs/soft
```

Mỗi tổ hợp ID và seed có thư mục riêng. Trainer từ chối thư mục đã tồn tại. Chỉ tiếp tục một lần huấn luyện bị gián đoạn bằng `last.pt` của lần đó.

```powershell
python -m face resume runs/pilot/A5/seed-42/last.pt
```

Trên máy có nhiều GPU, có thể dùng `torchrun` với cùng số rank khi tiếp tục.

```powershell
torchrun --standalone --nproc-per-node=2 -m face train --config face/configs/pilot.json --experiments A0 A5 --output runs/ddp
```

Pilot dùng iResNet-18 dạng preactivation, 512 chiều, ArcFace trên tất cả lớp đủ ảnh, SGD với cosine annealing và giới hạn gradient norm 5. Không dùng PartialFC. Bộ nhớ classifier tăng theo số ID. AMP chỉ bật khi dùng CUDA. DDP đồng bộ gradient, giữ đồ thị cục bộ P×K và dùng BatchNorm riêng trên mỗi rank. Nếu thiếu P × world_size ID hợp lệ, các rank có thể lấy trùng người. So sánh các lần chạy cùng số rank, seed và cấu hình dữ liệu.

`graph.start_epoch=2` nghĩa là hai epoch đầu chỉ dùng ArcFace. Từ epoch thứ ba, beta tăng tuyến tính trong `warmup_epochs` epoch. A0 dùng beta bằng 0 suốt quá trình. Mọi nhánh dùng cùng cửa sổ chọn checkpoint, bắt đầu từ epoch thứ ba trong pilot. Seed được đặt lại theo epoch và rank để phục hồi thứ tự batch cùng tăng cường dữ liệu. Phép toán GPU có thể không tái lập từng bit.

| Tệp trong `runs/pilot/A5/seed-42/` | Nội dung |
| --- | --- |
| `run.json` | Cấu hình đã áp dụng, phiên bản, thiết bị, hash từng tập, số ID hợp lệ |
| `epoch-0001.json` | Loss, gradient norm, tỉ lệ bỏ bước AMP, tốc độ, bộ nhớ CUDA trên rank 0, chẩn đoán đồ thị và kết quả validation |
| `last.pt` | Encoder, head, optimizer, scheduler, scaler và số epoch hoàn thành để resume |
| `best.pt` | Encoder cùng metadata ở epoch có validation EER thấp nhất trong cửa sổ chọn |

## So sánh và đánh giá cuối

Chọn cấu hình dựa trên val. Chỉ thêm `--test` sau khi chốt cấu hình và danh sách checkpoint.

```powershell
$models = (Get-ChildItem runs/pilot -Recurse -Filter best.pt).FullName
python -m face evaluate @models --output runs/pilot/validation.json
python -m face evaluate @models --test --bootstrap 500 --output runs/pilot/final.json
```

- Verification dùng cosine trực tiếp trên mọi cặp ảnh khác nhau của từng tập. Mỗi ngưỡng được chọn trên val để FAR không vượt mức yêu cầu, sau đó giữ cố định trên test. Báo cáo có số cặp, số false accept, TAR, FAR thực tế, EER, ROC rút gọn và các phân vị cosine. Không dùng đồ thị trên test.
- Mặc định bỏ qua mức FAR nếu `target_far × số cặp impostor < 10` ở bất kỳ tập được dùng. Giới hạn mặc định 5 triệu cặp mỗi tập sẽ loại FAR 10⁻⁶. Nếu nâng `eval.max_pairs`, cần dự trù RAM cho ma trận cosine và các mảng sắp xếp cỡ O(N²). Số cặp lớn không bảo đảm độc lập thống kê.
- `--bootstrap` lấy mẫu theo ID, đặt lại ngưỡng trên mỗi mẫu val và báo khoảng percentile 95% cho từng mô hình. Dùng cùng seed bootstrap cho các phương pháp. Khoảng này không đo độ bất định của chênh lệch giữa hai mô hình.
- `summary` báo trung bình và độ lệch chuẩn qua seed. Khi hai nhánh dùng cùng tập seed, `mean_delta_vs_A3` của A5 là trung bình của A5 trừ A3 theo từng seed. `stdev_delta_vs_A3` đo độ phân tán của các chênh lệch đó. Đối chiếu với A0 và các cặp A2–A1, A3–A2, A5–A1/A3/A4, A6–A5, A7–A5. TAR tăng và EER giảm là hướng cải thiện. Cần đọc TAR cùng FAR thực tế.
- `val_probe` dùng cùng mẫu validation và ε = 0.25 ở mọi nhánh. Xem `self_mass`, `nonself_positive`, `positive_coverage_1pct`, `first_exit`, `leak` và `effective_rank`. KL nhỏ trong khi xác suất quay về gần 1 có thể là dấu hiệu cụm ảnh bị chia nhỏ. Các chỉ số này chỉ dùng để chẩn đoán.

## Xuất encoder

```powershell
python -m face export runs/pilot/A5/seed-42/best.pt --output runs/pilot/A5-encoder.pt
```

Nạp bằng `torch.jit.load`. Input là tensor float RGB đã chuẩn hoá `[N,3,112,112]`, output mặc định là vector chuẩn L2 `[N,512]`. Bản xuất không chứa classifier, nhãn hoặc đồ thị. Đây là model nghiên cứu riêng. Không sử dụng để thay thế checkpoint production hay trộn vector từ các encoder khác nhau.

## Mã nguồn và tài liệu

- [Danh mục và cấu hình](experiments.py) · [Dữ liệu](data.py) · [Encoder và ArcFace](models.py) · [Training](train.py)
- [Đồ thị](graph.py) · [Loss](losses.py) · [Probe](probe.py) · [Đánh giá](evaluate.py) · [Metrics](metrics.py) · [Xuất model](artifacts.py)
- Tham khảo [ArcFace](https://openaccess.thecvf.com/content_CVPR_2019/html/Deng_ArcFace_Additive_Angular_Margin_Loss_for_Deep_Face_Recognition_CVPR_2019_paper.html), [Soft Nearest Neighbor](https://proceedings.mlr.press/v97/frosst19a.html), [SupCon](https://arxiv.org/abs/2004.11362), [CCLP](https://proceedings.mlr.press/v80/kamnitsas18a.html) và [OBD-SD](https://doi.org/10.1007/s44267-024-00051-0). Các thí nghiệm A3–A7 dùng định nghĩa trong bảng trên.
