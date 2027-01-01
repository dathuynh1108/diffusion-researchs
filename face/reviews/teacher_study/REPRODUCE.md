# Tái lập các bảng kết quả

Các lệnh dưới đây chạy trong cùng một phiên Bash hoặc Zsh, bắt đầu tại thư mục gốc của kho có `face/reviews/teacher_study`. Các phép tính dùng đặc trưng CFP đã có, [mục 11](#state) và [mục 12](#compact) dùng thêm LFW. Các báo cáo huấn luyện DigiFace có sẵn trong kho là nguồn đối chiếu riêng.

## 1. Môi trường và kiểm tra không cần dữ liệu CFP

Dùng môi trường Python 3.11 trở lên có PyTorch phù hợp với thiết bị. Nếu môi trường đã đủ thư viện thì có thể bỏ qua lệnh cài đặt. Chạy từ thư mục nghiên cứu để Python tìm thấy `analysis`, đồng thời thêm thư mục gốc vào `PYTHONPATH` cho các mô-đun `face`.

~~~bash
cd face/reviews/teacher_study
export PYTHONPATH="$(git rev-parse --show-toplevel)"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
python -m pip install -r "$PYTHONPATH/face/requirements.txt" scipy matplotlib
python -m pytest -p no:cacheprovider -q tests
~~~

Một số kiểm thử đọc các bảng tổng hợp đi kèm trong `results/v1`, `results/mps` và `results/direction`. Chúng không yêu cầu ảnh hoặc vector CFP. [validation.py](analysis/validation.py) và [learn_tail.py](analysis/learn_tail.py) chỉ được kiểm tra trên dữ liệu tổng hợp trong phạm vi này, không có bảng kết quả CFP tương ứng.

Đối chiếu từng kế hoạch với tệp SHA-256 đã lưu. Lệnh kiểm tra nội dung hiện tại, không xác nhận thời điểm soạn hoặc đăng ký bên ngoài.

~~~bash
shasum -a 256 -c results/*.sha256
~~~

Trên hệ thống có GNU Coreutils có thể dùng `sha256sum -c results/*.sha256` thay cho lệnh trên. Các tệp kiểm tra ghi cả tên kế hoạch, nên cần giữ nguyên thư mục làm việc.

## 2. Đầu vào và cách chia

Đặt biến môi trường `CACHE` trỏ đến thư mục có các khối đặc trưng CFP được phép sử dụng. Dùng đường dẫn tuyệt đối nếu thiết lập biến trước khi chuyển thư mục. Gói nghiên cứu không kèm ảnh, đặc trưng cá nhân hay quy trình dựng lại các khối từ ảnh gốc. Không thể suy ra các khối này từ CSV tổng hợp.

[Bộ nạp](analysis/cfp.py#L23-L59) đọc bằng `np.load(..., allow_pickle=False)`. Phải có đúng 55 tệp khớp mẫu `block-*.npz`, liên tiếp từ `block-0000.npz` đến `block-0054.npz`. Các mảng số phải đồng bộ theo hàng. Kích thước dưới đây tính sau khi nối các khối theo trục 0.

| Trường | Kích thước | Nội dung |
|---|---|---|
| labels | (7000,) | Mã người 1–500, mỗi người 14 ảnh |
| slots | (7000,) | Mỗi người có đủ các vị trí 1–14, trong đó 1–10 chính diện, 11–14 nghiêng |
| angles | (7000, k), k ≥ 1 | Mọi phần tử hữu hạn, cột đầu là yaw theo độ |
| cnn, vit | Mỗi mảng (7000, 512) | Vector có chuẩn L2 bằng 1 trong sai số cho phép của bộ nạp |

Sắp theo người rồi vị trí. Nếu có vector trùng khớp chính xác trong bất kỳ bộ mã hóa nào, loại toàn bộ người có vector đó. Phải còn 474 người. Cùng một bộ sinh số NumPy seed 70261 hoán vị người, rồi hoán vị riêng các ảnh chính diện và nghiêng trong từng người. Hai bộ mã hóa dùng chung chỉ số. Phép chia chính là 100 người học, 204 người hiệu chỉnh và 170 người đánh giá. Một số chẩn đoán dùng tập con hoặc phân vai lại theo [kế hoạch ban đầu](PILOT_PLAN.md) và [ghi chú hậu kiểm](POSTHOC.md). Đây là giao thức riêng, khác danh sách 7.000 cặp CFP-FP chuẩn.

## 3. Thư mục đầu ra mới

Tạo một thư mục duy nhất cho mỗi lần tái lập. [Hàm ghi](analysis/benchmark.py#L12-L17) tự tạo thư mục con và từ chối ghi đè tệp đã tồn tại. Nếu chạy lại cùng một nhóm, tạo `OUT` mới. Lệnh đầu tiên dưới đây sinh bảng kích thước lý thuyết, không cần `CACHE`.

~~~bash
OUT="$(mktemp -d "${TMPDIR:-/tmp}/teacher-study.XXXXXXXX")"
export OUT
printf '%s\n' "$OUT"
python -m analysis.certify "$OUT/theory"
~~~

Các phần còn lại cần `CACHE`. Lệnh kiểm tra sau chỉ in kích thước, không in ảnh, mã người hoặc vector.

~~~bash
python - "$CACHE" <<'PY'
from pathlib import Path
import sys
from analysis.cfp import load

if not sys.argv[1]:
    raise SystemExit("Cần đặt CACHE trước khi chạy thí nghiệm CFP.")
panel = load(Path(sys.argv[1]))
for name, view in panel.items():
    print(name, view.z.shape, view.yaw.shape)
PY
~~~

Kích thước mong đợi cho cả hai bộ mã hóa là (474, 14, 512) và (474, 14). Sau khi kiểm tra thành công, có thể chạy từng nhóm độc lập.

## 4. Điểm, khoảng bất định và đối chứng

~~~bash
python -m analysis.benchmark "$CACHE" "$OUT/v1"
python -m analysis.geometry "$CACHE" "$OUT/v1"
python -m analysis.intervals "$CACHE" "$OUT/v1"
python -m analysis.rectangle "$CACHE" "$OUT/v1"

python -m analysis.side "$CACHE" "$OUT/v2"
python -m analysis.sensitivity "$CACHE" "$OUT/v2"
python -m analysis.caps "$CACHE" "$OUT/v2"
python -m analysis.reallocation "$CACHE" "$OUT/v2"
python -m analysis.teacher_probe "$CACHE" "$OUT/v2"
python -m analysis.teacher_probe "$CACHE" "$OUT/v2" --extra
python -m analysis.witness "$CACHE" "$OUT/v2"
python -m analysis.transfer "$CACHE" "$OUT/v2"
python -m analysis.transfer_ci "$CACHE" "$OUT/v2"

python -m analysis.extensions "$CACHE" "$OUT/v3"
~~~

Hai lượt `teacher_probe` ghi riêng `teacher.csv` và `teacher_extra.csv`. [extensions.py](analysis/extensions.py) sinh ba bảng về đuôi điểm, chính sách đăng ký và danh sách đối chứng. [rotation.py](analysis/rotation.py#L82-L139) cung cấp hàm `run` riêng. Gọi một lần để tạo cả hai bảng còn lại. Bảng đầy đủ có 20 hàng dữ liệu, bảng ban đầu có 16 hàng sau khi bỏ đối chứng xoay về ảnh chính diện của cùng người.

~~~bash
python - "$CACHE" "$OUT/v3" <<'PY'
from pathlib import Path
import sys
from analysis import rotation
from analysis.benchmark import write
from analysis.cfp import load

source, output = map(Path, sys.argv[1:])
rows = rotation.run(load(source))
original = [row for row in rows if row["method"] != "own_front"]
assert (len(rows), len(original)) == (20, 16)
write(output / "rotation_owner.csv", rows)
write(output / "rotation.csv", original)
PY
~~~

## 5. Huấn luyện ma trận và can thiệp gradient

Hai lệnh chạy 48 và 42 nhánh, gồm cả các nhánh nền học lại. [Lịch học](MPS_PLAN.md) dùng FP32 trên MPS, sau đó chấm ma trận bằng FP64 trên CPU. Nếu không có MPS có thể thay `mps` bằng `cpu` ở đối số thiết bị. Giữ hai thư mục đầu ra riêng vì cả hai lệnh đều ghi `scores.csv` và `parity.csv`. Khi chạy bằng CPU, đối chiếu một bước cũng dùng CPU ở cả hai phía, không kiểm chứng tính nhất quán giữa thiết bị.

~~~bash
python -m analysis.adapter "$CACHE" "$OUT/mps" --device mps
python -m analysis.direction "$CACHE" "$OUT/direction" --device mps
~~~

## 6. Cận rủi ro và mô hình học nhẹ

~~~bash
python -m analysis.moments "$CACHE" "$OUT/theory"
python -m analysis.refill "$CACHE" "$OUT/theory"
python -m analysis.screen "$CACHE" "$OUT/screen"
python -m analysis.cohort_check "$CACHE" "$OUT/screen"
~~~

Hai lệnh đầu ghi cả bảng tính lý thuyết hoặc mô phỏng và bảng thăm dò trên CFP. Bảng `sizes.csv` được tạo ở mục 3. [screen.py](analysis/screen.py) chạy năm mô hình trong [kế hoạch sàng lọc](SCREEN.md). Lệnh cuối kiểm tra riêng trọng số và điểm của mô hình dùng nhóm tham chiếu.

## 7. Đối chiếu đầu ra

Số tệp và số hàng dưới đây tính cho các nhóm ở mục 3–6, không kể hàng tiêu đề.

| Nhóm | Số CSV | Mốc đối chiếu |
|---|---:|---|
| v1 | 6 | scores.csv có 256 hàng |
| v2 | 11 | teacher.csv có 32 hàng, teacher_extra.csv có 56 hàng |
| v3 | 5 | rotation.csv có 16 hàng, rotation_owner.csv có 20 hàng |
| mps | 4 | train.csv có 576 hàng, scores.csv có 200 hàng |
| direction | 3 | steps.csv có 42 hàng, scores.csv có 252 hàng |
| theory | 6 | sizes.csv có 60 hàng |
| screen | 6 | learn_teacher.csv có 56 hàng |

Khi so với các CSV cùng tên trong `results/`, ghép theo bộ mã hóa, nhánh, seed, vai trò và quy tắc chấm tương ứng. So cả số nhận đúng và nhận nhầm. Ngưỡng chuyển từ tập hiệu chỉnh có thể cho số nhận nhầm khác ngân sách ROC. Với một ảnh chính diện và một ảnh nghiêng ở giao thức 4 × 4 trên 170 người, mỗi lần chấm có 2.720 cặp đúng và 459.680 cặp khác người. Tại FMR mục tiêu $10^{-4}$, ROC cho phép tối đa 45 nhận nhầm vì dùng dấu lớn hơn nghiêm ngặt. Khác biệt số thực theo thiết bị hoặc thư viện có thể thay đổi các quyết định rất sát ngưỡng.

## 8. Can thiệp độ phủ kho

[Thiết kế ban đầu](GALLERY_PLAN.md), [cổng từng đầu](SUPPORT_PLAN.md), [tương tác hai phía](CROSS_PLAN.md) và [phân vai lại](POSTHOC.md) có thứ tự thời gian. Bốn khối 118 người tách biệt thay cho cách chia 100/204/170. Thay đổi kho tham chiếu trong mỗi khối, giữ nguyên ảnh đầu vào của cặp. Cùng seed 70261 cho thứ tự ban đầu, thêm seed 18071 để hoán vị lại người 10 lần. Không sử dụng nhãn để chấm ngoại trừ đối chứng `labeled` có nêu riêng.

~~~bash
python -m analysis.gallery "$CACHE" "$OUT/gallery"
python -m analysis.support "$CACHE" "$OUT/gallery"
python -m analysis.coverage_audit "$CACHE" "$OUT/gallery"
python -m analysis.cross "$CACHE" "$OUT/gallery"
python -m analysis.resplit "$CACHE" "$OUT/gallery"
python -m analysis.summarize "$OUT/gallery"
~~~

Có 8 bảng, gồm 3.200 dòng phân vai lại và 320 dòng tổng hợp. Có thể chạy riêng bước cuối từ bản sao `resplit.csv` vào một thư mục trống. Ngưỡng ROC cho nhánh có cổng của `gallery` chỉ khớp FA trong cổng. Ở các nhánh `support` và `cross`, ngưỡng ROC lấy trên toàn bộ phép so. Không dùng xếp hạng giữa hai luật đó làm kiểm định độ dài đường đi.

Môi trường đã dùng là arm64, Python 3.12.0, NumPy 2.5.4, SciPy 1.18.1, PyTorch 2.10.0, pytest 9.1.1.

## 9. Học trạng thái hiện diện, đổi ngưỡng và vẽ hình

Đây là phép chia mới gồm 6 khối 79 người. Chương trình tự tạo lại các lần phân vai theo cùng seed. Các đầu học không ghi trọng số ra đĩa. [Thử hai nửa](MASK_PLAN.md), [đồng thuận](AGREEMENT_PLAN.md) và [chẩn đoán khớp ngân sách](POSTHOC.md) bổ sung bốn bảng vào tám bảng ở mục 8.

~~~bash
python -m analysis.masking "$CACHE" "$OUT/gallery"
python -m analysis.agreement "$CACHE" "$OUT/gallery"
python -m analysis.rethreshold "$CACHE" "$OUT/gallery"
python -m analysis.paired "$OUT/gallery"
~~~

Các bảng theo thứ tự có 7.680, 4.800, 1.440 và 140 hàng. `fa_cov1_at_fa` đếm FA thuộc cặp chỉ một người trong kho sau khi đặt lại ngưỡng để khớp tổng FA của ứng viên. `fa_cov1_at_tp` làm tương tự sau khi khớp TA. `pooled_halves` là trung bình trên 20 cấu hình, không phải một ROC chung. Kịch bản hình vẽ chỉ đọc các bảng tổng hợp được lưu trong Git, có thể chạy không cần dữ liệu CFP. Dùng Matplotlib 3.11.2 cho bản đã lưu. Lệnh sau ghi lại `coverage.png`.

~~~bash
MPLBACKEND=Agg python -m analysis.plot_coverage
~~~

## 10. Kiểm tra bản công bố

Từ gốc kho, lệnh sau không cần cache.

~~~bash
python -m pytest -q -p no:cacheprovider face/tests face/reviews/teacher_study/tests
~~~

Trên môi trường nêu trên, 811 kiểm thử đạt, gồm 630 kiểm thử có trước, 120 kiểm thử của giai đoạn CFP và 61 kiểm thử bổ sung cho chuyển miền. Có 14 cảnh báo ngừng hỗ trợ TorchScript từ kiểm thử pipeline hiện hữu. Mã bổ sung cần SciPy. Không dùng kết quả trên đầu tuyến tính để xác nhận huấn luyện lại backbone.

Đã chạy lại các phép tính trong 53 bảng tổng hợp. Ở lượt so đầu tiên, 48 trong 49 bảng trước thử nghiệm bỏ người trùng từng byte sau thống nhất xuống dòng. Riêng `screen/learn_teacher.csv` có sai số tối đa $6{,}39\cdot10^{-16}$ ở số thực, không có khác biệt số đếm. Hai bảng học bỏ người và đồng thuận khớp khi chạy lại. Với bảng đổi ngưỡng đã tính lại, 1.440 hàng khớp ở mọi cột cũ sau khi bổ sung hai cột FA một phía. Bảng chênh lệch tái tạo từ các hàng đó được kiểm tra trong `tests/test_budget.py`. Các thử nghiệm ở mục 1–10 chỉ sử dụng vector benchmark CFP đã có sẵn tại máy, không có dữ liệu cá nhân trong đầu ra Git.

<a id="state"></a>

## 11. Mô hình trạng thái và chuyển miền

Dùng môi trường, biến `CACHE`, `OUT` và thư mục làm việc ở mục 1–3. Đặt `LFW` là đường dẫn tuyệt đối tới bộ đặc trưng LFW được phép nghiên cứu. Thư mục `paired` bên dưới có 70 khối `block-*.npz`. Dùng `allow_pickle=False` với bốn mảng `labels`, `slots`, `cnn`, `vit`. Nhãn số chỉ có nghĩa trong từng bộ. Vị trí trong mỗi người liên tiếp từ 0 đến tối đa 3. Hai mảng vector cùng thứ tự, mỗi hàng 512 số thực, bộ nạp chuẩn hóa L2. Kiểm kê 8.938 hàng của 5.747 người với 4.067/779/291/610 người có lần lượt 1/2/3/4 vị trí sau giới hạn bốn ảnh. Bộ nạp dùng chung thứ tự người và ảnh cho hai encoder.

Manifest cục bộ của CFP và LFW ghi cùng danh sách bốn dấu kiểm trọng số. Kiểm tra trùng vector chính xác không thấy bản sao giữa hai bộ. Điều này không loại trừ trùng người hay ảnh gần trùng. Không phát hành ảnh, vector, mã người hoặc điểm từng cặp. Các tệp JSON chứa hệ số logistic và ngưỡng tổng hợp. Người không có cache có thể kiểm tra toàn bộ bảng bằng pytest, dựng lại hình và gọi hàm chấm trên vector đơn vị có cùng hệ tọa độ.

~~~bash
shasum -a 256 -c results/state.sha256
python -m analysis.state_trial "$CACHE" "$OUT/state"
python -m analysis.state_freeze "$CACHE" "$OUT/state/heads.json"
cmp results/state/heads.json "$OUT/state/heads.json"
python -m analysis.state_transfer "$LFW" results/state/heads.json "$OUT/state"
python -m analysis.state_reverse "$CACHE" "$LFW" results/state/heads.json "$OUT/state"
python -m analysis.state_repeat "$LFW" results/state/heads.json "$OUT/state"
MPLBACKEND=Agg python -m analysis.plot_state
~~~

`state_trial` tạo 17.280 hàng CFP phát triển. `state_freeze` học lại hệ số, so với [bản đã khóa](results/state/heads.json) trên cùng môi trường. Khi dùng nền tảng khác, số thực có thể khác ở chữ số cuối. `state_transfer` luôn dùng hệ số đã khóa cho sáu bảng của lần chuyển miền chính. `state_reverse` học lại trên LFW, chạy chiều ngược, thêm ba đối chứng hậu kiểm cho chiều chính và lưu `reverse_heads.json`. `state_repeat` kiểm tra 10 cách hoán vị, kể cả seed chính. Lệnh cuối chỉ dùng số đếm đã công bố, ghi hình `state.png`.

`fixed` trong cột `rule` là ngưỡng khóa, `roc` dùng nhãn đánh giá để khớp trần FA, `equal_tar` đặt lại cả hai ngưỡng để khớp số TA thực của điểm chéo ở ngưỡng đã khóa. Hai luật đầu nhận khi lớn hơn ngưỡng, luật sau nhận cả điểm bằng ngưỡng. Các cột số `fixed` và `lost` đếm cặp thật sửa và mất so với `cross` ở cùng luật. `fa0/1/2` phân theo số người có mặt. Chênh lệch ghép cặp luôn là phương pháp chính trừ đối chứng. `tar_pp` dùng điểm phần trăm, `far_ppm` là chênh trên một triệu phép so khác người. Khi lấy mẫu lại, số dư TA có thể do nhiều bản sao của cùng người trong một lần rút. Các mốc đối chiếu và giả định ở [STATE.md](STATE.md).

### Chấm một cặp với mô hình đã khóa

Đầu vào `x`, `y` có dạng `(512,)`, `refs` có dạng `(m,512)`. Cả ba đã chuẩn hóa. Kho trong thí nghiệm có nhiều hơn 30 ảnh. Dùng đúng hệ số của encoder sinh ra các vector và không đưa ảnh đang so khớp vào kho. Hàm bên dưới trả về điểm thực và quyết định theo ngưỡng nghiên cứu, không phải xác suất cùng người.

~~~python
import json
from pathlib import Path
from analysis.state_model import verify

heads = json.loads(Path("results/state/heads.json").read_text())

def verify_pair(x, y, refs, encoder):
    head = heads[encoder]  # "cnn" or "vit"
    score = verify(x, y, refs, head)
    return score, score > head["thresholds"]["1000"]["diffuse_bounded"]
~~~

`verify` dựng lại đồ thị để kiểm tra độc lập từng cặp. `predict` trong cùng mô-đun dùng chung đồ thị cho cả lô và trả thêm các đối chứng. Các phép thử dùng NumPy/SciPy trên CPU, không cần thuê GPU.

<a id="compact"></a>
## 12. Teacher chỉ dùng khi học và xác minh một ảnh mỗi phía

Dùng môi trường và hai biến `CACHE`, `LFW` của mục 1, 2 và 11. Lần đo này dùng Python 3.12.0, NumPy 2.5.4, PyTorch 2.10.0 và Matplotlib 3.11.2, CPU hai luồng. Đặt `OUT` vào một thư mục mới. CSV và trọng số được tạo mới, chương trình từ chối ghi đè. Tất cả lệnh chạy trong `face/reviews/teacher_study`.

### Chỉ học mô hình chính

Không cần CFP khi học. Bộ nạp theo định dạng cache ghép đôi. Mỗi lần học dưới đây chỉ lấy đặc trưng của một encoder. Lệnh đầu tạo đầu chiếu ViT 128 chiều tương ứng `two_move_plain`. Lệnh thứ hai tạo ứng viên `mix_move_rank`.

~~~bash
OUT="$(mktemp -d)"
python -m analysis.fit_compact "$LFW" "$OUT/two.npz" --encoder vit
python -m analysis.fit_compact "$LFW" "$OUT/mix.npz" --encoder vit --graph mix_move --rank
~~~

Ở lúc xác minh, chỉ cần [compact_head.py](analysis/compact_head.py), NumPy, tệp trọng số và encoder đã sinh đặc trưng. Mỗi đầu là một vector từ một ảnh, cùng phiên bản encoder với đầu chiếu. Đổi biến `path` theo tệp đầu đã học.

~~~python
from analysis.compact_head import CompactHead

def verify_score(path, x, y):
    model = CompactHead.load(path)
    u = model.encode(x)
    v = model.encode(y)
    return float(u @ v)
~~~

Điểm cao hơn tương ứng độ tương đồng cao hơn. Ngưỡng hiệu chỉnh của từng nhánh nằm trong bảng `scores.csv`. Không dùng ngưỡng của đầu khác. Không có thao tác tra kho, phân loại người hoặc tính lại đồ thị.

### Tái tạo cả thí nghiệm

~~~bash
python -m analysis.run_compact --lfw "$LFW" --cfp "$CACHE" --out "$OUT" --heads "$OUT/spectral"
python -m analysis.compact_sensitivity --lfw "$LFW" --cfp "$CACHE" --out "$OUT"
python -m analysis.compact_diagnostic --lfw "$LFW" --out "$OUT"
python -m analysis.compact_degree --cfp "$CACHE" --out "$OUT"
python -m analysis.compact_train --lfw "$LFW" --cfp "$CACHE" --out "$OUT" --heads "$OUT/ft"
python -m analysis.compact_replay --cfp "$CACHE" --out "$OUT" --heads "$OUT/ft"
for src in results/compact/*.csv; do cmp "$src" "$OUT/$(basename "$src")" || break; done
python -m analysis.plot_compact
~~~

`run_compact` ghi sáu tệp cục bộ cho ứng viên trung bình bốn bước đã sửa ở ba số chiều và hai encoder. Các nhánh chỉ khác phép chiếu, các cặp đánh giá giống nhau. `random0–2` là ba phép chiếu trực chuẩn liên tiếp từ seed 2017. `lda01` và `lda1` thêm 0,1 hoặc 1 lần trung bình trị riêng của phương sai nội lớp vào đường chéo. `centroids` dùng tán xạ giữa lớp có trọng số số ảnh. `pls`, `cca` và `rrr` dùng cả hai encoder khi học, chỉ dùng một khi chấm. `plain` có hệ số 0, `rank` theo hạng hiệu dụng và `fixed` có hệ số 0,5. Trong `contrasts.csv`, cộng các phương pháp cách nhau bởi dấu cộng trong từng vế rồi lấy trái trừ phải. Cột chênh lệch ở đơn vị tỷ lệ. Nhân 100 để có điểm phần trăm.

`compact_train` ghi 48 đầu cuối đã loại bộ phân loại. `compact_replay` nạp từng tệp, kiểm tra mã hóa một ảnh riêng với mã hóa theo lô, tái lập các thống kê và tính khoảng ghép theo người. `plot_compact` luôn đọc bảng công bố trong `results/compact`. Khác thư viện đại số tuyến tính có thể làm đổi dấu vector riêng. Điều đó giữ nguyên cosine của phép chiếu tĩnh nhưng có thể thay đổi tối ưu với bộ phân loại khởi tạo ngẫu nhiên. Các bảng lưu giá trị đầy đủ để đối chiếu. Không đưa trọng số, ảnh hay vector theo người lên Git.
