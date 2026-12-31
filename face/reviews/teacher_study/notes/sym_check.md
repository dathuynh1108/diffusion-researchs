# Cận mômen cho điểm đối xứng khi cặp thử phải đứng đầu

Gọi $C$ là $m$ quan sát đối chứng độc lập cùng phân phối. Hai quan sát mới $X,Y$ độc lập với nhau và với $C$, có cùng phân phối với từng đối chứng. Ấn định trước hàm điểm đối xứng $s$. Đặt $R(C)$ bằng xác suất có điều kiện để $s(X,Y)$ **lớn hơn mọi điểm của cặp khác** trong $C\cup\{X,Y\}$. Mỗi cặp chỉ gồm hai chỉ số khác nhau. Khi đó, với $m,p\ge1$ nguyên,

$$
  \mathbb E[R(C)^p] \le \binom{m+2p}{2p}^{-1}.
$$

Vế trái là mômen của rủi ro theo tập đối chứng ngẫu nhiên. Cận áp dụng cho nhánh **augmented** trong [mã tính mômen](../analysis/moments.py) nếu dữ liệu thỏa giả thiết. Nhánh **cal_max** bỏ các so sánh giữa từng đầu cặp thử và đối chứng. Khi ấy ngay cả mômen thứ nhất cũng có thể vượt cận. Với hai đối chứng và điểm liên tục, xác suất một cặp độc lập thắng cặp đối chứng là $1/2$, trong khi cận trên cho quy tắc đầy đủ chỉ bằng $1/6$.

## Chứng minh bằng cách mã hóa các vị trí

Lấy $p$ cặp mới độc lập cùng dùng $C$. Mỗi cặp chỉ cạnh tranh với những cặp còn lại trong tập gồm chính hai đầu của nó và $C$. Không so sánh giữa các cặp thử. Do độc lập có điều kiện, xác suất tất cả cùng thắng bằng $\mathbb E[R(C)^p]$.

Cố định $m+2p$ đỉnh có chỉ số và toàn bộ điểm cạnh phân biệt. Có $(m+2p)!/m!$ cách đặt các đỉnh vào $2p$ vị trí đầu cặp có nhãn, để lại $m$ đối chứng. Với mỗi cách đặt hợp lệ, lần lượt xác định một đỉnh chắc chắn thuộc cặp thử rồi ghi lại nhãn vị trí của đỉnh đó.

1. Nếu một cặp đã lộ đúng một đầu $x$, chọn cặp như vậy có chỉ số nhỏ nhất. Chọn $y$ chưa lộ có điểm với $x$ cao nhất. Đỉnh $y$ phải thuộc một cặp thử, vì nếu là đối chứng thì bạn cặp thực của $x$ vẫn chưa lộ và phải có điểm cao hơn. Chưa cần biết $y$ thuộc cặp nào.
2. Nếu chưa có cặp nào lộ đúng một đầu, lấy cạnh cao nhất trên các đỉnh chưa lộ. Cả hai đầu đều thuộc các cặp thử. Cạnh nối hai đối chứng phải thua một cặp thử còn nguyên. Cạnh nối một đầu thử với đối chứng phải thua cặp thử chứa đầu đó. Chọn đầu có chỉ số nhỏ hơn.

Sau mỗi bước, bỏ đỉnh vừa chọn khỏi tập chưa lộ. Khi còn vị trí trống, một trong hai bước luôn thực hiện được. Biết thứ tự điểm, chỉ số đỉnh và dãy nhãn đã ghi là đủ để giải mã tuần tự. Dãy nhãn là hoán vị của $2p$ vị trí, nên có nhiều nhất $(2p)!$ cách thắng. Tính trao đổi được cho phép lấy tỷ lệ trong tất cả cách đặt, cho cận đã nêu.

Nếu có điểm bằng nhau, so sánh nghiêm ngặt chỉ có thể mất lượt thắng so với một thứ tự toàn phần phá hòa. Có thể ghép thêm một biến đều độc lập $U_i$ vào mỗi đỉnh rồi xếp cạnh theo thứ tự từ điển của $(s_{ij},U_i+U_j)$. Với $p=1$ và điểm phân biệt, kỳ vọng luôn bằng cận vì chỉ có một cạnh lớn nhất. Nếu dùng bất đẳng thức Cantelli khi có hòa, áp dụng cho rủi ro sau phá hòa có kỳ vọng chính xác và chặn trên rủi ro gốc.

Cận đạt được đồng thời ở mọi $p$ khi $s_{ij}=w_i+w_j$ với trọng số độc lập cùng phân phối liên tục. Cả hai đầu của từng cặp thử phải lớn hơn tất cả đối chứng. Điều này cũng đủ. Do đó đúng $2p$ đỉnh lớn nhất làm đầu thử và mọi hoán vị của chúng đều thắng. Tính chặt của từng mômen chưa cho thấy phân phối cộng tính đạt xác suất đuôi lớn nhất tại từng ngưỡng.

## Kiểm tra độc lập bằng liệt kê với hai cặp thử

Gọi $uv$ là cạnh lớn nhất và $W$ gồm $r=m+2$ đỉnh còn lại. Cả $u,v$ đều phải làm đầu thử. Nếu ghép chúng với nhau thì cặp kia phải là cạnh lớn nhất trên $W$, cho đúng một cách ghép khi bỏ nhãn và hướng. Nếu tách thành $ua,vb$, đỉnh $a$ phải đứng đầu theo điểm với $u$ trên $W\setminus\{b\}$, còn $b$ đứng đầu theo điểm với $v$ trên $W\setminus\{a\}$.

Đưa toàn bộ cạnh từ $u,v$ đến $W$ lên trên các cạnh nội bộ $W$, giữ nguyên thứ tự riêng của từng dãy và giữ $uv$ cao nhất. Mọi cách tách thành công vẫn được giữ lại, và hai điều kiện đứng đầu vừa nêu trở thành điều kiện đủ. Vì thế cực đại trên lớp thứ tự rút gọn này cũng là cực đại trên mọi đồ thị điểm. Đổi tên $W$ theo điểm với $u$ chỉ còn $r!$ thứ tự theo $v$.

Nếu hai đỉnh đứng đầu trùng nhau, có hai cách tách, tùy đầu nào nhận đỉnh chung. Nếu khác nhau, ngoài việc mỗi đầu nhận đỉnh tốt nhất của mình, chỉ có thể đổi chéo hai đỉnh đó khi chúng cùng đứng thứ hai ở dãy còn lại. Có $(r-1)!+(r-2)!$ thứ tự đạt hai cách tách. Mỗi cách ghép có $2!\,2^2=8$ cách gán nhãn và hướng.

| $m$ | Số thứ tự xét | Đạt 16 cách gán | Đạt 24 cách gán | Cực đại mômen bậc hai |
|---:|---:|---:|---:|---:|
| 1 | 6 | 3 | 3 | $1/5$ |
| 2 | 24 | 16 | 8 | $1/15$ |
| 3 | 120 | 90 | 30 | $1/35$ |
| 4 | 720 | 576 | 144 | $1/70$ |

[Bộ kiểm thử](../tests/test_moment_sym.py) đếm trực tiếp trên đồ thị điểm bằng cách tìm cạnh tốt nhất sau khi bỏ hai đầu của từng cạnh. Hai cạnh tạo được một cách ghép thắng khi chọn lẫn nhau. Sáu kiểm thử khác duyệt mọi vị trí có nhãn với trọng số là các lũy thừa khác nhau của hai cho $p=1,2,3$. Cả 10 kiểm thử đều đạt bằng lệnh dưới đây, dùng dữ liệu tổng hợp. Bảng mô tả các thứ tự rút gọn để tìm cực đại, không ước lượng tần suất trên dữ liệu khuôn mặt.

~~~sh
python -B -m pytest -p no:cacheprovider -q tests/test_moment_sym.py
~~~
