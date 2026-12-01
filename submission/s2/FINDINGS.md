# S2 · Phân tích Song song hóa, Chia dữ liệu và Autoscaling trên Cụm Worker

## 1. Dự đoán ban đầu so với Số đo thực tế (`n_workers = 8`)

Dự đoán được lưu trước khi đo tại `submission/s2/predictions.yaml` (`predictions_sha = e72857276120026a`, `mtime = 1796140548.3 < matrix_time = 1796140709.6`), chạy trên laptop **Windows 11 · AMD64 · 8 logical CPUs · Python 3.12.10** (`results/s2/matrix.json`).

| Workload & Cơ chế | Sequential (`s`) | Mode | Dự đoán (`×`) | Thực đo (`s`) | Speed-up đo (`×`) | Đánh giá dự đoán |
| :--- | ---: | :--- | ---: | ---: | ---: | :--- |
| **W1 · `w1_route_cost`**<br/>*(16 tác vụ Python thuần, giữ GIL)* | `3.032s` | `threads` | `1.00×` | `5.086s` | **`0.60×`** | Đúng bản chất không tăng tốc (thậm chí chậm hơn do tranh chấp GIL) |
| | | `processes` | `3.50×` | `9.283s` | **`0.33×`** | **Sai lệch lớn** — bị chi phí `spawn` 8 process trên Windows lấn át |
| | | `async` | `1.00×` | `2.650s` | **`1.14×`** | Khớp (~`1.0×`, dao động nhiệt/xung nhịp CPU nhẹ trên 1 luồng) |
| **W2 · `w2_checksum`**<br/>*(16 tác vụ `sha256` 160 MB trong C, nhả GIL)* | `1.385s` | `threads` | `4.50×` | `0.339s` | **`4.09×`** | **Rất sát** (`4.09×` trên 4 nhân vật lý / 8 luồng SMT) |
| | | `processes` | `3.50×` | `5.626s` | **`0.25×`** | **Sai lệch lớn** — `1.38s` việc thật bị cộng thêm `~5s` khởi tạo 8 process |
| | | `async` | `1.00×` | `1.525s` | **`0.91×`** | Khớp (~`1.0×`, chạy tuần tự trên một event loop) |
| **W3 · `w3_remote_call`**<br/>*(96 lệnh gọi socket cục bộ trễ 60 ms, IO-bound)* | `6.412s` | `threads` | `7.50×` | `0.948s` | **`6.76×`** | Khớp tốt (xấp xỉ trần `8×` trừ chi phí tạo socket & cấp phát thread) |
| | | `processes` | `6.00×` | `6.945s` | **`0.92×`** | **Sai lệch lớn** — `~0.95s` chờ IO song song cộng `~6s` `spawn` 8 process |
| | | `async` | `7.80×` | `1.055s` | **`6.08×`** | Khớp chiều hướng tăng tốc mạnh trên 1 luồng với `asyncio.Semaphore(8)` |

### Giải thích chi tiết các ô dự đoán sai và bài học kỹ thuật

1. **Vì sao cả 3 ô `processes` (`W1: 0.33×`, `W2: 0.25×`, `W3: 0.92×`) đều thấp hơn nhiều so với dự đoán (`3.5× – 6.0×`)?**
   - Khi dự đoán, ta giả định chi phí khởi tạo worker pool là nhỏ so với thời gian tính toán. Tuy nhiên trong `lab/s2/measure.py`, mỗi lần gọi `time_one()` đều tạo mới một `ProcessPoolExecutor(max_workers=8)` **ngay bên trong vùng bấm giờ**.
   - Trên **Windows 11**, start method bắt buộc là **`spawn`** (`CreateProcess` 8 tiến trình `python.exe` độc lập, nạp lại DLL hệ thống và import lại toàn bộ module). Chi phí cố định để khởi động đồng thời 8 tiến trình trên máy này mất khoảng **`5.0 – 6.2 giây`**. Khi tổng công việc tuần tự chỉ dài `1.38s – 6.41s`, thời gian khởi tạo tiến trình nuốt trọn lợi ích song song: ví dụ ở W3, phần chờ mạng thực tế giảm từ `6.41s` xuống `~0.95s`, nhưng cộng `~6.0s` `spawn` thành `6.95s` (`0.92×`).
   - Ngoài ra, để `run_processes` và `demo_spawn.py` chạy được dưới `spawn`, hai lỗi cơ bản đã được xử lý: (i) bọc đoạn tạo pool trong `if __name__ == "__main__":` để tránh đệ quy vô hạn khi process con import lại module; (ii) thay `lambda t: fn(*t)` (không thể `pickle`) bằng hàm mức module `_call_unpacked(fn, task)`.
2. **Vì sao `W1/threads` chỉ đạt `0.60×` (chậm hơn cả chạy tuần tự `1.00×`) trong khi `W2/threads` vọt lên `4.09×`?**
   - Ở **W1**, vòng lặp số học Python thuần giữ chặt **GIL (Global Interpreter Lock)**: tại mọi thời điểm chỉ 1 thread được chạy bytecode, còn 7 thread kia liên tục ngủ–thức tranh giành khóa sau mỗi `sys.getswitchinterval()` (`5 ms`), làm tốn thêm `2.05s` chi phí chuyển ngữ cảnh (`3.03s → 5.09s`).
   - Ở **W2**, `hashlib.sha256` (OpenSSL C extension) **nhả GIL** trước khi băm khối nhớ 1 MB, cho phép cả 4 nhân vật lý / 8 luồng SMT chạy song song thực sự mà **không tốn chi phí `spawn` process**, đạt `4.09×` (`1.385s → 0.339s`).
3. **Vì sao `W3/threads` (`6.76×`) nhỉnh hơn nhẹ so với `W3/async` (`6.08×`) trên Windows?**
   - Cả hai đều chồng lấp tối đa 8 kết nối chờ 60 ms (`96 / 8 × 0.06s = 0.72s` lý thuyết). Trên Windows, mỗi vòng lặp của `w3_remote_call_async` thực hiện mở mới và đóng kết nối TCP (`open_connection` + `wait_closed`) tuần tự theo từng slot của `asyncio.Semaphore(8)` trên một event loop Proactor duy nhất nên phát sinh độ trễ lập lịch coroutine nhỏ (~`1.5 ms`/request), trong khi 8 OS thread gọi thẳng blocking Winsock trong C. Dù vậy, `async` chỉ dùng **1 luồng duy nhất**, nên khi cần mở rộng lên `n = 1,000` kết nối đồng thời ở tầng API Gateway (Phần ③), `async` vượt trội về bộ nhớ và chi phí context-switch.

---

## 2. Đường cong Scaling W1 (`processes`) và Hệ số Amdahl `s`

Kết quả đo `python run.py s2 scale --w w1 --mode processes --ns 1,2,4,8` (`results/s2/scale_w1_processes.json`):

| Số process `n` | Thời gian `T(n)` (`s`) | Speed-up `S(n) = T(1)/T(n)` | Hiệu suất `E(n) = S(n)/n` | `1 / S(n)` |
| ---: | ---: | ---: | ---: | ---: |
| `1` | `3.926s` | `1.000×` | `100.0%` | `1.000` |
| `2` | `3.921s` | `1.001×` | `50.1%` | `0.999` |
| `4` | `5.422s` | `0.724×` | `18.1%` | `1.381` |
| `8` | `7.042s` | `0.558×` | `7.0%` | `1.794` |

### Khớp định luật Amdahl `S(n) = 1 / (s + (1 − s)/n)`

Viết lại theo dạng tuyến tính:
$$\frac{1}{S(n)} - \frac{1}{n} = s \left(1 - \frac{1}{n}\right)$$

- **Tại `n = 2`:** $s = \frac{1/1.0015 - 0.5}{1 - 0.5} = \mathbf{0.997}$ (`99.7%` phần tuần tự hiệu dụng).
- **Bình phương tối thiểu không ràng buộc trên `n ∈ {1, 2, 4, 8}`:**
  $$s_{\text{OLS}} = \frac{\sum (1 - 1/n)(1/S(n) - 1/n)}{\sum (1 - 1/n)^2} = \frac{2.5575}{1.5781} = \mathbf{1.621} \quad (\text{ràng buộc vật lý } s \in [0, 1] \Rightarrow \mathbf{s = 1.00})$$

**Ý nghĩa vật lý của `s ≈ 1.00` (và `s_OLS = 1.62 > 1`):**
- Định luật Amdahl cổ điển giả thiết phần không song song hóa được là hằng số $s \cdot T(1)$ không phụ thuộc $n$. Khi thực tế cho $S(4) = 0.724 < 1$ và $S(8) = 0.558 < 1$ (tức $s_{\text{OLS}} > 1$), số đo chứng minh ngoài phần tuần tự cố định còn có **chi phí điều phối tăng tuyến tính theo số worker** $T_{\text{overhead}}(n) \approx c_{\text{spawn}} \cdot n$ (`~0.6–0.8s` mỗi process `spawn` mới trên Windows):
  $$T(n) \approx \frac{T_{\text{compute}}}{n} + T_{\text{serial}} + c_{\text{spawn}} \cdot n$$
- Khi tổng việc tính toán chỉ là 16 tác vụ ngắn (`~3.0s`), việc khởi tạo thêm process từ `n = 2 → 8` làm $c_{\text{spawn}} \cdot n$ tăng nhanh hơn lượng giảm của $T_{\text{compute}}/n$. Bài học trực tiếp cho kiến trúc phục vụ AI: **tuyệt đối không `spawn` process theo từng batch/request**, mà phải khởi tạo sẵn **warm worker pool dài hạn** để chi phí `spawn` chỉ trả một lần lúc khởi động (`cold_start_s`).

---

## 3. Chia dữ liệu (`shard.py`) & So sánh Hai Chính sách Autoscaling (`cpu` vs `queue`)

### 3.1. Kết quả sửa lỗi chia dữ liệu (`results/s2/shard.json`)

Hai lỗi độc lập trong bản gốc `lab/s2/shard.py` gồm:
1. **Lệch tải theo kho (`shard_key`):** Cắt `parcel_id.split("-")[0]` chỉ lấy mã kho (`HCM` chiếm `9/20 = 45%` tổng kiện hàng), khiến 1 worker phải gánh ít nhất 45% tải (`imbalance ≥ 1.80×`). Sửa bằng cách dùng toàn bộ khóa định danh kiện hàng `parcel_id`.
2. **Mất và trùng kiện giữa các process (`shard_of`):** Hàm `hash()` mặc định của Python dùng SipHash ngẫu nhiên hóa theo `PYTHONHASHSEED` riêng cho mỗi tiến trình `spawn`, khiến 4 worker tính ra 4 giá trị `hash(key) % 4` khác nhau cho cùng một kiện hàng. Sửa bằng hàm băm tất định `hashlib.blake2b(key.encode("utf-8"), digest_size=8)`.

Kết quả kiểm chứng trên `6,000` kiện qua `4` process: `processed_once = 6000`, **`duplicates = 0`**, **`missing = 0`**, phân bố `[1495, 1526, 1502, 1477]`, **`imbalance = 1.02×`** (`≤ 1.25×`).

### 3.2. So sánh Policy A (`policy_cpu`) và Policy B (`policy_queue`) trên số đo của chính mình

Chạy mô phỏng trên cùng điều kiện tải cá nhân (`seed = 1741` sinh từ MSSV `2A202603683`, `cold_s = 0.2178s` truyền sang từ `results/s1.json`, tổng `2,240` request trong 90s — xem `results/s2/autoscale_cpu_sim.json` và `results/s2/autoscale_queue_sim.json`):

| Chỉ số đo lường | Policy A · `policy_cpu` (kiểu HPA 60% CPU) | Policy B · `policy_queue` (theo hàng đợi & tốc độ đến) | Chênh lệch / Cải thiện |
| :--- | ---: | ---: | :--- |
| **Số lần đổi số replica (`scale_changes`)** | `0` (kẹt cứng ở `1` worker) | `7` (scale chủ động lên tối đa `11` worker rồi hạ dần) | Phản ứng đúng pha burst |
| **Độ trễ chờ phân vị 95 (`p95_wait_s`)** | **`196.0 s`** | **`2.0 s`** | **Giảm `98.0×`** (đạt đúng ngưỡng `SLO = 2.0s`) |
| **Tỷ lệ vi phạm SLO > 2s (`slo_violation_rate`)** | **`95.49%`** (`2,139 / 2,240` tác vụ trễ) | **`0.00%`** (`0 / 2,240` tác vụ trễ) | **Triệt tiêu 100% vi phạm SLO** |
| **Tổng giây-tác-vụ trễ (`late_task_seconds`)** | `220,039.0 task·s` | `0.0 task·s` | Giảm `220,039 task·s` chờ đợi |
| **Tài nguyên tiêu thụ (`worker_seconds`)** | `282.0 worker·s` (kéo dài tới `t = 281s` mới vét xong) | `595.0 worker·s` (xử lý gọn trong `90s`) | Tăng `2.11×` tài nguyên để đổi lấy đúng hạn |
| **Tổng chi phí hàm mục tiêu (`cost`)** | **`44,289.8`** | **`595.0`** | **Giảm `74.4×` tổng chi phí** |

**Giải thích nguyên nhân cốt lõi:**
- Mỗi worker ở đây xử lý tác vụ **IO-bound** nên dù bận 100% công suất (`8 tasks/s`), mức sử dụng CPU tối đa chỉ đạt `CPU_PER_BUSY = 15%` (`0.15`). Vì `policy_cpu` so sánh `cpu = 15%` với ngưỡng mục tiêu `target = 60%`, tỷ số `ratio = 0.15 / 0.60 = 0.25 < 1` ở mọi thời điểm — bộ điều khiển tưởng hệ thống đang rảnh nên giữ nguyên `1` worker trong khi hàng đợi phình lên tới **`1,629` request** ở `t = 69s` và kéo lê đến tận `t = 281s` mới giải phóng xong.
- Ngược lại, `policy_queue` ước lượng trực tiếp tốc độ khách đến tức thời $\hat{\lambda} = \text{running} + \Delta\text{waiting}/\Delta t$ có làm mượt mũ theo `cold_s`, kết hợp số worker cần để xả `waiting` trong chân trời khấu hao `DECIDE_EVERY + 0.6 · cold_s`, tính đủ cả các worker đang `starting` (không xin trùng lặp), và giữ cửa sổ ổn định `hold_window` trước khi scale-down. Nhờ đó cả khi `T_cold = 0.22s` (từ S1) lẫn khi kiểm thử khắc nghiệt với `T_cold = 10s .. 40s` trên các seed công khai (`11, 12, 13`), chi phí của `policy_queue` chỉ bằng **`0.76× – 1.08×`** chi phí chuẩn tham chiếu (`≤ 1.25×`).
