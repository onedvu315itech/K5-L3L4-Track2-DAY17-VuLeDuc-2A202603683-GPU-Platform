# VietReceipt-AI · Thiết kế Scale 100× Hệ thống OCR & Trích xuất Hóa đơn Bán lẻ Thời gian thực

> Đối chiếu số liệu máy kiểm tại [`submission/s3/design.yaml`](design.yaml), dẫn nguồn trực tiếp từ [`results/s1.json`](../../results/s1.json) và [`results/s2.json`](../../results/s2.json).

---

## 1. Ứng dụng, Luồng xử lý 1 Request và Mô hình Tải (Scale 100×)

- **Ai dùng và dùng để làm gì:** **VietReceipt-AI** phục vụ nhân viên thu ngân (mobile POS) và kế toán hộ kinh doanh tại các cửa hàng bán lẻ/F&B Việt Nam. Khi thu ngân chụp ảnh hóa đơn nhiệt hoặc phiếu giao hàng bằng điện thoại, hệ thống cắt chỉnh nghiêng, nhận dạng từng dòng hàng + mã số thuế + tổng tiền VAT và trả JSON chuẩn hóa để đối chiếu hóa đơn điện tử ngay tại quầy.
- **Đường đi của một request:**
  1. `api-gateway` (Async FastAPI): Xác thực JWT, kiểm tra kích thước ảnh, ghi bản gốc bất đồng bộ lên Object Storage (S3/MinIO), đẩy job vào Redis Stream và giữ kết nối chờ kết quả.
  2. `preprocess-deskew` (CPU Worker): Giải mã JPEG bằng `libjpeg-turbo`, xoay EXIF, khử nghiêng phối cảnh (OpenCV C++) và cắt tối đa ~16 vùng dòng chữ (`64×256` ở dạng mảng `uint8`), băm khóa ổn định `blake2b` rồi đẩy sang hàng đợi GPU.
  3. `vision-extractor-gpu` (GPU Fast-Path — 100% lưu lượng): Dynamic batching (`≤ 15 ms`, tối đa batch 64 vùng ảnh) chạy backbone Vision + VietOCR ở **FP16 Tensor Cores** trên Tesla T4, trả kết quả kèm điểm tự tin `confidence`.
  4. `llm-fallback-verifier` (GPU Slow-Path — `5%` lưu lượng có `confidence < 0.85`): Với hóa đơn nhàu, mờ hoặc viết tay, luồng điều phối gọi mô hình `Qwen2.5-7B-Instruct-AWQ` (vLLM) để hậu kiểm cấu trúc JSON và mã số thuế.
- **Giả định tải từ 1× → 100× và lý do tin cậy:**
  - **Bản mẫu hiện tại (1× = 50 cửa hàng):** Trung bình `~518` hóa đơn/cửa hàng/ngày → `25,920` request/ngày (`0.30 RPS` trung bình, cao điểm trưa/tối `1.20 RPS`).
  - **Mở rộng 100× (= 5,000 cửa hàng):** Tổng sản lượng **`2,592,000` request/ngày** → tải trung bình ngày $\lambda_{\text{avg}} = \frac{2{,}592{,}000}{86{,}400} = \mathbf{30.0\text{ RPS}}$.
  - **Độ nhọn giờ cao điểm (`peak_to_avg = 4.0×`):** Đặc thù bán lẻ/F&B dồn đơn vào hai khung cao điểm `11:30–13:30` và `17:30–20:30` (chiếm ~65% giao dịch trong ngày), nên lưu lượng đỉnh đạt **$\lambda_{\text{peak}} = 30.0 \times 4.0 = \mathbf{120.0\text{ RPS}}$**.
  - **SLO (`slo_p95_ms = 600 ms`):** Thu ngân đứng tại quầy cần kết quả dưới `0.6 giây` để không làm nghẽn hàng thanh toán. Tổng độ trễ trung bình 95% fast-path là $W_1 + W_2 + W_3 = 45 + 35 + 80 = \mathbf{160\text{ ms}}$, và 5% fallback-path là $160 + 350 = \mathbf{510\text{ ms}} \le 600\text{ ms}$.
  - **Kịch bản thay thế khi giả định sai:** Nếu cuối tháng chốt thuế GTGT lưu lượng tăng vọt gấp 3 lần đỉnh thiết kế ($\lambda = 360\text{ RPS}$), tầng Gateway phân tách lưu lượng: giữ đường đồng bộ `< 600 ms` cho POS tại quầy (`priority=realtime`) và chuyển các lô upload kế toán cuối ngày sang `HTTP 202 Accepted` xử lý bất đồng bộ qua webhook.

---

## 2. Phân tích Nút thắt (Dẫn chứng Số đo từ Phần ① và Phần ②)

| Tầng dịch vụ | Bản chất nút thắt | Bằng chứng thực nghiệm từ Phần ① & Phần ② | Quyết định kỹ thuật rút ra |
| :--- | :--- | :--- | :--- |
| **`api-gateway`** | **IO-bound** (chờ mạng S3, Redis, socket) | Ở **Phần ② (`results/s2.json`)**, tác vụ chờ mạng 60 ms `w3_remote_call` tăng tốc **`6.08×`** chỉ bằng 1 luồng `asyncio.Semaphore(8)` (`6.41s → 1.05s`). Đồng thời ở Bậc 6, worker IO-bound bận tối đa chỉ tốn `15%` CPU nên `policy_cpu` để `p95_wait_s` vọt lên **`196s`**. | Dùng FastAPI `async` (1 tiến trình/pod tránh tốn RAM) và **tuyệt đối không scale theo CPU** — scale theo `concurrency` đang phục vụ. |
| **`preprocess-deskew`** | **CPU-bound hỗn hợp** (thư viện C + hậu xử lý Python) | Ở **Phần ②**, hàm C nhả GIL (`w2_checksum`) đạt **`4.09×`** với `threads` (`1.38s → 0.34s`), trong khi code Python giữ GIL (`w1_route_cost`) bị tụt còn **`0.60×`** với `threads` và nếu `spawn` process mới mỗi lượt bị phạt tới **`~5–6s`** (`S(8) = 0.56×`, hệ số tuần tự hiệu dụng Amdahl `s ≈ 1.00`). Ở **Phần ① (`gpu_prep`)**, truyền `uint8` thay vì `float32` giảm **16×** băng thông và nâng tốc độ suy luận **`2.50×`** (`1,763 → 4,400 img/s`). | Khởi tạo **warm process pool cố định** lúc bật pod (không `spawn` theo request), dùng OpenCV/libjpeg C++ nhả GIL và xuất tensor **`uint8`** sang tầng GPU. Chia tải bằng `blake2b` trên `request_id` (`imbalance = 1.02×` ở S2). |
| **`vision-extractor-gpu`** | **GPU-bound** (tích chập + giải mã chuỗi) | Ở **Phần ① (`results/s1.json`)**, bật FP16 Tensor Cores + `channels_last` + `batch=64` trên **Tesla T4** nâng thông lượng suy luận **`12.28×`** từ `1,762.9` lên **`21,648.96 img/s`**, `p95 = 3.17 ms`, `T_cold_s = 0.2178s` (`agreement = 0.9975`). | Bật FP16 + NHWC + dynamic batching tối đa `64` vùng chữ (`≤ 15 ms` gom batch). Không bật `torch.compile` ở pod auto-scale để giữ thời gian nạp model chỉ `~0.22s`. |
| **`llm-fallback-verifier`** | **GPU Memory-Bandwidth & KV-Cache bound** | Tốc độ sinh token 7B phụ thuộc băng thông đọc trọng số trên VRAM (`320 GB/s` trên Tesla T4) và dung lượng KV cache khi ghép batch liên tục (PagedAttention). | Lượng tử hóa trọng số **INT4 AWQ** (`4.2 GB`) để vừa khít 1 GPU Tesla T4 `15 GiB`, dành `9.0 GB` VRAM cho KV cache và chỉ định tuyến `5%` hóa đơn khó sang tầng này. |

---

## 3. Sizing Chi tiết, Định luật Little (`L = λW`) & Headroom Cold Start

### 3.1. Quy đổi thông lượng tầng GPU từ số đo S1

Từ `results/s1.json`, 1 GPU Tesla T4 đạt `X_gpu_img_s = 21,648.96 ảnh 64×64 / giây` ở `batch = 64`. Một hóa đơn bán lẻ trung bình gồm **16 dòng chữ** kích thước `64×256` (diện tích điểm ảnh gấp `4×` mỗi vùng → khối lượng tính toán tương đương `16 × 4 = 64` ảnh `64×64` của S1, tức lý thuyết bão hòa đạt `21,648.96 / 64 ≈ 338.3 hóa đơn/s`). Khi cộng thêm bước giải mã ký tự tuần tự và giới hạn cửa sổ chờ dynamic batching ở `15 ms` để giữ độ trễ thấp, một replica Tesla T4 duy trì ổn định **`X_3 = 60.0 RPS`**.

### 3.2. Bảng tính Replicas, Little's Law và Cold-Start Headroom tại đỉnh tải ($\lambda_{\text{peak}} = 120.0\text{ RPS}$)

Công thức chuẩn áp dụng thống nhất với `design.yaml`:
$$\text{replicas\_peak} = \left\lceil \frac{\lambda \cdot \text{share}}{X \cdot \rho} \right\rceil, \qquad L = (\lambda \cdot \text{share}) \cdot W, \qquad \text{Buffer}_{\text{cold}} = (\lambda \cdot \text{share}) \cdot T_{\text{cold}}$$

| Tầng (`name`) | $\lambda_i = \lambda \cdot \text{share}$ | $X_i$ (`RPS`/rep) | $\rho_i$ | `replicas_peak` | `replicas_min` | $W_i$ (`s`) | In-flight $L_i = \lambda_i W_i$ | $T_{\text{cold},i}$ (`s`) | Headroom $\lambda_i \cdot T_{\text{cold},i}$ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `api-gateway` | `120.0 RPS` | `80.0` | `0.75` | $\lceil 120 / 60 \rceil = \mathbf{2}$ | `2` | `0.045` | **`5.40`** req | `3.0s` | `360` req |
| `preprocess-deskew` | `120.0 RPS` | `35.0` | `0.70` | $\lceil 120 / 24.5 \rceil = \mathbf{5}$ | `2` | `0.035` | **`4.20`** req | `5.0s` | `600` req |
| `vision-extractor-gpu` | `120.0 RPS` | `60.0` | `0.70` | $\lceil 120 / 42.0 \rceil = \mathbf{3}$ | `1` | `0.080` | **`9.60`** req | `15.0s` *(0.22s model)* | **`1,800` req** *(26.1 req lúc nạp model)* |
| `llm-fallback-verifier` | `6.0 RPS` *(5%)* | `5.0` | `0.75` | $\lceil 6.0 / 3.75 \rceil = \mathbf{2}$ | `1` | `0.350` | **`2.10`** req | `35.0s` | **`210` req** |

- **Giải thích Cold Start tầng GPU:** Riêng bước `build_model + load_state_dict + warmup batch` ở S1 chỉ tốn **`T_cold_s = 0.218s`** (`26.1` request đến trong lúc warmup), nhưng trên Kubernetes một pod GPU mới cần kéo layer container cached (`~8s`) + khởi tạo CUDA runtime/context (`~6.8s`) + nạp model (`0.22s`) = **`15.0s`**. Trong 15s đó có tới `120 × 15 = 1,800` request mới tràn vào! Nhờ giữ $\rho = 0.70$, mỗi replica đang chạy sẵn còn dư `60 × (1 - 0.70) = 18 RPS` công suất dự phòng để hấp thụ bớt sóng tải trong lúc đợi KEDA bật replica tiếp theo.

### 3.3. Tính toán VRAM cho tầng LLM (`Weights + KV Cache`) trên Tesla T4 (`15,360 MiB ≈ 15.0 GiB`)

Sử dụng mô hình **`Qwen2.5-7B-Instruct-AWQ` (4-bit AWQ, 28 lớp, GQA với 4 KV heads, `head_dim = 128`)**:
- **VRAM cho trọng số (`Weights`):** $7.6 \times 10^9 \text{ tham số} \times 0.55\text{ B/tham số (gồm scale/zero group-128)} \approx \mathbf{4.2\text{ GB}}$.
- **VRAM cho CUDA context & activation workspace:** $\approx \mathbf{1.8\text{ GB}}$.
- **VRAM còn lại cho PagedAttention KV Cache:** $15.0 - (4.2 + 1.8) = \mathbf{9.0\text{ GB}}$.
- **Dung lượng KV Cache mỗi request** (trung bình `250` token prompt OCR + `100` token JSON đầu ra = `350` token ở FP16):
  $$\text{KV/token} = 2 \times 28_{\text{layers}} \times 4_{\text{kv\_heads}} \times 128_{\text{dim}} \times 2\text{ B} = 57{,}344\text{ B} \approx 56\text{ KiB/token}$$
  $$\text{KV/request (350 tokens)} = 350 \times 57{,}344\text{ B} \approx \mathbf{20.1\text{ MB}}$$
- **Số chuỗi đồng thời tối đa trên 1 replica:** $\lfloor 9{,}000\text{ MB} / 20.1\text{ MB} \rfloor \approx \mathbf{447\text{ chuỗi}}$, dư sức phục vụ lượng đồng thời $L_4 = 2.1$ chuỗi ở đỉnh tải mà không bao giờ tràn VRAM (OOM).

---

## 4. Kiến trúc Hệ thống & Tín hiệu Autoscaling

```mermaid
flowchart LR
  Client["5,000 Cửa hàng POS<br/>λ_peak = 120 RPS"] --> GW["Tier 1 · api-gateway<br/>Deployment (2 pods, async)<br/>Scale: concurrency"]
  GW -->|ghi ảnh gốc| S3[("Object Store<br/>S3 / MinIO")]
  GW -->|job metadata| Q1[["Redis Stream<br/>preprocess_jobs"]]
  Q1 --> PREP["Tier 2 · preprocess-deskew<br/>Deployment (2..5 pods, CPU)<br/>Scale: queue_depth · uint8 crops"]
  PREP -->|blake2b key + uint8| Q2[["Redis Stream<br/>receipt_vision_jobs"]]
  Q2 --> VIS["Tier 3 · vision-extractor-gpu<br/>InferenceService (1..3 × Tesla T4)<br/>FP16 + Batch≤64 · Scale: queue_depth"]
  VIS -- "95% conf ≥ 0.85<br/>(~160 ms E2E)" --> GW
  VIS -- "5% conf < 0.85<br/>(λ = 6 RPS)" --> LLM["Tier 4 · llm-fallback-verifier<br/>InferenceService (1..2 × Tesla T4)<br/>Qwen2.5-7B-AWQ vLLM · Scale: concurrency"]
  LLM -- "JSON hậu kiểm<br/>(~510 ms E2E)" --> GW
```

- **Loại tài nguyên Kubernetes & Tín hiệu Scale:**
  - `api-gateway` (`Deployment`): Scale theo **`concurrency`** (số kết nối HTTP đang mở). **Không dùng CPU** vì giống hệt thí nghiệm `policy_cpu` ở Phần ② (`p95_wait_s = 196s`), tiến trình async chờ mạng S3/Redis gần như không tốn CPU (~10–15%) ngay cả khi hàng trăm kết nối đang treo.
  - `preprocess-deskew` (`Deployment`) & `vision-extractor-gpu` (`InferenceService` / `Deployment` + KEDA): Scale theo **`queue_depth`** (`pendingEntriesCount` trên Redis Streams, kiểm mỗi `5s`, cửa sổ giữ ấm scale-down `45s` học trực tiếp từ `policy_queue` ở Phần ② đạt `p95_wait_s = 2.0s` và `0%` vi phạm SLO). Không dùng CPU/GPU-util thuần túy vì khi GPU đã chạm `95–100%` util thì nó bị chặn trần không phản ánh được hàng đợi đang dài thêm 50 hay 5,000 đơn.
  - `llm-fallback-verifier` (`InferenceService`): Scale theo **`concurrency`** (`vllm:num_requests_running + num_requests_waiting`) vì tốc độ tiêu thụ KV cache phụ thuộc trực tiếp số chuỗi đang giải mã song song.

---

## 5. Lựa chọn GPU, Chế độ Chia sẻ & Quản trị Quota Đa nhóm (Kueue)

- **Loại và số lượng GPU:** Dùng đồng nhất một pool **NVIDIA Tesla T4 (16 GB VRAM, Turing `sm_75`)**: tối thiểu **`2` GPU** ban đêm (`1` cho Vision + `1` cho LLM fallback), tối đa **`5` GPU** giờ cao điểm (`3` cho Vision + `2` cho LLM fallback), cộng `1` GPU danh định cho nhóm R&D tinh chỉnh model (**tổng cụm 6× Tesla T4**).
- **Vì sao chọn `dedicated` (1 GPU nguyên chiếc / replica) thay vì MIG, Time-slicing hay MPS?**
  - **MIG:** Kiến trúc Turing (`sm_75`) trên Tesla T4 **không hỗ trợ phần cứng MIG** (MIG chỉ có từ Ampere A100/A30/H100 trở lên).
  - **Time-slicing:** Chuyển ngữ cảnh toàn bộ GPU theo lát thời gian gây jitter độ trễ hàng chục ms và không cô lập bộ nhớ VRAM (nếu vLLM cấp phát 90% VRAM cho PagedAttention sẽ làm OOM tiến trình Vision chạy chung).
  - **MPS:** Hợp lý khi nhiều tiến trình nhỏ cố định, nhưng một replica `vision-extractor-gpu` ở đỉnh tải đã khai thác `70%` SM của T4 ở `batch=64`, nên cấp phát **`dedicated` (`nvidia.com/gpu: 1`)** vừa đơn giản hóa cô lập lỗi, vừa giữ độ trễ `p95 = 3.17 ms` ổn định.
- **Chia sẻ hạn ngạch đa nhóm bằng Kueue (`03-kueue-gpu-quotas.yaml`):**
  - Hai nhóm `serving-prod-cq` (nominal quota `3` T4 cho cụm Vision chính, được mượn thêm `borrowingLimit: 1`) và `ml-training-cq` (nhóm huấn luyện lại model hàng đêm từ dữ liệu hóa đơn lỗi, nominal `1` T4, `borrowingLimit: 2`) nằm chung `cohort: shared-gpu-pool`.
  - Ban đêm khi tải bán lẻ thấp (`1` T4 serving), nhóm Training tự động mượn các T4 nhàn rỗi để fine-tune; khi giờ cao điểm trưa/tối đến, `serving-prod-cq` có `reclaimWithinCohort: Any` lập tức thu hồi (preempt) GPU từ job training về phục vụ khách hàng thực.

---

## 6. Manifest Triển khai (`submission/s3/manifests/`)

Ba file YAML hợp lệ (kiểm chứng bằng `python run.py s3 check`) đặt tại [`submission/s3/manifests/`](manifests/):
1. [`01-vision-extractor-deployment.yaml`](manifests/01-vision-extractor-deployment.yaml): `Deployment` và `Service` cho tầng quan trọng nhất `vision-extractor-gpu`, yêu cầu số nguyên `nvidia.com/gpu: 1`, cấu hình `startupProbe` và `readinessProbe` (`/health/ready`) chỉ báo Ready **sau khi** nạp xong trọng số FP16 và chạy xong 1 batch warmup (`T_cold_s = 0.22s`), kèm `preStop` sleep 5s để rút kết nối êm.
2. [`02-keda-queue-scaledobject.yaml`](manifests/02-keda-queue-scaledobject.yaml): KEDA `ScaledObject` scale từ `1 → 3` replica dựa trên độ dài hàng đợi Redis Stream `receipt_vision_jobs` (`pendingEntriesCount: "25"`, chu kỳ `5s`, cửa sổ chống co giật scale-down `45s`) và `PodDisruptionBudget` giữ `minAvailable: 1`.
3. [`03-kueue-gpu-quotas.yaml`](manifests/03-kueue-gpu-quotas.yaml): `ResourceFlavor`, hai `ClusterQueue` (`serving-prod-cq`, `ml-training-cq`) và `LocalQueue` quản lý mượn/thu hồi GPU Tesla T4 theo `cohort`.

---

## 7. Khi Hệ thống Hỏng (4 Kịch bản Đặc thù của VietReceipt-AI)

1. **Bão hóa đơn mờ/nhàu làm tràn tầng LLM Fallback (`5% → 35%`):**
   - *Hiện tượng:* Mưa ẩm hoặc giấy in nhiệt kém ở một chuỗi siêu thị làm tỷ lệ `confidence < 0.85` vọt từ `5%` (`6 RPS`) lên `35%` (`42 RPS`), vượt 5.6× sức chứa của 2 replica `llm-fallback-verifier` và làm đầy KV cache.
   - *Phát hiện:* Cảnh báo Prometheus khi `vietreceipt_ocr_low_conf_ratio > 0.12` liên tục 2 phút hoặc `vllm:gpu_cache_usage_perc > 0.85`.
   - *Phản ứng:* Circuit-breaker tự động hạ ngưỡng gọi LLM trực tuyến xuống `confidence < 0.65`, trả kết quả OCR nhanh kèm cờ `status: provisional` cho dải `0.65–0.85` đồng thời đẩy vào stream hậu kiểm nền, và mượn khẩn cấp `1` GPU từ `ml-training-cq` qua Kueue.
2. **Đột biến chốt thuế cuối tháng gấp 3× đỉnh thiết kế (`360 RPS`) nhanh hơn `T_cold = 15s`:**
   - *Hiện tượng:* Kế toán hàng nghìn hộ kinh doanh upload dồn toàn bộ hóa đơn tháng trong 10 phút; trong `15s` chờ pod GPU mới lên, có tới `360 × 15 = 5,400` ảnh dồn ứ.
   - *Phát hiện:* `redis_stream_pending_entries{stream="receipt_vision_jobs"} > 200` hoặc độ trễ chờ ước tính vượt `250 ms`.
   - *Phản ứng:* Tầng `api-gateway` kích hoạt phân làn ưu tiên (load shedding theo ngữ cảnh): giữ luồng đồng bộ `< 600 ms` cho thu ngân tại quầy (`X-Client-Mode: pos-checkout`) và chuyển mọi request upload lô kế toán sang `HTTP 202 Accepted` + callback bất đồng bộ.
3. **Ứng dụng di động gửi ảnh gốc 12 MP (HEIC/PNG chưa nén) gây nghẽn RAM & băng thông:**
   - *Hiện tượng:* Bản cập nhật app lỗi bỏ qua bước nén ảnh phía client, đẩy file `6–10 MB`/ảnh làm `preprocess-deskew` tăng vọt bộ nhớ giải mã.
   - *Phát hiện:* `ingress_payload_bytes_p95 > 1.5MB` hoặc `container_memory_working_set_bytes` của `preprocess-deskew` vượt `80%` giới hạn.
   - *Phản ứng:* Gateway chặn sớm các payload `> 4 MB` (`HTTP 413`), kích hoạt chế độ giải mã giảm bậc DCT `1/4` ngay trong `libjpeg-turbo` (giảm 16× RAM giải mã) và luôn truyền vùng cắt giữa các tầng ở dạng `uint8` nén nhẹ.
4. **Tràn số học FP16 (`NaN` / `Inf` logits) trên ảnh hóa đơn đảo màu tương phản cực đoan:**
   - *Hiện tượng:* Sau khi cập nhật trọng số mới, một số ảnh chụp dưới đèn neon chói gây tràn dải động `float16` (`±65,504`) ở lớp tích chập sâu, trả về `NaN`.
   - *Phát hiện:* Bộ đếm `vision_extractor_nan_output_total > 0` hoặc độ lệch KL phân phối lớp dự đoán tăng đột biến so với trung bình trượt 7 ngày.
   - *Phản ứng:* Worker tự động bắt ngoại lệ `torch.isnan(logits).any()`, chạy lại riêng batch đó ở chế độ an toàn `FP32` (`autocast(enabled=False)`), lưu hash mẫu lỗi vào bucket cách ly để kiểm thử hồi quy, và Argo Rollouts tự động dừng/rollback bản canary.

---

## 8. Chi phí Vận hành, So sánh Hai Phương án & Điểm Hòa vốn

### 8.1. Chi phí phương án chính (Phương án A — Cụm Kubernetes Autoscale Tesla T4 theo Queue)

Đơn giá tham chiếu đám mây (AWS `g4dn.xlarge` on-demand có 1× Tesla T4): **`$0.526 / GPU-giờ`**.
- **Mức tối thiểu (`replicas_min = 1 Vision + 1 LLM = 2 GPU` suốt 24h):**
  $$\text{GPU-hours/day}_{\min} = 2 \times 24 = \mathbf{48\text{ GPU-giờ/ngày}} \implies 48 \times \$0.526 = \mathbf{\$25.25/\text{ngày}}$$
- **Mức thực tế có Autoscaling theo lịch tải ngày** (`6h` cao điểm × `5 GPU` + `10h` trung bình × `3 GPU` + `8h` đêm × `2 GPU`; nếu ghim cứng đỉnh 24/24 là `5 × 24 = 120 GPU-giờ/ngày`):
  $$\text{GPU-hours/day}_{\text{peak-profile}} = (6 \times 5) + (10 \times 3) + (8 \times 2) = \mathbf{76\text{ GPU-giờ/ngày}} \implies 76 \times \$0.526 = \mathbf{\$39.98/\text{ngày}}$$
- **Cộng hạ tầng CPU (`api-gateway` + `preprocess-deskew` + Redis/S3 ≈ `$14.45/ngày`):** Tổng chi phí toàn hệ thống là **`$54.43 / ngày`** cho **`2,592,000` request/ngày**:
  $$\text{Chi phí / 1,000 request} = \frac{\$54.43}{2{,}592} = \mathbf{\$0.021 / 1{,}000\text{ request}} \quad (\text{riêng phần GPU chỉ } \$0.0154 / 1{,}000\text{ request})$$

### 8.2. Phương án rẻ hơn (Phương án B — Spot GPU + Gộp chung Vision & INT4-LLM trên 1 T4 duy nhất bằng ONNX Runtime + Scale-to-Zero tầng LLM) & Điểm hòa vốn

- **Thiết kế Phương án B:** Dùng máy **Spot Tesla T4** (`~$0.16 / GPU-giờ`, rẻ hơn `70%`), xuất mô hình Vision sang **ONNX Runtime / TensorRT INT8** để giảm một nửa tải GPU (`chỉ cần 1–2 GPU ở đỉnh`) và chuyển hoàn toàn `5%` hóa đơn khó sang xử lý **bất đồng bộ theo lô mỗi 5 phút** (cho phép `replicas_min = 0` đối với tầng LLM), kéo tổng chi phí xuống chỉ còn **`~$16.80 / ngày` (`$0.0065 / 1,000 request` — tiết kiệm 69%)**.
- **Cái giá phải trả (Đánh đổi):**
  1. `5%` hóa đơn mờ không còn trả kết quả tức thì dưới `600 ms` tại quầy thu ngân mà phải chờ `35s` cold start (hoặc chờ lô 5 phút).
  2. Máy Spot có nguy cơ bị thu hồi với thông báo trước chỉ 2 phút, gây biến động độ trễ `p99` nếu hai node bị thu hồi trùng giờ cao điểm.
- **Điểm hòa vốn (Break-even analysis) giữa Serverless GPU theo request / Spot so với Cụm K8s giữ ấm (`replicas_min = 2`):**
  - Nếu so với thuê API Vision/VLM thương mại bên ngoài (giá thị trường trung bình `~$0.15 / 1,000 ảnh hóa đơn`), cụm tự vận hành tốn chi phí nền tối thiểu ~`$39.70/ngày` (`48 GPU-h × $0.526 + $14.45 CPU`). Điểm hòa vốn nằm ở sản lượng:
    $$N_{\text{break-even}} = \frac{\$39.70}{\$0.15 / 1{,}000} \approx \mathbf{265{,}000\text{ request/ngày}} \quad (\approx 510\text{ cửa hàng})$$
  - Ở quy mô **50 cửa hàng đầu tiên** (`25,920` req/ngày `< 265,000`), gọi API serverless trả theo lượt rẻ hơn gần `10×` (`~$3.89/ngày`); nhưng khi mở rộng **100× lên 5,000 cửa hàng** (`2,592,000` req/ngày `> 265,000` gấp gần `10×`), tự vận hành cụm Tesla T4 autoscale theo hàng đợi (`$54.43/ngày` so với `$388.80/ngày` API ngoài) **tiết kiệm được `$334/ngày` (`~$10,000/tháng`)** và kiểm soát hoàn toàn SLO `600 ms`.
