# S1 · Nhật ký tối ưu pipeline GPU (`lab/s1/pipeline.py`)

## Bảng tổng hợp số đo (`results/s1/bench_*.json`)

| Tag | `pipeline_sha` | Train (`img/s`) | Train speed-up | `loss_tail_mean` | Infer (`img/s`) | Infer speed-up | `p50` (`ms`) | `p95` (`ms`) | `cold` (`s`) | `agreement` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline` | `39106c29a962b173` | 676.0 | 1.00× | 1.8959 | 1,762.9 | 1.00× | 3.47 | 3.85 | 0.215 | 1.0000 |
| `workers8` | `11c41c33139d9ed7` | 779.2 | 1.15× | 1.8433 | 1,121.1 | 0.64× | 7.72 | 12.67 | 0.383 | 1.0000 |
| `gpu_prep` | `1ccfb4838f46390c` | 1,108.0 | 1.64× | 1.8976 | 4,399.5 | 2.50× | 3.44 | 3.76 | 0.182 | 0.9965 |
| `batch_nosync` | `57892eaa5400c244` | 2,357.2 | 3.49× | 1.6055 | 10,749.4 | 6.10× | 5.53 | 5.67 | 0.286 | 0.9990 |
| `amp_fp16` | `308a06b4d30f9b23` | 3,196.1 | 4.73× | 1.6861 | 21,649.0 | 12.28× | 2.58 | 3.17 | 0.218 | 0.9975 |

---

## 0. Chẩn đoán baseline trước khi sửa (`profile_baseline_summary.json`)

- **Số đo profile:** Trung vị mỗi step train tốn `data_wait_ms = 6.09 ms` (chờ batch từ CPU) và `compute_ms = 17.61 ms` (chuyển dữ liệu + tính toán trên Tesla T4). Ở pha inference (`bench_baseline.json`), tổng thời gian xử lý 2,000 ảnh là `2000 / 1762.9 = 1.134s`, trong khi tổng thời gian GPU thực sự chạy 125 batch chỉ khoảng `125 × 3.47 ms = 0.434s`.
- **Nút thắt thấy trước khi sửa:** Pipeline bị nghẽn kép ở cả hai phía: (1) **Data & Transfer bottleneck** — luồng chính CPU (`NUM_WORKERS = 0`, trên máy ảo chỉ có `2 vCPU`) phải gọi `PIL.Image.fromarray().resize(64, 64)` tuần tự cho từng ảnh rồi đẩy tensor `float32` kích thước `64×64×3` (`49,152 B`/ảnh) qua PCIe làm GPU ngồi chờ hơn 60% thời gian wall-clock khi inference và 26% mỗi step khi train; (2) **Compute & Sync bottleneck** — `batch = 16` quá nhỏ trên GPU 15 GB VRAM khiến phải phóng 625 lượt kernel FP32 nhỏ lẻ mỗi epoch chưa khai thác Tensor Cores, cộng thêm `loss.item()` ở mọi step buộc CPU đồng bộ chờ GPU liên tục.

---

## 1. Lượt 1 (`workers8`) — Thay đổi KHÔNG giúp ích (`0.64×` inference)

- **Nút thắt nhắm tới:** Thời gian chờ dữ liệu `data_wait_ms = 6.09 ms`/step khi `NUM_WORKERS = 0`.
- **Mình đổi gì:** Chỉ đổi `NUM_WORKERS` từ `0` → `8` (giữ nguyên `PIL.Image.resize` trong `Dataset.__getitem__` và `batch = 16`).
- **Số trước → sau (`baseline` → `workers8`):** Train chỉ nhích nhẹ `676.0 → 779.2 img/s` (`1.15×`), trong khi Infer **tụt mạnh từ `1,762.9 → 1,121.1 img/s` (`0.64×`, chậm đi 36%)**, độ trễ `p95` tăng vọt từ `3.85 ms → 12.67 ms`, và `cold_start_s` tăng gần gấp đôi `0.215s → 0.383s` (`agreement = 1.0000`).
- **Vì sao không giúp ích:** Máy ảo Colab chỉ có **`cpu_count = 2` vCPU** (`results/env.json`). Việc khởi tạo 8 tiến trình DataLoader worker trên 2 nhân vật lý gây over-subscription nặng: 8 tiến trình tranh chấp lịch CPU (context-switching), tốn chi phí khởi tạo tiến trình ở đầu mỗi lượt lặp (`cold_start_s` tăng lên `0.383s`) và chi phí serialize/IPC qua hàng đợi shared memory cho 125 batch nhỏ chỉ có 2,000 ảnh test lớn hơn nhiều so với lợi ích song song hóa trên 2 vCPU.

---

## 2. Lượt 2 (`gpu_prep`) — Chuyển tiền xử lý sang GPU & truyền `uint8` qua PCIe

- **Nút thắt nhắm tới:** CPU phải biến đổi PIL từng ảnh một và truyền `float32` `64×64×3` (`49,152 B`/ảnh) qua PCIe.
- **Mình đổi gì:** Quay về `NUM_WORKERS = 0`, `batch = 16`, nhưng nạp sẵn mảng gốc `uint8` `(N, 3, 32, 32)` vào `pin_memory()` để cắt lát trực tiếp theo batch (`3,072 B`/ảnh — giảm **16×** băng thông PCIe), sau đó chuyển lên GPU bằng `non_blocking=True` rồi mới thực hiện `F.interpolate(..., size=(64, 64), mode="bilinear", align_corners=False)` và chuẩn hóa `MEAN/STD` ngay trên GPU.
- **Số trước → sau (`baseline` → `gpu_prep`):** Train tăng từ `676.0 → 1,108.0 img/s` (`1.64×`, `loss_tail_mean = 1.8976`); Infer tăng vọt từ `1,762.9 → 4,399.5 img/s` (`2.50×`), `p95 = 3.76 ms`, `cold = 0.182s`, `agreement = 0.9965` (`≥ 0.98`).
- **Vì sao hiệu quả:** Loại bỏ hoàn toàn vòng lặp Python/PIL tuần tự trên 2 vCPU yếu và giảm 16 lần dung lượng copy CPU→GPU, biến phép nội suy song tuyến tính thành một CUDA kernel song song chạy chỉ mất vài chục micro-giây cho cả batch.

---

## 3. Lượt 3 (`batch_nosync`) — Tăng batch (`16 → 64`) và bỏ đồng bộ `.item()` mỗi step

- **Nút thắt nhắm tới:** `compute_ms = 17.61 ms` với `batch = 16` phải gọi 625 step nhỏ lẻ chưa lấp đầy các SM của Tesla T4, đồng thời `loss.item()` mỗi step ép đồng bộ `cudaStreamSynchronize` và `opt.zero_grad()` tốn băng thông ghi 0.
- **Mình đổi gì:** Tăng `BATCH_SIZE = 64` và `INFER_BATCH = 64`, đổi sang `opt.zero_grad(set_to_none=True)`, và lưu `loss.detach()` trên GPU trong suốt epoch rồi mới `.cpu().tolist()` một lần duy nhất khi kết thúc epoch.
- **Số trước → sau (`gpu_prep` → `batch_nosync`):** Train tăng gấp đôi từ `1,108.0 → 2,357.2 img/s` (`3.49×` so với baseline, `loss_tail_mean` giảm tốt hơn còn `1.6055` nhờ gradient ít nhiễu hơn ở batch 64); Infer tăng từ `4,399.5 → 10,749.4 img/s` (`6.10×` so với baseline), `p95` mỗi batch thay đổi từ `3.76 → 5.67 ms`, `agreement = 0.9990`.
- **Vì sao hiệu quả (và quan hệ throughput vs `p95`):** Gom 64 ảnh mỗi lần giảm 4× số lần launch kernel và tăng cường độ tính toán trên mỗi byte đọc trọng số ResNet-18, còn bỏ `.item()` giúp CPU nạp trước hàng đợi lệnh CUDA không bị khựng. Đáng chú ý, dù một batch lớn hơn làm `p95` của cả batch tăng nhẹ (`3.76 → 5.67 ms`, tức tăng `1.51×`), mỗi batch xử lý nhiều gấp `4×` số ảnh nên thông lượng tổng tăng gấp `2.44×` (và vẫn thấp hơn rất xa ngưỡng SLO hàng chục–trăm ms).

---

## 4. Lượt 4 (`amp_fp16`) — FP16 Tensor Cores + `channels_last` (Export sang `results/s1.json`)

- **Nút thắt nhắm tới:** Các phép tích chập `Conv2d` của ResNet-18 vẫn đang thực thi FP32 trên CUDA cores thường (`8.1 TFLOPS` đỉnh), bỏ phí cụm **FP16 Tensor Cores** (`65 TFLOPS` đỉnh) trên kiến trúc Turing `sm_75` của Tesla T4.
- **Mình đổi gì:** Bật `torch.amp.autocast(device_type="cuda", dtype=torch.float16)` kết hợp `GradScaler` khi train; chuyển model và batch đầu vào sang `float16` cùng bố cục bộ nhớ `torch.channels_last` (NHWC) cho cả train và inference (`@torch.inference_mode()`).
- **Số trước → sau (`batch_nosync` → `amp_fp16`):** Train tăng từ `2,357.2 → 3,196.1 img/s` (**`4.73×`** so với baseline, vượt xa ngưỡng `1.8×`, `loss_tail_mean = 1.6861 ≤ 2.180`); Infer tăng gấp đôi từ `10,749.4 → 21,649.0 img/s` (**`12.28×`** so với baseline, vượt xa ngưỡng `3.0×`), `p50 = 2.58 ms`, `p95 = 3.17 ms` (nhanh hơn cả batch 16 FP32 của baseline!), `T_cold_s = 0.218s`, `agreement = 0.9975`.
- **Vì sao hiệu quả & lý do chọn export:** FP16 giảm một nửa băng thông bộ nhớ VRAM cho activation/weight đồng thời kết hợp `channels_last` giúp cuDNN kích hoạt trực tiếp các kernel NHWC Tensor Core trên T4. Tag `amp_fp16` được chọn xuất ra `results/s1.json` vì vừa đạt tốc độ suy luận cao nhất (`21,649 img/s`, `p95 = 3.17 ms`), vừa giữ `T_cold_s = 0.218s` cực nhỏ (tránh chi phí biên dịch hàng chục giây của `torch.compile` gây bất lợi khi scale worker mới ở Phần ② và ③).
