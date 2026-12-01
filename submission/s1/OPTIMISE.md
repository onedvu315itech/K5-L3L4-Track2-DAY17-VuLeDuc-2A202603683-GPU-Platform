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

- **Số đo profile:** `data_wait_ms = 6.09 ms` / step vs `compute_ms = 17.61 ms` / step trên Tesla T4 (`2 vCPU`).
- **Nút thắt thấy trước khi sửa:** [TODO: Tự viết 2–3 câu giải thích nút thắt từ số đo profile và inference baseline]

---

## 1. Lượt 1 (`workers8`) — Thay đổi KHÔNG giúp ích (`0.64×` inference)

- **Nút thắt nhắm tới:** `data_wait_ms = 6.09 ms`/step khi `NUM_WORKERS = 0`.
- **Mình đổi gì:** Đổi `NUM_WORKERS` từ `0` → `8` (giữ nguyên `PIL.Image.resize` trên CPU, `batch = 16`).
- **Số trước → sau:** Train `676.0 → 779.2 img/s` (`1.15×`), nhưng Infer tụt từ `1,762.9 → 1,121.1 img/s` (`0.64×`), `p95` tăng vọt `3.85 → 12.67 ms`, `cold` tăng `0.215 → 0.383s`.
- **Vì sao không giúp ích:** [TODO: Tự giải thích 2–3 câu vì sao mở 8 worker trên máy ảo 2 vCPU lại phản tác dụng]

---

## 2. Lượt 2 (`gpu_prep`) — Chuyển tiền xử lý sang GPU & truyền `uint8` qua PCIe

- **Nút thắt nhắm tới:** Từng ảnh bị `PIL` resize tuần tự trên CPU và truyền `float32` `64×64×3` (`49,152 B`/ảnh) qua PCIe.
- **Mình đổi gì:** Giữ mảng `uint8` `32×32×3` (`3,072 B`/ảnh, nhỏ hơn 16×) trong pinned memory rồi resize bilinear (`F.interpolate`) + chuẩn hóa `MEAN/STD` theo batch trên GPU (giữ `batch = 16`, `NUM_WORKERS = 0`).
- **Số trước → sau (`baseline` → `gpu_prep`):** Train `676.0 → 1,108.0 img/s` (`1.64×`); Infer `1,762.9 → 4,399.5 img/s` (`2.50×`), `agreement = 0.9965`.
- **Vì sao hiệu quả:** [TODO: Tự giải thích 1–2 câu bằng lời của bạn]

---

## 3. Lượt 3 (`batch_nosync`) — Tăng batch (`16 → 64`) và bỏ đồng bộ `.item()` mỗi step

- **Nút thắt nhắm tới:** `compute_ms = 17.61 ms` với `batch = 16` phải gọi 625 lần các kernel nhỏ chưa lấp đầy GPU, cộng thêm `loss.item()` ép đồng bộ CPU–GPU ở mọi step.
- **Mình đổi gì:** Tăng `BATCH_SIZE = 64`, `INFER_BATCH = 64`, dùng `opt.zero_grad(set_to_none=True)` và giữ `loss.detach()` trên GPU đến cuối epoch mới chuyển về CPU một lần.
- **Số trước → sau (`gpu_prep` → `batch_nosync`):** Train `1,108.0 → 2,357.2 img/s` (`3.49×` baseline, `loss_tail_mean = 1.6055`); Infer `4,399.5 → 10,749.4 img/s` (`6.10×` baseline), `p95` mỗi batch `3.76 → 5.67 ms`, `agreement = 0.9990`.
- **Vì sao hiệu quả (và quan hệ throughput vs `p95`):** [TODO: Tự giải thích 2 câu — vì sao throughput tăng mạnh nhưng `p95` của một batch 64 ảnh cao hơn một chút so với batch 16 ảnh]

---

## 4. Lượt 4 (`amp_fp16`) — FP16 Tensor Cores + `channels_last` (Export sang `results/s1.json`)

- **Nút thắt nhắm tới:** Các lớp tích chập vẫn tính FP32 trên CUDA cores thay vì dùng FP16 Tensor Cores của kiến trúc Turing (`sm_75`).
- **Mình đổi gì:** Bật `torch.amp.autocast(dtype=torch.float16)` + `GradScaler` cho train, chuyển model & input sang `float16` kèm định dạng bộ nhớ `torch.channels_last` cho train và inference.
- **Số trước → sau (`batch_nosync` → `amp_fp16`):** Train `2,357.2 → 3,196.1 img/s` (`4.73×` baseline, `loss_tail_mean = 1.6861`); Infer `10,749.4 → 21,649.0 img/s` (`12.28×` baseline), `p50 = 2.58 ms`, `p95 = 3.17 ms`, `T_cold_s = 0.218s`, `agreement = 0.9975`.
- **Vì sao hiệu quả & lý do chọn export:** [TODO: Tự giải thích 2 câu — bao gồm lợi ích giữ `T_cold_s = 0.22s` thấp cho S2/S3]
