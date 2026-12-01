# S1 · GPU Stack (`results/env.json`)

## 1. Chuỗi phần cứng → framework trên môi trường đo

```text
[Phần cứng]     Tesla T4 · 15360 MiB VRAM · Compute Capability 7.5 (sm_75, kiến trúc Turing, có FP16 Tensor Cores)
                Host: x86_64 · 2 vCPU · Linux 6.6.159+
       │
       ▼
[Kernel Driver] NVIDIA Driver 580.82.07 (cung cấp CUDA Driver API / libcuda.so.1 ở tầng hệ điều hành)
       │
       ▼
[Runtime & Lib] CUDA Runtime 13.0 (libcudart đi kèm wheel) + cuDNN 92800 (v9.28.0, thư viện primitive tích chập/DNN)
       │
       ▼
[Framework]     PyTorch 2.14.1+cu130 · Python 3.13.16 (`cuda_available: true`)
```

## 2. Câu hỏi 1 — Wheel PyTorch build cho CUDA mới hơn mức driver hỗ trợ

> Đề bài: *Một wheel PyTorch build cho CUDA mới hơn mức driver hỗ trợ sẽ báo lỗi gì, và lỗi đó nằm ở tầng nào?*

- **Tầng xảy ra lỗi:** Lỗi nằm ở **ranh giới giao tiếp giữa CUDA Runtime (`libcudart` đóng gói trong wheel PyTorch) và NVIDIA Kernel Driver (`libcuda.so` trên máy chủ)**.
- **Thông báo lỗi và nguyên nhân:** Khi khởi tạo ngữ cảnh GPU (`torch.cuda.init()` hoặc chuyển tensor lên `.to("cuda")`), PyTorch sẽ ném lỗi `RuntimeError: The NVIDIA driver on your system is too old (found version ...)` hoặc `CUDA driver version is insufficient for CUDA runtime version` (và `torch.cuda.is_available()` trả về `False`). Nguyên nhân là CUDA Driver API đảm bảo tính tương thích ngược (driver mới chạy được runtime cũ), nhưng driver cũ không có các entry point/ABI mà bản CUDA Runtime mới hơn yêu cầu (trừ khi hệ thống cài gói CUDA Forward Compatibility riêng cho dòng GPU datacenter).

## 3. Câu hỏi 2 — Image chỉ build cho `sm_90` chạy trên GPU Tesla T4 (`sm_75`)

> Đề bài: *Một image chỉ build cho `sm_90` chạy trên GPU của bạn sẽ ra sao?*

- **Hiện tượng / lỗi khi chạy:** Quá trình import `torch` và kiểm tra `torch.cuda.is_available()` vẫn có thể báo có GPU, kèm cảnh báo kiến trúc không khớp (`UserWarning: Tesla T4 with CUDA capability sm_75 is not compatible with the current PyTorch installation`). Ngay khi thực thi phép toán đầu tiên trên GPU (launch CUDA kernel), chương trình dừng với lỗi: `RuntimeError: CUDA error: no kernel image is available for execution on the device` (ở tầng nạp và thực thi mã máy GPU SASS/PTX).
- **Nguyên nhân kiến trúc (`sm_90` vs `sm_75`):** `sm_90` là mã kiến trúc của thế hệ **NVIDIA Hopper** (ví dụ H100), còn GPU đang dùng là **Tesla T4** thuộc thế hệ **Turing (`sm_75`, `capability: [7, 5]`)**. Mã nhị phân SASS biên dịch cho `sm_90` chứa các tập lệnh phần cứng mới (như TMA, WGMMA) không tồn tại trên silicon `sm_75`, và mã trung gian PTX của `sm_90` cũng chỉ hỗ trợ biên dịch JIT tiến lên thế hệ mới hơn chứ không thể dịch ngược lùi về `sm_75`.
