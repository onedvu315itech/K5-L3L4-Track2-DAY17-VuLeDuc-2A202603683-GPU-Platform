# S1 · GPU Stack (`results/env.json`)

## 1. Chuỗi phần cứng → framework trên môi trường đo

```text
[Phần cứng]     Tesla T4 · 15360 MiB VRAM · Compute Capability 7.5 (sm_75, Turing)
                Host: x86_64 · 2 vCPU · Linux 6.6.159+
       │
       ▼
[Kernel Driver] NVIDIA Driver 580.82.07 (CUDA Driver API / libcuda.so)
       │
       ▼
[Runtime & Lib] CUDA Runtime 13.0 (libcudart) + cuDNN 92800 (v9.28.0)
       │
       ▼
[Framework]     PyTorch 2.14.1+cu130 · Python 3.13.16
```

## 2. Câu hỏi 1 — Wheel PyTorch build cho CUDA mới hơn mức driver hỗ trợ

> Đề bài: *Một wheel PyTorch build cho CUDA mới hơn mức driver hỗ trợ sẽ báo lỗi gì, và lỗi đó nằm ở tầng nào?*

- **Tầng xảy ra lỗi:** [TODO: Tự điền tầng giao tiếp nào giữa 4 tầng trên]
- **Thông báo lỗi và nguyên nhân:** [TODO: Tự giải thích ngắn gọn bằng lời của bạn (2–3 câu)]

## 3. Câu hỏi 2 — Image chỉ build cho `sm_90` chạy trên GPU Tesla T4 (`sm_75`)

> Đề bài: *Một image chỉ build cho `sm_90` chạy trên GPU của bạn sẽ ra sao?*

- **Hiện tượng / lỗi khi chạy:** [TODO: Tự điền lỗi xảy ra khi gọi kernel trên GPU]
- **Nguyên nhân kiến trúc (`sm_90` vs `sm_75`):** [TODO: Tự giải thích ngắn gọn bằng lời của bạn (2–3 câu)]
