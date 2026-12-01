"""Section 1 · the pipeline you optimise.

Contract with the frozen benchmark (lab/s1/bench.py) — keep these names:
    build_model() -> nn.Module
    make_optimizer(model) -> torch.optim.Optimizer
    train_loader() / infer_loader() -> iterable of (x, y)   x: uint8 or float, any layout
    train_one_epoch(model, opt, loader, device) -> list[float]  (per-step losses)
    prepare_for_inference(model, device) -> nn.Module
    infer_step(model, x_on_device) -> logits   (x already moved by the bench)
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
import torchvision

from lab.common import DATA

IMAGE_SIZE = 64
BATCH_SIZE = 64
INFER_BATCH = 64
NUM_WORKERS = 0
MEAN, STD = (0.491, 0.482, 0.447), (0.247, 0.243, 0.262)
_STATS: dict[tuple[torch.device, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}


def _preprocess_batch(x: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    key = (x.device, dtype)
    if key not in _STATS:
        m = torch.tensor(MEAN, device=x.device, dtype=dtype).view(1, 3, 1, 1)
        s = torch.tensor(STD, device=x.device, dtype=dtype).view(1, 3, 1, 1)
        _STATS[key] = (m, s)
    mean, std = _STATS[key]
    xf = x.to(dtype=dtype).mul_(1.0 / 255.0)
    xf = F.interpolate(xf, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False)
    return xf.sub_(mean).div_(std)


class FastParcelLoader:
    """Slices pre-loaded uint8 (N, 3, 32, 32) tensors directly without per-item PIL overhead."""

    def __init__(self, split: str, batch_size: int, shuffle: bool):
        d = np.load(DATA / "cifar10k.npz")
        x = torch.from_numpy(d[f"x_{split}"]).permute(0, 3, 1, 2).contiguous()
        y = torch.from_numpy(d[f"y_{split}"]).long().contiguous()
        if torch.cuda.is_available():
            x = x.pin_memory()
            y = y.pin_memory()
        self.x, self.y = x, y
        self.dataset = torch.utils.data.TensorDataset(x, y)
        self.batch_size = batch_size
        self.shuffle = shuffle

    def __len__(self) -> int:
        return (len(self.y) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        n = len(self.y)
        if self.shuffle:
            perm = torch.randperm(n)
            xs, ys = self.x[perm], self.y[perm]
            if torch.cuda.is_available():
                xs, ys = xs.pin_memory(), ys.pin_memory()
        else:
            xs, ys = self.x, self.y
        bs = self.batch_size
        for i in range(0, n, bs):
            yield xs[i : i + bs], ys[i : i + bs]


def build_model() -> torch.nn.Module:
    return torchvision.models.resnet18(num_classes=10)


def make_optimizer(model):
    return torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9, weight_decay=5e-4)


def train_loader():
    return FastParcelLoader("train", batch_size=BATCH_SIZE, shuffle=True)


def infer_loader():
    return FastParcelLoader("test", batch_size=INFER_BATCH, shuffle=False)


def train_one_epoch(model, opt, loader, device) -> list[float]:
    use_amp = device.type == "cuda"
    if use_amp:
        model.to(memory_format=torch.channels_last)
    model.train()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    loss_buf = []
    for x, y in loader:
        x = _preprocess_batch(x.to(device, non_blocking=True))
        if use_amp:
            x = x.contiguous(memory_format=torch.channels_last)
        y = y.to(device, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            loss = F.cross_entropy(model(x), y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        loss_buf.append(loss.detach().float())
    return [float(v) for v in torch.stack(loss_buf).cpu().tolist()]


def prepare_for_inference(model, device):
    model = model.to(device).eval()
    if device.type == "cuda":
        model = model.to(dtype=torch.float16, memory_format=torch.channels_last)
    return model


@torch.inference_mode()
def infer_step(model, x):
    use_fp16 = x.device.type == "cuda"
    xb = _preprocess_batch(x, dtype=torch.float16 if use_fp16 else torch.float32)
    if use_fp16:
        xb = xb.contiguous(memory_format=torch.channels_last)
    return model(xb)
