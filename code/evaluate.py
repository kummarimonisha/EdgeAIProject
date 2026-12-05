"""Evaluation metrics: accuracy, model size, parameter count, inference latency."""

import os
import tempfile
import time

import torch
import torch.nn as nn


@torch.no_grad()
def accuracy(model, loader, device="cpu") -> float:
    """Top-1 classification accuracy (%) over a data loader."""
    model.to(device).eval()
    correct, total = 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        preds = model(images).argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    return 100.0 * correct / total


def model_size_mb(model) -> float:
    """On-disk size (MB) of the serialized model state."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pt") as f:
        path = f.name
    try:
        torch.save(model.state_dict(), path)
        size = os.path.getsize(path) / (1024 * 1024)
    finally:
        os.remove(path)
    return size


def compressed_size_mb(model) -> float:
    """Theoretical compressed on-disk size (MB).

    Dense serialization stores pruned zeros as full floats, which hides the
    benefit of sparsity. This metric estimates the footprint an edge deployment
    would actually ship: non-zero values counted at their real dtype width
    (INT8 weights at 1 byte, FP32 at 4 bytes), summed over the state dict.
    """
    bytes_total = 0.0
    for tensor in model.state_dict().values():
        if not hasattr(tensor, "numel"):
            continue
        dtype = str(tensor.dtype)
        if "qint8" in dtype or "int8" in dtype or "quint8" in dtype:
            bytes_per = 1
        elif "float16" in dtype or "half" in dtype:
            bytes_per = 2
        elif "int32" in dtype or "float32" in dtype or "float" in dtype:
            bytes_per = 4
        else:
            bytes_per = 4
        try:
            nz = int((tensor != 0).sum().item())
        except Exception:
            nz = tensor.numel()
        bytes_total += nz * bytes_per
    return bytes_total / (1024 * 1024)


def count_parameters(model) -> int:
    """Number of non-zero parameters (reflects effective size after pruning)."""
    nonzero = 0
    for p in model.parameters():
        nonzero += int((p != 0).sum().item())
    return nonzero


def total_parameters(model) -> int:
    return sum(p.numel() for p in model.parameters())


@torch.no_grad()
def measure_latency(model, input_shape=(1, 3, 32, 32), device="cpu",
                    warmup=10, runs=100) -> tuple:
    """Mean and std per-inference latency in milliseconds (batch size 1).

    Uses a single-threaded-equivalent workload with batch size 1, the realistic
    scenario for streaming on-device inference. Returns (mean_ms, std_ms).
    """
    model.to(device).eval()
    x = torch.randn(*input_shape, device=device)

    for _ in range(warmup):
        model(x)

    times = []
    for _ in range(runs):
        start = time.perf_counter()
        model(x)
        times.append((time.perf_counter() - start) * 1000.0)

    t = torch.tensor(times)
    return float(t.mean()), float(t.std())
