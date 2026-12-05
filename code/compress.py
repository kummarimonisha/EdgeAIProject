"""Compression utilities: magnitude pruning and INT8 dynamic quantization."""

import copy

import torch
import torch.nn as nn
import torch.nn.utils.prune as prune


def apply_magnitude_pruning(model, amount: float = 0.5):
    """Apply global unstructured L1 magnitude pruning to all Conv2d and Linear weights.

    `amount` is the fraction of weights (globally) set to zero. Pruning masks are
    made permanent so the resulting zeros persist and count toward sparsity.
    Returns (pruned_model, achieved_sparsity).
    """
    model = copy.deepcopy(model)
    params_to_prune = [
        (m, "weight") for m in model.modules()
        if isinstance(m, (nn.Conv2d, nn.Linear))
    ]
    prune.global_unstructured(
        params_to_prune, pruning_method=prune.L1Unstructured, amount=amount
    )
    # Make pruning permanent (remove reparametrization, keep the zeros).
    for module, name in params_to_prune:
        prune.remove(module, name)

    sparsity = _global_sparsity(model)
    return model, sparsity


def _global_sparsity(model) -> float:
    """Fraction of zero-valued weights across prunable layers."""
    zeros, total = 0, 0
    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            w = m.weight.detach()
            zeros += (w == 0).sum().item()
            total += w.numel()
    return zeros / total if total else 0.0


def apply_dynamic_quantization(model):
    """Apply INT8 dynamic quantization to Linear layers (CPU).

    Dynamic quantization is the portable, CPU-friendly path in PyTorch: Linear
    weights are stored as INT8 and activations are quantized on the fly at
    inference. This is the standard "edge deployment" quantization for models
    dominated by fully-connected compute and runs without special hardware.
    Returns a quantized copy of the model.
    """
    model = copy.deepcopy(model).cpu().eval()
    quantized = torch.quantization.quantize_dynamic(
        model, {nn.Linear}, dtype=torch.qint8
    )
    return quantized
