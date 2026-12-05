"""Run all compression configurations and write measured metrics to results.json.

Configurations:
  1. Baseline                     (FP32 teacher)
  2. Pruned                       (magnitude pruning)
  3. Quantized                    (INT8 dynamic)
  4. Distilled                    (small student via KD)
  5. Prune -> Quantize
  6. Prune -> Quantize -> Distill (full ordered pipeline)
"""

import argparse
import json
import os
from functools import partial

import torch

from compress import apply_dynamic_quantization, apply_magnitude_pruning
from data import get_loaders
from evaluate import (accuracy, compressed_size_mb, count_parameters,
                      measure_latency, model_size_mb, total_parameters)
from models import StudentCNN, TeacherCNN
from train import train_distillation, train_supervised

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
PRUNE_AMOUNT = 0.5


def summarize(name, model, test_loader, latency_runs):
    """Collect the full metric set for one configuration."""
    acc = accuracy(model, test_loader)
    size = model_size_mb(model)
    csize = compressed_size_mb(model)
    nonzero = count_parameters(model)
    total = total_parameters(model)
    lat_mean, lat_std = measure_latency(model, runs=latency_runs)
    rec = {
        "name": name,
        "accuracy": round(acc, 2),
        "size_mb": round(size, 3),
        "compressed_size_mb": round(csize, 3),
        "nonzero_params": nonzero,
        "total_params": total,
        "sparsity": round(1.0 - nonzero / total, 3) if total else 0.0,
        "latency_ms": round(lat_mean, 3),
        "latency_std_ms": round(lat_std, 3),
    }
    print(f"  -> {name}: acc={acc:.2f}%  size={size:.3f}MB  comp={csize:.3f}MB  "
          f"nz_params={nonzero:,}  latency={lat_mean:.3f}ms")
    return rec


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--kd-epochs", type=int, default=15)
    parser.add_argument("--latency-runs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(max(1, os.cpu_count() // 2))
    os.makedirs(RESULTS_DIR, exist_ok=True)

    train_loader, test_loader = get_loaders()
    eval_fn = partial(accuracy, loader=test_loader)
    results = []

    teacher_ckpt = os.path.join(RESULTS_DIR, "teacher.pt")
    pruned_ckpt = os.path.join(RESULTS_DIR, "pruned.pt")

    # ---- 1. Baseline teacher (FP32) ----
    print("\n[1/6] Baseline teacher (FP32)...")
    teacher = TeacherCNN()
    if os.path.exists(teacher_ckpt):
        print("  loading cached teacher checkpoint")
        teacher.load_state_dict(torch.load(teacher_ckpt))
    else:
        train_supervised(teacher, train_loader, test_loader, epochs=args.epochs,
                         evaluate_fn=eval_fn, log_prefix="teacher")
        torch.save(teacher.state_dict(), teacher_ckpt)
    teacher.eval()
    results.append(summarize("Baseline (FP32)", teacher, test_loader, args.latency_runs))

    # ---- 2. Pruned ----
    print(f"\n[2/6] Magnitude pruning (amount={PRUNE_AMOUNT})...")
    if os.path.exists(pruned_ckpt):
        print("  loading cached pruned checkpoint")
        pruned = TeacherCNN()
        pruned.load_state_dict(torch.load(pruned_ckpt))
    else:
        pruned, sparsity = apply_magnitude_pruning(teacher, amount=PRUNE_AMOUNT)
        print(f"  achieved sparsity: {sparsity:.3f}; fine-tuning...")
        train_supervised(pruned, train_loader, test_loader, epochs=max(3, args.epochs // 3),
                         lr=0.01, evaluate_fn=eval_fn, log_prefix="prune-ft")
        # Re-apply pruning mask after fine-tuning to restore exact zeros.
        pruned, sparsity = apply_magnitude_pruning(pruned, amount=PRUNE_AMOUNT)
        torch.save(pruned.state_dict(), pruned_ckpt)
    pruned.eval()
    results.append(summarize("Pruned", pruned, test_loader, args.latency_runs))

    # ---- 3. Quantized (INT8 dynamic) ----
    print("\n[3/6] INT8 dynamic quantization...")
    quantized = apply_dynamic_quantization(teacher)
    results.append(summarize("Quantized (INT8)", quantized, test_loader, args.latency_runs))

    # ---- 4. Distilled student ----
    print("\n[4/6] Knowledge distillation (small student)...")
    student_ckpt = os.path.join(RESULTS_DIR, "student.pt")
    student = StudentCNN()
    if os.path.exists(student_ckpt):
        print("  loading cached student checkpoint")
        student.load_state_dict(torch.load(student_ckpt))
    else:
        train_distillation(student, teacher, train_loader, test_loader, epochs=args.kd_epochs,
                           evaluate_fn=eval_fn, log_prefix="distill")
        torch.save(student.state_dict(), student_ckpt)
    student.eval()
    results.append(summarize("Distilled", student, test_loader, args.latency_runs))

    # ---- 5. Prune -> Quantize ----
    print("\n[5/6] Prune -> Quantize...")
    pq = apply_dynamic_quantization(pruned)
    results.append(summarize("Prune+Quant", pq, test_loader, args.latency_runs))

    # ---- 6. Prune -> Quantize -> Distill (full pipeline) ----
    print("\n[6/6] Prune -> Quantize -> Distill (full pipeline)...")
    # Distill a student from the pruned (fine-tuned) teacher, then prune+quantize it.
    student2_ckpt = os.path.join(RESULTS_DIR, "student_pipeline.pt")
    student2 = StudentCNN()
    if os.path.exists(student2_ckpt):
        print("  loading cached pipeline-student checkpoint")
        student2.load_state_dict(torch.load(student2_ckpt))
    else:
        train_distillation(student2, pruned, train_loader, test_loader, epochs=args.kd_epochs,
                           evaluate_fn=eval_fn, log_prefix="pipeline")
        torch.save(student2.state_dict(), student2_ckpt)
    student2_pruned, _ = apply_magnitude_pruning(student2, amount=PRUNE_AMOUNT)
    pipeline = apply_dynamic_quantization(student2_pruned)
    results.append(summarize("Prune+Quant+Distill", pipeline, test_loader, args.latency_runs))

    # ---- Write results ----
    out = {
        "meta": {
            "dataset": "CIFAR-10",
            "epochs": args.epochs,
            "kd_epochs": args.kd_epochs,
            "prune_amount": PRUNE_AMOUNT,
            "latency_runs": args.latency_runs,
            "device": "cpu",
            "torch_threads": torch.get_num_threads(),
        },
        "results": results,
    }
    out_path = os.path.join(RESULTS_DIR, "results.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
