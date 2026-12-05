# Order Matters: Pruning, Quantization, and Knowledge Distillation for Efficient On-Device CNN Inference

Edge AI course project. A comparative study of three model-compression techniques —
magnitude **pruning**, INT8 **quantization**, and **knowledge distillation** — applied
individually and as an ordered pipeline to a compact CNN on CIFAR-10. All experiments
run on a CPU (an "edge" proxy), measuring accuracy, model size, parameter count, and
inference latency.

## Repository layout

```
code/
  models.py        # Teacher and student CNN definitions
  data.py          # CIFAR-10 loaders
  train.py         # Baseline training + distillation training loops
  compress.py      # Pruning and INT8 dynamic quantization utilities
  evaluate.py      # Accuracy, latency, size, param-count metrics
  run_experiments.py  # Orchestrates all configurations, writes results.json
  plots.py         # Generates all figures from results.json
results/
  results.json     # Measured metrics for every configuration
  figures/         # Generated PNG/PDF figures
report/
  main.tex         # IEEE two-column report (compile on Overleaf)
  references.bib   # Bibliography
```

## How to reproduce

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install matplotlib numpy

cd code
python run_experiments.py      # trains + compresses + benchmarks, writes results/results.json
python plots.py                # writes results/figures/*.png and *.pdf
```

## Configurations compared

| # | Configuration | Techniques |
|---|---------------|-----------|
| 1 | Baseline | FP32 teacher CNN |
| 2 | Pruned | Magnitude pruning |
| 3 | Quantized | INT8 dynamic quantization |
| 4 | Distilled | Small student via KD |
| 5 | Prune -> Quantize | Pruning then INT8 |
| 6 | Prune -> Quantize -> Distill | Full ordered pipeline |

See `report/main.tex` for the full write-up.
