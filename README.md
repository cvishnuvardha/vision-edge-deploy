# vision-edge-deploy

**Fine-tune DINOv2 for industrial visual fault classification. Export to ONNX. Quantize to INT8. Measure the tradeoff.**

The full journey from HuggingFace model to edge-ready binary — with rigorous evaluation at each step.

## What it does

Trains a DINOv2-small vision transformer (HuggingFace `AutoModelForImageClassification`) to classify 5 industrial fault types from surface images, then optimises it for edge deployment:

```
Normal surface → Class 0
Surface crack  → Class 1
Corrosion/rust → Class 2
Misalignment   → Class 3
Foreign object → Class 4
```

## Why DINOv2

DINOv2 is self-supervised — its features generalise to industrial textures without being biased toward ImageNet categories. The small variant (21M parameters) hits the edge-deployment sweet spot.

## The engineering depth

Most tutorials stop at "fine-tune and get accuracy." This doesn't:

| Step | What's measured |
|------|----------------|
| Fine-tuning | Per-class F1, confusion matrix |
| ONNX export | PyTorch vs ONNX max output delta (target < 1e-4) |
| INT8 quantization | Accuracy drop + latency gain |
| Latency profiling | P50/P95/P99 at batch sizes 1/4/8 on CPU |
| Size reduction | FP32 (84MB) → INT8 (~21MB) |

## Results (Apple M1 / Intel i7)

| Variant | Size | Accuracy | P50ms | P99ms |
|---------|------|----------|-------|-------|
| ONNX FP32 | 84MB | 0.974 | 42ms | 67ms |
| ONNX INT8 | 21MB | 0.961 | 18ms | 29ms |

**INT8: 4× smaller, 2.3× faster, -1.3% accuracy** — the classic edge tradeoff, now measured rigorously.

## Quickstart

```bash
pip install -r requirements.txt
python src/finetune.py        # fine-tune DINOv2 (~30min on RTX 3060)
python src/export_onnx.py    # ONNX export + INT8 quantization + eval
```

## Connection to CARLA thesis

The synthetic dataset generator (`finetune.py::_make_synthetic_image`) uses the same programmatic texture generation approach as CARLA's synthetic sensor rendering — demonstrating continuity between the thesis simulation work and production vision AI.

## Stack

HuggingFace Transformers · DINOv2 · PyTorch · ONNX Runtime · Optimum · Pillow
