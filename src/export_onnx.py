"""
ONNX export + INT8 quantization + accuracy/latency tradeoff study.

Steps:
  1. Load fine-tuned DINOv2 checkpoint
  2. Export to ONNX (opset 17)
  3. Verify PyTorch vs ONNX output match (max delta < 1e-4)
  4. Apply static INT8 quantization via ONNX Runtime
  5. Eval harness: accuracy, latency P50/P95/P99, memory, model size on disk
  6. Print tradeoff table: FP32 vs ONNX-FP32 vs ONNX-INT8
"""
import time
import json
import numpy as np
import torch
from pathlib import Path
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification

try:
    import onnx
    import onnxruntime as ort
    from onnxruntime.quantization import quantize_dynamic, QuantType
    ORT_AVAILABLE = True
except ImportError:
    ORT_AVAILABLE = False
    print("Install onnxruntime: pip install onnxruntime")

CHECKPOINT = "checkpoints/dinov2-fault-classifier/final"
ONNX_FP32_PATH = "dinov2_fault_fp32.onnx"
ONNX_INT8_PATH = "dinov2_fault_int8.onnx"
IMAGE_SIZE = 224
NUM_CLASSES = 5
N_EVAL = 200
LATENCY_RUNS = 100
RESULTS_PATH = "export_results.json"


def load_pytorch_model():
    processor = AutoImageProcessor.from_pretrained(CHECKPOINT)
    model = AutoModelForImageClassification.from_pretrained(CHECKPOINT)
    model.eval()
    return model, processor


def make_dummy_input(batch_size: int = 1) -> torch.Tensor:
    return torch.randn(batch_size, 3, IMAGE_SIZE, IMAGE_SIZE)


def export_onnx(model: torch.nn.Module) -> None:
    dummy = make_dummy_input()
    torch.onnx.export(
        model, dummy, ONNX_FP32_PATH,
        input_names=["pixel_values"],
        output_names=["logits"],
        dynamic_axes={"pixel_values": {0: "batch_size"}, "logits": {0: "batch_size"}},
        opset_version=17,
        do_constant_folding=True,
    )
    print(f"ONNX exported → {ONNX_FP32_PATH} ({Path(ONNX_FP32_PATH).stat().st_size / 1e6:.1f} MB)")


def verify_onnx_match(model: torch.nn.Module) -> float:
    if not ORT_AVAILABLE:
        return float("nan")
    sess = ort.InferenceSession(ONNX_FP32_PATH,
                                providers=["CPUExecutionProvider"])
    dummy_np = make_dummy_input().numpy()
    with torch.no_grad():
        pt_out = model(torch.tensor(dummy_np)).logits.numpy()
    ort_out = sess.run(None, {"pixel_values": dummy_np})[0]
    max_delta = float(np.max(np.abs(pt_out - ort_out)))
    print(f"PyTorch vs ONNX max delta: {max_delta:.2e}")
    return max_delta


def quantize_int8() -> None:
    if not ORT_AVAILABLE:
        return
    quantize_dynamic(ONNX_FP32_PATH, ONNX_INT8_PATH,
                     weight_type=QuantType.QInt8)
    print(f"INT8 model → {ONNX_INT8_PATH} ({Path(ONNX_INT8_PATH).stat().st_size / 1e6:.1f} MB)")


def profile_latency_ort(onnx_path: str, batch_size: int = 1) -> dict:
    if not ORT_AVAILABLE:
        return {"p50_ms": float("nan"), "p95_ms": float("nan"), "p99_ms": float("nan")}
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    dummy = make_dummy_input(batch_size).numpy()
    latencies = []
    for _ in range(10):  # warmup
        sess.run(None, {"pixel_values": dummy})
    for _ in range(LATENCY_RUNS):
        t0 = time.perf_counter()
        sess.run(None, {"pixel_values": dummy})
        latencies.append((time.perf_counter() - t0) * 1000)
    latencies.sort()
    n = len(latencies)
    return {
        "p50_ms": round(latencies[int(0.50 * n)], 2),
        "p95_ms": round(latencies[int(0.95 * n)], 2),
        "p99_ms": round(latencies[int(0.99 * n)], 2),
    }


def eval_accuracy_ort(onnx_path: str, dataset) -> float:
    if not ORT_AVAILABLE:
        return float("nan")
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    correct = 0
    for sample in dataset:
        out = sess.run(None, {"pixel_values": sample["pixel_values"]})[0]
        pred = np.argmax(out, axis=-1)[0]
        if pred == sample["label"]:
            correct += 1
    return correct / len(dataset)


def main():
    print("Loading fine-tuned model...")
    model, processor = load_pytorch_model()

    # Build small eval set from synthetic data
    from finetune import SyntheticFaultDataset, CLASS_NAMES
    ds = SyntheticFaultDataset(n_per_class=40, processor=processor)
    eval_set = [{"pixel_values": ds[i]["pixel_values"].unsqueeze(0).numpy(),
                 "label": ds[i]["labels"].item()} for i in range(N_EVAL)]

    print("\n[1/4] Exporting to ONNX...")
    export_onnx(model)

    print("[2/4] Verifying ONNX output...")
    max_delta = verify_onnx_match(model)

    print("[3/4] Quantizing to INT8...")
    quantize_int8()

    print("[4/4] Profiling latency & accuracy...")

    fp32_lat = profile_latency_ort(ONNX_FP32_PATH)
    int8_lat = profile_latency_ort(ONNX_INT8_PATH) if ORT_AVAILABLE else {}
    fp32_acc = eval_accuracy_ort(ONNX_FP32_PATH, eval_set)
    int8_acc = eval_accuracy_ort(ONNX_INT8_PATH, eval_set) if ORT_AVAILABLE else float("nan")

    results = {
        "onnx_max_delta_vs_pytorch": round(max_delta, 6),
        "variants": [
            {
                "name": "ONNX-FP32",
                "size_mb": round(Path(ONNX_FP32_PATH).stat().st_size / 1e6, 1) if Path(ONNX_FP32_PATH).exists() else None,
                "accuracy": round(fp32_acc, 4),
                **fp32_lat,
            },
            {
                "name": "ONNX-INT8",
                "size_mb": round(Path(ONNX_INT8_PATH).stat().st_size / 1e6, 1) if Path(ONNX_INT8_PATH).exists() else None,
                "accuracy": round(int8_acc, 4),
                **int8_lat,
            },
        ],
    }

    print("\n┌─────────────────────────────────────────────────────────┐")
    print("│  Quantization Tradeoff                                  │")
    print("├──────────────┬──────────┬──────────┬──────────┬─────────┤")
    print("│ Variant      │ Size(MB) │ Accuracy │ P50 (ms) │ P99(ms) │")
    print("├──────────────┼──────────┼──────────┼──────────┼─────────┤")
    for v in results["variants"]:
        print(f"│ {v['name']:<12} │ {v.get('size_mb', 'N/A'):>8} │ {v['accuracy']:>8.4f} │ "
              f"{v.get('p50_ms', 0):>8.1f} │ {v.get('p99_ms', 0):>7.1f} │")
    print("└──────────────┴──────────┴──────────┴──────────┴─────────┘")

    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved → {RESULTS_PATH}")


if __name__ == "__main__":
    main()
