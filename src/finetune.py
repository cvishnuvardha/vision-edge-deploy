"""
Fine-tune DINOv2-small (HuggingFace) for industrial visual fault classification.

Classes (synthetic):
  0 — Normal surface
  1 — Surface crack
  2 — Corrosion / rust
  3 — Assembly misalignment
  4 — Foreign object

Why DINOv2:
  - Self-supervised ViT — rich visual features without ImageNet class bias
  - Small variant (21M params) deployable on edge hardware
  - HuggingFace AutoModelForImageClassification API
"""
import torch
import numpy as np
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset, DataLoader, random_split
from transformers import (
    AutoImageProcessor,
    AutoModelForImageClassification,
    TrainingArguments,
    Trainer,
)
import evaluate

MODEL_ID = "facebook/dinov2-small"
OUTPUT_DIR = Path("checkpoints/dinov2-fault-classifier")
NUM_CLASSES = 5
IMAGE_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 10

CLASS_NAMES = ["normal", "crack", "corrosion", "misalignment", "foreign_object"]
CLASS_TO_ID = {c: i for i, c in enumerate(CLASS_NAMES)}


# ── Synthetic dataset (no real images required) ───────────────────────────────

def _make_synthetic_image(label: int, size: int = IMAGE_SIZE) -> np.ndarray:
    """Generate a distinguishable synthetic texture per fault class."""
    rng = np.random.RandomState(label * 100 + np.random.randint(0, 10000))
    img = np.ones((size, size, 3), dtype=np.uint8) * 200

    if label == 0:  # Normal — uniform gray with slight noise
        img = (img + rng.randint(-20, 20, img.shape)).clip(0, 255).astype(np.uint8)

    elif label == 1:  # Crack — dark diagonal lines
        img = (img + rng.randint(-15, 15, img.shape)).clip(0, 255).astype(np.uint8)
        for _ in range(rng.randint(2, 6)):
            x0, y0 = rng.randint(0, size, 2)
            length = rng.randint(30, size // 2)
            angle = rng.uniform(0, np.pi)
            x1 = int(x0 + length * np.cos(angle))
            y1 = int(y0 + length * np.sin(angle))
            for t in np.linspace(0, 1, length * 2):
                px = int(x0 + t * (x1 - x0))
                py = int(y0 + t * (y1 - y0))
                if 0 <= px < size and 0 <= py < size:
                    w = rng.randint(1, 4)
                    img[max(0, py - w):min(size, py + w),
                        max(0, px - w):min(size, px + w)] = rng.randint(10, 60, 3)

    elif label == 2:  # Corrosion — orange/brown patches
        img[:] = [180, 160, 150]
        for _ in range(rng.randint(3, 10)):
            cy, cx = rng.randint(20, size - 20, 2)
            r = rng.randint(10, 40)
            y_idx, x_idx = np.ogrid[:size, :size]
            mask = (x_idx - cx) ** 2 + (y_idx - cy) ** 2 <= r ** 2
            img[mask] = [rng.randint(140, 180), rng.randint(60, 100), rng.randint(20, 50)]

    elif label == 3:  # Misalignment — offset grid pattern
        img[:] = 220
        offset = rng.randint(5, 25)
        for i in range(0, size, 20):
            img[i:i+2, :] = 100
            img[:, (i + offset) % size:(i + offset) % size + 2] = 100

    else:  # Foreign object — dark blob on clean surface
        img = (img + rng.randint(-10, 10, img.shape)).clip(0, 255).astype(np.uint8)
        cy, cx = rng.randint(40, size - 40, 2)
        r = rng.randint(15, 45)
        y_idx, x_idx = np.ogrid[:size, :size]
        mask = (x_idx - cx) ** 2 + (y_idx - cy) ** 2 <= r ** 2
        img[mask] = rng.randint(20, 80, 3)

    return img


class SyntheticFaultDataset(Dataset):
    def __init__(self, n_per_class: int = 500, processor=None):
        self.processor = processor
        self.images, self.labels = [], []
        for label in range(NUM_CLASSES):
            for _ in range(n_per_class):
                arr = _make_synthetic_image(label)
                self.images.append(Image.fromarray(arr))
                self.labels.append(label)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        pil_img = self.images[idx]
        label = self.labels[idx]
        if self.processor:
            encoded = self.processor(images=pil_img, return_tensors="pt")
            pixel_values = encoded["pixel_values"].squeeze(0)
        else:
            pixel_values = torch.zeros(3, IMAGE_SIZE, IMAGE_SIZE)
        return {"pixel_values": pixel_values, "labels": torch.tensor(label)}


# ── Training ──────────────────────────────────────────────────────────────────

def compute_metrics(eval_pred):
    metric = evaluate.load("accuracy")
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return metric.compute(predictions=preds, references=labels)


def train():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    processor = AutoImageProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForImageClassification.from_pretrained(
        MODEL_ID,
        num_labels=NUM_CLASSES,
        id2label={i: c for i, c in enumerate(CLASS_NAMES)},
        label2id=CLASS_TO_ID,
        ignore_mismatched_sizes=True,
    )

    full_ds = SyntheticFaultDataset(n_per_class=500, processor=processor)
    n_train = int(0.8 * len(full_ds))
    train_ds, val_ds = random_split(full_ds, [n_train, len(full_ds) - n_train])

    args = TrainingArguments(
        output_dir=str(OUTPUT_DIR),
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        learning_rate=5e-5,
        warmup_ratio=0.1,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        logging_steps=20,
        report_to="none",
        remove_unused_columns=False,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
    )
    trainer.train()
    trainer.save_model(str(OUTPUT_DIR / "final"))
    processor.save_pretrained(str(OUTPUT_DIR / "final"))
    print(f"Model saved → {OUTPUT_DIR}/final")


if __name__ == "__main__":
    train()
