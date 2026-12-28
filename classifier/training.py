"""
Training module for the LightweightCNN model on the 5-class dataset.

Supports loading labeled images directly from the 5 category folders:
    dataset/Plants/
    dataset/Animals/
    dataset/Waste/
    dataset/Vehicles/
    dataset/Medical_Images/
"""

import random
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from .cnn_model import LightweightCNN

VALID_IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
TRAIN_INPUT_SIZE = (64, 64)

# Ordered 5-class definition: (folder_name, display_main_category, display_subcategory)
FIVE_CLASS_SPECS: List[Tuple[str, str, str]] = [
    ("Plants", "Plants", "Plants (5-Class CNN)"),
    ("Animals", "Animals", "Animals (5-Class CNN)"),
    ("Waste", "Waste", "Waste (5-Class CNN)"),
    ("Vehicles", "Vehicles", "Vehicles (5-Class CNN)"),
    ("Medical_Images", "Medical Images", "Medical Images (5-Class CNN)"),
]


class LabeledImageDataset(Dataset):
    """Lightweight dataset reading labeled images from disk and resizing to 64x64."""

    def __init__(
        self,
        samples: List[Tuple[Path, int]],
        input_size: Tuple[int, int] = TRAIN_INPUT_SIZE,
        augment: bool = False,
    ):
        self.samples = samples
        self.input_size = input_size
        self.augment = augment

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path, label = self.samples[idx]
        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Could not read training image: {img_path}")

        resized = cv2.resize(bgr, self.input_size, interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

        if self.augment:
            if random.random() < 0.5:
                rgb = cv2.flip(rgb, 1)
            # Mild brightness/contrast jitter for small-dataset generalization
            if random.random() < 0.5:
                alpha = random.uniform(0.9, 1.1)
                beta = random.uniform(-10, 10)
                rgb = np.clip(rgb.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        arr = rgb.astype(np.float32) / 255.0
        chw = np.transpose(arr, (2, 0, 1))
        return torch.from_numpy(np.ascontiguousarray(chw)), label


def collect_dataset_samples(dataset_dir: Path) -> Dict[int, List[Tuple[Path, int]]]:
    """Scan the 5 category folders and group image paths by class index."""
    by_class: Dict[int, List[Tuple[Path, int]]] = {}
    for class_idx, (folder_name, _, _) in enumerate(FIVE_CLASS_SPECS):
        cat_dir = dataset_dir / folder_name
        if not cat_dir.is_dir():
            continue
        class_samples: List[Tuple[Path, int]] = []
        for file_path in sorted(cat_dir.rglob("*")):
            if (
                file_path.is_file()
                and file_path.name != ".gitkeep"
                and file_path.suffix.lower() in VALID_IMAGE_EXTS
            ):
                class_samples.append((file_path, class_idx))
        if class_samples:
            by_class[class_idx] = class_samples
    return by_class


def stratified_split(
    by_class: Dict[int, List[Tuple[Path, int]]],
    val_split: float = 0.2,
    seed: int = 42,
) -> Tuple[List[Tuple[Path, int]], List[Tuple[Path, int]]]:
    """Split samples per class into training and validation sets."""
    rng = random.Random(seed)
    train_samples: List[Tuple[Path, int]] = []
    val_samples: List[Tuple[Path, int]] = []

    for class_idx in sorted(by_class.keys()):
        items = list(by_class[class_idx])
        rng.shuffle(items)
        if len(items) >= 5:
            val_count = max(1, int(round(len(items) * val_split)))
            val_samples.extend(items[:val_count])
            train_samples.extend(items[val_count:])
        else:
            train_samples.extend(items)
            val_samples.extend(items)

    rng.shuffle(train_samples)
    rng.shuffle(val_samples)
    return train_samples, val_samples


def train_cnn_model(
    dataset_dir: Path,
    output_weights_path: Path,
    epochs: int = 35,
    batch_size: int = 16,
    learning_rate: float = 1e-3,
    val_split: float = 0.2,
    seed: int = 42,
) -> dict:
    """
    Train 5-class LightweightCNN on labeled images and save compact weights to disk.
    """
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    by_class = collect_dataset_samples(dataset_dir)
    total_samples = sum(len(v) for v in by_class.values())
    if total_samples == 0:
        raise ValueError(
            "No labeled training images found in dataset/. "
            "Please add JPG/JPEG/PNG images to the 5 category folders."
        )

    train_samples, val_samples = stratified_split(by_class, val_split=val_split, seed=seed)

    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)

    train_loader = DataLoader(
        LabeledImageDataset(train_samples, input_size=TRAIN_INPUT_SIZE, augment=True),
        batch_size=min(batch_size, len(train_samples)),
        shuffle=True,
    )
    val_loader = DataLoader(
        LabeledImageDataset(val_samples, input_size=TRAIN_INPUT_SIZE, augment=False),
        batch_size=min(batch_size, len(val_samples)),
        shuffle=False,
    )

    device = torch.device("cpu")
    num_classes = len(FIVE_CLASS_SPECS)
    model = LightweightCNN(num_classes=num_classes, dropout_rate=0.25).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_acc = -1.0
    best_train_acc = 0.0
    best_state = None
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        train_correct = 0
        train_total = 0

        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            train_correct += (outputs.argmax(dim=1) == labels).sum().item()
            train_total += labels.size(0)

        scheduler.step()
        train_loss = running_loss / max(1, train_total)
        train_acc = (train_correct / max(1, train_total)) * 100.0

        model.eval()
        val_correct = 0
        val_total = 0
        with torch.inference_mode():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                val_correct += (outputs.argmax(dim=1) == labels).sum().item()
                val_total += labels.size(0)

        val_acc = (val_correct / max(1, val_total)) * 100.0
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "train_acc": round(train_acc, 2),
                "val_acc": round(val_acc, 2),
            }
        )

        if val_acc > best_val_acc or (val_acc == best_val_acc and train_acc >= best_train_acc):
            best_val_acc = val_acc
            best_train_acc = train_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    class_labels = [spec[0] for spec in FIVE_CLASS_SPECS]
    class_metadata = [
        (folder.lower(), folder.lower(), main_disp, sub_disp)
        for folder, main_disp, sub_disp in FIVE_CLASS_SPECS
    ]

    output_weights_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "architecture": "LightweightCNN",
            "input_size": TRAIN_INPUT_SIZE,
            "class_labels": class_labels,
            "class_metadata": class_metadata,
            "model_state_dict": best_state,
        },
        output_weights_path,
    )

    size_mb = output_weights_path.stat().st_size / (1024 * 1024)
    return {
        "total_samples": total_samples,
        "train_samples": len(train_samples),
        "val_samples": len(val_samples),
        "epochs": epochs,
        "final_train_acc": round(history[-1]["train_acc"], 2),
        "best_train_acc": round(best_train_acc, 2),
        "best_val_acc": round(best_val_acc, 2),
        "class_labels": class_labels,
        "weights_path": str(output_weights_path),
        "model_size_mb": round(size_mb, 4),
        "history": history,
    }
