"""
Memory monitoring script for normal CNN inference in Django/Python.
Measures baseline process RSS, model load RSS, and peak RSS during inference.

Usage:
    python scripts/check_memory.py
"""

import io
import os
import sys
import tempfile
from pathlib import Path

import psutil
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "image_project.settings")

import django

django.setup()

from django.conf import settings
from classifier.cnn_model import CLASS_METADATA, LightweightCNN
from classifier.inference import classify_image_bytes, reset_cached_model
import torch


def get_rss_mb() -> float:
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024 * 1024)


def main():
    baseline_ram = get_rss_mb()
    print(f"Baseline Django + Python RSS : {baseline_ram:.2f} MB")

    weights_path = Path(settings.MODEL_WEIGHTS_PATH)
    temp_weights_used = False
    original_weights_path = settings.MODEL_WEIGHTS_PATH

    if not weights_path.is_file():
        print("No trained weights found at classifier/models_ai/cnn_weights.pth.")
        print("Creating a temporary checkpoint in-memory/tempdir solely to benchmark inference RAM...")
        tmp_dir = tempfile.TemporaryDirectory()
        tmp_weights = Path(tmp_dir.name) / "temp_cnn_weights.pth"
        model = LightweightCNN(num_classes=len(CLASS_METADATA))
        torch.save(
            {
                "architecture": "LightweightCNN",
                "input_size": (128, 128),
                "class_metadata": CLASS_METADATA,
                "model_state_dict": model.state_dict(),
            },
            tmp_weights,
        )
        del model
        settings.MODEL_WEIGHTS_PATH = tmp_weights
        temp_weights_used = True

    reset_cached_model()

    # Create a 128x128 JPEG sample in memory
    img = Image.new("RGB", (256, 256), color=(64, 128, 192))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    raw_bytes = buf.getvalue()

    after_prep_ram = get_rss_mb()
    result = classify_image_bytes(raw_bytes)
    after_first_inf_ram = get_rss_mb()

    # Run a second inference to verify cached model does not leak or duplicate
    _ = classify_image_bytes(raw_bytes)
    after_second_inf_ram = get_rss_mb()

    print(f"After sample prep RSS        : {after_prep_ram:.2f} MB")
    print(f"After 1st inference RSS      : {after_first_inf_ram:.2f} MB")
    print(f"After 2nd inference RSS      : {after_second_inf_ram:.2f} MB")
    print(f"Sample output (category)     : {result['main_category']} -> {result['subcategory']}")

    if after_second_inf_ram < 500.0:
        print(f"PASS: Inference RAM ({after_second_inf_ram:.2f} MB) is below 500 MB limit.")
    else:
        print(f"FAIL: Inference RAM ({after_second_inf_ram:.2f} MB) exceeds 500 MB limit.")
        sys.exit(1)

    if temp_weights_used:
        settings.MODEL_WEIGHTS_PATH = original_weights_path
        tmp_dir.cleanup()


if __name__ == "__main__":
    main()
