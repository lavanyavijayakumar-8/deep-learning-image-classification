"""
Standalone CLI script to train the LightweightCNN model on a labeled dataset.

Usage:
    python scripts/train_model.py --epochs 15 --batch-size 16
"""

import argparse
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from classifier.training import train_cnn_model


def main():
    parser = argparse.ArgumentParser(
        description="Train LightweightCNN on labeled images in dataset/."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=BASE_DIR / "dataset",
        help="Path to the labeled dataset directory.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=BASE_DIR / "classifier" / "models_ai" / "cnn_weights.pth",
        help="Output path for the trained model weights.",
    )
    parser.add_argument("--epochs", type=int, default=35, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=16, help="Training batch size.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate.")
    args = parser.parse_args()

    print(f"Scanning dataset directory: {args.dataset_dir}")
    try:
        summary = train_cnn_model(
            dataset_dir=args.dataset_dir,
            output_weights_path=args.output,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}")
        sys.exit(1)

    print("Training completed successfully!")
    print(f"  Total samples    : {summary['total_samples']}")
    print(f"  Train / Val split: {summary['train_samples']} / {summary['val_samples']}")
    print(f"  Epochs           : {summary['epochs']}")
    print(f"  Class labels     : {summary['class_labels']}")
    print(f"  Best Train Acc   : {summary['best_train_acc']}%")
    print(f"  Best Val Acc     : {summary['best_val_acc']}%")
    print(f"  Saved Weights    : {summary['weights_path']}")
    print(f"  Model Size       : {summary['model_size_mb']} MB")


if __name__ == "__main__":
    main()
