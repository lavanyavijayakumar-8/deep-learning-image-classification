"""
Audits the complete project folder size, dataset size, model weights size,
runtime Python dependency size (from requirements.txt), and total deployment bundle size.

Usage:
    python scripts/check_project_size.py
"""

import importlib.metadata as md
import re
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

EXCLUDED_DIRS = {"__pycache__", ".venv", "venv", "env", ".git"}
DEPLOY_EXCLUDED_DIRS = EXCLUDED_DIRS | {"media"}
DEPLOY_EXCLUDED_EXTS = {".sqlite3", ".log"}


def get_dir_size_bytes(root: Path, excluded_dirs: set, excluded_exts: set = None) -> int:
    total = 0
    excluded_exts = excluded_exts or set()
    if not root.exists():
        return 0
    for path in root.rglob("*"):
        if any(part in excluded_dirs for part in path.parts):
            continue
        if path.is_file():
            if path.suffix.lower() in excluded_exts:
                continue
            total += path.stat().st_size
    return total


def parse_requirements(req_path: Path) -> list:
    pkgs = []
    if not req_path.is_file():
        return pkgs
    for line in req_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or line.startswith("-"):
            continue
        name = re.split(r"[=<>!~]", line)[0].strip()
        if name:
            pkgs.append(name)
    return pkgs


def get_dependencies_size_bytes(req_path: Path) -> tuple:
    pkgs = parse_requirements(req_path)
    total = 0
    breakdown = []
    for pkg in pkgs:
        try:
            dist = md.distribution(pkg)
            sz = sum(
                f.locate().stat().st_size
                for f in (dist.files or [])
                if f.locate().is_file()
            )
            total += sz
            breakdown.append((pkg, sz / (1024 * 1024)))
        except md.PackageNotFoundError:
            breakdown.append((pkg, 0.0))
    return total, breakdown


def main():
    total_project_bytes = get_dir_size_bytes(BASE_DIR, EXCLUDED_DIRS)
    dataset_bytes = get_dir_size_bytes(BASE_DIR / "dataset", EXCLUDED_DIRS)
    deploy_files_bytes = get_dir_size_bytes(BASE_DIR, DEPLOY_EXCLUDED_DIRS, DEPLOY_EXCLUDED_EXTS)

    pth_path = BASE_DIR / "classifier" / "models_ai" / "cnn_weights.pth"
    onnx_path = BASE_DIR / "classifier" / "models_ai" / "cnn_model.onnx"
    pth_mb = pth_path.stat().st_size / (1024 * 1024) if pth_path.is_file() else 0.0
    onnx_mb = onnx_path.stat().st_size / (1024 * 1024) if onnx_path.is_file() else 0.0

    dep_bytes, dep_breakdown = get_dependencies_size_bytes(BASE_DIR / "requirements.txt")
    total_bundle_bytes = deploy_files_bytes + dep_bytes

    total_project_mb = total_project_bytes / (1024 * 1024)
    dataset_mb = dataset_bytes / (1024 * 1024)
    deploy_files_mb = deploy_files_bytes / (1024 * 1024)
    dep_mb = dep_bytes / (1024 * 1024)
    total_bundle_mb = total_bundle_bytes / (1024 * 1024)

    print(f"Project folder path       : {BASE_DIR}")
    print(f"Total project folder size : {total_project_mb:.4f} MB")
    print(f"Dataset size (150 images) : {dataset_mb:.4f} MB")
    print(f"CNN weights (.pth) size   : {pth_mb:.4f} MB")
    print(f"CNN model (.onnx) size    : {onnx_mb:.4f} MB")
    print(f"Deployment app+assets size: {deploy_files_mb:.4f} MB (incl. dataset, staticfiles, models)")
    print(f"Runtime dependencies size : {dep_mb:.2f} MB (from requirements.txt)")
    for pkg, mb in dep_breakdown:
        print(f"  - {pkg:<22}: {mb:6.2f} MB")
    print("-" * 60)
    print(f"ACTUAL DEPLOYMENT BUNDLE  : {total_bundle_mb:.2f} MB (strict limit: 500.00 MB)")

    if total_bundle_mb >= 500.0:
        print("FAIL: Complete deployment bundle exceeds 500 MB limit.")
        sys.exit(1)
    print("PASS: Complete deployment bundle is well below the 500 MB limit.")


if __name__ == "__main__":
    main()
