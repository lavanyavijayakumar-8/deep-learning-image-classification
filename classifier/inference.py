"""
Lazy CPU-only inference service for the LightweightCNN model.

Supports:
- Ultra-lightweight ONNX Runtime inference (`cnn_model.onnx` + `model_meta.json`)
  so production deployments do not need PyTorch (~514 MB).
- Fallback to PyTorch `.pth` weights when `MODEL_WEIGHTS_PATH` points to a `.pth`
  checkpoint and no matching `.onnx` file is used.
"""

import gc
import json
import threading
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from django.conf import settings

from .categories import CLASS_METADATA
from .utils import preprocess_image_bytes

try:
    import onnxruntime as ort
except ImportError:
    ort = None


class ModelNotTrainedError(RuntimeError):
    """Raised when trained CNN weights are not found on disk."""


class InferenceError(RuntimeError):
    """Raised when model loading or ONNX/PyTorch inference fails."""


_model_lock = threading.Lock()
_cached_backend: Optional[str] = None  # "onnx" or "torch"
_cached_session = None
_cached_torch_model = None
_cached_class_metadata: List[tuple] = CLASS_METADATA
_cached_input_size: Tuple[int, int] = (64, 64)


def get_weights_path() -> Path:
    """Return configured path to the trained CNN weights file."""
    return Path(getattr(settings, "MODEL_WEIGHTS_PATH", ""))


def get_onnx_paths() -> Tuple[Path, Path]:
    """Return paths to ONNX model and metadata JSON next to MODEL_WEIGHTS_PATH."""
    weights_path = get_weights_path()
    onnx_path = weights_path.with_name("cnn_model.onnx")
    meta_path = weights_path.with_name("model_meta.json")
    return onnx_path, meta_path


def is_model_available() -> bool:
    """Check whether trained ONNX or PyTorch model weights exist on disk."""
    weights_path = get_weights_path()
    onnx_path, meta_path = get_onnx_paths()
    has_onnx = (
        ort is not None
        and onnx_path.is_file()
        and onnx_path.stat().st_size > 0
        and meta_path.is_file()
    )
    has_pth = weights_path.is_file() and weights_path.stat().st_size > 0
    return has_onnx or has_pth


def reset_cached_model() -> None:
    """Clear the cached model from memory."""
    global _cached_backend, _cached_session, _cached_torch_model
    with _model_lock:
        _cached_backend = None
        _cached_session = None
        _cached_torch_model = None
    gc.collect()


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals)


def _load_model_lazy() -> None:
    """Load ONNX Runtime session (preferred) or PyTorch model once and cache it."""
    global _cached_backend, _cached_session, _cached_torch_model
    global _cached_class_metadata, _cached_input_size

    if _cached_backend is not None:
        return

    with _model_lock:
        if _cached_backend is not None:
            return

        weights_path = get_weights_path()
        onnx_path, meta_path = get_onnx_paths()

        # Prefer ONNX Runtime when available and matching weights exist
        if (
            ort is not None
            and onnx_path.is_file()
            and onnx_path.stat().st_size > 0
            and meta_path.is_file()
        ):
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            sess_opts = ort.SessionOptions()
            sess_opts.intra_op_num_threads = 1
            sess_opts.inter_op_num_threads = 1
            _cached_session = ort.InferenceSession(
                str(onnx_path),
                sess_options=sess_opts,
                providers=["CPUExecutionProvider"],
            )
            _cached_class_metadata = [tuple(x) for x in meta["class_metadata"]]
            _cached_input_size = tuple(meta.get("input_size", [64, 64]))
            _cached_backend = "onnx"
            gc.collect()
            return

        # Fallback to PyTorch `.pth` if ONNX is not present
        if not weights_path.is_file() or weights_path.stat().st_size == 0:
            raise ModelNotTrainedError(
                "Model training is required before classification."
            )

        import torch
        from .cnn_model import LightweightCNN

        device = torch.device("cpu")
        checkpoint = torch.load(weights_path, map_location=device, weights_only=True)
        class_metadata = checkpoint.get("class_metadata", CLASS_METADATA)
        input_size = tuple(checkpoint.get("input_size", (64, 64)))

        model = LightweightCNN(num_classes=len(class_metadata))
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(device)
        model.eval()

        _cached_class_metadata = class_metadata
        _cached_input_size = input_size
        _cached_torch_model = model
        _cached_backend = "torch"
        del checkpoint
        gc.collect()


def classify_image_bytes(raw_bytes: bytes) -> Dict[str, object]:
    """
    Run CPU-only inference on raw image bytes.
    Returns predicted main category, subcategory, confidence (%), and top 3 predictions.
    """
    try:
        _load_model_lazy()
    except ModelNotTrainedError:
        raise
    except Exception as exc:
        raise InferenceError(f"Failed to load model: {exc}") from exc

    input_array = preprocess_image_bytes(raw_bytes, target_size=_cached_input_size)
    if input_array.ndim != 4 or input_array.shape[1] != 3 or input_array.dtype != np.float32:
        raise InferenceError(
            f"Invalid preprocessed tensor shape/dtype: {input_array.shape}, {input_array.dtype}"
        )

    try:
        if _cached_backend == "onnx":
            input_name = _cached_session.get_inputs()[0].name
            logits = _cached_session.run(None, {input_name: input_array})[0][0]
            probs_list = _softmax(logits).tolist()
            del logits, input_array
        else:
            import torch

            input_tensor = torch.from_numpy(input_array)
            with torch.inference_mode():
                probabilities = _cached_torch_model.predict_proba(input_tensor)[0]
            probs_list = probabilities.tolist()
            del input_tensor, input_array, probabilities
    except Exception as exc:
        raise InferenceError(f"Model inference execution failed: {exc}") from exc

    ranked_indices = sorted(
        range(len(probs_list)), key=lambda idx: probs_list[idx], reverse=True
    )

    best_idx = ranked_indices[0]
    _, _, main_category, subcategory = _cached_class_metadata[best_idx]
    confidence = round(probs_list[best_idx] * 100.0, 2)

    top_predictions = []
    for idx in ranked_indices[:3]:
        _, _, m_cat, s_cat = _cached_class_metadata[idx]
        top_predictions.append(
            {
                "main_category": m_cat,
                "subcategory": s_cat,
                "confidence": round(probs_list[idx] * 100.0, 2),
            }
        )

    return {
        "main_category": main_category,
        "subcategory": subcategory,
        "confidence": confidence,
        "is_medical": main_category == "Medical Images",
        "top_predictions": top_predictions,
    }
