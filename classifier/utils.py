"""
Image validation and preprocessing utilities using Pillow (and optional OpenCV Headless).
"""

import base64
import io
from pathlib import Path
from typing import Tuple

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

try:
    import cv2
except ImportError:
    cv2 = None

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
ALLOWED_PIL_FORMATS = {"JPEG", "PNG"}
MAX_UPLOAD_SIZE_BYTES = 5 * 1024 * 1024  # 5 MB
TARGET_SIZE = (64, 64)


class ImageValidationError(ValueError):
    """Raised when an uploaded image fails extension, size, or integrity checks."""


def validate_uploaded_image(uploaded_file) -> bytes:
    """
    Validate file extension, size (<= 5 MB), and actual image integrity.
    Returns raw file bytes if valid; raises ImageValidationError otherwise.
    """
    if uploaded_file is None:
        raise ImageValidationError("No image file was provided.")

    filename = getattr(uploaded_file, "name", "")
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ImageValidationError(
            "Unsupported file extension. Please upload a JPG, JPEG, or PNG image."
        )

    file_size = getattr(uploaded_file, "size", None)
    if file_size is not None and file_size > MAX_UPLOAD_SIZE_BYTES:
        raise ImageValidationError(
            "File size exceeds the 5 MB maximum limit. Please upload a smaller image."
        )

    if hasattr(uploaded_file, "seek"):
        uploaded_file.seek(0)
    raw_bytes = uploaded_file.read()
    if hasattr(uploaded_file, "seek"):
        uploaded_file.seek(0)

    if not raw_bytes:
        raise ImageValidationError("The uploaded file is empty.")

    if len(raw_bytes) > MAX_UPLOAD_SIZE_BYTES:
        raise ImageValidationError(
            "File size exceeds the 5 MB maximum limit. Please upload a smaller image."
        )

    # Step 1: Verify structure and format using Pillow
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img_format = (img.format or "").upper()
            if img_format not in ALLOWED_PIL_FORMATS:
                raise ImageValidationError(
                    "Invalid image format detected. Only JPG, JPEG, and PNG images are allowed."
                )
            img.verify()
        with Image.open(io.BytesIO(raw_bytes)) as img_load:
            img_load.load()
    except ImageValidationError:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise ImageValidationError(
            "The uploaded file is corrupted or not a valid image."
        ) from exc

    # Step 2: Confirm pixel decodability with OpenCV Headless when available
    if cv2 is not None:
        np_buf = np.frombuffer(raw_bytes, dtype=np.uint8)
        decoded = cv2.imdecode(np_buf, cv2.IMREAD_COLOR)
        if decoded is None or decoded.size == 0:
            raise ImageValidationError(
                "Unable to decode image pixels. The file may be corrupted."
            )
        del np_buf, decoded

    return raw_bytes


def detect_image_mime(raw_bytes: bytes) -> str:
    """Return canonical MIME type ('image/jpeg' or 'image/png') from verified image bytes."""
    with Image.open(io.BytesIO(raw_bytes)) as img:
        fmt = (img.format or "").upper()
    if fmt == "PNG":
        return "image/png"
    return "image/jpeg"


def make_preview_data_uri(raw_bytes: bytes, max_dim: int = 320) -> str:
    """Create a compact base64 JPEG data URI for session-safe result previews."""
    with Image.open(io.BytesIO(raw_bytes)) as img:
        img = ImageOps.exif_transpose(img)
        rgb = img.convert("RGB")
        rgb.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=78, optimize=True)
    b64_data = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64_data}"


def preprocess_image_bytes(
    raw_bytes: bytes, target_size: Tuple[int, int] = TARGET_SIZE
) -> np.ndarray:
    """
    Decode image bytes, resize to target_size RGB, normalize to [0, 1],
    and return a float32 NCHW array of shape (1, 3, H, W).
    """
    if cv2 is not None:
        np_buf = np.frombuffer(raw_bytes, dtype=np.uint8)
        bgr_img = cv2.imdecode(np_buf, cv2.IMREAD_COLOR)
        del np_buf
        if bgr_img is None:
            raise ImageValidationError("Failed to decode image for preprocessing.")
        resized_bgr = cv2.resize(bgr_img, target_size, interpolation=cv2.INTER_AREA)
        del bgr_img
        rgb_img = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB)
        del resized_bgr
    else:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img = ImageOps.exif_transpose(img)
            rgb_img = np.asarray(
                img.convert("RGB").resize(target_size, Image.Resampling.BILINEAR),
                dtype=np.uint8,
            )

    normalized = rgb_img.astype(np.float32) / 255.0
    del rgb_img

    chw = np.transpose(normalized, (2, 0, 1))
    del normalized

    batch = np.expand_dims(chw, axis=0)
    return np.ascontiguousarray(batch, dtype=np.float32)
