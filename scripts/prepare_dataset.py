"""
Automated Dataset Preparation Script for VisionCNN.

Downloads ~30 publicly available, openly licensed (Public Domain / CC0 / CC-BY / CC-BY-SA)
images per category from Wikimedia Commons for:
    - Plants
    - Animals
    - Waste
    - Vehicles
    - Medical_Images

Features:
- Pre-flight internet & Wikimedia Commons API connectivity check.
- Automatic retry with exponential backoff on transient HTTP/network errors.
- Resizes all images to 64x64 pixels and saves optimized JPEGs.
- Enforces a strict < 25 MB total dataset size limit.
- Validates every image with Pillow and OpenCV Headless and removes corrupted files.
"""

import io
import json
import socket
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset"

TARGET_PER_CATEGORY = 30
TARGET_SIZE = (64, 64)
MAX_DATASET_BYTES = 25 * 1024 * 1024  # 25 MB strict cap
MAX_RETRIES = 3

USER_AGENT = (
    "VisionCNN-EducationalDatasetPrep/1.0 "
    "(https://commons.wikimedia.org; educational-project)"
)

ALLOWED_LICENSE_KEYWORDS = (
    "cc0",
    "public domain",
    "cc by",
    "cc-by",
    "pd",
)

CATEGORY_QUERIES: Dict[str, List[str]] = {
    "Plants": [
        "flower plant garden",
        "green leaf tree",
        "potted plant leaves",
    ],
    "Animals": [
        "domestic dog",
        "domestic cat",
        "wild bird perched",
        "african elephant",
        "horse standing",
        "golden retriever dog",
        "tabby cat portrait",
    ],
    "Waste": [
        "plastic bottles recycling",
        "waste paper recycling",
        "scrap metal recycling",
        "glass bottles recycling",
        "organic compost waste",
    ],
    "Vehicles": [
        "automobile sedan car",
        "public transit bus",
        "motorcycle bike",
        "delivery truck",
        "bicycle parked",
        "city bus street",
        "hatchback car",
    ],
    "Medical_Images": [
        "chest x-ray",
        "normal chest radiograph",
        "pneumonia chest radiograph",
        "chest radiograph pa",
        "thorax x-ray",
        "radiograph lungs",
        "xray chest",
        "medical radiograph",
    ],
}


def check_connectivity() -> None:
    """Verify DNS resolution and Wikimedia Commons API reachability before downloading."""
    test_url = (
        "https://commons.wikimedia.org/w/api.php"
        "?action=query&meta=siteinfo&format=json"
    )
    req = urllib.request.Request(test_url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            if resp.status != 200:
                raise RuntimeError(f"Wikimedia Commons returned HTTP {resp.status}")
            json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise ConnectionError(
            f"Cannot reach Wikimedia Commons API ({exc.reason}). "
            "Check your internet connection, DNS, or firewall/sandbox network permissions."
        ) from exc
    except (socket.timeout, TimeoutError) as exc:
        raise ConnectionError(
            "Timed out connecting to Wikimedia Commons API. Please retry."
        ) from exc


def fetch_url_with_retry(url: str, timeout: int = 15, retries: int = MAX_RETRIES) -> bytes:
    """Fetch raw bytes from URL with exponential backoff retry on transient errors."""
    last_exc = None
    for attempt in range(1, retries + 1):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            last_exc = exc
            if exc.code in (429, 500, 502, 503, 504) and attempt < retries:
                wait_sec = 2 ** attempt
                time.sleep(wait_sec)
                continue
            raise
        except (urllib.error.URLError, socket.timeout, TimeoutError, ConnectionResetError) as exc:
            last_exc = exc
            if attempt < retries:
                time.sleep(2 ** attempt)
                continue
            raise
    raise RuntimeError(f"Failed to fetch {url}: {last_exc}")


def is_open_license(license_name: str) -> bool:
    """Verify the image carries an open/public license."""
    if not license_name:
        return False
    lower = license_name.lower()
    if "non-commercial" in lower or "nc" in lower.split("-"):
        return False
    return any(kw in lower for kw in ALLOWED_LICENSE_KEYWORDS)


def fetch_wikimedia_candidates(query: str, limit: int = 25) -> List[Tuple[str, str, str]]:
    """Query Wikimedia Commons API for openly licensed JPEG/PNG image thumbnails."""
    params = {
        "action": "query",
        "generator": "search",
        "gsrsearch": f"filetype:bitmap {query}",
        "gsrnamespace": "6",
        "gsrlimit": str(limit),
        "prop": "imageinfo",
        "iiprop": "url|mime|extmetadata",
        "iiurlwidth": "256",
        "format": "json",
    }
    url = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(params)
    raw = fetch_url_with_retry(url, timeout=15)
    data = json.loads(raw.decode("utf-8"))

    pages = data.get("query", {}).get("pages", {})
    results: List[Tuple[str, str, str]] = []
    for page in pages.values():
        infos = page.get("imageinfo", [])
        if not infos:
            continue
        info = infos[0]
        mime = info.get("mime", "")
        if mime not in ("image/jpeg", "image/png"):
            continue
        extmeta = info.get("extmetadata", {})
        license_name = extmeta.get("LicenseShortName", {}).get("value", "")
        if not is_open_license(license_name):
            continue
        thumb_url = info.get("thumburl") or info.get("url")
        title = page.get("title", "Unknown")
        if thumb_url:
            results.append((thumb_url, license_name, title))
    return results


def download_and_optimize_image(url: str, dest_path: Path) -> bool:
    """Download image bytes, validate with Pillow & OpenCV, resize to 64x64, and save optimized JPEG."""
    raw_bytes = fetch_url_with_retry(url, timeout=15)
    if not raw_bytes:
        return False

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img.verify()
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError):
        return False

    np_buf = np.frombuffer(raw_bytes, dtype=np.uint8)
    decoded = cv2.imdecode(np_buf, cv2.IMREAD_COLOR)
    if decoded is None or decoded.size == 0:
        return False

    with Image.open(io.BytesIO(raw_bytes)) as img:
        rgb = img.convert("RGB")
        resized = rgb.resize(TARGET_SIZE, Image.Resampling.LANCZOS)
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        resized.save(dest_path, format="JPEG", quality=85, optimize=True)

    return True


def get_dataset_size_bytes() -> int:
    """Calculate total size of all files in dataset/."""
    total = 0
    for p in DATASET_DIR.rglob("*"):
        if p.is_file():
            total += p.stat().st_size
    return total


def validate_and_clean_category(cat_dir: Path) -> int:
    """Validate all image files directly in cat_dir and remove any corrupted ones."""
    valid_count = 0
    for img_path in sorted(cat_dir.iterdir()):
        if not img_path.is_file() or img_path.name == ".gitkeep":
            continue
        is_valid = True
        try:
            with Image.open(img_path) as img:
                img.verify()
            raw = img_path.read_bytes()
            arr = np.frombuffer(raw, dtype=np.uint8)
            dec = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if dec is None or dec.size == 0:
                is_valid = False
        except Exception:
            is_valid = False

        if is_valid:
            valid_count += 1
        else:
            print(f"  Removing corrupted file: {img_path}")
            img_path.unlink(missing_ok=True)
    return valid_count


def main():
    print(f"Dataset directory: {DATASET_DIR}")
    print("Checking internet connectivity and Wikimedia Commons API access...")
    try:
        check_connectivity()
        print("Connectivity OK: Wikimedia Commons API is reachable.\n")
    except ConnectionError as exc:
        print(f"CONNECTIVITY ERROR: {exc}")
        sys.exit(1)

    print(f"Target: {TARGET_PER_CATEGORY} images/category | 64x64 RGB | Max total size: 25 MB\n")

    seen_urls = set()
    size_limit_hit = False

    for category, queries in CATEGORY_QUERIES.items():
        cat_dir = DATASET_DIR / category
        cat_dir.mkdir(parents=True, exist_ok=True)

        existing = [
            p for p in cat_dir.iterdir()
            if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png")
        ]
        count = len(existing)
        print(f"[{category}] Current valid images: {count}/{TARGET_PER_CATEGORY}")

        for query in queries:
            if count >= TARGET_PER_CATEGORY or size_limit_hit:
                break
            try:
                candidates = fetch_wikimedia_candidates(query, limit=25)
            except Exception as exc:
                print(f"  Query '{query}' failed after retries: {exc}")
                continue

            for url, license_name, title in candidates:
                if count >= TARGET_PER_CATEGORY:
                    break
                if get_dataset_size_bytes() >= MAX_DATASET_BYTES:
                    print("  STOP: 25 MB dataset size limit reached.")
                    size_limit_hit = True
                    break
                if url in seen_urls:
                    continue
                seen_urls.add(url)

                idx = count + 1
                dest = cat_dir / f"{category.lower()}_{idx:03d}.jpg"
                while dest.exists():
                    idx += 1
                    dest = cat_dir / f"{category.lower()}_{idx:03d}.jpg"

                try:
                    if download_and_optimize_image(url, dest):
                        count += 1
                except Exception:
                    dest.unlink(missing_ok=True)
                time.sleep(0.1)

        print(f"[{category}] Ready: {count} images")

    print("\n--- Final Dataset Verification ---")
    total_valid = 0
    for category in CATEGORY_QUERIES:
        cat_dir = DATASET_DIR / category
        valid = validate_and_clean_category(cat_dir)
        total_valid += valid
        print(f"  {category:<16}: {valid} valid images")

    total_bytes = get_dataset_size_bytes()
    total_mb = total_bytes / (1024 * 1024)
    print(f"\nTotal valid images : {total_valid}")
    print(f"Total dataset size : {total_mb:.4f} MB (limit: 25.00 MB)")

    if total_valid == 0:
        print("ERROR: No valid images are present in dataset/.")
        sys.exit(1)
    if total_mb >= 25.0:
        print("ERROR: Dataset exceeded 25 MB limit.")
        sys.exit(1)


if __name__ == "__main__":
    main()
