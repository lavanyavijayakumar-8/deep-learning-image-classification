"""Views for the Multi-Category Image Classification Website."""

import logging
import sys

from django.conf import settings
from django.core.files.base import ContentFile
from django.db import DatabaseError
from django.shortcuts import get_object_or_404, redirect, render

from .categories import CATEGORY_HIERARCHY
from .forms import ImageUploadForm
from .inference import (
    InferenceError,
    ModelNotTrainedError,
    classify_image_bytes,
    is_model_available,
)
from .models import ClassificationRecord
from .utils import ImageValidationError, make_preview_data_uri, validate_uploaded_image

logger = logging.getLogger(__name__)

CATEGORY_CARDS = [
    {
        "key": "plants",
        "title": "Plants",
        "image": "images/cat_plants.png",
        "description": "Classify healthy plants, diseased leaves, flowers, trees, and foliage.",
        "subcategories": [sub for _, sub in CATEGORY_HIERARCHY["plants"][1]],
        "accent": "success",
    },
    {
        "key": "animals",
        "title": "Animals",
        "image": "images/cat_animals.png",
        "description": "Identify dogs, cats, birds, elephants, and horses with CNN feature extraction.",
        "subcategories": [sub for _, sub in CATEGORY_HIERARCHY["animals"][1]],
        "accent": "info",
    },
    {
        "key": "waste",
        "title": "Waste",
        "image": "images/cat_waste.png",
        "description": "Sort plastic, paper, metal, glass, and organic waste for smart recycling.",
        "subcategories": [sub for _, sub in CATEGORY_HIERARCHY["waste"][1]],
        "accent": "warning",
    },
    {
        "key": "vehicles",
        "title": "Vehicles",
        "image": "images/cat_vehicles.png",
        "description": "Recognize cars, buses, motorbikes, trucks, and bicycles across scenes.",
        "subcategories": [sub for _, sub in CATEGORY_HIERARCHY["vehicles"][1]],
        "accent": "primary",
    },
    {
        "key": "medical_images",
        "title": "Medical Images",
        "image": "images/cat_medical.png",
        "description": "Analyze chest X-ray categories (educational use only, not a medical diagnosis).",
        "subcategories": [sub for _, sub in CATEGORY_HIERARCHY["medical_images"][1]],
        "accent": "danger",
    },
]


def home_view(request):
    """Landing page showcasing the project, 5 categories, and key features."""
    return render(
        request,
        "home.html",
        {
            "categories": CATEGORY_CARDS,
            "model_available": is_model_available(),
        },
    )


def upload_view(request):
    """Image upload & classification page with validation and lazy CNN inference."""
    form = ImageUploadForm()
    error_message = None

    if request.method == "POST":
        form = ImageUploadForm(request.POST, request.FILES)
        if not form.is_valid():
            error_message = "Please select a valid JPG, JPEG, or PNG image to classify."
        else:
            uploaded_file = form.cleaned_data["image"]
            try:
                raw_bytes = validate_uploaded_image(uploaded_file)
                result = classify_image_bytes(raw_bytes)

                record = ClassificationRecord(
                    predicted_category=result["main_category"],
                    predicted_subcategory=result["subcategory"],
                    confidence_score=result["confidence"],
                )
                if getattr(settings, "USE_EXTERNAL_MEDIA_STORAGE", False) or getattr(
                    settings, "PERSIST_UPLOADED_IMAGES_TO_DISK", True
                ):
                    record.image.save(uploaded_file.name, ContentFile(raw_bytes), save=False)
                record.save()

                if not record.image:
                    request.session[f"preview_uri_{record.pk}"] = make_preview_data_uri(
                        raw_bytes
                    )

                request.session[f"top_preds_{record.pk}"] = result["top_predictions"]
                return redirect("classifier:result", pk=record.pk)

            except ImageValidationError as exc:
                logger.warning("Image validation failed: %s", exc)
                error_message = str(exc)
            except ModelNotTrainedError as exc:
                logger.error("Classification blocked because model weights are missing: %s", exc)
                error_message = str(exc)
            except InferenceError as exc:
                logger.exception("CNN inference failed: %s", exc)
                sys.stderr.flush()
                error_message = f"Classification inference error: {exc}"
            except DatabaseError as exc:
                db_engine = settings.DATABASES.get("default", {}).get("ENGINE", "unknown")
                logger.exception(
                    "Database error saving classification record (db_engine=%s): %s",
                    db_engine,
                    exc,
                )
                sys.stderr.flush()
                if "does not exist" in str(exc).lower():
                    error_message = (
                        "Database tables are not initialized. "
                        "Please run database migrations on the production database."
                    )
                else:
                    error_message = (
                        "Database error while saving the classification record. "
                        "Check database connectivity and server logs."
                    )
            except Exception as exc:
                db_engine = settings.DATABASES.get("default", {}).get("ENGINE", "unknown")
                logger.exception(
                    "Unexpected error during image classification (type=%s, db_engine=%s): %s",
                    type(exc).__name__,
                    db_engine,
                    exc,
                )
                sys.stderr.flush()
                error_message = (
                    f"Image processing failed ({type(exc).__name__}). "
                    "Please check server logs for details."
                )

    return render(
        request,
        "upload.html",
        {
            "form": form,
            "error_message": error_message,
            "model_available": is_model_available(),
        },
    )


def result_view(request, pk: int):
    """Display classification result, confidence score, uploaded image, and disclaimer."""
    record = get_object_or_404(ClassificationRecord, pk=pk)
    top_predictions = request.session.get(f"top_preds_{record.pk}", [])
    preview_data_uri = request.session.get(f"preview_uri_{record.pk}")
    return render(
        request,
        "result.html",
        {
            "record": record,
            "top_predictions": top_predictions,
            "preview_data_uri": preview_data_uri,
        },
    )


def history_view(request):
    """Display previous classification records with thumbnails and result links."""
    records = ClassificationRecord.objects.all()[:50]
    return render(request, "history.html", {"records": records})


def about_view(request):
    """Project documentation page covering architecture, objectives, and limitations."""
    return render(
        request,
        "about.html",
        {
            "categories": CATEGORY_CARDS,
        },
    )
