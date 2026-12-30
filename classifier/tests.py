"""
Automated test suite for the Multi-Category Image Classification Website.
Covers URL routing, missing model behavior, image validation, training,
end-to-end classification, medical disclaimer, and history tracking.
"""

import io
import sys
import tempfile
from pathlib import Path

from django.core.files.uploadedfile import SimpleUploadedFile
from django.template.context import BaseContext, RequestContext
from django.test import Client, TestCase, override_settings
from django.urls import reverse
from PIL import Image

from .cnn_model import CLASS_METADATA
from .inference import reset_cached_model
from .models import ClassificationRecord
from .training import train_cnn_model

# Workaround for Django 5.0.14 + Python 3.14 test client copy(context) bug
if sys.version_info >= (3, 14):
    def _safe_base_context_copy(self):
        duplicate = object.__new__(type(self))
        duplicate.__dict__.update(self.__dict__)
        duplicate.dicts = self.dicts[:]
        return duplicate

    BaseContext.__copy__ = _safe_base_context_copy
    RequestContext.__copy__ = _safe_base_context_copy


def make_jpeg_bytes(color=(30, 144, 255), size=(160, 160)) -> bytes:
    img = Image.new("RGB", size, color=color)
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


class ClassifierWebsiteTests(TestCase):
    def setUp(self):
        self.client = Client()
        reset_cached_model()

    def tearDown(self):
        reset_cached_model()

    def test_public_pages_render_ok(self):
        for url_name in ("classifier:home", "classifier:upload", "classifier:history", "classifier:about"):
            response = self.client.get(reverse(url_name))
            self.assertEqual(response.status_code, 200)

    def test_missing_model_shows_training_required_message(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            missing_weights = Path(tmp_dir) / "does_not_exist.pth"
            with override_settings(MODEL_WEIGHTS_PATH=missing_weights):
                reset_cached_model()
                upload_file = SimpleUploadedFile(
                    "sample.jpg", make_jpeg_bytes(), content_type="image/jpeg"
                )
                response = self.client.post(
                    reverse("classifier:upload"), {"image": upload_file}
                )
                self.assertEqual(response.status_code, 200)
                self.assertContains(response, "Model training is required before classification.")
                self.assertEqual(ClassificationRecord.objects.count(), 0)

    def test_invalid_extension_and_corrupted_image_rejected(self):
        # Unsupported extension
        bad_ext = SimpleUploadedFile("notes.txt", b"hello world", content_type="text/plain")
        resp1 = self.client.post(reverse("classifier:upload"), {"image": bad_ext})
        self.assertEqual(resp1.status_code, 200)
        self.assertContains(resp1, "Unsupported file extension")

        # Corrupted JPEG bytes
        corrupt_jpg = SimpleUploadedFile("broken.jpg", b"not-a-real-jpeg", content_type="image/jpeg")
        resp2 = self.client.post(reverse("classifier:upload"), {"image": corrupt_jpg})
        self.assertEqual(resp2.status_code, 200)
        self.assertContains(resp2, "corrupted or not a valid image")

    def test_oversized_image_rejected(self):
        oversized = SimpleUploadedFile(
            "huge.jpg", b"x" * (5 * 1024 * 1024 + 10), content_type="image/jpeg"
        )
        resp = self.client.post(reverse("classifier:upload"), {"image": oversized})
        self.assertEqual(resp.status_code, 200)
        self.assertContains(resp, "5 MB maximum limit")

    def test_train_and_classify_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            dataset_dir = tmp_path / "dataset"
            media_dir = tmp_path / "media"
            weights_path = tmp_path / "cnn_weights.pth"

            # Populate 3 real sample images per 2 classes so training runs fast
            sample_classes = [
                ("Plants", (34, 139, 34)),
                ("Medical_Images", (200, 200, 200)),
            ]
            for cat_folder, rgb in sample_classes:
                sub_dir = dataset_dir / cat_folder
                sub_dir.mkdir(parents=True, exist_ok=True)
                for i in range(5):
                    Image.new("RGB", (64, 64), color=rgb).save(sub_dir / f"img_{i}.png")

            summary = train_cnn_model(
                dataset_dir=dataset_dir,
                output_weights_path=weights_path,
                epochs=2,
                batch_size=2,
            )
            self.assertTrue(weights_path.is_file())
            self.assertLess(summary["model_size_mb"], 20.0)

            with override_settings(MODEL_WEIGHTS_PATH=weights_path, MEDIA_ROOT=media_dir):
                reset_cached_model()
                upload_file = SimpleUploadedFile(
                    "leaf.jpg", make_jpeg_bytes(color=(34, 139, 34)), content_type="image/jpeg"
                )
                response = self.client.post(
                    reverse("classifier:upload"), {"image": upload_file}, follow=True
                )
                self.assertEqual(response.status_code, 200)
                self.assertEqual(ClassificationRecord.objects.count(), 1)

                record = ClassificationRecord.objects.first()
                self.assertIn(record.predicted_category, {"Plants", "Animals", "Waste", "Vehicles", "Medical Images"})
                self.assertGreater(record.confidence_score, 0.0)
                self.assertContains(response, record.predicted_subcategory)

                # Verify history page shows the saved record
                hist_resp = self.client.get(reverse("classifier:history"))
                self.assertEqual(hist_resp.status_code, 200)
                self.assertContains(hist_resp, record.predicted_subcategory)

    def test_medical_disclaimer_displayed_for_medical_prediction(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            with override_settings(MEDIA_ROOT=Path(tmp_dir)):
                rec = ClassificationRecord.objects.create(
                    image=SimpleUploadedFile("xray.jpg", make_jpeg_bytes(), content_type="image/jpeg"),
                    predicted_category="Medical Images",
                    predicted_subcategory="Normal Chest X-ray",
                    confidence_score=91.5,
                )
                resp = self.client.get(reverse("classifier:result", args=[rec.pk]))
                self.assertEqual(resp.status_code, 200)
                self.assertContains(resp, "not a medical diagnosis")

    def test_serverless_upload_skips_local_disk_write_and_preserves_preview(self):
        with override_settings(
            PERSIST_UPLOADED_IMAGES_TO_DISK=False,
            USE_EXTERNAL_MEDIA_STORAGE=False,
        ):
            reset_cached_model()
            upload_file = SimpleUploadedFile(
                "plant.jpg", make_jpeg_bytes(color=(34, 139, 34)), content_type="image/jpeg"
            )
            response = self.client.post(
                reverse("classifier:upload"), {"image": upload_file}, follow=True
            )
            self.assertEqual(response.status_code, 200)
            self.assertEqual(ClassificationRecord.objects.count(), 1)
            rec = ClassificationRecord.objects.first()
            self.assertFalse(bool(rec.image))
            self.assertContains(response, "data:image/jpeg;base64,")

            hist_resp = self.client.get(reverse("classifier:history"))
            self.assertEqual(hist_resp.status_code, 200)
            self.assertContains(hist_resp, rec.predicted_subcategory)

    def test_valid_jpg_jpeg_png_with_missing_or_generic_mime_accepted(self):
        def make_png_bytes() -> bytes:
            img = Image.new("RGB", (64, 64), color=(10, 120, 200))
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            return buf.getvalue()

        cases = [
            ("photo.jpg", make_jpeg_bytes(), ""),
            ("photo.jpeg", make_jpeg_bytes(), "application/octet-stream"),
            ("photo.PNG", make_png_bytes(), "image/x-png"),
        ]
        with override_settings(
            PERSIST_UPLOADED_IMAGES_TO_DISK=False,
            USE_EXTERNAL_MEDIA_STORAGE=False,
        ):
            reset_cached_model()
            for fname, data, mime in cases:
                upload_file = SimpleUploadedFile(fname, data, content_type=mime)
                resp = self.client.post(
                    reverse("classifier:upload"), {"image": upload_file}, follow=True
                )
                self.assertEqual(resp.status_code, 200)
                self.assertContains(resp, "data:image/jpeg;base64,")

    def test_disguised_unsupported_image_format_rejected(self):
        gif_buf = io.BytesIO()
        Image.new("RGB", (64, 64), color=(255, 0, 0)).save(gif_buf, format="GIF")
        disguised = SimpleUploadedFile(
            "anim.jpg", gif_buf.getvalue(), content_type="image/jpeg"
        )
        resp = self.client.post(reverse("classifier:upload"), {"image": disguised})
        self.assertEqual(resp.status_code, 200)
        self.assertContains(resp, "Invalid image format detected")

    def test_rgba_and_grayscale_images_classify_and_compress_preview(self):
        rgba_buf = io.BytesIO()
        Image.new("RGBA", (800, 600), color=(34, 139, 34, 180)).save(rgba_buf, format="PNG")

        gray_buf = io.BytesIO()
        Image.new("L", (800, 600), color=180).save(gray_buf, format="JPEG")

        with override_settings(
            PERSIST_UPLOADED_IMAGES_TO_DISK=False,
            USE_EXTERNAL_MEDIA_STORAGE=False,
        ):
            reset_cached_model()
            for fname, data, mime in [
                ("alpha.png", rgba_buf.getvalue(), "image/png"),
                ("xray_gray.jpg", gray_buf.getvalue(), "image/jpeg"),
            ]:
                upload_file = SimpleUploadedFile(fname, data, content_type=mime)
                resp = self.client.post(
                    reverse("classifier:upload"), {"image": upload_file}, follow=True
                )
                self.assertEqual(resp.status_code, 200)
                self.assertContains(resp, "data:image/jpeg;base64,")

    def test_unexpected_exception_logs_full_traceback(self):
        from unittest.mock import patch
        from django.db import DatabaseError
        from .inference import InferenceError

        upload_file = SimpleUploadedFile(
            "sample.jpg", make_jpeg_bytes(), content_type="image/jpeg"
        )
        with patch(
            "classifier.views.ClassificationRecord.save",
            side_effect=RuntimeError("simulated runtime error"),
        ):
            with self.assertLogs("classifier.views", level="ERROR") as cm:
                resp = self.client.post(
                    reverse("classifier:upload"), {"image": upload_file}
                )
            self.assertEqual(resp.status_code, 200)
            self.assertContains(resp, "Image processing failed (RuntimeError).")
            log_output = "\n".join(cm.output)
            self.assertIn("RuntimeError", log_output)
            self.assertIn("simulated runtime error", log_output)

        upload_file2 = SimpleUploadedFile(
            "sample2.jpg", make_jpeg_bytes(), content_type="image/jpeg"
        )
        with patch(
            "classifier.views.ClassificationRecord.save",
            side_effect=DatabaseError('relation "classifier_classificationrecord" does not exist'),
        ):
            with self.assertLogs("classifier.views", level="ERROR"):
                resp2 = self.client.post(
                    reverse("classifier:upload"), {"image": upload_file2}
                )
            self.assertEqual(resp2.status_code, 200)
            self.assertContains(resp2, "Database tables are not initialized.")

        upload_file3 = SimpleUploadedFile(
            "sample3.jpg", make_jpeg_bytes(), content_type="image/jpeg"
        )
        with patch(
            "classifier.views.classify_image_bytes",
            side_effect=InferenceError("mock onnx failure"),
        ):
            with self.assertLogs("classifier.views", level="ERROR"):
                resp3 = self.client.post(
                    reverse("classifier:upload"), {"image": upload_file3}
                )
            self.assertEqual(resp3.status_code, 200)
            self.assertContains(resp3, "Classification inference error: mock onnx failure")
