"""Database models for storing image classification history."""

from django.db import models


class ClassificationRecord(models.Model):
    """Stores each uploaded image and its CNN classification output."""

    image = models.ImageField(upload_to="uploads/%Y/%m/%d/")
    predicted_category = models.CharField(max_length=100)
    predicted_subcategory = models.CharField(max_length=100)
    confidence_score = models.FloatField(help_text="Softmax probability percentage (0-100).")
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]
        verbose_name = "Classification Record"
        verbose_name_plural = "Classification Records"

    def __str__(self) -> str:
        return (
            f"{self.predicted_category} - {self.predicted_subcategory} "
            f"({self.confidence_score:.2f}%)"
        )

    @property
    def is_medical(self) -> bool:
        return self.predicted_category == "Medical Images"
