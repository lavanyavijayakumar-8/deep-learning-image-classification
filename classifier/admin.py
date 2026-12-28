"""Django admin registration for ClassificationRecord."""

from django.contrib import admin

from .models import ClassificationRecord


@admin.register(ClassificationRecord)
class ClassificationRecordAdmin(admin.ModelAdmin):
    list_display = (
        "id",
        "predicted_category",
        "predicted_subcategory",
        "confidence_score",
        "created_at",
    )
    list_filter = ("predicted_category", "created_at")
    search_fields = ("predicted_category", "predicted_subcategory")
    readonly_fields = ("created_at",)
