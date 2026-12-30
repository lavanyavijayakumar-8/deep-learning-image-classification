"""Django form for validating uploaded images."""

from django import forms


class ImageUploadForm(forms.Form):
    """Form handling single-image upload with client & server validation."""

    image = forms.FileField(
        required=True,
        widget=forms.ClearableFileInput(
            attrs={
                "class": "d-none",
                "id": "imageInput",
                "accept": ".jpg,.jpeg,.png,image/jpeg,image/jpg,image/png",
            }
        ),
    )
