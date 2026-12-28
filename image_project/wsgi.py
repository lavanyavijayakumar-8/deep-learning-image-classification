"""WSGI config for image_project (supports standard WSGI and Vercel serverless)."""

import os
from django.core.wsgi import get_wsgi_application

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "image_project.settings")

application = get_wsgi_application()

# Vercel Python runtime looks for `app`
app = application
