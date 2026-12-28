"""URL routing for the classifier application."""

from django.urls import path

from . import views

app_name = "classifier"

urlpatterns = [
    path("", views.home_view, name="home"),
    path("classify/", views.upload_view, name="upload"),
    path("result/<int:pk>/", views.result_view, name="result"),
    path("history/", views.history_view, name="history"),
    path("about/", views.about_view, name="about"),
]
