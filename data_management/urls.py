from django.urls import path, include
from rest_framework.routers import DefaultRouter
from . import views

router = DefaultRouter()
router.register(r'properties', views.PropertyViewSet)
router.register(r'leads', views.LeadViewSet)
router.register(r'csv-uploads', views.CSVUploadViewSet)

urlpatterns = [
    path('', include(router.urls)),
]
