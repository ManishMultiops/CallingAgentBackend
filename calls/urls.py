from django.urls import path, include
from rest_framework.routers import DefaultRouter
from . import views
from . import webhook_views

router = DefaultRouter()
router.register(r'calls', views.CallViewSet)
router.register(r'analytics', views.CallAnalyticsViewSet)
router.register(r'bot-settings', views.BotSettingsViewSet, basename='botsettings')
router.register(r'visits', views.VisitAppointmentViewSet, basename='visits')

urlpatterns = [
    path('', include(router.urls)),
    # Twilio webhooks
    path('webhook/twiml/<int:call_id>/', webhook_views.twiml_webhook, name='twiml_webhook'),
    path('webhook/process_speech/<int:call_id>/', webhook_views.process_speech, name='process_speech'),
    path('webhook/status_callback/<int:call_id>/', webhook_views.status_callback, name='status_callback'),
]
