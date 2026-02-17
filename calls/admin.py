from django.contrib import admin
from .models import Call, CallAnalytics, BotSettings, ProductDemo


@admin.register(Call)
class CallAdmin(admin.ModelAdmin):
    list_display = ['lead', 'user', 'status', 'started_at', 'duration', 'conversion_status']
    list_filter = ['status', 'conversion_status', 'started_at', 'user']
    search_fields = ['lead__name', 'lead__phone_number', 'twilio_call_sid']
    readonly_fields = ['started_at', 'ended_at', 'twilio_call_sid']
    fieldsets = (
        ('Call Information', {
            'fields': ('lead', 'user', 'twilio_call_sid', 'status')
        }),
        ('Timing', {
            'fields': ('started_at', 'ended_at', 'duration')
        }),
        ('Content', {
            'fields': ('transcription', 'call_summary', 'recording_url'),
            'classes': ('collapse',)
        }),
        ('Context & Callback', {
            'fields': ('product_context', 'callback_state', 'callback_scheduled_time'),
            'classes': ('collapse',)
        }),
        ('Conversion', {
            'fields': ('conversion_status',)
        }),
    )
    ordering = ['-started_at']


@admin.register(CallAnalytics)
class CallAnalyticsAdmin(admin.ModelAdmin):
    list_display = ['user', 'date', 'total_calls', 'completed_calls', 'converted_calls', 'dropped_calls']
    list_filter = ['date', 'user']
    search_fields = ['user__username']
    readonly_fields = ['date']
    ordering = ['-date']


@admin.register(BotSettings)
class BotSettingsAdmin(admin.ModelAdmin):
    list_display = ['user', 'bot_voice', 'twilio_account_sid', 'twilio_phone_number', 'created_at', 'updated_at']
    list_filter = ['bot_voice', 'created_at']
    search_fields = ['user__username']
    readonly_fields = ['created_at', 'updated_at']
    fieldsets = (
        ('User', {
            'fields': ('user',)
        }),
        ('Voice Settings', {
            'fields': ('bot_voice',)
        }),
        ('Message Settings', {
            'fields': (
                'greeting_message',
                'greeting_english', 'greeting_hindi', 'greeting_chinese', 'greeting_french',
            )
        }),
        ('Twilio Credentials', {
            'fields': (
                'twilio_account_sid', 'twilio_auth_token', 'twilio_phone_number',
            )
        }),
        ('OpenAI Credentials', {
            'fields': ('openai_api_key',)
        }),
        ('Timestamps', {
            'fields': ('created_at', 'updated_at'),
            'classes': ('collapse',)
        }),
    )
    ordering = ['-updated_at']


@admin.register(ProductDemo)
class ProductDemoAdmin(admin.ModelAdmin):
    list_display = ['lead_name', 'product_title', 'scheduled_at', 'status', 'user']
    list_filter = ['status', 'scheduled_at', 'user']
    search_fields = ['lead_name', 'lead_phone', 'product_title', 'notes']
    readonly_fields = ['created_at']
    ordering = ['-scheduled_at']