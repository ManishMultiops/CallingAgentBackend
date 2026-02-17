from django.contrib import admin
from .models import Product, Lead, CSVUpload


@admin.register(Product)
class ProductAdmin(admin.ModelAdmin):
    list_display = ['title', 'user', 'created_at']
    list_filter = ['created_at', 'user']
    search_fields = ['title', 'description']
    fieldsets = (
        ('Basic Information', {
            'fields': ('title', 'user')
        }),
        ('Details', {
            'fields': ('description',)
        }),
    )
    ordering = ['-created_at']


@admin.register(Lead)
class LeadAdmin(admin.ModelAdmin):
    list_display = ['name', 'phone_number', 'product', 'status', 'scheduled_call_at', 'scheduled_call_processed', 'user', 'created_at']
    list_filter = ['status', 'created_at', 'user', 'scheduled_call_processed']
    search_fields = ['name', 'phone_number', 'product_interested']
    list_editable = ['status']
    fieldsets = (
        ('Lead Information', {
            'fields': ('name', 'phone_number', 'user', 'status')
        }),
        ('Product Interest', {
            'fields': ('product', 'product_interested')
        }),
        ('Scheduled Calling', {
            'fields': ('scheduled_call_at', 'scheduled_call_processed')
        }),
        ('Callback Information', {
            'fields': ('callback_scheduled_at', 'original_lead'),
            'classes': ('collapse',)
        }),
        ('Notes', {
            'fields': ('notes',)
        }),
    )
    ordering = ['-created_at']


@admin.register(CSVUpload)
class CSVUploadAdmin(admin.ModelAdmin):
    list_display = ['user', 'uploaded_at', 'processed', 'total_records', 'processed_records']
    list_filter = ['processed', 'uploaded_at', 'user']
    search_fields = ['user__username']
    readonly_fields = ['uploaded_at', 'total_records', 'processed_records']
    fieldsets = (
        ('Upload Information', {
            'fields': ('user', 'file', 'uploaded_at')
        }),
        ('Processing Status', {
            'fields': ('processed', 'total_records', 'processed_records')
        }),
    )
    ordering = ['-uploaded_at']
