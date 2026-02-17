from django.db import models
from django.contrib.auth import get_user_model

User = get_user_model()


class Product(models.Model):
    title = models.CharField(max_length=200)
    description = models.TextField(blank=True, null=True)
    price_range = models.CharField(max_length=100, blank=True, null=True, help_text="Estimated price range for the product")
    is_active = models.BooleanField(default=True)
    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name='products')
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)
    
    class Meta:
        ordering = ['-created_at']
        verbose_name_plural = 'Products'
    
    def __str__(self):
        return f"{self.title}"


class Lead(models.Model):
    STATUS_CHOICES = [
        ('pending', 'Pending'),
        ('in_progress', 'In Progress'),
        ('completed', 'Completed'),
        ('rejected', 'Rejected'),
        ('converted', 'Converted'),
        ('callback_scheduled', 'Callback Scheduled'),
    ]
    
    LANGUAGE_CHOICES = [
        ('en', 'English'),
        ('hi', 'Hindi'),
        ('zh', 'Chinese'),
        ('fr', 'French'),
    ]
    
    name = models.CharField(max_length=100)
    phone_number = models.CharField(max_length=20)
    product_interested = models.CharField(max_length=200, blank=True, null=True)  # Keep for backward compatibility
    product = models.ForeignKey(Product, on_delete=models.CASCADE, related_name='leads', null=True, blank=True)
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default='pending')
    preferred_language = models.CharField(max_length=5, choices=LANGUAGE_CHOICES, default='en', help_text="Preferred language for calling")
    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name='leads')
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)
    notes = models.TextField(blank=True, null=True)
    callback_scheduled_at = models.DateTimeField(blank=True, null=True, help_text="When to call back this lead")
    original_lead = models.ForeignKey('self', on_delete=models.CASCADE, null=True, blank=True, help_text="Original lead if this is a callback")
    scheduled_call_at = models.DateTimeField(blank=True, null=True, help_text="When to initiate the first call to this lead")
    scheduled_call_processed = models.BooleanField(default=False, help_text="Whether the scheduled initial call has been initiated")
    
    # Advanced lead scoring and intelligence fields (added for enhancements)
    lead_score = models.IntegerField(default=0, help_text="Automated lead score 0-100")
    lead_warmth_score = models.FloatField(default=0.0, help_text="Lead warmth score 0-1")
    optimal_call_time = models.TimeField(blank=True, null=True, help_text="Predicted best time to call")
    preferred_budget_range = models.CharField(max_length=100, blank=True, null=True, help_text="Extracted budget range from conversations")
    preferred_locations = models.JSONField(default=list, blank=True, help_text="Preferred locations extracted from conversations")
    timeline_preference = models.CharField(max_length=100, blank=True, null=True, help_text="Timeline preference (e.g., 'within 1 month')")
    extracted_preferences = models.JSONField(default=dict, blank=True, help_text="Additional preferences extracted from conversations")
    consent_for_recording = models.BooleanField(default=False, help_text="Consent for call recording")
    opt_out_requested = models.BooleanField(default=False, help_text="Lead has opted out of calls")
    
    class Meta:
        ordering = ['-created_at']
    
    def __str__(self):
        return f"{self.name} - {self.product.title if self.product else 'No Product'}"


class CSVUpload(models.Model):
    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name='csv_uploads')
    file = models.FileField(upload_to='csv_uploads/')
    uploaded_at = models.DateTimeField(auto_now_add=True)
    processed = models.BooleanField(default=False)
    total_records = models.IntegerField(default=0)
    processed_records = models.IntegerField(default=0)
    
    def __str__(self):
        return f"CSV Upload by {self.user.username} - {self.uploaded_at}"