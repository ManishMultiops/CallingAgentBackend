from django.db import models
from django.contrib.auth import get_user_model
from data_management.models import Lead

User = get_user_model()

class Call(models.Model):
    STATUS_CHOICES = [
        ('initiated', 'Initiated'),
        ('ringing', 'Ringing'),
        ('in_progress', 'In Progress'),
        ('completed', 'Completed'),
        ('busy', 'Busy'),
        ('no_answer', 'No Answer'),
        ('failed', 'Failed'),
        ('canceled', 'Canceled'),
    ]
    
    CONVERSION_STATUS_CHOICES = [
        ('pending', 'Pending'),
        ('converted', 'Converted'),
        ('not_interested', 'Not Interested'),
        ('callback_requested', 'Callback Requested'),
    ]
    
    lead = models.ForeignKey(Lead, on_delete=models.CASCADE, related_name='calls')
    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name='calls')
    twilio_call_sid = models.CharField(max_length=100, blank=True, null=True)
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default='initiated')
    started_at = models.DateTimeField(auto_now_add=True)
    ended_at = models.DateTimeField(blank=True, null=True)
    duration = models.IntegerField(default=0, help_text="Duration in seconds")
    recording_url = models.URLField(blank=True, null=True)
    recording_file = models.FileField(upload_to='call_recordings/', blank=True, null=True)
    transcription = models.TextField(blank=True, null=True)
    call_summary = models.TextField(blank=True, null=True)
    product_context = models.TextField(blank=True, null=True, help_text="Context about the product being discussed")
    callback_state = models.BooleanField(default=False, help_text="Whether callback is being scheduled")
    callback_scheduled_time = models.DateTimeField(blank=True, null=True, help_text="When to call back")
    conversion_status = models.CharField(max_length=20, choices=CONVERSION_STATUS_CHOICES, default='pending')
    
    # Advanced analytics fields (added for enhancements)
    sentiment_score = models.CharField(max_length=20, blank=True, null=True, help_text="positive/neutral/negative sentiment")
    sentiment_confidence = models.FloatField(default=0.0, help_text="Sentiment confidence score 0-1")
    quality_score = models.IntegerField(default=0, help_text="Call quality score 0-100")
    extracted_topics = models.JSONField(default=list, blank=True, help_text="Key topics extracted from conversation")
    conversion_probability = models.FloatField(default=0.0, help_text="Predicted conversion probability 0-1")
    competitor_mentions = models.JSONField(default=list, blank=True, help_text="Competitor names mentioned in call")
    objection_types = models.JSONField(default=list, blank=True, help_text="Types of objections raised")

    
    def __str__(self):
        return f"Call to {self.lead.name} - {self.status}"


class CallAnalytics(models.Model):
    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name='analytics')
    date = models.DateField()
    total_calls = models.IntegerField(default=0)
    completed_calls = models.IntegerField(default=0)
    converted_calls = models.IntegerField(default=0)
    dropped_calls = models.IntegerField(default=0)
    total_duration = models.IntegerField(default=0)  # in seconds
    
    class Meta:
        unique_together = ['user', 'date']
        ordering = ['-date']
    
    def __str__(self):
        return f"Analytics for {self.user.username} - {self.date}"


class ProductDemo(models.Model):
    """Scheduled product demos"""
    lead = models.ForeignKey('data_management.Lead', on_delete=models.CASCADE, related_name='product_demos')
    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name='product_demos')
    scheduled_at = models.DateTimeField()
    created_at = models.DateTimeField(auto_now_add=True)
    notes = models.TextField(blank=True, null=True)
    status = models.CharField(max_length=20, default='scheduled', help_text="scheduled | completed | canceled")
    
    # Denormalized fields for easy access by other teams
    lead_name = models.CharField(max_length=100, blank=True, null=True)
    lead_phone = models.CharField(max_length=20, blank=True, null=True)
    product_title = models.CharField(max_length=200, blank=True, null=True)

    class Meta:
        ordering = ['-scheduled_at']

    def __str__(self):
        return f"Demo for {self.lead_name or self.lead.name} at {self.scheduled_at}"

class BotSettings(models.Model):
    """Bot configuration settings for each user"""
    
    LANGUAGE_CHOICES = [
        ('en', 'English'),
        ('hi', 'Hindi'),
        ('zh', 'Chinese'),
        ('fr', 'French'),
    ]
    
    VOICE_CHOICES = [
        # English - Female
        ('Polly.Joanna-Neural', 'Joanna (Neural) - English Female'),
        ('Polly.Salli-Neural', 'Salli (Neural) - English Female'),
        # English - Male
        ('Polly.Matthew-Neural', 'Matthew (Neural) - English Male'),
        ('Polly.Joey-Neural', 'Joey (Neural) - English Male'),
        # Google Wavenet - English (US)
        ('Google.en-US-Wavenet-A', 'Google Wavenet A - English Male (Neutral, professional)'),
        ('Google.en-US-Wavenet-B', 'Google Wavenet B - English Male (Deeper, authoritative)'),
        ('Google.en-US-Wavenet-C', 'Google Wavenet C - English Female (Light, friendly)'),
        ('Google.en-US-Wavenet-D', 'Google Wavenet D - English Male (Warm, conversational) – Recommended'),
        ('Google.en-US-Wavenet-E', 'Google Wavenet E - English Female (Bright, cheerful)'),
        ('Google.en-US-Wavenet-F', 'Google Wavenet F - English Female (Professional, clear) – Recommended'),
        ('Google.en-US-Wavenet-G', 'Google Wavenet G - English Female (Softer, gentle)'),
        ('Google.en-US-Wavenet-H', 'Google Wavenet H - English Female (Warm, melodic)'),
        ('Google.en-US-Wavenet-I', 'Google Wavenet I - English Male (Deep, resonant)'),
        ('Google.en-US-Wavenet-J', 'Google Wavenet J - English Male (Energetic, engaging)'),
        # Other languages
        ('Polly.Zhiyu-Neural', 'Zhiyu (Neural) - Chinese Female'),
        ('Polly.Kajal-Neural', 'Kajal (Neural) - Hindi Female (Deeper)'),
        ('Polly.Aditi-Neural', 'Aditi (Neural) - Hindi Female (Lighter)'),
        ('Polly.Lea-Neural', 'Lea (Neural) - French Female'),
    ]
    
    PROVIDER_CHOICES = [
        ('openai', 'OpenAI Realtime'),
        ('deepgram', 'Deepgram + GPT-4o-mini'),
        ('sarvam', 'Sarvam AI + GPT-4o-mini'),
    ]
    
    user = models.OneToOneField(User, on_delete=models.CASCADE, related_name='bot_settings')
    voice_provider = models.CharField(
        max_length=20,
        choices=PROVIDER_CHOICES,
        default='openai',
        help_text="Voice provider engine to use for calls"
    )
    bot_voice = models.CharField(
        max_length=50, 
        choices=VOICE_CHOICES, 
        default='Polly.Joanna-Neural',
        help_text="Voice to use for bot speech"
    )
    greeting_message = models.TextField(
        default="Hello! {name} I'm calling from {company_name}. How can I help you today?",
        help_text="Default greeting message for calls. Supports {name} and {company_name} placeholders"
    )
    # Language-specific greetings
    greeting_english = models.TextField(
        default="Hello! {name} I'm calling from {company_name}. How can I help you today?",
        help_text="Greeting message in English. Supports {name} and {company_name} placeholders"
    )
    greeting_hindi = models.TextField(
        default="नमस्ते! {name} मैं {company_name} की तरफ से कॉल कर रही हूं। आज मैं आपकी कैसे मदद कर सकती हूं?",
        help_text="Greeting message in Hindi. Supports {name} and {company_name} placeholders"
    )
    greeting_chinese = models.TextField(
        default="你好！{name} 我是从{company_name}打来的电话。今天我能为您做些什么？",
        help_text="Greeting message in Chinese. Supports {name} and {company_name} placeholders"
    )
    greeting_french = models.TextField(
        default="Bonjour! {name} Je vous appelle de la part de {company_name}. Comment puis-je vous aider aujourd'hui ?",
        help_text="Greeting message in French. Supports {name} and {company_name} placeholders"
    )
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    # Per-user credentials (required for multi-user setup)
    twilio_account_sid = models.CharField(max_length=128, default='', blank=True, help_text="User-specific Twilio Account SID")
    twilio_auth_token = models.CharField(max_length=128, default='', blank=True, help_text="User-specific Twilio Auth Token")
    twilio_phone_number = models.CharField(max_length=32, default='', blank=True, help_text="User-specific Twilio Phone Number")
    openai_api_key = models.CharField(max_length=256, default='', blank=True, help_text="User-specific OpenAI API Key")
    deepgram_api_key = models.CharField(max_length=256, default='', blank=True, help_text="User-specific Deepgram API Key")
    sarvam_api_key = models.CharField(max_length=256, default='', blank=True, help_text="User-specific Sarvam AI API Key")
    
    class Meta:
        verbose_name = "Bot Settings"
        verbose_name_plural = "Bot Settings"
    
    def __str__(self):
        return f"Bot Settings for {self.user.username}"