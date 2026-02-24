from rest_framework import serializers
from .models import Call, CallAnalytics, BotSettings, ProductDemo
from data_management.serializers import LeadSerializer


class CallSerializer(serializers.ModelSerializer):
    lead = LeadSerializer(read_only=True)
    lead_id = serializers.IntegerField(write_only=True)
    
    class Meta:
        model = Call
        fields = '__all__'
        read_only_fields = ('user', 'started_at', 'ended_at', 'duration', 'recording_url', 'recording_file', 'transcription', 'call_summary')

    def create(self, validated_data):
        validated_data['user'] = self.context['request'].user
        return super().create(validated_data)


class CallAnalyticsSerializer(serializers.ModelSerializer):
    class Meta:
        model = CallAnalytics
        fields = '__all__'
        read_only_fields = ('user',)


class BotSettingsSerializer(serializers.ModelSerializer):
    class Meta:
        model = BotSettings
        fields = [
            'voice_provider',
            'bot_voice',
            'greeting_message', 'greeting_english', 'greeting_hindi', 'greeting_chinese', 'greeting_french',
            'twilio_account_sid', 'twilio_auth_token', 'twilio_phone_number',
            'openai_api_key', 'deepgram_api_key', 'sarvam_api_key'
        ]
    
    def create(self, validated_data):
        validated_data['user'] = self.context['request'].user
        return super().create(validated_data)


class ProductDemoSerializer(serializers.ModelSerializer):
    class Meta:
        model = ProductDemo
        fields = [
            'id', 'lead', 'lead_name', 'lead_phone', 'product_title', 
            'scheduled_at', 'status', 'notes', 'created_at'
        ]
        read_only_fields = ['id', 'created_at']
