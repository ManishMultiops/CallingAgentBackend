from rest_framework import serializers
from .models import Call, CallAnalytics, BotSettings, VisitAppointment
from data_management.serializers import LeadSerializer


class CallSerializer(serializers.ModelSerializer):
    lead = LeadSerializer(read_only=True)
    lead_id = serializers.IntegerField(write_only=True)
    
    class Meta:
        model = Call
        fields = '__all__'
        read_only_fields = ('user', 'started_at', 'ended_at', 'duration', 'recording_url', 'transcription', 'call_summary')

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
            'bot_voice',
            'greeting_message', 'greeting_english', 'greeting_hindi', 'greeting_chinese', 'greeting_french',
            'twilio_account_sid', 'twilio_auth_token', 'twilio_phone_number',
            'openai_api_key'
        ]
    
    def create(self, validated_data):
        validated_data['user'] = self.context['request'].user
        return super().create(validated_data)


class VisitAppointmentSerializer(serializers.ModelSerializer):
    lead_name = serializers.CharField(source='lead.name', read_only=True)
    property_name = serializers.SerializerMethodField()

    class Meta:
        model = VisitAppointment
        fields = ['id', 'lead', 'lead_name', 'property_name', 'scheduled_at', 'status', 'notes', 'created_at']
        read_only_fields = ['id', 'created_at', 'lead_name', 'property_name']

    def get_property_name(self, obj):
        try:
            return obj.lead.property.name if obj.lead and obj.lead.property else None
        except Exception:
            return None
