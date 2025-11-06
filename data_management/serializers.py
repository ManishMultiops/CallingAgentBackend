from rest_framework import serializers
from .models import Property, Lead, CSVUpload


class PropertySerializer(serializers.ModelSerializer):
    class Meta:
        model = Property
        fields = '__all__'
        read_only_fields = ('user', 'created_at', 'updated_at')

    def create(self, validated_data):
        validated_data['user'] = self.context['request'].user
        return super().create(validated_data)


class LeadSerializer(serializers.ModelSerializer):
    property = PropertySerializer(read_only=True)
    property_id = serializers.IntegerField(write_only=True, required=False, allow_null=True)
    
    class Meta:
        model = Lead
        fields = '__all__'
        read_only_fields = ('user', 'created_at', 'updated_at')

    def create(self, validated_data):
        validated_data['user'] = self.context['request'].user
        # Handle property assignment during creation
        if 'property_id' in validated_data:
            property_id = validated_data.pop('property_id')
            if property_id:
                from .models import Property
                try:
                    validated_data['property'] = Property.objects.get(id=property_id, user=self.context['request'].user)
                except Property.DoesNotExist:
                    pass  # Property not found, leave as None
        return super().create(validated_data)
    
    def update(self, instance, validated_data):
        # Handle property assignment during update
        if 'property_id' in validated_data:
            property_id = validated_data.pop('property_id')
            if property_id:
                from .models import Property
                try:
                    validated_data['property'] = Property.objects.get(id=property_id, user=self.context['request'].user)
                except Property.DoesNotExist:
                    validated_data['property'] = None
            else:
                validated_data['property'] = None
        return super().update(instance, validated_data)


class CSVUploadSerializer(serializers.ModelSerializer):
    class Meta:
        model = CSVUpload
        fields = '__all__'
        read_only_fields = ('user', 'uploaded_at', 'processed', 'total_records', 'processed_records')

    def create(self, validated_data):
        validated_data['user'] = self.context['request'].user
        return super().create(validated_data)
