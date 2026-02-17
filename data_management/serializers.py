from rest_framework import serializers
from .models import Product, Lead, CSVUpload


class ProductSerializer(serializers.ModelSerializer):
    class Meta:
        model = Product
        fields = '__all__'
        read_only_fields = ('user', 'created_at', 'updated_at')

    def create(self, validated_data):
        validated_data['user'] = self.context['request'].user
        return super().create(validated_data)


class LeadSerializer(serializers.ModelSerializer):
    product = ProductSerializer(read_only=True)
    product_id = serializers.IntegerField(write_only=True, required=False, allow_null=True)
    
    class Meta:
        model = Lead
        fields = '__all__'
        read_only_fields = ('user', 'created_at', 'updated_at')

    def create(self, validated_data):
        validated_data['user'] = self.context['request'].user
        # Handle product assignment during creation
        if 'product_id' in validated_data:
            product_id = validated_data.pop('product_id')
            if product_id:
                try:
                    validated_data['product'] = Product.objects.get(id=product_id, user=self.context['request'].user)
                except Product.DoesNotExist:
                    pass  # Product not found, leave as None
        return super().create(validated_data)
    
    def update(self, instance, validated_data):
        # Handle product assignment during update
        if 'product_id' in validated_data:
            product_id = validated_data.pop('product_id')
            if product_id:
                try:
                    validated_data['product'] = Product.objects.get(id=product_id, user=self.context['request'].user)
                except Product.DoesNotExist:
                    validated_data['product'] = None
            else:
                validated_data['product'] = None
        return super().update(instance, validated_data)


class CSVUploadSerializer(serializers.ModelSerializer):
    class Meta:
        model = CSVUpload
        fields = '__all__'
        read_only_fields = ('user', 'uploaded_at', 'processed', 'total_records', 'processed_records')

    def create(self, validated_data):
        validated_data['user'] = self.context['request'].user
        return super().create(validated_data)
