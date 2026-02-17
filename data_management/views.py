from rest_framework import viewsets, status
from rest_framework.decorators import action
from rest_framework.response import Response
from rest_framework.parsers import MultiPartParser, FormParser
from django.db.models import Q
from django.utils import timezone
from datetime import timedelta
import pandas as pd
import io
from .models import Product, Lead, CSVUpload
from .serializers import ProductSerializer, LeadSerializer, CSVUploadSerializer


class ProductViewSet(viewsets.ModelViewSet):
    serializer_class = ProductSerializer
    queryset = Product.objects.all()
    
    def get_queryset(self):
        if self.request.user.is_authenticated:
            return Product.objects.filter(user=self.request.user, is_active=True)
        return Product.objects.none()
    
    def perform_create(self, serializer):
        if self.request.user.is_authenticated:
            serializer.save(user=self.request.user)
        else:
            serializer.save()
    
    @action(detail=False, methods=['get'])
    def active(self, request):
        """Get only active products"""
        queryset = self.get_queryset().filter(is_active=True)
        serializer = self.get_serializer(queryset, many=True)
        return Response(serializer.data)
    
    @action(detail=False, methods=['get'])
    def search(self, request):
        query = request.query_params.get('q', '')
        queryset = self.get_queryset()
        
        if query:
            queryset = queryset.filter(
                Q(title__icontains=query) |
                Q(description__icontains=query)
            )
        
        serializer = self.get_serializer(queryset, many=True)
        return Response(serializer.data)


class LeadViewSet(viewsets.ModelViewSet):
    serializer_class = LeadSerializer
    queryset = Lead.objects.all()
    
    def get_queryset(self):
        if self.request.user.is_authenticated:
            qs = Lead.objects.filter(user=self.request.user)
            status_filter = self.request.query_params.get('status')
            if status_filter:
                qs = qs.filter(status=status_filter)
            return qs
        return Lead.objects.none()
    
    def perform_create(self, serializer):
        if self.request.user.is_authenticated:
            serializer.save(user=self.request.user)
        else:
            serializer.save()
    
    def perform_update(self, serializer):
        """Override to update call conversion_status when lead status changes to completed/converted"""
        instance = serializer.instance
        old_status = instance.status
        serializer.save()
        # Check if status changed to completed or converted
        new_status = serializer.instance.status
        if old_status != new_status and new_status in ['completed', 'converted']:
            # Update related calls' conversion_status to 'converted'
            from calls.models import Call
            Call.objects.filter(lead=serializer.instance).update(conversion_status='converted')
    
    @action(detail=False, methods=['post'])
    def bulk_update_status(self, request):
        """Bulk update lead statuses; if new status is 'in_progress', initiate calls."""
        ids = request.data.get('ids', [])
        new_status = request.data.get('status')
        if not ids or not new_status:
            return Response({'error': 'ids and status are required'}, status=status.HTTP_400_BAD_REQUEST)
        allowed = {'pending','in_progress','completed','rejected','converted','callback_scheduled'}
        if new_status not in allowed:
            return Response({'error': 'Invalid status'}, status=status.HTTP_400_BAD_REQUEST)
        leads = Lead.objects.filter(user=request.user, id__in=ids)
        updated = 0
        started = 0
        for lead in leads:
            lead.status = new_status
            lead.save()
            updated += 1
            if new_status == 'in_progress':
                # start call immediately
                from calls.models import Call
                import json
                product_context = None
                if lead.product:
                    product_context = json.dumps({
                        'title': lead.product.title,
                        'description': lead.product.description or ''
                    })
                call = Call.objects.create(
                    lead=lead,
                    user=request.user,
                    status='initiated',
                    product_context=product_context
                )
                try:
                    from calls.tasks import initiate_call_task
                    initiate_call_task(call.id)
                    started += 1
                except Exception as e:
                    print(f"Bulk start call error for lead {lead.id}: {e}")
            elif new_status in ['completed', 'converted']:
                # Update related calls' conversion_status to 'converted'
                from calls.models import Call
                Call.objects.filter(lead=lead).update(conversion_status='converted')
        return Response({'updated': updated, 'calls_started': started})
    
    @action(detail=False, methods=['get'])
    def stats(self, request):
        queryset = self.get_queryset()
        stats = {
            'total': queryset.count(),
            'pending': queryset.filter(status='pending').count(),
            'in_progress': queryset.filter(status='in_progress').count(),
            'completed': queryset.filter(status='completed').count(),
            'rejected': queryset.filter(status='rejected').count(),
            'converted': queryset.filter(status='converted').count(),
        }
        return Response(stats)
    
    @action(detail=False, methods=['get'])
    def search(self, request):
        query = request.query_params.get('q', '')
        queryset = self.get_queryset()
        
        if query:
            queryset = queryset.filter(
                Q(name__icontains=query) |
                Q(phone_number__icontains=query) |
                Q(product__title__icontains=query)
            )
        
        serializer = self.get_serializer(queryset, many=True)
        return Response(serializer.data)
    
    @action(detail=False, methods=['get'])
    def callbacks(self, request):
        """Get all scheduled callbacks"""
        queryset = self.get_queryset().filter(
            callback_scheduled_at__isnull=False
        ).order_by('callback_scheduled_at')
        
        # Add callback status information
        now = timezone.now()
        callback_data = []
        
        for lead in queryset:
            callback_info = {
                'id': lead.id,
                'name': lead.name,
                'phone_number': lead.phone_number,
                'product': lead.product.title if lead.product else None,
                'callback_scheduled_at': lead.callback_scheduled_at,
                'status': lead.status,
                'notes': lead.notes,
                'original_lead': lead.original_lead.id if lead.original_lead else None,
                'is_due': lead.callback_scheduled_at <= now,
                'is_overdue': lead.callback_scheduled_at < now - timedelta(hours=1),
                'time_until_callback': str(lead.callback_scheduled_at - now) if lead.callback_scheduled_at > now else None,
                'created_at': lead.created_at,
                'updated_at': lead.updated_at
            }
            callback_data.append(callback_info)
        
        return Response(callback_data)
    
    @action(detail=False, methods=['get'])
    def callback_stats(self, request):
        """Get callback statistics"""
        queryset = self.get_queryset()
        now = timezone.now()
        
        stats = {
            'total_scheduled': queryset.filter(callback_scheduled_at__isnull=False).count(),
            'due_now': queryset.filter(
                callback_scheduled_at__isnull=False,
                callback_scheduled_at__lte=now,
                status='pending'
            ).count(),
            'overdue': queryset.filter(
                callback_scheduled_at__isnull=False,
                callback_scheduled_at__lt=now - timedelta(hours=1),
                status='pending'
            ).count(),
            'upcoming_today': queryset.filter(
                callback_scheduled_at__isnull=False,
                callback_scheduled_at__gt=now,
                callback_scheduled_at__lt=now + timedelta(days=1),
                status='pending'
            ).count(),
            'completed_today': queryset.filter(
                callback_scheduled_at__isnull=False,
                callback_scheduled_at__date=now.date(),
                status='completed'
            ).count()
        }
        
        return Response(stats)
    
    @action(detail=True, methods=['get'])
    def recommendations(self, request, pk=None):
        """Get product recommendations for a lead"""
        lead = self.get_object()
        from calls.product_recommender import recommend_products
        
        recs = recommend_products(lead)
        
        return Response({
            'lead_id': lead.id,
            'lead_name': lead.name,
            'recommendations': recs
        })
    
    @action(detail=False, methods=['get'])
    def high_value_leads(self, request):
        """Get leads sorted by score (highest first)"""
        queryset = self.get_queryset().order_by('-lead_score', '-lead_warmth_score')
        
        limit = int(request.GET.get('limit', 20))
        min_score = int(request.GET.get('min_score', 50))
        
        queryset = queryset.filter(lead_score__gte=min_score)[:limit]
        
        serializer = self.get_serializer(queryset, many=True)
        return Response({
            'count': queryset.count(),
            'leads': serializer.data
        })


class CSVUploadViewSet(viewsets.ModelViewSet):
    serializer_class = CSVUploadSerializer
    queryset = CSVUpload.objects.all()
    parser_classes = [MultiPartParser, FormParser]
    
    def get_queryset(self):
        if self.request.user.is_authenticated:
            return CSVUpload.objects.filter(user=self.request.user)
        return CSVUpload.objects.all()
    
    def perform_create(self, serializer):
        if self.request.user.is_authenticated:
            serializer.save(user=self.request.user)
        else:
            serializer.save()
    
    @action(detail=False, methods=['get'])
    def sample(self, request):
        """Download a sample CSV template for bulk lead upload"""
        import csv
        from django.http import HttpResponse
        response = HttpResponse(content_type='text/csv')
        response['Content-Disposition'] = 'attachment; filename="leads_sample.csv"'
        writer = csv.writer(response)
        # Header
        writer.writerow([
            'Name',
            'Number',
            'Product ID',
            'Preferred Language',  # en | hi | zh
            'Schedule At'          # YYYY-MM-DD HH:MM:SS (optional)
        ])
        # Example rows
        writer.writerow(['John Doe', '+919999999999', '1', 'en', ''])
        writer.writerow(['Jane Smith', '+14150000000', '2', 'hi', ''])
        writer.writerow(['Li Wei', '+8613800138000', '1', 'chi', ''])
        writer.writerow(['Jean Dupont', '+33123456789', '2', 'fre', ''])
        return response
    
    @action(detail=True, methods=['post'])
    def process(self, request, pk=None):
        csv_upload = self.get_object()
        
        if csv_upload.processed:
            return Response({'message': 'CSV already processed'}, status=status.HTTP_400_BAD_REQUEST)
        
        try:
            # Read CSV file
            df = pd.read_csv(csv_upload.file)
            
            # Validate required columns
            required_columns = ['Name', 'Number', 'Product ID']
            if not all(col in df.columns for col in required_columns):
                return Response({
                    'error': f'CSV must contain columns: {", ".join(required_columns)}'
                }, status=status.HTTP_400_BAD_REQUEST)
            
            # Process each row
            processed_count = 0
            for _, row in df.iterrows():
                try:
                    product_obj = Product.objects.get(id=row['Product ID'], user=request.user)
                    # Optional fields
                    preferred_language = row['Preferred Language'] if 'Preferred Language' in df.columns and pd.notna(row['Preferred Language']) else 'en'
                    scheduled_call_at = None
                    if 'Schedule At' in df.columns and pd.notna(row['Schedule At']):
                        try:
                            scheduled_call_at = pd.to_datetime(row['Schedule At'])
                        except Exception:
                            scheduled_call_at = None

                    Lead.objects.create(
                        name=row['Name'],
                        phone_number=row['Number'],
                        product=product_obj,
                        user=request.user,
                        preferred_language=preferred_language if preferred_language in ['en','hi','zh', 'fr', 'chi', 'fre'] else 'en',
                        scheduled_call_at=scheduled_call_at
                    )
                    processed_count += 1
                except Product.DoesNotExist:
                    continue  # Skip invalid product IDs
            
            # Update CSV upload record
            csv_upload.processed = True
            csv_upload.total_records = len(df)
            csv_upload.processed_records = processed_count
            csv_upload.save()
            
            return Response({
                'message': f'Successfully processed {processed_count} records',
                'total_records': csv_upload.total_records,
                'processed_records': csv_upload.processed_records
            })
            
        except Exception as e:
            return Response({
                'error': f'Error processing CSV: {str(e)}'
            }, status=status.HTTP_400_BAD_REQUEST)