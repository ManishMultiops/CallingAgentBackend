from rest_framework import viewsets, status, permissions
from rest_framework.decorators import action
from rest_framework.response import Response
from rest_framework.exceptions import PermissionDenied
from django.db.models import Count, Sum, Avg, Q
from django.db.models.functions import TruncDate
from django.utils import timezone
from datetime import datetime, timedelta
from .models import Call, CallAnalytics, BotSettings, ProductDemo
from .serializers import CallSerializer, CallAnalyticsSerializer, BotSettingsSerializer, ProductDemoSerializer
from data_management.models import Lead
from .tasks import initiate_call_task


class CallViewSet(viewsets.ModelViewSet):
    serializer_class = CallSerializer
    queryset = Call.objects.all()
    
    def get_queryset(self):
        queryset = Call.objects.filter(user=self.request.user)
        lead_id = self.request.query_params.get('lead_id')
        if lead_id:
            queryset = queryset.filter(lead_id=lead_id)
        return queryset
    
    def perform_create(self, serializer):
        serializer.save(user=self.request.user)
    
    @action(detail=False, methods=['post'])
    def initiate_call(self, request):
        lead_id = request.data.get('lead_id')
        product_context = request.data.get('product_context')
        
        if not lead_id:
            return Response({'error': 'lead_id is required'}, status=status.HTTP_400_BAD_REQUEST)
        
        try:
            lead = Lead.objects.select_related('product').get(id=lead_id, user=request.user)
        except Lead.DoesNotExist:
            return Response({'error': 'Lead not found'}, status=status.HTTP_404_NOT_FOUND)
        
        # If product_context not provided, extract from lead.product (selected product)
        if not product_context and lead.product:
            import json
            product_obj = lead.product
            product_context = json.dumps({
                'title': product_obj.title,
                'description': product_obj.description or ''
            })
        
        # Create call record
        call = Call.objects.create(
            lead=lead,
            user=request.user,
            status='initiated',
            product_context=product_context
        )
        
        # Start the call directly (without Celery)
        from .tasks import initiate_call_task
        import logging
        logger = logging.getLogger(__name__)
        
        try:
            logger.info(f"Attempting to initiate call {call.id} for lead {lead.name} ({lead.phone_number})")
            
            # Set lead status to in_progress
            lead.status = 'in_progress'
            lead.save(update_fields=['status'])
            logger.info(f"Updated lead {lead.id} status to 'in_progress'")
            
            result = initiate_call_task(call.id)
            logger.info(f"Call initiation result: {result}")
            
            # Check if call failed
            if result and "failed" in result.lower():
                logger.error(f"Call initiation failed: {result}")
                call.refresh_from_db()
                return Response({
                    'error': result,
                    'call_id': call.id,
                    'status': call.status
                }, status=status.HTTP_500_INTERNAL_SERVER_ERROR)
            
            # Refresh call to get updated status
            call.refresh_from_db()
            logger.info(f"Call {call.id} status after initiation: {call.status}, Twilio SID: {call.twilio_call_sid}")
            
        except Exception as e:
            logger.exception(f"Exception initiating call {call.id}: {e}")
            call.status = 'failed'
            call.save()
            return Response({
                'error': f'Failed to initiate call: {str(e)}',
                'call_id': call.id
            }, status=status.HTTP_500_INTERNAL_SERVER_ERROR)
        
        serializer = self.get_serializer(call)
        return Response(serializer.data, status=status.HTTP_201_CREATED)
    
    @action(detail=False, methods=['get'])
    def analytics(self, request):
        # Filter calls by current user for analytics
        queryset = Call.objects.filter(user=request.user)
        
        # Get date range
        days = int(request.GET.get('days', 30))
        end_date = timezone.now().date()
        start_date = end_date - timedelta(days=days)
        
        # Filter by date range
        queryset = queryset.filter(started_at__date__range=[start_date, end_date])
        
        # Calculate analytics
        total_calls = queryset.count()
        completed_calls = queryset.filter(status='completed').count()
        # Count calls as converted if:
        # 1. Call's conversion_status is 'converted', OR
        # 2. Related lead's status is 'completed' or 'converted' (fallback for visits scheduled)
        converted_calls = queryset.filter(
            Q(conversion_status='converted') | 
            Q(lead__status__in=['completed', 'converted'])
        ).distinct().count()
        dropped_calls = queryset.filter(status__in=['failed', 'busy', 'no_answer']).count()
        
        # Average call duration
        avg_duration = queryset.filter(duration__gt=0).aggregate(
            avg_duration=Avg('duration')
        )['avg_duration'] or 0
        
        # Daily breakdown using TruncDate for better cross-DB support (Postgres/SQLite)
        daily_stats = queryset.annotate(
            day=TruncDate('started_at')
        ).values('day').annotate(
            total=Count('id'),
            completed=Count('id', filter=Q(status='completed')),
            converted=Count('id', filter=Q(conversion_status='converted') | Q(lead__status__in=['completed', 'converted']))
        ).order_by('day')
        
        return Response({
            'total_calls': total_calls,
            'completed_calls': completed_calls,
            'converted_calls': converted_calls,
            'dropped_calls': dropped_calls,
            'conversion_rate': (converted_calls / completed_calls * 100) if completed_calls > 0 else 0,
            'average_duration': round(avg_duration, 2),
            'daily_stats': list(daily_stats)
        })
    
    @action(detail=True, methods=['post'])
    def update_status(self, request, pk=None):
        call = self.get_object()
        new_status = request.data.get('status')
        conversion_status = request.data.get('conversion_status')
        
        if new_status:
            call.status = new_status
        if conversion_status:
            call.conversion_status = conversion_status
        
        call.save()
        
        serializer = self.get_serializer(call)
        return Response(serializer.data)
    
    @action(detail=False, methods=['get'])
    def sentiment_analytics(self, request):
        """Get sentiment analytics across all calls"""
        queryset = self.get_queryset().filter(status='completed')
        
        # Filter by date range if provided
        days = int(request.GET.get('days', 30))
        end_date = timezone.now().date()
        start_date = end_date - timedelta(days=days)
        queryset = queryset.filter(started_at__date__range=[start_date, end_date])
        
        sentiment_counts = queryset.values('sentiment_score').annotate(
            count=Count('id')
        )
        
        total = queryset.count()
        sentiment_data = {
            'positive': 0,
            'neutral': 0,
            'negative': 0
        }
        
        for item in sentiment_counts:
            sentiment = item.get('sentiment_score', 'neutral')
            if sentiment in sentiment_data:
                sentiment_data[sentiment] = item['count']
        
        avg_confidence = queryset.filter(sentiment_confidence__gt=0).aggregate(
            avg_confidence=Avg('sentiment_confidence')
        )['avg_confidence'] or 0
        
        return Response({
            'total_calls': total,
            'sentiment_distribution': sentiment_data,
            'average_confidence': round(avg_confidence, 2),
            'positive_percentage': round((sentiment_data['positive'] / total * 100) if total > 0 else 0, 2)
        })
    
    @action(detail=False, methods=['get'])
    def quality_metrics(self, request):
        """Get call quality metrics"""
        queryset = self.get_queryset().filter(status='completed')
        
        days = int(request.GET.get('days', 30))
        end_date = timezone.now().date()
        start_date = end_date - timedelta(days=days)
        queryset = queryset.filter(started_at__date__range=[start_date, end_date])
        
        avg_quality = queryset.filter(quality_score__gt=0).aggregate(
            avg_quality=Avg('quality_score')
        )['avg_quality'] or 0
        
        quality_distribution = {
            'excellent': queryset.filter(quality_score__gte=80).count(),
            'good': queryset.filter(quality_score__gte=60, quality_score__lt=80).count(),
            'fair': queryset.filter(quality_score__gte=40, quality_score__lt=60).count(),
            'poor': queryset.filter(quality_score__lt=40).count()
        }
        
        return Response({
            'average_quality_score': round(avg_quality, 2),
            'quality_distribution': quality_distribution,
            'total_calls': queryset.count()
        })
    
    @action(detail=False, methods=['get'])
    def topic_analytics(self, request):
        """Get most common topics extracted from calls"""
        queryset = self.get_queryset().filter(status='completed')
        
        days = int(request.GET.get('days', 30))
        end_date = timezone.now().date()
        start_date = end_date - timedelta(days=days)
        queryset = queryset.filter(started_at__date__range=[start_date, end_date])
        
        # Collect all topics
        all_topics = []
        for call in queryset:
            if call.extracted_topics:
                all_topics.extend(call.extracted_topics)
        
        # Count topic frequencies
        topic_counts = {}
        for topic in all_topics:
            topic_lower = topic.lower().strip()
            topic_counts[topic_lower] = topic_counts.get(topic_lower, 0) + 1
        
        # Sort by frequency
        top_topics = sorted(topic_counts.items(), key=lambda x: x[1], reverse=True)[:20]
        
        return Response({
            'top_topics': [{'topic': topic, 'count': count} for topic, count in top_topics],
            'total_topics_extracted': len(all_topics),
            'unique_topics': len(topic_counts)
        })
    
    @action(detail=False, methods=['get'])
    def conversion_predictions(self, request):
        """Get conversion probability analytics"""
        queryset = self.get_queryset().filter(status='completed')
        
        days = int(request.GET.get('days', 30))
        end_date = timezone.now().date()
        start_date = end_date - timedelta(days=days)
        queryset = queryset.filter(started_at__date__range=[start_date, end_date])
        
        avg_probability = queryset.filter(conversion_probability__gt=0).aggregate(
            avg_probability=Avg('conversion_probability')
        )['avg_probability'] or 0
        
        high_probability = queryset.filter(conversion_probability__gte=0.7).count()
        medium_probability = queryset.filter(
            conversion_probability__gte=0.4,
            conversion_probability__lt=0.7
        ).count()
        low_probability = queryset.filter(conversion_probability__lt=0.4).count()
        
        return Response({
            'average_probability': round(avg_probability, 3),
            'high_probability_calls': high_probability,
            'medium_probability_calls': medium_probability,
            'low_probability_calls': low_probability,
            'total_calls': queryset.count()
        })


class CallAnalyticsViewSet(viewsets.ReadOnlyModelViewSet):
    serializer_class = CallAnalyticsSerializer
    queryset = CallAnalytics.objects.all()
    
    def get_queryset(self):
        return CallAnalytics.objects.filter(user=self.request.user)


class BotSettingsViewSet(viewsets.ModelViewSet):
    serializer_class = BotSettingsSerializer
    queryset = BotSettings.objects.all()
    permission_classes = [permissions.IsAuthenticated]
    
    def get_queryset(self):
        if self.request.user.is_authenticated:
            return BotSettings.objects.filter(user=self.request.user)
        return BotSettings.objects.none()
    
    def get_object(self):
        """Get or create bot settings for the current user"""
        if not self.request.user.is_authenticated:
            raise PermissionDenied("Authentication required")
            
        company_name = self.request.user.company_name or "our company"
        
        # Store language-specific greeting templates with placeholders
        greeting_english = "Hello! {name} I'm calling from {company_name}. How can I help you today?"
        greeting_hindi = "नमस्ते! {name} मैं {company_name} की तरफ से कॉल कर रहा हूं। आज मैं आपकी कैसे मदद कर सकता हूं?"
        greeting_chinese = "你好！{name} 我是从{company_name}打来的电话。今天我能为您做些什么？"
            
        obj, created = BotSettings.objects.get_or_create(
            user=self.request.user,
            defaults={
                'bot_voice': 'Polly.Joanna-Neural',
                'greeting_message': greeting_english,  # Default template to English
                'greeting_english': greeting_english,
                'greeting_hindi': greeting_hindi,
                'greeting_chinese': greeting_chinese,
                'twilio_account_sid': '',  # Required fields - user must set these
                'twilio_auth_token': '',
                'twilio_phone_number': '',
                'openai_api_key': ''
            }
        )
        return obj
    
    def list(self, request, *args, **kwargs):
        """Return the user's bot settings"""
        if not request.user.is_authenticated:
            return Response({'error': 'Authentication required'}, status=status.HTTP_401_UNAUTHORIZED)
            
        settings = self.get_object()
        serializer = self.get_serializer(settings)
        return Response(serializer.data)

    def create(self, request, *args, **kwargs):
        """Upsert the current user's bot settings via POST to the collection URL.
        This avoids requiring the client to know the settings object's PK.
        """
        if not request.user.is_authenticated:
            return Response({'error': 'Authentication required'}, status=status.HTTP_401_UNAUTHORIZED)

        settings = self.get_object()
        serializer = self.get_serializer(settings, data=request.data, partial=True)
        serializer.is_valid(raise_exception=True)
        serializer.save()
        return Response(serializer.data, status=status.HTTP_200_OK)


class ProductDemoViewSet(viewsets.ReadOnlyModelViewSet):
    serializer_class = ProductDemoSerializer
    queryset = ProductDemo.objects.all()
    permission_classes = [permissions.IsAuthenticated]

    def get_queryset(self):
        """Filter visits by the current user"""
        if self.request.user.is_authenticated:
            return ProductDemo.objects.filter(user=self.request.user)
        return ProductDemo.objects.none()