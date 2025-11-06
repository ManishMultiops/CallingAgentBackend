"""
Smart Retry Service
Intelligent retry scheduling for failed/busy calls
"""
from celery import shared_task
from django.utils import timezone
from datetime import timedelta, datetime
from .models import Call
from data_management.models import Lead


def calculate_retry_delay(failure_count, call_status, last_call_time=None):
    """
    Calculate retry delay using exponential backoff
    
    Args:
        failure_count: Number of consecutive failures
        call_status: Status of the last call (busy, no-answer, failed)
        last_call_time: When the last call was made
    
    Returns:
        timedelta: Delay before next retry
    """
    base_delay_hours = 1  # Base delay: 1 hour
    
    # Exponential backoff: 1h, 2h, 4h, 8h, 24h max
    delay_hours = min(24, base_delay_hours * (2 ** min(failure_count - 1, 4)))
    
    # Adjust based on call status
    if call_status == 'busy':
        # If busy, retry sooner (30 min to 4 hours)
        delay_hours = min(4, 0.5 * (2 ** min(failure_count - 1, 3)))
    elif call_status == 'no-answer':
        # No answer - retry at different time of day
        delay_hours = 4  # Try again in 4 hours (likely different time)
    
    return timedelta(hours=delay_hours)


def find_optimal_retry_time(lead, call_status, failure_count):
    """
    Find optimal time to retry a failed call
    
    Args:
        lead: Lead model instance
        call_status: Status of the failed call
        failure_count: Number of consecutive failures
    
    Returns:
        datetime: Optimal retry time
    """
    now = timezone.now()
    
    # Calculate base delay
    delay = calculate_retry_delay(failure_count, call_status)
    base_retry_time = now + delay
    
    # If lead has optimal call time, try to align with it
    if lead.optimal_call_time:
        # Get today at optimal time
        optimal_datetime = datetime.combine(base_retry_time.date(), lead.optimal_call_time)
        optimal_datetime = timezone.make_aware(optimal_datetime)
        
        # If optimal time hasn't passed today and is within reasonable window
        if optimal_datetime > now and (optimal_datetime - now) < timedelta(days=1):
            return optimal_datetime
        # Try tomorrow at optimal time
        elif optimal_datetime < now:
            optimal_datetime += timedelta(days=1)
            if (optimal_datetime - now) < timedelta(days=7):  # Don't schedule too far
                return optimal_datetime
    
    # Analyze historical success times for this lead
    successful_calls = Call.objects.filter(
        lead=lead,
        status='completed',
        conversion_status__in=['converted', 'interested']
    ).order_by('-started_at')[:5]
    
    if successful_calls.exists():
        # Find most common successful hour
        hour_counts = {}
        for call in successful_calls:
            hour = call.started_at.hour
            hour_counts[hour] = hour_counts.get(hour, 0) + 1
        
        if hour_counts:
            best_hour = max(hour_counts.items(), key=lambda x: x[1])[0]
            
            # Adjust base_retry_time to the best hour
            optimal_retry = base_retry_time.replace(hour=best_hour, minute=0, second=0)
            
            # If that time has passed, use next day
            if optimal_retry < now:
                optimal_retry += timedelta(days=1)
            
            # Don't schedule more than 7 days out
            if (optimal_retry - now) < timedelta(days=7):
                return optimal_retry
    
    # Default: avoid calling outside business hours (9 AM - 8 PM)
    retry_time = base_retry_time
    if retry_time.hour < 9:
        retry_time = retry_time.replace(hour=9, minute=0, second=0)
    elif retry_time.hour >= 20:
        retry_time = retry_time.replace(hour=9, minute=0, second=0) + timedelta(days=1)
    
    return retry_time


def schedule_smart_retry(call, max_retries=3):
    """
    Schedule a smart retry for a failed call
    
    Args:
        call: Call model instance that failed
        max_retries: Maximum number of retries allowed
    
    Returns:
        bool: True if retry scheduled, False if max retries reached
    """
    lead = call.lead
    
    # Count consecutive failures for this lead
    recent_calls = Call.objects.filter(
        lead=lead,
        status__in=['failed', 'busy', 'no-answer']
    ).order_by('-started_at')[:max_retries]
    
    failure_count = recent_calls.count()
    
    # Check if we've exceeded max retries
    if failure_count >= max_retries:
        print(f"Max retries ({max_retries}) reached for lead {lead.id}")
        lead.status = 'rejected'
        lead.save()
        return False
    
    # Calculate optimal retry time
    retry_time = find_optimal_retry_time(lead, call.status, failure_count)
    
    # Schedule the retry
    lead.scheduled_call_at = retry_time
    lead.scheduled_call_processed = False
    lead.status = 'pending'  # Reset to pending for retry
    lead.save()
    
    print(f"Scheduled smart retry for lead {lead.id} at {retry_time}")
    return True


def get_leads_for_smart_retry():
    """
    Get leads that are eligible for smart retry
    
    Returns:
        QuerySet: Leads eligible for retry
    """
    now = timezone.now()
    
    # Get leads with failed calls that need retry
    failed_calls = Call.objects.filter(
        status__in=['failed', 'busy', 'no-answer'],
        started_at__gte=now - timedelta(days=7)  # Only recent failures
    ).select_related('lead')
    
    # Get unique leads that need retry
    lead_ids = set(failed_calls.values_list('lead_id', flat=True))
    
    # Filter leads that don't already have a scheduled call or are not converted/rejected
    leads = Lead.objects.filter(
        id__in=lead_ids,
        scheduled_call_at__isnull=True,
        status__in=['pending', 'in_progress']
    )
    
    return leads


@shared_task
def process_smart_retries():
    """
    Celery task to process smart retries
    """
    leads = get_leads_for_smart_retry()
    scheduled_count = 0
    
    for lead in leads:
        # Get the most recent failed call
        last_failed_call = Call.objects.filter(
            lead=lead,
            status__in=['failed', 'busy', 'no-answer']
        ).order_by('-started_at').first()
        
        if last_failed_call:
            if schedule_smart_retry(last_failed_call):
                scheduled_count += 1
    
    return f"Scheduled {scheduled_count} smart retries"
