"""
Lead Scoring Service
Calculates lead scores, warmth scores, and optimal call times
"""
from django.utils import timezone
from datetime import timedelta, time as dt_time
from django.db.models import Count, Avg, Q
from data_management.models import Lead
from .models import Call


def calculate_lead_score(lead):
    """
    Calculate automated lead score (0-100) based on multiple factors
    
    Args:
        lead: Lead model instance
    
    Returns:
        int: Lead score 0-100
    """
    score = 0
    
    # Property match factor (0-30 points)
    if lead.property:
        score += 30
    elif lead.product_interested:
        score += 15
    
    # Call history factor (0-25 points)
    call_count = Call.objects.filter(lead=lead).count()
    if call_count > 0:
        completed_calls = Call.objects.filter(lead=lead, status='completed').count()
        if completed_calls > 0:
            score += 25
        else:
            score += 10
    
    # Conversion status factor (0-20 points)
    if lead.status == 'converted':
        score += 20
    elif lead.status == 'completed':
        score += 15
    elif lead.status == 'in_progress':
        score += 10
    elif lead.status == 'callback_scheduled':
        score += 12
    
    # Engagement factor (0-15 points)
    if lead.extracted_preferences and len(lead.extracted_preferences) > 0:
        score += 15
    elif lead.preferred_budget_range or lead.preferred_locations:
        score += 10
    
    # Visit scheduled factor (0-10 points)
    if hasattr(lead, 'visit_appointments'):
        scheduled_visits = lead.visit_appointments.filter(status='scheduled').count()
        if scheduled_visits > 0:
            score += 10
    
    return min(100, score)


def calculate_lead_warmth(lead):
    """
    Calculate lead warmth score (0-1) based on recent interactions
    
    Args:
        lead: Lead model instance
    
    Returns:
        float: Warmth score 0-1
    """
    warmth = 0.0
    
    # Recent call activity (0-0.3)
    recent_calls = Call.objects.filter(
        lead=lead,
        started_at__gte=timezone.now() - timedelta(days=7)
    ).count()
    
    if recent_calls >= 3:
        warmth += 0.3
    elif recent_calls >= 2:
        warmth += 0.2
    elif recent_calls >= 1:
        warmth += 0.1
    
    # Positive sentiment in recent calls (0-0.2)
    recent_positive_calls = Call.objects.filter(
        lead=lead,
        started_at__gte=timezone.now() - timedelta(days=7),
        sentiment_score='positive'
    ).count()
    
    if recent_positive_calls > 0:
        warmth += 0.2
    
    # High engagement (preferences) (0-0.2)
    if lead.extracted_preferences and len(lead.extracted_preferences) > 0:
        warmth += 0.2
    elif lead.preferred_budget_range or lead.preferred_locations:
        warmth += 0.1
    
    # Conversion probability (0-0.15)
    recent_calls = Call.objects.filter(
        lead=lead,
        started_at__gte=timezone.now() - timedelta(days=30)
    )
    
    if recent_calls.exists():
        avg_probability = recent_calls.aggregate(Avg('conversion_probability'))['conversion_probability__avg'] or 0.0
        warmth += min(0.15, avg_probability * 0.15)
    
    # Status factor (0-0.15)
    if lead.status == 'in_progress':
        warmth += 0.15
    elif lead.status in ['completed', 'callback_scheduled']:
        warmth += 0.1
    elif lead.status == 'pending':
        warmth += 0.05
    
    return min(1.0, max(0.0, warmth))


def predict_optimal_call_time(lead):
    """
    Predict optimal call time for a lead based on historical success rates
    
    Args:
        lead: Lead model instance
    
    Returns:
        time: Optimal call time (or None if insufficient data)
    """
    # Get all calls for this lead
    calls = Call.objects.filter(lead=lead, status='completed')
    
    if calls.count() < 2:
        # Not enough data, use default
        return None
    
    # Group by hour of day and calculate success rate
    success_by_hour = {}
    
    for call in calls:
        hour = call.started_at.hour
        is_successful = call.conversion_status in ['converted', 'interested'] or call.sentiment_score == 'positive'
        
        if hour not in success_by_hour:
            success_by_hour[hour] = {'total': 0, 'successful': 0}
        
        success_by_hour[hour]['total'] += 1
        if is_successful:
            success_by_hour[hour]['successful'] += 1
    
    # Find hour with best success rate
    best_hour = None
    best_rate = 0.0
    
    for hour, stats in success_by_hour.items():
        if stats['total'] >= 2:  # Need at least 2 calls to trust the data
            rate = stats['successful'] / stats['total']
            if rate > best_rate:
                best_rate = rate
                best_hour = hour
    
    if best_hour is not None:
        return dt_time(hour=best_hour, minute=0)
    
    return None


def update_lead_scores_batch(leads=None):
    """
    Update scores for multiple leads
    
    Args:
        leads: QuerySet of leads (if None, updates all leads)
    
    Returns:
        int: Number of leads updated
    """
    if leads is None:
        leads = Lead.objects.all()
    
    updated_count = 0
    
    for lead in leads:
        try:
            # Update lead score
            lead.lead_score = calculate_lead_score(lead)
            
            # Update warmth score
            lead.lead_warmth_score = calculate_lead_warmth(lead)
            
            # Update optimal call time
            optimal_time = predict_optimal_call_time(lead)
            if optimal_time:
                lead.optimal_call_time = optimal_time
            
            lead.save(update_fields=['lead_score', 'lead_warmth_score', 'optimal_call_time'])
            updated_count += 1
        except Exception as e:
            print(f"Error updating scores for lead {lead.id}: {e}")
            continue
    
    return updated_count


def extract_lead_preferences(transcription, lead):
    """
    Extract preferences from conversation and update lead
    
    Args:
        transcription: Call transcription text
        lead: Lead model instance
    """
    if not transcription:
        return
    
    from django.conf import settings
    from .agent_helper import get_completion
    
    try:
        prompt = f"""
        Extract structured information from this phone call conversation about the customer's preferences.
        Return a JSON object with these fields:
        - budget_range: Estimated budget range (e.g., "₹50L - ₹1Cr")
        - preferred_locations: Array of preferred locations mentioned
        - timeline: When they want to buy/move (e.g., "within 3 months")
        - property_requirements: Array of requirements (e.g., ["3 BHK", "gym", "pool"])
        - concerns: Array of concerns raised
        
        If a field is not mentioned, use null or empty array.
        Return ONLY valid JSON, no other text.
        
        Conversation: {transcription[:2000]}
        """
        
        result = get_completion(
            prompt=prompt,
            api_key=settings.OPENAI_API_KEY,
            model="gpt-3.5-turbo",
            max_tokens=200,
            temperature=0.2
        )
        
        import json
        preferences = json.loads(result.strip())
        
        # Update lead fields
        if preferences.get('budget_range'):
            lead.preferred_budget_range = preferences['budget_range']
        
        if preferences.get('preferred_locations'):
            lead.preferred_locations = preferences['preferred_locations']
        
        if preferences.get('timeline'):
            lead.timeline_preference = preferences['timeline']
        
        if preferences.get('property_requirements') or preferences.get('concerns'):
            if not lead.extracted_preferences:
                lead.extracted_preferences = {}
            
            if preferences.get('property_requirements'):
                lead.extracted_preferences['requirements'] = preferences['property_requirements']
            if preferences.get('concerns'):
                lead.extracted_preferences['concerns'] = preferences['concerns']
        
        lead.save()
        
    except Exception as e:
        print(f"Error extracting preferences: {e}")
