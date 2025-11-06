"""
Callback Scheduling Service
"""
from datetime import datetime
from django.utils import timezone
from data_management.models import Lead
from django.contrib.auth import get_user_model

User = get_user_model()


def schedule_callback(original_lead, scheduled_time, property_context=None):
    """Schedule a callback by creating a new lead"""
    try:
        # Check if scheduled_time is None
        if scheduled_time is None:
            print("Error: scheduled_time is None in schedule_callback")
            return None
            
        # Create new lead for callback
        callback_lead = Lead.objects.create(
            name=original_lead.name,
            phone_number=original_lead.phone_number,
            product_interested=original_lead.product_interested,
            property=original_lead.property,
            status='pending',
            user=original_lead.user,
            callback_scheduled_at=scheduled_time,
            original_lead=original_lead,
            notes=f"Callback scheduled for {scheduled_time.strftime('%A, %B %d at %I:%M %p')}. Original call ID: {original_lead.id}"
        )
        
        # Update original lead status and callback time
        original_lead.status = 'callback_scheduled'
        original_lead.callback_scheduled_at = scheduled_time
        original_lead.save()
        
        print(f"Callback scheduled: New lead {callback_lead.id} for {scheduled_time}")
        
        return callback_lead
        
    except Exception as e:
        print(f"Error scheduling callback: {e}")
        return None


def get_pending_callbacks():
    """Get all pending callbacks that are due"""
    now = timezone.now()
    
    # Get callbacks that are due (within the next hour)
    due_callbacks = Lead.objects.filter(
        status='pending',
        callback_scheduled_at__isnull=False,
        callback_scheduled_at__lte=now + timezone.timedelta(hours=1),
        callback_scheduled_at__gte=now
    ).order_by('callback_scheduled_at')
    
    return due_callbacks


def mark_callback_completed(callback_lead):
    """Mark a callback as completed"""
    try:
        callback_lead.status = 'completed'
        callback_lead.save()
        
        # Also update original lead if it exists
        if callback_lead.original_lead:
            original_lead = callback_lead.original_lead
            original_lead.status = 'completed'
            original_lead.save()
        
        print(f"Callback completed: Lead {callback_lead.id}")
        
    except Exception as e:
        print(f"Error marking callback completed: {e}")


def get_callback_status(lead):
    """Get callback status for a lead"""
    if lead.status == 'callback_scheduled':
        return "Callback scheduled"
    elif lead.callback_scheduled_at:
        return f"Callback scheduled for {lead.callback_scheduled_at.strftime('%A, %B %d at %I:%M %p')}"
    else:
        return "No callback scheduled"
