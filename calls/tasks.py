from celery import shared_task
from django.conf import settings
from twilio.rest import Client
from twilio.twiml.voice_response import VoiceResponse

import whisper
import requests
import tempfile
import os
from .models import Call
from data_management.models import Lead
from .callback_service import get_pending_callbacks, mark_callback_completed
from django.utils import timezone
from data_management.models import Lead


def initiate_call_task(call_id):
    """Initiate a call using Twilio"""
    try:
        call = Call.objects.get(id=call_id)
        lead = call.lead
        
        # Load per-user Twilio credentials (required for multi-user setup)
        from .models import BotSettings
        try:
            bot_settings = BotSettings.objects.get(user=call.user)
            account_sid = bot_settings.twilio_account_sid
            auth_token = bot_settings.twilio_auth_token
            from_number = bot_settings.twilio_phone_number
            
            # Validate that credentials are set
            if not all([account_sid, auth_token, from_number]):
                raise ValueError("User Twilio credentials not configured")
        except BotSettings.DoesNotExist:
            raise ValueError("User bot settings not found")

        # Initialize Twilio client
        client = Client(account_sid, auth_token)
        
        # Create TwiML for the call
        twiml_url = f"{settings.BASE_URL}/api/calls/webhook/twiml/{call_id}/"
        
        # Make the call
        twilio_call = client.calls.create(
            to=lead.phone_number,
            from_=from_number,
            url=twiml_url,
            record=True,
            status_callback=f"{settings.BASE_URL}/api/calls/webhook/status_callback/{call_id}/"
        )
        
        # Update call with Twilio SID
        call.twilio_call_sid = twilio_call.sid
        call.status = 'ringing'
        call.save()
        
        return f"Call initiated: {twilio_call.sid}"
        
    except Exception as e:
        # Update call status to failed
        call = Call.objects.get(id=call_id)
        call.status = 'failed'
        call.save()
        return f"Call failed: {str(e)}"


def process_call_recording(call_id, recording_url):
    """Process call recording and generate transcription"""
    try:
        call = Call.objects.get(id=call_id)
        
        # Download recording
        response = requests.get(recording_url)
        if response.status_code == 200:
            # Save to temporary file
            with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as temp_file:
                temp_file.write(response.content)
                temp_file_path = temp_file.name
            
            # Transcribe using Whisper
            model = whisper.load_model("base")
            result = model.transcribe(temp_file_path)
            transcription = result["text"]
            
            # Generate summary using OpenAI Agents SDK
            if settings.OPENAI_API_KEY:
                from .agent_helper import get_completion
                
                prompt = f"""
                Analyze this phone call transcription and provide:
                1. A brief summary of the conversation
                2. The customer's interest level (high/medium/low)
                3. Key points discussed
                4. Recommended next steps
                5. Conversion status (not_interested/interested/follow_up/converted)
                
                Transcription: {transcription}
                """
                
                call_summary = get_completion(
                    prompt=prompt,
                    api_key=settings.OPENAI_API_KEY,
                    model="gpt-3.5-turbo",
                    max_tokens=500
                )
                
                # Extract conversion status from summary
                if "converted" in call_summary.lower():
                    call.conversion_status = "converted"
                elif "interested" in call_summary.lower():
                    call.conversion_status = "interested"
                elif "follow up" in call_summary.lower():
                    call.conversion_status = "follow_up"
                else:
                    call.conversion_status = "not_interested"
            else:
                call_summary = "Summary not available - OpenAI API key not configured"
            
            # ADVANCED ANALYTICS - Apply all new analytics features
            if transcription:
                from .advanced_analytics import (
                    analyze_sentiment, extract_topics, calculate_quality_score,
                    predict_conversion_probability, extract_competitor_mentions,
                    detect_objections
                )
                from .lead_scoring import extract_lead_preferences
                
                # Sentiment analysis
                sentiment, confidence = analyze_sentiment(transcription)
                call.sentiment_score = sentiment
                call.sentiment_confidence = confidence
                
                # Extract topics
                topics = extract_topics(transcription)
                call.extracted_topics = topics
                
                # Detect objections
                objections = detect_objections(transcription)
                call.objection_types = objections
                
                # Extract competitor mentions
                competitors = extract_competitor_mentions(transcription)
                call.competitor_mentions = competitors
                
                # Calculate quality score (will be updated after saving call)
                # Calculate conversion probability (will be updated after saving call)
            
            # Update call record (save first to get ID for quality/probability calculation)
            call.transcription = transcription
            call.call_summary = call_summary
            call.status = 'completed'
            call.save()
            
            # Calculate quality score and conversion probability (after initial save)
            if transcription:
                from .advanced_analytics import calculate_quality_score, predict_conversion_probability
                call.quality_score = calculate_quality_score(call)
                call.conversion_probability = predict_conversion_probability(call)
                call.save()
                
                # Extract lead preferences from conversation
                from .lead_scoring import extract_lead_preferences
                extract_lead_preferences(transcription, call.lead)
                
                # Update lead scores
                from .lead_scoring import update_lead_scores_batch
                update_lead_scores_batch(leads=[call.lead])
            
            # Update lead status based on conversion
            if call.conversion_status == 'converted':
                call.lead.status = 'converted'
                call.lead.save()
            elif call.conversion_status in ['interested', 'follow_up']:
                call.lead.status = 'in_progress'
                call.lead.save()
            else:
                call.lead.status = 'rejected'
                call.lead.save()
            
            # Clean up temporary file
            os.unlink(temp_file_path)
            
            return f"Call processed successfully: {call_id}"
        
    except Exception as e:
        return f"Error processing call: {str(e)}"


@shared_task
def process_scheduled_callbacks():
    """Process all scheduled callbacks that are due"""
    try:
        # Get all pending callbacks that are due
        due_callbacks = get_pending_callbacks()
        
        processed_count = 0
        
        for callback_lead in due_callbacks:
            try:
                # Create a new call for the callback
                call = Call.objects.create(
                    lead=callback_lead,
                    user=callback_lead.user,
                    status='initiated',
                    property_context=callback_lead.property.__dict__ if callback_lead.property else None
                )
                
                # Initiate the callback call
                result = initiate_call_task(call.id)
                
                if "Call initiated" in result:
                    processed_count += 1
                    print(f"Callback initiated for lead {callback_lead.id}: {callback_lead.name}")
                else:
                    print(f"Failed to initiate callback for lead {callback_lead.id}: {result}")
                    
            except Exception as e:
                print(f"Error processing callback for lead {callback_lead.id}: {e}")
                continue
        
        return f"Processed {processed_count} scheduled callbacks"
        
    except Exception as e:
        return f"Error processing scheduled callbacks: {str(e)}"


@shared_task
def cleanup_old_callbacks():
    """Clean up old completed callbacks to keep database clean"""
    try:
        from django.utils import timezone
        from datetime import timedelta
        
        # Delete callbacks that are older than 30 days and completed
        cutoff_date = timezone.now() - timedelta(days=30)
        
        old_callbacks = Lead.objects.filter(
            callback_scheduled_at__isnull=False,
            status='completed',
            updated_at__lt=cutoff_date
        )
        
        count = old_callbacks.count()
        old_callbacks.delete()
        
        return f"Cleaned up {count} old callbacks"
        
    except Exception as e:
        return f"Error cleaning up callbacks: {str(e)}"


@shared_task
def process_scheduled_lead_calls():
    """Initiate calls for leads with scheduled_call_at in the past and not yet processed"""
    try:
        now = timezone.now()
        # Fetch due leads
        due_leads = Lead.objects.filter(
            scheduled_call_at__isnull=False,
            scheduled_call_at__lte=now,
            scheduled_call_processed=False
        )[:50]

        processed = 0
        for lead in due_leads:
            try:
                print(f"[Scheduler] Initiating scheduled call for lead {lead.id} - {lead.name} at {lead.scheduled_call_at} (now={now})")
                # Create a new call record
                from .models import Call
                call = Call.objects.create(
                    lead=lead,
                    user=lead.user,
                    status='initiated',
                    property_context=lead.property.__dict__ if lead.property else None
                )

                result = initiate_call_task(call.id)
                if "Call initiated" in result:
                    lead.scheduled_call_processed = True
                    # Move lead to in_progress when call has started
                    lead.status = 'in_progress'
                    lead.save()
                    processed += 1
                else:
                    print(f"[Scheduler] Failed to initiate call for lead {lead.id}: {result}")
                    # Leave as not processed for retry on next run
                    pass
            except Exception as e:
                print(f"[Scheduler] Error initiating scheduled call for lead {lead.id}: {e}")
                continue

        return f"Processed {processed} scheduled lead calls"
    except Exception as e:
        print(f"[Scheduler] Error processing scheduled lead calls: {str(e)}")
        return f"Error processing scheduled lead calls: {str(e)}"


@shared_task
def update_lead_scores_periodic():
    """Periodic task to update lead scores for all leads"""
    from .lead_scoring import update_lead_scores_batch
    
    try:
        updated_count = update_lead_scores_batch()
        return f"Updated scores for {updated_count} leads"
    except Exception as e:
        print(f"Error updating lead scores: {e}")
        return f"Error updating lead scores: {str(e)}"
