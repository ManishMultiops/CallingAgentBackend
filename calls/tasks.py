from celery import shared_task
from django.conf import settings
from twilio.rest import Client
from twilio.twiml.voice_response import VoiceResponse


import requests
import tempfile
import os
from .models import Call
from data_management.models import Lead
from .callback_service import get_pending_callbacks, mark_callback_completed
from django.utils import timezone
from data_management.models import Lead


def initiate_call_task(call_id):
    """Initiate a call using Twilio (or local audio mode)"""
    try:
        call = Call.objects.get(id=call_id)
        lead = call.lead
        
        # Validate call and lead exist
        if not call:
            raise ValueError(f"Call {call_id} not found")
        if not lead:
            raise ValueError(f"Lead not found for call {call_id}")
        if not lead.phone_number:
            raise ValueError(f"Phone number not set for lead {lead.id}")
        
        # Check if local audio mode is enabled
        use_local_audio = getattr(settings, "USE_LOCAL_AUDIO", False)
        
        if use_local_audio:
            # Local audio mode: Skip actual phone call
            import logging
            import threading
            import time
            logger = logging.getLogger(__name__)
            logger.info(f"✓ Local audio mode: Skipping phone call for call {call_id}")
            logger.info(f"  Call will use local microphone/speakers when websocket connects")
            
            # Update call status to indicate it's ready for local audio
            call.twilio_call_sid = f"local-audio-{call_id}"  # Fake SID for tracking
            call.status = 'ringing'  # Set to ringing so frontend shows call in progress
            call.save()
            
            # Start background task to connect websocket
            def connect_local_websocket():
                """Connect to websocket in background thread"""
                time.sleep(2)  # Give server a moment to be ready
                try:
                    import websockets
                    import json
                    import asyncio
                    
                    # Use localhost for local development (more reliable than BASE_URL which might be ngrok)
                    ws_url = f"ws://localhost:8080/api/calls/realtime/{call_id}/"
                    logger.info(f"  Connecting to local audio websocket: {ws_url}")
                    
                    async def connect():
                        try:
                            # Connect with timeout
                            async with websockets.connect(
                                ws_url,
                                ping_interval=20,
                                ping_timeout=10,
                                close_timeout=10
                            ) as websocket:
                                logger.info(f"  ✓ WebSocket connection established for call {call_id}")
                                
                                # Send start event immediately to simulate Twilio connection
                                start_event = {
                                    "event": "start",
                                    "start": {
                                        "streamSid": f"local-stream-{call_id}",
                                        "accountSid": "local-audio",
                                        "call": {
                                            "sid": f"local-call-{call_id}",
                                            "from": "local-audio",
                                            "to": "local-device"
                                        }
                                    }
                                }
                                await websocket.send(json.dumps(start_event))
                                logger.info(f"  ✓ Start event sent for call {call_id}")
                                
                                # Wait for connected response
                                try:
                                    response = await asyncio.wait_for(websocket.recv(), timeout=5.0)
                                    logger.info(f"  ✓ Received response: {response[:100]}")
                                except asyncio.TimeoutError:
                                    logger.warning(f"  ⚠️  No response received, but connection is active")
                                
                                # Send periodic pings to keep connection alive
                                while True:
                                    await asyncio.sleep(30)
                                    try:
                                        await websocket.send(json.dumps({"event": "ping"}))
                                    except websockets.exceptions.ConnectionClosed:
                                        logger.info(f"  WebSocket connection closed for call {call_id}")
                                        break
                                    except Exception as e:
                                        logger.warning(f"  Error sending ping: {e}")
                                        break
                        except websockets.exceptions.InvalidURI as e:
                            logger.error(f"✗ Invalid websocket URL: {ws_url} - {e}")
                        except websockets.exceptions.ConnectionRefused as e:
                            logger.error(f"✗ Connection refused to {ws_url} - Is server running? - {e}")
                        except Exception as e:
                            logger.error(f"✗ Error in websocket connection: {type(e).__name__}: {e}")
                    
                    # Run in new event loop
                    loop = asyncio.new_event_loop()
                    asyncio.set_event_loop(loop)
                    try:
                        loop.run_until_complete(connect())
                    finally:
                        loop.close()
                except ImportError:
                    logger.warning("⚠️  websockets library not installed. Install with: pip install websockets")
                    logger.warning("   Local audio mode requires websockets library for automatic connection")
                except Exception as e:
                    logger.error(f"✗ Failed to setup local audio websocket: {type(e).__name__}: {e}")
            
            # Start websocket connection in background thread
            ws_thread = threading.Thread(target=connect_local_websocket, daemon=True)
            ws_thread.start()
            
            return f"Local audio call ready: {call_id} (no phone call made, websocket connecting...)"
        
        # Normal Twilio call flow
        # Load per-user Twilio credentials (required for multi-user setup)
        import logging
        logger = logging.getLogger(__name__)
        
        from .models import BotSettings
        try:
            bot_settings = BotSettings.objects.get(user=call.user)
            # Strip and clean credentials - remove all whitespace including newlines
            account_sid = (bot_settings.twilio_account_sid or "").strip().replace('\n', '').replace('\r', '').replace(' ', '')
            auth_token = (bot_settings.twilio_auth_token or "").strip().replace('\n', '').replace('\r', '').replace(' ', '')
            from_number = (bot_settings.twilio_phone_number or "").strip().replace('\n', '').replace('\r', '')
            
            logger.info(f"Twilio credentials check for user {call.user.id}: account_sid={'set' if account_sid else 'missing'}, auth_token={'set' if auth_token else 'missing'}, from_number={'set' if from_number else 'missing'}")
            
            # Validate that credentials are set and not empty
            if not account_sid:
                raise ValueError("Twilio Account SID is empty or not configured in Bot Settings. Please add your Twilio Account SID.")
            if not auth_token:
                raise ValueError("Twilio Auth Token is empty or not configured in Bot Settings. Please add your Twilio Auth Token.")
            if not from_number:
                raise ValueError("Twilio Phone Number is empty or not configured in Bot Settings. Please add your Twilio Phone Number.")
            
            # Validate Account SID format (should start with AC)
            if not account_sid.startswith('AC'):
                logger.warning(f"Account SID doesn't start with 'AC' - may be invalid: {account_sid[:5]}...")
            
            # Validate Auth Token format (should be 32 characters after cleaning)
            if len(auth_token) != 32:
                logger.error(f"Auth Token length is {len(auth_token)} (expected 32) after cleaning. Original may have had extra characters.")
                logger.error(f"Please check Bot Settings - Auth Token should be exactly 32 characters with no spaces or newlines.")
                raise ValueError(f"Twilio Auth Token is invalid length ({len(auth_token)} characters, expected 32). Please check for extra spaces or characters in Bot Settings.")
            
            # Validate phone number format (should start with +)
            if not from_number.startswith('+'):
                logger.warning(f"Phone number doesn't start with '+' - may be invalid: {from_number}")
                # Try to add + if it's missing
                if from_number and not from_number.startswith('+'):
                    from_number = '+' + from_number.lstrip('+')
                    logger.info(f"Auto-corrected phone number to: {from_number}")
                    
        except BotSettings.DoesNotExist:
            raise ValueError(f"Bot settings not found for user {call.user.id}. Please configure Twilio credentials in Bot Settings.")

        # Validate BASE_URL is set
        base_url = getattr(settings, 'BASE_URL', None)
        if not base_url:
            raise ValueError("BASE_URL not configured. Set RAILWAY_PUBLIC_DOMAIN or BASE_URL environment variable.")
        
        logger.info(f"Using BASE_URL: {base_url}")

        # Initialize Twilio client
        client = Client(account_sid, auth_token)
        
        # Create TwiML for the call
        twiml_url = f"{base_url}/api/calls/webhook/twiml/{call_id}/"
        status_callback_url = f"{base_url}/api/calls/webhook/status_callback/{call_id}/"
        
        logger.info(f"Initiating Twilio call: to={lead.phone_number}, from={from_number}, twiml_url={twiml_url}")
        
        # Make the call
        try:
            # Validate phone number format
            to_number = lead.phone_number.strip()
            if not to_number.startswith('+'):
                to_number = '+' + to_number.lstrip('+')
                logger.info(f"Auto-corrected 'to' phone number to: {to_number}")
            
            logger.info(f"Creating Twilio call: to={to_number}, from={from_number}")
            
            twilio_call = client.calls.create(
                to=to_number,
                from_=from_number,
                url=twiml_url,
                record=True,
                status_callback=status_callback_url
            )
            
            logger.info(f"Twilio call created successfully: SID={twilio_call.sid}, Status={twilio_call.status}")
            
            # Update call with Twilio SID
            call.twilio_call_sid = twilio_call.sid
            call.status = 'ringing'
            call.save()
            
            return f"Call initiated: {twilio_call.sid}"
        except Exception as twilio_error:
            error_type = type(twilio_error).__name__
            error_msg = str(twilio_error)
            logger.error(f"Twilio API error: {error_type}: {error_msg}")
            
            # Provide more helpful error messages
            if "401" in error_msg or "Authenticate" in error_msg:
                raise ValueError(
                    f"Twilio authentication failed (401). Please verify:\n"
                    f"1. Account SID is correct (starts with 'AC')\n"
                    f"2. Auth Token is correct (32 characters)\n"
                    f"3. Both are saved in Bot Settings for user {call.user.id}\n"
                    f"Error: {error_msg}"
                )
            elif "400" in error_msg or "Invalid" in error_msg:
                raise ValueError(f"Invalid Twilio request: {error_msg}. Check phone number format (must include country code with +).")
            else:
                raise ValueError(f"Twilio API error: {error_msg}")
        
    except Exception as e:
        # Update call status to failed
        import logging
        logger = logging.getLogger(__name__)
        logger.exception(f"Error in initiate_call_task for call {call_id}: {e}")
        
        try:
            call = Call.objects.get(id=call_id)
            call.status = 'failed'
            call.save()
        except Exception:
            pass  # If we can't update, at least return the error
        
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
            import whisper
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
                # Extract conversion status from summary ONLY if not already set by Realtime Agent
                # If the bot used the 'end_call' tool, conversion_status might already be set
                if call.conversion_status == 'pending':
                    if "converted" in call_summary.lower():
                        call.conversion_status = "converted"
                    elif "interested" in call_summary.lower():
                        call.conversion_status = "interested"
                    elif "follow up" in call_summary.lower():
                        call.conversion_status = "follow_up"
                    else:
                        call.conversion_status = "not_interested"
                else:
                    # Log that we are keeping the existing status
                    print(f"Keeping existing conversion status '{call.conversion_status}' (set by Realtime Agent/Tool)")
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
                import json
                
                # Properly serialize property context from callback_lead.property
                property_context = None
                if callback_lead.property:
                    property_obj = callback_lead.property
                    property_context = json.dumps({
                        'name': property_obj.name,
                        'location': property_obj.location or '',
                        'property_type': property_obj.property_type or '',
                        'price': str(property_obj.price) if property_obj.price else '',
                        'area': property_obj.area or '',
                        'description': property_obj.description or '',
                        'amenities': property_obj.amenities or ''
                    })
                
                call = Call.objects.create(
                    lead=callback_lead,
                    user=callback_lead.user,
                    status='initiated',
                    property_context=property_context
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
                import json
                
                # Properly serialize property context from lead.property
                property_context = None
                if lead.property:
                    property_obj = lead.property
                    property_context = json.dumps({
                        'name': property_obj.name,
                        'location': property_obj.location or '',
                        'property_type': property_obj.property_type or '',
                        'price': str(property_obj.price) if property_obj.price else '',
                        'area': property_obj.area or '',
                        'description': property_obj.description or '',
                        'amenities': property_obj.amenities or ''
                    })
                
                call = Call.objects.create(
                    lead=lead,
                    user=lead.user,
                    status='initiated',
                    property_context=property_context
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
