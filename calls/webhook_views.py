from django.http import HttpResponse
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_POST
from django.utils.decorators import method_decorator
from django.views import View
from django.conf import settings
from twilio.twiml.voice_response import VoiceResponse, Gather
from twilio.twiml.messaging_response import MessagingResponse
import json
from .models import Call, BotSettings
from .tasks import process_call_recording
from .realtime_pipeline import get_stream_url

# Voice configuration using Amazon Polly Neural Voices for natural human-like speech
BOT_VOICE = getattr(settings, 'TWILIO_BOT_VOICE', 'Polly.Joanna-Neural')
BOT_LANGUAGE = getattr(settings, 'TWILIO_BOT_LANGUAGE', 'en-US')


def get_user_bot_settings(user, language='en'):
    """Get bot settings for a user with language-specific voice and greeting"""
    try:
        bot_settings = BotSettings.objects.get(user=user)
        
        # Map language codes to voice choices
        # English: prefer user's selection (Polly.* or Google.*); fallback to Matthew
        def resolve_en_voice(selected_voice):
            if selected_voice and (selected_voice.startswith('Polly.') or selected_voice.startswith('Google.')):
                return selected_voice
            return 'Polly.Matthew-Neural'

        voice_mapping = {
            'en': resolve_en_voice(getattr(bot_settings, 'bot_voice', None)),
            'hi': 'Polly.Aditi-Neural', 
            'zh': 'Polly.Zhiyu-Neural',
            'fr': 'Polly.Lea-Neural'
        }
        
        # Get language-specific greeting
        greeting_mapping = {
            'en': bot_settings.greeting_english,
            'hi': bot_settings.greeting_hindi,
            'zh': bot_settings.greeting_chinese,
            'fr': bot_settings.greeting_french
        }
        
        return {
            'bot_voice': voice_mapping.get(language, 'Polly.Matthew-Neural'),
            'greeting_message': greeting_mapping.get(language) or bot_settings.greeting_english
        }
    except BotSettings.DoesNotExist:
        # Return default settings if user doesn't have custom settings
        company_name = user.company_name or "our company"
        
        # Default greeting templates by language (with placeholders)
        default_greetings = {
            'en': "Hello! {name} I'm calling from {company_name}. How can I help you today?",
            'hi': "नमस्ते! {name} मैं {company_name} की तरफ से कॉल कर रही हूं। आज मैं आपकी कैसे मदद कर सकती हूं?",
            'zh': "你好！{name} 我是从{company_name}打来的电话。今天我能为您做些什么？",
            'fr': "Bonjour! {name} Je vous appelle de la part de {company_name}. Comment puis-je vous aider aujourd'hui ?"
        }
        
        voice_mapping = {
            'en': 'Polly.Matthew-Neural',  # fallback when no user settings exist
            'hi': 'Polly.Aditi-Neural',
            'zh': 'Polly.Zhiyu-Neural',
            'fr': 'Polly.Lea-Neural'
        }
        
        return {
            'bot_voice': voice_mapping.get(language, BOT_VOICE),
            'greeting_message': default_greetings.get(language, default_greetings['en'])
        }


def split_response_for_interruption(text, max_length=50):
    """Split long responses into shorter segments for better interruption handling"""
    if len(text) <= max_length:
        return [text]
    
    # Split by sentences first
    sentences = text.split('. ')
    segments = []
    current_segment = ""
    
    for sentence in sentences:
        if len(current_segment + sentence) <= max_length:
            current_segment += sentence + ". "
        else:
            if current_segment:
                segments.append(current_segment.strip())
            current_segment = sentence + ". "
    
    if current_segment:
        segments.append(current_segment.strip())
    
    # If still too long, split by words
    if len(segments) == 1 and len(segments[0]) > max_length:
        words = segments[0].split()
        segments = []
        current_segment = ""
        
        for word in words:
            if len(current_segment + " " + word) <= max_length:
                current_segment += " " + word if current_segment else word
            else:
                if current_segment:
                    segments.append(current_segment)
                current_segment = word
        
        if current_segment:
            segments.append(current_segment)
    
    return segments


def get_language_specific_message(message_key, language='en'):
    """Get language-specific messages for conversation flow"""
    messages = {
        'follow_up': {
            'en': "What would you like to know about this? I'm here to help!",
            'hi': "इसके बारे में आप क्या जानना चाहते हैं? मैं आपकी मदद के लिए यहाँ हूँ!",
            'zh': "您想了解什么？我在这里为您提供帮助！",
            'fr': "Que aimeriez-vous savoir à ce sujet ? Je suis là pour vous aider !"
        },
        'no_input': {
            'en': "I didn't hear anything. Let me try again.",
            'hi': "मैंने कुछ नहीं सुना। मुझे फिर से कोशिश करने दें।",
            'zh': "我没有听到任何声音。让我再试一次。",
            'fr': "Je n'ai rien entendu. Laissez-moi réessayer."
        },
        'anything_else': {
            'en': "Is there anything else you'd like to know?",
            'hi': "क्या आप कुछ और जानना चाहते हैं?",
            'zh': "您还想了解其他什么吗？",
            'fr': "Y a-t-il autre chose que vous aimeriez savoir ?"
        },
        'thank_you': {
            'en': "Thank you for your time. Have a great day!",
            'hi': "आपके समय के लिए धन्यवाद। आपका दिन शुभ हो!",
            'zh': "感谢您的时间。祝您有美好的一天！",
            'fr': "Merci de votre temps. Passez une excellente journée !"
        },
        'error': {
            'en': "Sorry, there was an error.",
            'hi': "क्षमा करें, एक त्रुटि हुई।",
            'zh': "抱歉，出现了错误。",
            'fr': "Désolé, une erreur s'est produite."
        },
        'listening': {
            'en': "I'm listening.",
            'hi': "मैं सुन रहा हूं।",
            'zh': "我在听。",
            'fr': "J'écoute."
        },
        'listening_go_ahead': {
            'en': "I'm listening. Please go ahead.",
            'hi': "मैं सुन रहा हूं। कृपया आगे बढ़ें।",
            'zh': "我在听。请继续。",
            'fr': "J'écoute. Je vous en prie, continuez."
        },
        'please_go_ahead': {
            'en': "Please go ahead.",
            'hi': "कृपया आगे बढ़ें।",
            'zh': "请继续。",
            'fr': "Je vous en prie, continuez."
        }
    }
    
    return messages.get(message_key, {}).get(language, messages.get(message_key, {}).get('en', ''))


def say_with_voice(response_or_gather, text, voice=None):
    """Helper function to add speech with configured voice and appropriate language"""
    voice_to_use = voice or BOT_VOICE
    
    # For Hindi voice, use English language but Hindi voice will still speak Hindi text
    # This is more compatible with Twilio's current support
    if voice_to_use == 'Polly.Kajal-Neural':
        # Use English language code but Hindi voice will handle Hindi text
        return response_or_gather.say(text, voice=voice_to_use, language='en-US')
    elif voice_to_use == 'Polly.Zhiyu-Neural':
        return response_or_gather.say(text, voice=voice_to_use, language='zh-CN')
    elif voice_to_use == 'Polly.Lea-Neural':
        return response_or_gather.say(text, voice=voice_to_use, language='fr-FR')
    else:
        # Default English, including Google Wavenet voices
        return response_or_gather.say(text, voice=voice_to_use, language='en-US')


def create_gather_with_language(language='en', call_id=None, timeout=8):
    """Helper function to create Gather with appropriate language for speech recognition"""
    # Map language codes to Twilio speech recognition languages
    language_mapping = {
        'en': 'en-US',
        'hi': 'hi-IN',  # Hindi speech recognition
        'zh': 'zh-CN',  # Chinese speech recognition
        'fr': 'fr-FR'   # French speech recognition
    }
    
    twilio_language = language_mapping.get(language, 'en-US')
    
    return Gather(
        input='speech',
        timeout=timeout,
        speech_timeout='auto',
        language=twilio_language,  # This is the key addition!
        action=f'{settings.BASE_URL}/api/calls/webhook/process_speech/{call_id}/',
        method='POST',
        partialResultCallback=f'{settings.BASE_URL}/api/calls/webhook/process_speech/{call_id}/',
        partialResultCallbackMethod='POST'
    )


def create_twiml_response(twiml_content):
    """Create HTTP response with TwiML content and ngrok headers"""
    response = HttpResponse(twiml_content, content_type='text/xml')
    response['ngrok-skip-browser-warning'] = 'true'
    return response


@csrf_exempt
@require_POST
def twiml_webhook(request, call_id):
    """Generate TwiML for the call conversation"""
    print(f"TwiML webhook called for call_id: {call_id}")
    try:
        call = Call.objects.get(id=call_id)
        lead = call.lead
        print(f"Found call: {call.id}, lead: {lead.name}")
        
        # Get user-specific bot settings based on lead's preferred language
        lead_language = getattr(lead, 'preferred_language', 'en') or 'en'
        bot_settings = get_user_bot_settings(call.user, lead_language)
        print(f"Using bot settings for language {lead_language}: {bot_settings}")
        
        # Create TwiML response
        response = VoiceResponse()
        
        # Check if realtime is enabled - if so, skip Twilio greeting (realtime API will handle it)
        if getattr(settings, 'ENABLE_REALTIME_CALLS', False):
            try:
                stream_url = get_stream_url(call_id)
            except Exception as stream_error:
                print(f"Realtime stream URL error: {stream_error}")
                stream_url = None

            if stream_url:
                connect = response.connect()
                # For <Connect><Stream>, use 'inbound_track' (bidirectional='true' handles bidirectional streaming)
                # 'both_tracks' is only valid for <Start> verb, not <Connect>
                connect.stream(
                    url=stream_url,
                    track='inbound_track',
                    bidirectional='true'
                )
                twiml_str = str(response)
                print(f"Generated Realtime TwiML: {twiml_str}")
                print("Realtime mode: Skipping Twilio greeting (realtime API will handle it)")
                return create_twiml_response(twiml_str)

        # Non-realtime path: Add Twilio greeting before Gather
        # Generate personalized greeting using user's custom greeting template
        greeting = generate_personalized_greeting(
            lead.name,
            call.property_context,
            bot_settings['greeting_message'],
            company_name=call.user.company_name or "our company",
            language=lead_language
        )
        print(f"Generated greeting: {greeting}")
        print(f"Lead name: {lead.name}")
        print(f"Company name: {call.user.company_name}")
        print(f"Template used: {bot_settings['greeting_message']}")
        print(f"Language: {lead_language}")
        
        # Start with a greeting using user's configured voice
        try:
            say_with_voice(response, greeting, bot_settings['bot_voice'])
            print(f"Successfully added greeting with voice: {bot_settings['bot_voice']}")
        except Exception as e:
            print(f"Error adding greeting: {e}")
            # Fallback to English voice
            say_with_voice(response, greeting, 'Polly.Joanna-Neural')

        # Gather user input with interruption handling and language support
        gather = create_gather_with_language(lead_language, call_id, timeout=8)
        follow_up_message = get_language_specific_message('follow_up', lead_language)
        try:
            say_with_voice(gather, follow_up_message, bot_settings['bot_voice'])
        except Exception as e:
            print(f"Error adding follow-up message: {e}")
            say_with_voice(gather, follow_up_message, 'Polly.Joanna-Neural')
        response.append(gather)
        
        # If no input, continue with conversation
        no_input_message = get_language_specific_message('no_input', lead_language)
        try:
            say_with_voice(response, no_input_message, bot_settings['bot_voice'])
        except Exception as e:
            print(f"Error adding no-input message: {e}")
            say_with_voice(response, no_input_message, 'Polly.Joanna-Neural')
        response.redirect(f'{settings.BASE_URL}/api/calls/webhook/twiml/{call_id}/')
        
        twiml_str = str(response)
        print(f"Generated TwiML: {twiml_str}")
        return create_twiml_response(twiml_str)
        
    except Call.DoesNotExist:
        print(f"Call {call_id} not found")
        response = VoiceResponse()
        say_with_voice(response, "Sorry, there was an error with this call.")
        response.hangup()
        return create_twiml_response(str(response))
    except Exception as e:
        print(f"Error in twiml_webhook: {str(e)}")
        response = VoiceResponse()
        say_with_voice(response, "Sorry, there was an error with this call.")
        response.hangup()
        return create_twiml_response(str(response))


@csrf_exempt
@require_POST
def process_speech(request, call_id):
    """Process user speech and generate AI response"""
    print(f"Process speech webhook called for call_id: {call_id}")
    # Prepare to optionally override OpenAI API key per user for this request
    original_openai_key = getattr(settings, 'OPENAI_API_KEY', None)
    try:
        call = Call.objects.get(id=call_id)
        lead = call.lead
        
        # Get user-specific bot settings based on lead's preferred language
        lead_language = getattr(lead, 'preferred_language', 'en') or 'en'
        bot_settings = get_user_bot_settings(call.user, lead_language)
        print(f"Using bot settings for language {lead_language}: {bot_settings}")
        # If user has a custom OpenAI key, use it for this request
        try:
            full_bot_settings = BotSettings.objects.get(user=call.user)
            if full_bot_settings.openai_api_key:
                settings.OPENAI_API_KEY = full_bot_settings.openai_api_key
            else:
                raise ValueError("User OpenAI API key not configured")
        except BotSettings.DoesNotExist:
            raise ValueError("User bot settings not found")
        
        # Get the speech input
        speech_result = request.POST.get('SpeechResult', '')
        # Check for partial results (interruption detection)
        partial_result = request.POST.get('UnstableSpeechResult', '')
        is_final = request.POST.get('IsFinal', 'true').lower() == 'true'
        
        print(f"Speech result: {speech_result}")
        print(f"Partial result: {partial_result}")
        print(f"Is final: {is_final}")
        
        # If we have partial results and user is speaking, handle interruption
        if partial_result and not is_final:
            print(f"User is speaking (partial result): '{partial_result}' - stopping bot")
            # Create immediate response to stop bot speech
            response = VoiceResponse()
            say_with_voice(response, get_language_specific_message('listening', lead_language), bot_settings['bot_voice'])
            
            # Continue gathering speech with language support
            gather = create_gather_with_language(lead_language, call_id, timeout=8)
            say_with_voice(gather, get_language_specific_message('please_go_ahead', lead_language), bot_settings['bot_voice'])
            response.append(gather)
            
            # Fallback
            say_with_voice(response, get_language_specific_message('thank_you', lead_language), bot_settings['bot_voice'])
            response.hangup()
            return create_twiml_response(str(response))
        
        # Create TwiML response
        response = VoiceResponse()
        
        if speech_result:
            # Store the conversation
            if not call.transcription:
                call.transcription = ""
            
            call.transcription += f"Customer: {speech_result}\n"
            
            # Check if this might be an interruption (very short speech during bot talking)
            # This is a heuristic - if user says something very short while bot is speaking
            if len(speech_result.strip()) < 10 and any(word in speech_result.lower() for word in ['wait', 'hold', 'stop', 'excuse', 'sorry']):
                print(f"Potential interruption detected: '{speech_result}'")
                # Handle as interruption
                response = VoiceResponse()
                say_with_voice(response, get_language_specific_message('listening_go_ahead', lead_language), bot_settings['bot_voice'])
                
                # Continue conversation with language support
                gather = create_gather_with_language(lead_language, call_id, timeout=8)
                say_with_voice(gather, get_language_specific_message('follow_up', lead_language), bot_settings['bot_voice'])
                response.append(gather)
                
                # Fallback
                say_with_voice(response, get_language_specific_message('thank_you', lead_language), bot_settings['bot_voice'])
                response.hangup()
                return create_twiml_response(str(response))
            
            # Disambiguate visit/viewing vs callback; prioritize visit/viewing when both appear
            user_text_lower = speech_result.lower()
            visit_triggers = [
                'visit', 'viewing', 'site visit', 'see the property', 'meet', 'meeting', 'appointment', 'showing', 'tour'
            ]
            callback_triggers = [
                'call back', 'callback', 'call me back', 'return my call', 'call later', 'call tomorrow', 'call at'
            ]
            positive_triggers = ['yes', 'yeah', 'yep', 'sure', 'interested', 'i am interested', "i'm interested"]
            wants_visit = any(t in user_text_lower for t in visit_triggers)
            wants_callback = any(t in user_text_lower for t in callback_triggers)
            expresses_interest = any(t in user_text_lower for t in positive_triggers) and 'interested' in user_text_lower
            # Handle visit/viewing first
            if wants_visit or (expresses_interest and not wants_callback):
                # Try to extract a time; reuse callback time extraction
                from .callback_agent import extract_date_time
                appt_time = extract_date_time(speech_result)
                if appt_time:
                    # Mark lead as completed and note the appointment
                    lead.status = 'completed'
                    note_line = f"Appointment scheduled for {appt_time.strftime('%A, %B %d at %I:%M %p')}"
                    lead.notes = (lead.notes + "\n" if lead.notes else "") + note_line
                    lead.save()
                    # Mark call as converted since visit was scheduled
                    call.conversion_status = 'converted'
                    call.save()
                    # Create appointment record
                    try:
                        from .models import VisitAppointment
                        VisitAppointment.objects.create(
                            lead=lead,
                            user=call.user,
                            scheduled_at=appt_time,
                            notes=call.property_context if isinstance(call.property_context, str) else None
                        )
                    except Exception as e:
                        print(f"Failed to create VisitAppointment: {e}")
                    confirmation_text = get_language_specific_message('thank_you', lead_language)
                    try:
                        say_with_voice(response, f"Great! I have scheduled your visit for {appt_time.strftime('%A, %B %d at %I:%M %p')}. {confirmation_text}", bot_settings['bot_voice'])
                    except Exception:
                        say_with_voice(response, f"Great! I have scheduled your visit for {appt_time.strftime('%A, %B %d at %I:%M %p')}. {confirmation_text}", 'Polly.Joanna-Neural')
                    response.hangup()
                    return create_twiml_response(str(response))
                else:
                    # Ask for a specific time and mark state in transcription
                    ask_time_text = "What time should I schedule the visit? You can say something like 'tomorrow at 11 AM'."
                    say_with_voice(response, ask_time_text, bot_settings['bot_voice'])
                    # Continue gathering to capture the time
                    gather = create_gather_with_language(lead_language, call_id, timeout=8)
                    say_with_voice(gather, get_language_specific_message('please_go_ahead', lead_language), bot_settings['bot_voice'])
                    response.append(gather)
                    # Mark visit time pending in transcription
                    call.transcription += "[VISIT_TIME_PENDING]\n"
                    call.save()
                    return create_twiml_response(str(response))

            # If we previously asked for visit time, try to parse it now
            if call.transcription and '[VISIT_TIME_PENDING]' in call.transcription:
                from .callback_agent import extract_date_time
                appt_time = extract_date_time(speech_result)
                if appt_time:
                    lead.status = 'completed'
                    note_line = f"Appointment scheduled for {appt_time.strftime('%A, %B %d at %I:%M %p')}"
                    lead.notes = (lead.notes + "\n" if lead.notes else "") + note_line
                    lead.save()
                    # Mark call as converted since visit was scheduled
                    call.conversion_status = 'converted'
                    call.transcription = call.transcription.replace('[VISIT_TIME_PENDING]', '').strip() + "\n"
                    call.save()
                    # Create appointment record
                    try:
                        from .models import VisitAppointment
                        VisitAppointment.objects.create(
                            lead=lead,
                            user=call.user,
                            scheduled_at=appt_time,
                            notes=call.property_context if isinstance(call.property_context, str) else None
                        )
                    except Exception as e:
                        print(f"Failed to create VisitAppointment: {e}")
                    say_with_voice(response, f"Perfect, your visit is set for {appt_time.strftime('%A, %B %d at %I:%M %p')}.", bot_settings['bot_voice'])
                    response.hangup()
                    return create_twiml_response(str(response))
                else:
                    say_with_voice(response, "I didn't quite catch the time. Could you say it like 'tomorrow at 2 PM'?", bot_settings['bot_voice'])
                    gather = create_gather_with_language(lead_language, call_id, timeout=8)
                    response.append(gather)
                    return create_twiml_response(str(response))

            # Check for call termination first
            from .termination_agent import detect_call_termination, generate_termination_response, should_interrupt_bot_speech, generate_interruption_response
            
            if detect_call_termination(speech_result):
                # User wants to end the call
                termination_result = generate_termination_response(speech_result, call.property_context, lead_language)
                ai_response = termination_result['response']
                
                call.transcription += f"AI: {ai_response}\n"
                call.save()
                
                # End the call gracefully
                say_with_voice(response, ai_response, bot_settings['bot_voice'])
                response.hangup()
                return create_twiml_response(str(response))
            
            # Note: Interruption handling is done at TwiML level, not here
            
            # Check for callback requests
            from .callback_agent import generate_callback_response, generate_callback_confirmation_response
            from .callback_service import schedule_callback
            
            # Check if this is a callback confirmation (call has callback_state)
            if hasattr(call, 'callback_state') and call.callback_state:
                # This is a callback confirmation
                callback_result = generate_callback_confirmation_response(
                    speech_result, 
                    call.callback_scheduled_time,
                    call.property_context
                )
                ai_response = callback_result['response']
                
                if callback_result.get('confirmed', False):
                    # Schedule the callback
                    callback_lead = schedule_callback(lead, call.callback_scheduled_time, call.property_context)
                    if callback_lead:
                        # Update the lead's callback_scheduled_at field
                        lead.callback_scheduled_at = call.callback_scheduled_time
                        lead.status = 'callback_scheduled'
                        lead.save()
                        
                        # Clear callback state and end call
                        call.callback_state = False
                        call.callback_scheduled_time = None
                        call.save()
                        
                        # End the call gracefully
                        say_with_voice(response, ai_response, bot_settings['bot_voice'])
                        response.hangup()
                        return create_twiml_response(str(response))
                elif callback_result.get('new_scheduled_time'):
                    # Update scheduled time
                    call.callback_scheduled_time = callback_result['new_scheduled_time']
                    call.save()
            else:
                # Check for new callback requests
                callback_result = generate_callback_response(
                    speech_result, 
                    call.property_context, 
                    lead.product_interested
                )
                
                if callback_result['callback_requested']:
                    ai_response = callback_result['response']
                    
                    if callback_result.get('scheduled_time'):
                        # Store callback state for confirmation
                        call.callback_state = True
                        call.callback_scheduled_time = callback_result['scheduled_time']
                        call.save()
                        
                        # Update lead status to indicate callback is being scheduled
                        lead.status = 'callback_scheduled'
                        lead.save()
                    else:
                        # Store callback state for time collection
                        call.callback_state = True
                        call.callback_scheduled_time = None
                        call.save()
                        
                        # Update lead status to indicate callback is being scheduled
                        lead.status = 'callback_scheduled'
                        lead.save()
                else:
                    # Use regular property agent
                    from .property_agent import generate_property_response_sync
                    ai_response = generate_property_response_sync(
                        speech_result, 
                        call.property_context, 
                        lead.product_interested,
                        lead_language,
                        conversation_history=call.transcription,
                        user=call.user
                    )
            call.transcription += f"AI: {ai_response}\n"
            call.save()
            
            # Normal response flow - speak the AI response with interruption handling
            # Split long responses into shorter segments for better interruption handling
            ai_response_segments = split_response_for_interruption(ai_response)
            
            for i, segment in enumerate(ai_response_segments):
                if i == 0:
                    # First segment - use regular say
                    say_with_voice(response, segment, bot_settings['bot_voice'])
                else:
                    # Subsequent segments - use gather to allow interruption with language support
                    gather = create_gather_with_language(lead_language, call_id, timeout=3)
                    say_with_voice(gather, segment, bot_settings['bot_voice'])
                    response.append(gather)
                    
                    # Fallback for each segment
                    say_with_voice(response, "", bot_settings['bot_voice'])
            
            # Final gather for user response with language support
            gather = create_gather_with_language(lead_language, call_id, timeout=8)
            anything_else_message = get_language_specific_message('anything_else', lead_language)
            say_with_voice(gather, anything_else_message, bot_settings['bot_voice'])
            response.append(gather)
            
            # Fallback
            thank_you_message = get_language_specific_message('thank_you', lead_language)
            say_with_voice(response, thank_you_message, bot_settings['bot_voice'])
            response.hangup()
        else:
            no_input_message = get_language_specific_message('no_input', lead_language)
            say_with_voice(response, no_input_message, bot_settings['bot_voice'])
            response.redirect(f'{settings.BASE_URL}/api/calls/webhook/twiml/{call_id}/')
        
        return create_twiml_response(str(response))
        
    except Call.DoesNotExist:
        response = VoiceResponse()
        error_message = get_language_specific_message('error', 'en')  # Default to English for errors
        say_with_voice(response, error_message)
        response.hangup()
        return create_twiml_response(str(response))
    finally:
        # Restore original OpenAI key to avoid leaking credentials across requests
        try:
            settings.OPENAI_API_KEY = original_openai_key
        except Exception:
            pass


@csrf_exempt
@require_POST
def status_callback(request, call_id):
    """Handle call status updates and update lead status accordingly"""
    try:
        call = Call.objects.get(id=call_id)
        lead = call.lead
        
        call_status = request.POST.get('CallStatus', '')
        call_duration = request.POST.get('CallDuration', 0)
        recording_url = request.POST.get('RecordingUrl', '')
        
        print(f"Status callback for call {call_id}: {call_status}")
        
        # Update call status
        call.status = call_status.lower()
        call.duration = int(call_duration) if call_duration else 0
        
        # Update lead status based on call outcome
        if call_status.lower() == 'completed':
            # Call was completed - analyze the outcome
            new_lead_status = analyze_call_outcome(call, lead)
            lead.status = new_lead_status
            print(f"Call completed. Updated lead status to: {new_lead_status}")
        elif call_status.lower() in ['busy', 'no-answer', 'failed']:
            # Call failed - use smart retry to schedule retry
            from .smart_retry import schedule_smart_retry
            schedule_smart_retry(call, max_retries=3)
            print(f"Call failed ({call_status}). Smart retry scheduled if eligible.")
        elif call_status.lower() == 'in-progress':
            # Call is in progress
            lead.status = 'in_progress'
            print(f"Call in progress. Updated lead status to: in_progress")
        
        lead.save()
        
        if recording_url:
            call.recording_url = recording_url
            # Process the recording directly
            from .tasks import process_call_recording
            try:
                process_call_recording(call_id, recording_url)
            except Exception as e:
                print(f"Error processing recording: {e}")
        
        call.save()
        
        http_response = HttpResponse("OK")
        http_response['ngrok-skip-browser-warning'] = 'true'
        return http_response
        
    except Call.DoesNotExist:
        print(f"Call {call_id} not found")
        http_response = HttpResponse("Call not found", status=404)
        http_response['ngrok-skip-browser-warning'] = 'true'
        return http_response
    except Exception as e:
        print(f"Error in status_callback: {e}")
        http_response = HttpResponse("Error", status=500)
        http_response['ngrok-skip-browser-warning'] = 'true'
        return http_response


def analyze_call_outcome(call, lead):
    """Analyze the call outcome to determine appropriate lead status"""
    try:
        # Check if call was very short (likely not interested)
        if call.duration < 30:  # Less than 30 seconds
            print(f"Call was very short ({call.duration}s) - likely not interested")
            return 'rejected'
        
        # Check if call had callback scheduled
        if call.callback_scheduled_time:
            print(f"Callback was scheduled during the call")
            return 'callback_scheduled'
        
        # Check transcription for indicators
        if call.transcription:
            transcription_lower = call.transcription.lower()
            
            # Look for negative indicators
            negative_indicators = [
                'not interested', 'no thanks', 'not right now', 'busy',
                'don\'t want', 'don\'t need', 'already have', 'not looking'
            ]
            
            for indicator in negative_indicators:
                if indicator in transcription_lower:
                    print(f"Negative indicator found in transcription: {indicator}")
                    return 'rejected'
            
            # Look for positive indicators
            positive_indicators = [
                'interested', 'yes', 'tell me more', 'sounds good',
                'when can i see', 'what\'s the price', 'schedule viewing',
                'send me details', 'i\'d like to know more'
            ]
            
            positive_count = 0
            for indicator in positive_indicators:
                if indicator in transcription_lower:
                    positive_count += 1
                    print(f"Positive indicator found: {indicator}")
            
            # If we have positive indicators and decent call duration
            if positive_count > 0 and call.duration > 60:
                print(f"Call shows interest with {positive_count} positive indicators")
                return 'interested'
        
        # Check call duration for engagement level
        if call.duration > 120:  # More than 2 minutes - likely engaged
            print(f"Long call duration ({call.duration}s) - likely engaged")
            return 'in_progress'
        elif call.duration > 60:  # 1-2 minutes - some interest
            print(f"Medium call duration ({call.duration}s) - some interest")
            return 'pending'
        else:  # Less than 1 minute - probably not interested
            print(f"Short call duration ({call.duration}s) - probably not interested")
            return 'rejected'
            
    except Exception as e:
        print(f"Error analyzing call outcome: {e}")
        return 'pending'  # Default to pending if analysis fails


def generate_personalized_greeting(lead_name, property_context=None, custom_greeting=None, company_name=None, language='en'):
    """Generate a personalized greeting message"""
    try:
        print(f"generate_personalized_greeting called with:")
        print(f"  lead_name: {lead_name}")
        print(f"  company_name: {company_name}")
        print(f"  custom_greeting: {custom_greeting}")
        
        if custom_greeting:
            # Use the custom greeting template from user settings, support {var} and {{var}}
            greeting = custom_greeting.replace("{name}", lead_name).replace("{{name}}", lead_name)
            if company_name:
                greeting = greeting.replace("{company_name}", company_name).replace("{{company_name}}", company_name)
            # Get company_name from user or context later if available; fallback handled at call site
            # Replace property/location if present
            if property_context and isinstance(property_context, dict):
                property_name = property_context.get('name', 'this property')
                location = property_context.get('location', 'the area')
                greeting = greeting.replace("{property}", property_name).replace("{{property}}", property_name)
                greeting = greeting.replace("{location}", location).replace("{{location}}", location)
            print(f"  Final greeting after replacements: {greeting}")
            return greeting
        
        # Default greeting templates by language
        default_templates = {
            'en': {
                'with_prop': "Hi {name}, I am Shyara, your Real Estate assistant. I'm calling about the {property} in {location}. It's a beautiful {type} that I think you'll love. I'd love to tell you more about it and answer any questions you might have.",
                'without_prop': "Hi {name}, I am Shyara, your Real Estate assistant. I'm calling to discuss some amazing property opportunities that might interest you. I'd love to hear what you're looking for and help you find the perfect property."
            },
            'hi': {
                'with_prop': "नमस्ते {name}, मैं श्यारा हूँ, आपकी रियल एस्टेट सहायक। मैं {location} में {property} के बारे में कॉल कर रही हूँ। यह एक सुंदर {type} है जो मुझे लगता है कि आपको पसंद आएगा।",
                'without_prop': "नमस्ते {name}, मैं श्यारा हूँ, आपकी रियल एस्टेट सहायक। मैं कुछ अद्भुत संपत्तियों के अवसरों पर चर्चा करने के लिए कॉल कर रही हूँ जो आपकी रुचि के हो सकते हैं।"
            },
            'zh': {
                'with_prop': "您好 {name}，我是 Shyara，您的房地产助手。我打电话是想向您介绍 {location} 的 {property}。这是一个非常漂亮的 {type}，我想您会喜欢的。",
                'without_prop': "您好 {name}，我是 Shyara，您的房地产助手。我打电话是想讨论一些您可能感兴趣的绝佳房产机会。"
            },
            'fr': {
                'with_prop': "Bonjour {name}, je suis Shyara, votre assistante immobilière. Je vous appelle au sujet de la propriété {property} à {location}. C'est une magnifique {type} qui, je pense, vous plaira énormément. Je serais ravie de vous en dire plus et de répondre à vos questions.",
                'without_prop': "Bonjour {name}, je suis Shyara, votre assistante immobilière. Je vous appelle pour discuter de superbes opportunités immobilières qui pourraient vous intéresser. J'aimerais savoir ce que vous recherchez et vous aider à trouver la propriété idéale."
            }
        }
        
        lang_templates = default_templates.get(language, default_templates['en'])
        
        if property_context and isinstance(property_context, dict):
            property_name = property_context.get('name', 'this property')
            location = property_context.get('location', 'the area')
            property_type = property_context.get('property_type', 'property')
            
            greeting = lang_templates['with_prop'].format(
                name=lead_name,
                property=property_name,
                location=location,
                type=property_type
            )
        else:
            greeting = lang_templates['without_prop'].format(name=lead_name)
        
        return greeting
        
    except Exception as e:
        print(f"Error generating personalized greeting: {e}")
        return f"Hi {lead_name}, I am Shyara, your Real Estate assistant. How can I help you today?"


# The generate_ai_response function has been replaced with the Property Agent
# See property_agent.py for the new implementation
