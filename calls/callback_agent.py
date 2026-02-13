"""
Callback Scheduling Agent using OpenAI Agents SDK
"""
import re
from datetime import datetime, timedelta
from dateutil import parser
from django.conf import settings
from django.utils import timezone
from .agent_helper import get_completion


def detect_callback_request(user_input):
    """Detect if user is requesting a callback using AI"""
    try:
        if not settings.OPENAI_API_KEY:
            # Fallback to keyword detection if no API key
            callback_keywords = [
                'call me back', 'call back', 'call me tomorrow', 'call me later',
                'schedule a call', 'callback', 'call me at', 'call me on',
                'ring me back', 'phone me back', 'get back to me', 'call again',
                'call tomorrow', 'call later', 'schedule callback', 'arrange call',
                # French callback phrases
                'rappelez-moi', 'rappel', 'rappeler demain', 'rappeler plus tard',
                'planifier un appel', 'rappeler à', 'rappeler sur',
                'me recontacter'
            ]
            user_input_lower = user_input.lower()
            return any(keyword in user_input_lower for keyword in callback_keywords)
        
        # Use AI to detect callback requests with Agents SDK
        prompt = f"""
        Analyze the following user input to determine if they are requesting a callback or scheduling a future call.
        
        User input: "{user_input}"
        
        Respond with only "YES" if the user is requesting a callback/scheduling, or "NO" if they are not.
        
        Examples of callback requests:
        - "Can you call me back tomorrow?"
        - "I'm busy right now, call me later"
        - "Schedule a call for next week"
        - "Call me at 2 PM"
        - "I need to think about it, call me back"
        - "Can you call me tomorrow morning?"
        
        Examples of NOT callback requests:
        - "Tell me more about the property"
        - "What's the price?"
        - "I'm interested"
        - "Can you send me details?"
        """
        
        result = get_completion(
            prompt=prompt,
            api_key=settings.OPENAI_API_KEY,
            model="gpt-3.5-turbo",
            max_tokens=10,
            temperature=0.1
        ).strip().upper()
        return result == "YES"
        
    except Exception as e:
        print(f"Error in AI callback detection: {e}")
        # Fallback to keyword detection
        callback_keywords = [
            'call me back', 'call back', 'call me tomorrow', 'call me later',
            'schedule a call', 'callback', 'call me at', 'call me on',
            'ring me back', 'phone me back', 'get back to me', 'call again',
            'call tomorrow', 'call later', 'schedule callback', 'arrange call'
        ]
        user_input_lower = user_input.lower()
        return any(keyword in user_input_lower for keyword in callback_keywords)


def extract_date_time(user_input):
    """Extract date and time from user input using AI"""
    try:
        if not settings.OPENAI_API_KEY:
            # Fallback to regex parsing
            return extract_date_time_fallback(user_input)
        
        # Use AI to extract date and time with Agents SDK
        prompt = f"""
        Extract the date and time from the following user input. If no specific date/time is mentioned, respond with "NONE".
        
        User input: "{user_input}"
        Current time: {timezone.now().strftime('%Y-%m-%d %H:%M:%S')}
        
        Respond with a specific date and time in this exact format: YYYY-MM-DD HH:MM:SS
        If the user mentions relative times like "tomorrow", "next week", "later today", calculate the actual date/time.
        If no specific time is mentioned, use 10:00 AM as default.
        If no specific date is mentioned, assume today or tomorrow as appropriate.
        
        Examples:
        - "call me tomorrow at 2 PM" → 2024-10-28 14:00:00
        - "call me later today" → 2024-10-27 15:00:00 (if current time is before 3 PM)
        - "call me next week" → 2024-11-03 10:00:00
        - "call me at 3 PM" → 2024-10-27 15:00:00 (if current time is before 3 PM today)
        - "call me tomorrow morning" → 2024-10-28 09:00:00
        - "no specific time" → NONE
        """
        
        result = get_completion(
            prompt=prompt,
            api_key=settings.OPENAI_API_KEY,
            model="gpt-3.5-turbo",
            max_tokens=50,
            temperature=0.1
        ).strip()
        
        if result == "NONE":
            return None
        
        # Parse the AI response
        try:
            parsed_date = datetime.strptime(result, '%Y-%m-%d %H:%M:%S')
            # Convert to timezone-aware datetime
            parsed_date = timezone.make_aware(parsed_date)
            
            # If the parsed date is in the past, assume it's for tomorrow
            if parsed_date < timezone.now():
                parsed_date = parsed_date + timedelta(days=1)
            
            return parsed_date
        except ValueError:
            print(f"Could not parse AI date response: {result}")
            return extract_date_time_fallback(user_input)
        
    except Exception as e:
        print(f"Error in AI date extraction: {e}")
        return extract_date_time_fallback(user_input)


def extract_date_time_fallback(user_input):
    """Fallback date/time extraction using regex patterns"""
    try:
        # Try to parse the input with dateutil
        parsed_date = parser.parse(user_input, fuzzy=True)
        
        # If the parsed date is in the past, assume it's for tomorrow
        if parsed_date < timezone.now():
            parsed_date = parsed_date + timedelta(days=1)
        
        return parsed_date
    except Exception:
        # If parsing fails, try common patterns
        patterns = [
            r'tomorrow\s+at\s+(\d{1,2}):?(\d{0,2})\s*(am|pm)?',
            r'tomorrow\s+(\d{1,2}):?(\d{0,2})\s*(am|pm)?',
            r'(\d{1,2}):?(\d{0,2})\s*(am|pm)',
            r'(\d{1,2})\s*(am|pm)',
        ]
        
        user_input_lower = user_input.lower()
        
        for pattern in patterns:
            match = re.search(pattern, user_input_lower)
            if match:
                # Get tomorrow's date
                tomorrow = timezone.now() + timedelta(days=1)
                
                if 'tomorrow' in user_input_lower:
                    # Tomorrow at specific time
                    hour = int(match.group(1))
                    minute = int(match.group(2)) if match.group(2) else 0
                    
                    # Handle AM/PM
                    if match.group(3):
                        period = match.group(3).lower()
                        if period == 'pm' and hour != 12:
                            hour += 12
                        elif period == 'am' and hour == 12:
                            hour = 0
                    
                    return tomorrow.replace(hour=hour, minute=minute, second=0, microsecond=0)
                else:
                    # Today at specific time
                    hour = int(match.group(1))
                    minute = int(match.group(2)) if len(match.groups()) > 1 and match.group(2) else 0
                    
                    # Handle AM/PM
                    if len(match.groups()) > 2 and match.group(3):
                        period = match.group(3).lower()
                        if period == 'pm' and hour != 12:
                            hour += 12
                        elif period == 'am' and hour == 12:
                            hour = 0
                    
                    today = timezone.now().replace(hour=hour, minute=minute, second=0, microsecond=0)
                    
                    # If time has passed today, schedule for tomorrow
                    if today < timezone.now():
                        return tomorrow.replace(hour=hour, minute=minute, second=0, microsecond=0)
                    else:
                        return today
        
        return None
    except Exception as e:
        print(f"Error extracting date/time: {e}")
        return None


def generate_callback_response(user_input, property_context=None, product_interest="real estate"):
    """Generate response for callback requests"""
    try:
        if not settings.OPENAI_API_KEY:
            return "I understand you'd like a callback. Could you please tell me when would be a good time to call you back?"
        
        # Check if user is requesting a callback
        if detect_callback_request(user_input):
            # Try to extract date/time from the input
            scheduled_time = extract_date_time(user_input)
            
            if scheduled_time:
                # We have a specific time, confirm it
                time_str = scheduled_time.strftime("%A, %B %d at %I:%M %p")
                
                property_info = ""
                if property_context:
                    property_info = f" about the {property_context.get('name', 'property')} in {property_context.get('location', 'the area')}"
                
                response = f"Perfect! I'll schedule a callback for you on {time_str}{property_info}. "
                response += "Is that time convenient for you?"
                
                return {
                    'response': response,
                    'callback_requested': True,
                    'scheduled_time': scheduled_time,
                    'needs_confirmation': True
                }
            else:
                # No specific time mentioned, ask for it
                response = "I'd be happy to call you back! When would be a convenient time for you? "
                response += "You can say something like 'tomorrow at 2 PM' or 'call me at 10 AM'."
                
                return {
                    'response': response,
                    'callback_requested': True,
                    'scheduled_time': None,
                    'needs_confirmation': False
                }
        else:
            # Not a callback request, use regular property agent
            return {
                'response': None,  # Will use regular agent
                'callback_requested': False,
                'scheduled_time': None,
                'needs_confirmation': False
            }
            
    except Exception as e:
        print(f"Error in generate_callback_response: {e}")
        return {
            'response': "I understand you'd like a callback. Could you please tell me when would be a good time to call you back?",
            'callback_requested': True,
            'scheduled_time': None,
            'needs_confirmation': False
        }


def generate_callback_confirmation_response(user_input, scheduled_time, property_context=None):
    """Generate response when confirming callback time using AI"""
    try:
        if not settings.OPENAI_API_KEY:
            return generate_callback_confirmation_fallback(user_input, scheduled_time, property_context)
        
        # If we don't yet have a scheduled_time, try to extract one from this user input
        if scheduled_time is None:
            new_time = extract_date_time(user_input)
            if new_time:
                time_str = new_time.strftime("%A, %B %d at %I:%M %p")
                property_info = ""
                if property_context and isinstance(property_context, dict):
                    property_info = f" about the {property_context.get('name', 'property')} in {property_context.get('location', 'the area')}"
                response_text = f"How about {time_str}{property_info}? Does that work for you?"
                return {
                    'response': response_text,
                    'confirmed': False,
                    'end_call': False,
                    'new_scheduled_time': new_time
                }
            # Couldn't parse; ask for a time explicitly
            return {
                'response': "I'd be happy to schedule that. What time should I set it for? You can say something like 'tomorrow at 10 PM'.",
                'confirmed': False,
                'end_call': False
            }
        
        # Use AI to understand confirmation intent with Agents SDK
        prompt = f"""
        Analyze the following user input to determine their response to a scheduled callback time.
        
        User input: "{user_input}"
        Scheduled time: {scheduled_time.strftime('%A, %B %d at %I:%M %p')}
        
        Respond with one of these options:
        - "CONFIRM" if the user confirms the scheduled time
        - "DECLINE" if the user declines or says the time doesn't work
        - "NEW_TIME" if the user suggests a different time
        - "UNCLEAR" if the response is unclear
        
        Examples:
        - "Yes, that works" → CONFIRM
        - "Perfect, see you then" → CONFIRM
        - "No, I can't make it" → DECLINE
        - "That doesn't work for me" → DECLINE
        - "How about 3 PM instead?" → NEW_TIME
        - "Can we do it tomorrow morning?" → NEW_TIME
        - "I'm not sure" → UNCLEAR
        """
        
        result = get_completion(
            prompt=prompt,
            api_key=settings.OPENAI_API_KEY,
            model="gpt-3.5-turbo",
            max_tokens=20,
            temperature=0.1
        ).strip().upper()
        
        if result == "CONFIRM":
            time_str = scheduled_time.strftime("%A, %B %d at %I:%M %p")
            property_info = ""
            if property_context and isinstance(property_context, dict):
                property_info = f" about the {property_context.get('name', 'property')} in {property_context.get('location', 'the area')}"
            
            response_text = f"Excellent! I've scheduled your callback for {time_str}{property_info}. "
            response_text += "Thank you for your time today. Have a great day!"
            
            return {
                'response': response_text,
                'confirmed': True,
                'end_call': True
            }
        elif result == "DECLINE":
            response_text = "No problem! When would be a better time for you? "
            response_text += "You can suggest any time that works for your schedule."
            
            return {
                'response': response_text,
                'confirmed': False,
                'end_call': False
            }
        elif result == "NEW_TIME":
            # Try to extract new time from user input
            new_time = extract_date_time(user_input)
            if new_time:
                time_str = new_time.strftime("%A, %B %d at %I:%M %p")
                property_info = ""
                if property_context:
                    property_info = f" about the {property_context.get('name', 'property')} in {property_context.get('location', 'the area')}"
                
                response_text = f"How about {time_str}{property_info}? Does that work for you?"
                
                return {
                    'response': response_text,
                    'confirmed': False,
                    'end_call': False,
                    'new_scheduled_time': new_time
                }
            else:
                response_text = "I didn't quite catch the new time. Could you please suggest a specific time that works for you?"
                return {
                    'response': response_text,
                    'confirmed': False,
                    'end_call': False
                }
        else:  # UNCLEAR
            response_text = "I didn't quite catch that. Could you please confirm if the time I suggested works for you, or suggest a different time?"
            return {
                'response': response_text,
                'confirmed': False,
                'end_call': False
            }
            
    except Exception as e:
        print(f"Error in AI callback confirmation: {e}")
        return generate_callback_confirmation_fallback(user_input, scheduled_time, property_context)


def generate_callback_confirmation_fallback(user_input, scheduled_time, property_context=None):
    """Fallback callback confirmation using keyword detection"""
    try:
        # Check if scheduled_time is None
        if scheduled_time is None:
            print("Error: scheduled_time is None in callback confirmation fallback")
            return {
                'response': "I apologize, but there seems to be an issue with the scheduled time. Let me schedule a callback for you. When would be a good time?",
                'confirmed': False,
                'end_call': False
            }
        
        # Check if user confirms the time
        confirm_keywords = ['yes', 'yeah', 'sure', 'ok', 'okay', 'that works', 'good', 'fine', 'confirmed']
        decline_keywords = ['no', 'nope', 'not good', 'can\'t', 'cannot', 'unavailable', 'busy']
        
        user_input_lower = user_input.lower()
        
        is_confirmed = any(keyword in user_input_lower for keyword in confirm_keywords)
        is_declined = any(keyword in user_input_lower for keyword in decline_keywords)
        
        if is_confirmed:
            time_str = scheduled_time.strftime("%A, %B %d at %I:%M %p")
            
            property_info = ""
            if property_context and isinstance(property_context, dict):
                property_info = f" about the {property_context.get('name', 'property')} in {property_context.get('location', 'the area')}"
            
            response = f"Excellent! I've scheduled your callback for {time_str}{property_info}. "
            response += "Thank you for your time today. Have a great day!"
            
            return {
                'response': response,
                'confirmed': True,
                'end_call': True
            }
        elif is_declined:
            response = "No problem! When would be a better time for you? "
            response += "You can suggest any time that works for your schedule."
            
            return {
                'response': response,
                'confirmed': False,
                'end_call': False
            }
        else:
            # Try to extract new time from user input
            new_time = extract_date_time(user_input)
            if new_time:
                time_str = new_time.strftime("%A, %B %d at %I:%M %p")
                
                property_info = ""
                if property_context:
                    property_info = f" about the {property_context.get('name', 'property')} in {property_context.get('location', 'the area')}"
                
                response = f"How about {time_str}{property_info}? Does that work for you?"
                
                return {
                    'response': response,
                    'confirmed': False,
                    'end_call': False,
                    'new_scheduled_time': new_time
                }
            else:
                response = "I didn't quite catch that. Could you please confirm if the time I suggested works for you, or suggest a different time?"
                
                return {
                    'response': response,
                    'confirmed': False,
                    'end_call': False
                }
                
    except Exception as e:
        print(f"Error in generate_callback_confirmation_response: {e}")
        return {
            'response': "Thank you for your time. Have a great day!",
            'confirmed': True,
            'end_call': True
        }
