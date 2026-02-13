"""
Property Conversation Agent using OpenAI Agents SDK
"""
import json
import re
from django.conf import settings
from .agent_helper import get_completion
from .db_helper import (
    search_properties_by_type,
    search_properties_by_location,
    search_properties_by_price_range,
    search_properties_by_amenities,
    get_property_details,
    get_all_property_types,
    format_property_summary,
    get_all_amenities_from_database
)


def validate_property_context(property_context):
    """Validate that property context has the required fields"""
    if not property_context or not isinstance(property_context, dict):
        return False
    
    # Check for essential fields
    required_fields = ['name', 'location', 'price']
    for field in required_fields:
        if not property_context.get(field):
            print(f"Warning: Missing required field '{field}' in property context")
            return False
    
    return True


def generate_property_response_sync(user_input, property_context=None, product_interest="real estate", language='en', conversation_history=None, user=None):
    """Generate a response using OpenAI API with property context"""
    try:
        # Determine OpenAI API key: per-user from context if available, else settings
        # This function is invoked from webhook_views with call context; to keep signature stable,
        # we read a thread-local override if set by the caller.
        openai_api_key = getattr(settings, 'OPENAI_API_KEY', None)
        try:
            from django.contrib.auth import get_user_model
        except Exception:
            pass

        # Continue with processing even if API key is not available - let agent_helper handle it
        # This prevents generic fallback messages and allows proper response generation
        
        # Parse property context - it might come as a JSON string from database
        parsed_property_context = None
        if property_context:
            if isinstance(property_context, str):
                try:
                    parsed_property_context = json.loads(property_context)
                except (json.JSONDecodeError, TypeError):
                    # Try to parse as Python dict string representation
                    try:
                        # Use eval to parse Python dict string (safe because we control the input)
                        parsed_property_context = eval(property_context)
                    except Exception:
                        parsed_property_context = None
            elif isinstance(property_context, dict):
                parsed_property_context = property_context
        
        # Build property context for the prompt (more flexible approach)
        property_info = ""
        if parsed_property_context and isinstance(parsed_property_context, dict):
            try:
                # Try to format price, but don't fail if it's missing or invalid
                try:
                    price = int(float(parsed_property_context.get('price', 0)))
                    price_formatted = f"₹{price:,}"
                except (ValueError, TypeError):
                    price_val = parsed_property_context.get('price', 'price on request')
                    price_formatted = f"₹{price_val}" if str(price_val).replace('.', '').replace(',', '').isdigit() else str(price_val)
                
                # Build property info with available data, but don't fail if some fields are missing
                property_info = f"""
PROPERTY CONTEXT (available information):
- Property Name: {parsed_property_context.get('name', 'the property')}
- Location: {parsed_property_context.get('location', 'the area')}
- Property Type: {parsed_property_context.get('property_type', 'residential')}
- Price: {price_formatted}
- Area: {parsed_property_context.get('area', 'not specified')}
- Description: {parsed_property_context.get('description', 'modern property')}
- Amenities: {parsed_property_context.get('amenities', 'standard amenities')}

Use this information to help answer the customer's questions, but feel free to provide general real estate guidance if specific details are not available.
"""
            except Exception as e:
                # If parsing fails, use minimal property info rather than returning generic message
                property_info = f"""
PROPERTY CONTEXT:
- Property: {parsed_property_context.get('name', 'a property')} in {parsed_property_context.get('location', 'a good location')}
- Type: {parsed_property_context.get('property_type', 'residential property')}

You can provide general real estate guidance and assistance with this property.
"""
        else:
            # No property context, but don't return generic message - continue with general real estate assistance
            property_info = """
PROPERTY CONTEXT:
No specific property details available, but you are a helpful real estate agent who can:
- Provide general real estate advice
- Answer questions about property buying/selling
- Discuss market trends and opportunities
- Help with property-related inquiries
- Be conversational and engaging
"""
        
        # Detect if the user is asking for a general property overview/summary
        user_text_lower = (user_input or "").lower()
        summary_triggers = [
            "tell me about",
            "about the property",
            "describe",
            "overview",
            "details about",
            "tell me more",
            "what can you tell",
            "property details"
        ]
        is_summary_request = any(trigger in user_text_lower for trigger in summary_triggers)
        
        # Detect if user is asking about other properties, options, or amenities not in current property
        other_properties_info = ""
        if user:
            # DYNAMIC keyword detection - get actual property types and amenities from database
            try:
                # Get all property types dynamically from database
                available_property_types = get_all_property_types(user)
                property_type_keywords = [pt.lower() for pt in available_property_types]  # Dynamic property types
                
                # Get all amenities dynamically from database
                available_amenities = get_all_amenities_from_database(user)
                amenity_keywords = list(available_amenities)  # Dynamic amenities from actual properties
            except Exception as e:
                print(f"Error getting dynamic keywords: {e}")
                # Fallback to some common keywords if database query fails
                property_type_keywords = ["villa", "apartment", "plot", "commercial", "office", "shop"]
                amenity_keywords = ["pool", "gym", "parking", "garden", "elevator", "security"]
            
            # Static intent keywords (these are conversational patterns, not data-specific)
            intent_keywords = [
                "other properties", "other options", "do you have", "any other", "other",
                "different", "alternatives", "another property", "more properties",
                "what else", "show me", "list", "available", "properties with"
            ]
            
            # Check if user is asking about other options (using intent keywords OR property types)
            asking_about_others = (
                any(keyword in user_text_lower for keyword in intent_keywords) or
                any(pt in user_text_lower for pt in property_type_keywords)
            )
            
            # Check if user is asking about amenities (dynamic check against actual amenities in database)
            asking_about_amenities = any(amenity in user_text_lower for amenity in amenity_keywords)
            
            if asking_about_others or asking_about_amenities:
                try:
                    # Try to extract property type from user input
                    property_types = get_all_property_types(user)
                    detected_type = None
                    for prop_type in property_types:
                        if prop_type in user_text_lower:
                            detected_type = prop_type
                            break
                    
                    # Try to extract location keyword
                    location_keyword = None
                    # Simple heuristic: check for common location words
                    location_words = ["near", "in", "at", "location", "area", "city"]
                    words = user_text_lower.split()
                    for i, word in enumerate(words):
                        if word in location_words and i + 1 < len(words):
                            location_keyword = words[i + 1]
                            break
                    
                    # Try to extract price range
                    price_numbers = re.findall(r'\d+[,\d]*\s*(?:lakh|crore|rupees|rs|₹)?', user_text_lower)
                    min_price = None
                    max_price = None
                    # Simple price extraction (can be improved)
                    if "under" in user_text_lower or "below" in user_text_lower or "less than" in user_text_lower:
                        if price_numbers:
                            try:
                                max_price_str = price_numbers[0].replace(',', '').replace('lakh', '00000').replace('crore', '0000000').replace('rupees', '').replace('rs', '').replace('₹', '').strip()
                                max_price = float(max_price_str)
                            except:
                                pass
                    elif "above" in user_text_lower or "more than" in user_text_lower or "over" in user_text_lower:
                        if price_numbers:
                            try:
                                min_price_str = price_numbers[0].replace(',', '').replace('lakh', '00000').replace('crore', '0000000').replace('rupees', '').replace('rs', '').replace('₹', '').strip()
                                min_price = float(min_price_str)
                            except:
                                pass
                    
                    # Query database based on detected criteria
                    other_properties = []
                    
                    if detected_type:
                        other_properties = search_properties_by_type(user, detected_type)
                    elif location_keyword:
                        other_properties = search_properties_by_location(user, location_keyword)
                    elif min_price or max_price:
                        other_properties = search_properties_by_price_range(user, min_price, max_price)
                    elif asking_about_amenities:
                        # Extract amenity keywords from user input
                        found_amenities = [kw for kw in amenity_keywords if kw in user_text_lower]
                        if found_amenities:
                            other_properties = search_properties_by_amenities(user, found_amenities)
                    
                    # If no specific search, get all property types available
                    if not other_properties:
                        # Get a few properties of different types
                        all_types = get_all_property_types(user)
                        for prop_type in all_types[:3]:  # Limit to 3 types
                            props = search_properties_by_type(user, prop_type)
                            other_properties.extend(props[:2])  # 2 properties per type
                            if len(other_properties) >= 6:  # Limit total results
                                break
                    
                    # Format other properties information
                    if other_properties:
                        # Remove current property from results if it's there
                        current_prop_name = parsed_property_context.get('name', '').lower() if parsed_property_context else ''
                        other_properties = [p for p in other_properties if p.get('name', '').lower() != current_prop_name]
                        
                        if other_properties:
                            other_properties_info = "\n\nOTHER AVAILABLE PROPERTIES:\n"
                            for i, prop in enumerate(other_properties[:5], 1):  # Limit to 5 properties
                                other_properties_info += f"{i}. {format_property_summary(prop)}\n"
                            
                            other_properties_info += "\nIMPORTANT: When user asks about other properties, options, or amenities, you can reference these available properties from the database. Always use accurate information from this list."
                except Exception as e:
                    print(f"Error querying database for other properties: {e}")
                    # Continue without other properties info

        summary_instructions = ""
        if is_summary_request:
            summary_instructions = """
SUMMARY MODE (when user asks for an overview/details):
- Give a concise 2–4 sentence summary focusing on benefits and features.
- Include: Property Name and Property Type, plus a short benefit-focused line from the Description.
- DO NOT include address, location, price, or specific amenities unless the user explicitly asks for them.
- Focus on what makes the property appealing, not technical details.
"""

        # Detect specific intents to control response content
        location_triggers = [
            "where is", "location", "address", "located", "how far"
        ]
        ask_location = any(t in user_text_lower for t in location_triggers)

        # Instruction blocks for specific intents
        location_instructions = """
LOCATION MODE (when user asks about location/address):
- Respond with ONLY the Exact Location/Address.
- Do NOT include property type, price, description, or any other fields.
""" if ask_location else ""

        repetition_guard = """
REPETITION GUARD:
- Avoid repeating property information unless the user explicitly asks for it.
- NEVER mention address, location, price, or specific details unless explicitly requested.
- Focus on engaging conversation and understanding their needs rather than listing property facts.
"""

        history_block = ""
        if conversation_history:
            try:
                lines = conversation_history.strip().splitlines()[-6:]
                history_text = "\n".join(lines)
                history_block = f"""
CONVERSATION HISTORY (most recent last):
{history_text}
"""
            except Exception:
                pass

        prompt = f"""
You are a friendly, knowledgeable real estate agent having a conversation with a potential customer. 

{property_info}
{other_properties_info}
{history_block}
The customer just asked: "{user_input}"

YOUR ROLE:
- Be helpful, conversational, and engaging
- Answer their questions directly and thoroughly
- Share relevant information naturally and conversationally
- Show genuine interest in helping them
- Be enthusiastic but professional

RESPONSE STYLE:
- Keep responses conversational and natural (2-3 sentences)
- Answer their specific questions first
- Add helpful follow-up information when relevant
- Ask engaging questions to understand their needs
- Be warm and personable
- Use simple, clear language

GENERAL GUIDELINES:
- If they ask about price, location, amenities, or property details - share the relevant information naturally
- If they ask about other properties or options - provide helpful suggestions from the available properties
- If they want general real estate advice - offer your expertise
- If they seem interested - suggest scheduling a viewing or next steps
- If they're not interested - thank them politely and offer to help with other properties

LANGUAGE:
- Respond in {language.upper()} language only
    - If language is 'hi', respond in Hindi (हिंदी). IMPORTANT: You are a FEMALE agent. Always use FEMALE grammatical forms (e.g., 'karti hu', 'aaungi') instead of male forms.
- If language is 'zh', respond in Chinese (中文)  
- If language is 'fr', respond in French (Français)
- If language is 'en', respond in English

{summary_instructions}
{location_instructions}

CONVERSATION EXAMPLES:
- "Great question! Based on what you're looking for, this property has some excellent features..."
- "I can definitely help you with that. The property is located in..."
- "That sounds interesting! What specifically would you like to know more about?"
- "I'd be happy to answer any questions you have about this property or help you explore other options."
- "Thank you for your interest! Would you like to schedule a viewing?"

Be helpful, natural, and engaging in your responses!
"""
        
        # Use OpenAI Agents SDK
        response = get_completion(
            prompt=prompt,
            api_key=openai_api_key,
            model="gpt-3.5-turbo",
            max_tokens=200 if is_summary_request else 80,
            temperature=0.3
        )
        
        return response.strip() if isinstance(response, str) else str(response).strip()
        
    except Exception as e:
        print(f"Error in generate_property_response_sync: {str(e)}")
        print(f"User input: {user_input}")
        print(f"Property context (raw): {property_context}")
        print(f"Property context (type): {type(property_context)}")
        print(f"Language: {language}")
        
        # Try to provide a helpful response even when there are errors
        # Don't return generic messages that block conversation
        try:
            # Attempt a simple response without complex context
            simple_response_prompt = f"""The user asked: "{user_input}". 
            
You are a helpful real estate agent. Please provide a friendly, conversational response that addresses their question about properties or real estate. Keep it brief and engaging.

Respond in {language} language."""
            
            # Try using OpenAI API key from settings if available
            fallback_api_key = getattr(settings, 'OPENAI_API_KEY', None)
            if fallback_api_key:
                response = get_completion(
                    prompt=simple_response_prompt,
                    api_key=fallback_api_key,
                    model="gpt-3.5-turbo",
                    max_tokens=100,
                    temperature=0.7
                )
                return response.strip() if response else "I'm here to help with your property questions! What would you like to know?"
            else:
                # No API key available - provide a general helpful response
                if language == 'hi':
                    return "मैं आपकी संपत्ति से संबंधित मदद करने के लिए यहाँ हूँ। आप क्या जानना चाहेंगे?"
                elif language == 'zh':
                    return "我很乐意帮您解答关于房产的问题！您想了解什么？"
                elif language == 'fr':
                    return "Je suis là pour vous aider avec vos questions sur l'immobilier ! Que aimeriez-vous savoir ?"
                else:
                    return "I'm here to help with your property questions! What would you like to know?"
        except:
            # Final fallback - still avoid generic messages
            if language == 'hi':
                return "आपका स्वागत है! मैं संपत्ति के बारे में आपकी मदद कर सकती हूँ।"
            elif language == 'zh':
                return "谢谢您的询问！我很乐意帮您了解房产信息。"
            elif language == 'fr':
                return "Merci de votre demande ! Je suis ravi de vous aider avec des informations sur l'immobilier."
            else:
                return "Thank you for your inquiry! I'm happy to help you with property information."
