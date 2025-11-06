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

        if not openai_api_key:
            if language == 'hi':
                return "आपकी रुचि के लिए धन्यवाद। हमारा कोई व्यक्ति जल्द ही आपसे संपर्क करेगा।"
            elif language == 'zh':
                return "感谢您的兴趣。我们会很快有人联系您。"
            else:
                return "Thank you for your interest. We'll have someone contact you soon."
        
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
        
        # Build property context for the prompt
        property_info = ""
        if parsed_property_context and isinstance(parsed_property_context, dict):
            # Validate the property context
            if not validate_property_context(parsed_property_context):
                if language == 'hi':
                    return "माफ करें, संपत्ति की जानकारी उपलब्ध नहीं है। कृपया हमारे कार्यालय से संपर्क करें।"
                elif language == 'zh':
                    return "抱歉，房产信息不可用。请联系我们的办公室。"
                else:
                    return "I'm sorry, property information is not available. Please contact our office."
            
            try:
                price = int(float(parsed_property_context.get('price', 0)))
                price_formatted = f"₹{price:,}"
            except (ValueError, TypeError):
                price_formatted = f"₹{parsed_property_context.get('price', '0')}"
            
            property_info = f"""
SPECIFIC PROPERTY INFORMATION (USE THIS EXACT DATA):
- Property Name: {parsed_property_context.get('name', 'Property')}
- Exact Location/Address: {parsed_property_context.get('location', 'Location not specified')}
- Property Type: {parsed_property_context.get('property_type', 'Property type not specified')}
- Exact Price: {price_formatted}
- Area/Size: {parsed_property_context.get('area', 'Area not specified')}
- Description: {parsed_property_context.get('description', 'No description available')}
- Amenities: {parsed_property_context.get('amenities', 'Standard amenities')}

IMPORTANT: When answering questions about this property, ALWAYS use the exact information provided above. Do not make up or generalize information.
"""
        else:
            # No valid property context available
            if language == 'hi':
                return "माफ करें, संपत्ति की जानकारी उपलब्ध नहीं है। कृपया हमारे कार्यालय से संपर्क करें।"
            elif language == 'zh':
                return "抱歉，房产信息不可用。请联系我们的办公室。"
            else:
                return "I'm sorry, property information is not available. Please contact our office."
        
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
You are a friendly, conversational real estate sales representative calling about {product_interest}. 
{property_info}
{other_properties_info}
{history_block}
The customer just said: "{user_input}"

CONVERSATION GUIDELINES:
- Be conversational and natural, like talking to a friend
- Show genuine interest in their needs and preferences
- Ask follow-up questions to understand their requirements
- Share relevant property benefits and features naturally
- Keep responses conversational (2-3 sentences max)
- Avoid generic responses like "thank you for your interest"
- Be enthusiastic but not pushy
- Use "I" and "we" to make it personal

IMPORTANT - INFORMATION DISCLOSURE RULES:
- DO NOT mention the property address/location UNLESS the user explicitly asks about it (e.g., "where is it?", "what's the address?")
- DO NOT mention the price UNLESS the user explicitly asks about it (e.g., "how much?", "what's the price?")
- DO NOT mention specific amenities, area, or property details UNLESS the user asks about them
- DO NOT volunteer property information that the user hasn't requested
- Only provide specific details when the user explicitly asks for them

WHEN USER ASKS SPECIFIC QUESTIONS:
- For location/address questions: Give the exact address/location from the property information ONLY when asked
- For price questions: State the exact price from the property information ONLY when asked
- For amenity/feature questions: Use the specific amenities, area, and description provided ONLY when asked
- If user asks about other properties, options, or amenities NOT in the current property, use the "OTHER AVAILABLE PROPERTIES" section below
- When mentioning other properties, provide accurate details from the database (name, type, location, price, amenities) ONLY when relevant to their question

GENERAL CONVERSATION:
- Focus on understanding their needs, preferences, and interests
- Ask engaging questions about what they're looking for
- Offer to schedule viewings when appropriate
- If the question is not related to real estate or properties, politely apologize and redirect to property-related topics

{summary_instructions}
{location_instructions}
{repetition_guard}

CRITICAL INFORMATION HANDLING RULES: 
- NEVER volunteer property details (address, price, amenities, area) unless explicitly asked by the user
- When user asks a specific question: Use the exact information provided in the "SPECIFIC PROPERTY INFORMATION" section above. Do not make up details.
- When asked about other properties or options: Use ONLY the information from the "OTHER AVAILABLE PROPERTIES" section if it exists. If no other properties are listed, politely inform the user that you can discuss other options if they're interested, but provide only accurate information from the database.
- NEVER make up property names, prices, locations, or amenities. Only use information from the database.
- Keep responses conversational and focused on engagement - save specific details for when they ask

LANGUAGE REQUIREMENT:
- Respond in {language.upper()} language only
- If language is 'hi', respond in Hindi (हिंदी)
- If language is 'zh', respond in Chinese (中文)
- If language is 'en', respond in English

AVAILABLE SERVICES:
- Schedule property viewings
- Provide property comparisons
- Answer questions about features and amenities
- Discuss pricing and financing options
- Arrange site visits

Examples of good responses (DO NOT include address/price unless asked):
- "That's interesting! What made you consider this property?"
- "I'd love to hear more about what you're looking for in a property."
- "That sounds like exactly what we can help with. This property has great features for that."
- "Great question! Let me explain how this property works for your needs."
- "Would you like to schedule a viewing to see the property in person?"
- "I apologize, but I'm specifically here to help with property-related questions. Is there anything about this property you'd like to know?"

Examples of what NOT to do:
- ❌ "This property is located at 123 Main Street and costs ₹50,00,000..."
- ❌ "The address is XYZ and the price is..."
- ✅ "This property is in a great location! Would you like to know more about the area?" (if they ask about location)
- ✅ "The price is ₹50,00,000" (ONLY if they explicitly ask "how much?" or "what's the price?")
"""
        
        # Use OpenAI Agents SDK
        response = get_completion(
            prompt=prompt,
            api_key=openai_api_key,
            model="gpt-3.5-turbo",
            max_tokens=500 if is_summary_request else 120,
            temperature=0.7
        )
        
        return response.strip() if isinstance(response, str) else str(response).strip()
        
    except Exception as e:
        print(f"Error in generate_property_response_sync: {str(e)}")
        print(f"User input: {user_input}")
        print(f"Property context (raw): {property_context}")
        print(f"Property context (type): {type(property_context)}")
        print(f"Language: {language}")
        
        if language == 'hi':
            return "आपकी रुचि के लिए धन्यवाद। हमारा कोई व्यक्ति जल्द ही आपसे संपर्क करेगा।"
        elif language == 'zh':
            return "感谢您的兴趣。我们会很快有人联系您。"
        else:
            return "Thank you for your interest. We'll have someone contact you soon."
