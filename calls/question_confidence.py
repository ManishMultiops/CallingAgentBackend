"""
Question Confidence and Relevance Validation
Validates user questions before generating responses to prevent false positives from mis-transcription
"""
import re
from typing import Dict, Tuple, Optional
from django.conf import settings
from .agent_helper import get_completion


def _rephrase_as_product_question(text, product_context=None, language='en'):
    """
    Use AI to rephrase Whisper transcription into clear, product-relevant questions.
    This converts any unclear or mis-transcribed text into meaningful product-related questions.
    
    Flow: Twilio Audio → Whisper → This function (AI rephrase) → OpenAI Realtime
    """
    if not text or not text.strip():
        return text
    
    original_text = text.strip()
    
    print(f"[NORMALIZE] Original Whisper text: '{original_text}'")
    
    # Always use AI to rephrase - no static patterns
    # AI will convert any transcription into a clear, product-relevant question
    rephrased = _rephrase_as_product_question(original_text, product_context)
    
    if rephrased and rephrased.strip() and rephrased.upper() != "UNRELATED":
        final_text = rephrased.strip()
        print(f"[NORMALIZE] AI rephrased: '{original_text}' → '{final_text}'")
        return final_text
    else:
        # If AI couldn't rephrase or returned UNRELATED, return original (or empty if truly unrelated)
        if rephrased and rephrased.upper() == "UNRELATED":
            print(f"[NORMALIZE] AI determined text is unrelated to product: '{original_text}'")
            return ""  # Return empty to skip processing
        else:
            # AI failed or returned None - return original as fallback
            print(f"[NORMALIZE] AI rephrasing failed, using original: '{original_text}'")
            return original_text


def _rephrase_as_product_question(text: str, product_context: Optional[dict] = None) -> Optional[str]:
    """
    Use AI to automatically rephrase ANY Whisper transcription into a clear, product-relevant question.
    This is the PRIMARY method - no static patterns, all AI-generated.
    """
    try:
        openai_api_key = getattr(settings, 'OPENAI_API_KEY', None)
        if not openai_api_key:
            return None
        
        # Build product context hint
        product_hint = ""
        if product_context:
            if isinstance(product_context, dict):
                product_hint = f"\nProduct Context: {product_context.get('title', 'a product')}"
            elif isinstance(product_context, str):
                product_hint = f"\nProduct Context: {product_context[:200]}"
        
        prompt = f"""
You are an AI assistant that converts Whisper audio transcriptions into clear, product-related questions for a sales assistant.

Original Whisper transcription: "{text}"
{product_hint}

Your task:
1. Analyze the transcription and determine if it's related to products or services
2. If product-related, rephrase it as a clear, complete, natural product question
3. If completely unrelated (e.g., "hello", "how are you", random noise), return "UNRELATED"
4. Make the output sound natural and conversational

Guidelines:
- Convert short phrases into complete questions (e.g., "price" → "what is the price of this product")
- Fix mis-transcriptions (e.g., "whats the price" → "what is the price of this product")
- Remove filler words (uh, um, ah, er) and make it clear
- Keep the original intent but make it product-focused
- Use natural language that a sales assistant would understand

Examples:
- "whats the price" → "what is the price of this product"
- "details" → "can you give me more details about this product"
- "tell me about" → "tell me about this product"
- "features" → "what are the features of this product"
- "uh what price" → "what is the price of this product"
- "price please" → "what is the price of this product"
- "quality" → "how is the quality of this product"
- "hello" → "UNRELATED"
- "how are you" → "UNRELATED"
- "random noise" → "UNRELATED"

Respond with ONLY the rephrased product question or "UNRELATED", nothing else.
"""
        
        print(f"[NORMALIZE] Calling AI to rephrase: '{text}'")
        result = get_completion(
            prompt=prompt,
            api_key=openai_api_key,
            model="gpt-3.5-turbo",
            max_tokens=40,
            temperature=0.2  # Slightly higher for more natural rephrasing
        )
        
        rephrased = result.strip()
        print(f"[NORMALIZE] AI response: '{rephrased}'")
        
        if rephrased.upper() != "UNRELATED" and len(rephrased) > 3:
            return rephrased
        
        return rephrased if rephrased.upper() == "UNRELATED" else None
    except Exception as e:
        print(f"[NORMALIZE] Error in AI rephrasing: {e}")
        import traceback
        traceback.print_exc()
        return None


def _interpret_unclear_text(text: str, product_context: Optional[dict] = None) -> Optional[str]:
    """
    Use AI to interpret unclear Whisper transcriptions into product-related questions.
    """
    try:
        openai_api_key = getattr(settings, 'OPENAI_API_KEY', None)
        if not openai_api_key:
            return None
        
        prompt = f"""
The following text is a Whisper transcription that might be unclear or mis-transcribed. 
Interpret it as a product-related question if possible.

Original transcription: "{text}"

If this seems like a product question (about price, features, quality, details, etc.), 
rephrase it as a clear product question. If it's not product-related or too unclear, return "UNKNOWN".

Examples:
- "whats the price" → "what is the price"
- "details" → "tell me more about the product"
- "tell me about" → "tell me about the product"
- "uh what price" → "what is the price"
- "random noise" → "UNKNOWN"

Respond with ONLY the interpreted question or "UNKNOWN", nothing else.
"""
        
        result = get_completion(
            prompt=prompt,
            api_key=openai_api_key,
            model="gpt-3.5-turbo",
            max_tokens=20,
            temperature=0.1
        )
        
        interpreted = result.strip()
        if interpreted.upper() != "UNKNOWN" and len(interpreted) > 3:
            return interpreted
        
        return None
    except Exception as e:
        print(f"Error interpreting unclear text: {e}")
        return None


def validate_question_relevance(user_input: str, product_context: Optional[dict] = None, language: str = 'en', threshold: float = None) -> Tuple[bool, float, str]:
    """
    Validate if user question is relevant to product context and calculate confidence score.
    Uses AI to automatically determine confidence and intent.
    
    Returns:
        (is_relevant, confidence_score, detected_intent)
        - is_relevant: True if question is about product (confidence >= threshold)
        - confidence_score: 0.0 to 1.0 (1.0 = 100% confident)
        - detected_intent: What the user is asking about (price, features, etc.)
    """
    if not user_input or not user_input.strip():
        return False, 0.0, "no_input"
    
    user_input_lower = user_input.lower().strip()
    
    # Quick check for obvious non-product keywords (fast rejection)
    obvious_non_product = [
        'weather', 'sports', 'movie', 'music', 'food', 'restaurant', 'hotel', 'travel', 'flight',
        'cricket', 'football', 'news', 'politics', 'health', 'doctor', 'hospital', 'school', 'college',
        'joke', 'story', 'song', 'recipe', 'game', 'sport'
    ]
    
    # Quick rejection for obvious non-product questions
    if any(keyword in user_input_lower for keyword in obvious_non_product):
        return False, 0.1, "non_product"
    
    # Quick rejection for very short noise (likely transcription errors)
    if len(user_input.strip()) < 3:
        return False, 0.1, "noise"
    
    # Primary method: Use AI to automatically determine confidence and intent
    try:
        print(f"[AI VALIDATION] Starting AI validation for: '{user_input}'")
        ai_result = _validate_with_ai_enhanced(user_input, product_context, language)
        if ai_result:
            confidence, intent = ai_result
            print(f"[AI VALIDATION] AI result: confidence={confidence:.2%}, intent={intent}")
            # Use configurable threshold (default 0.3 = 30%)
            if threshold is None:
                threshold = getattr(settings, 'QUESTION_CONFIDENCE_THRESHOLD', 0.3)
            is_relevant = confidence >= threshold
            print(f"[AI VALIDATION] Final: is_relevant={is_relevant}, confidence={confidence:.2%}, threshold={threshold:.2%}")
            return is_relevant, confidence, intent
        else:
            print(f"[AI VALIDATION] AI returned None, using fallback")
    except Exception as e:
        print(f"[AI VALIDATION] Error in AI validation, falling back to keyword-based: {e}")
        import traceback
        traceback.print_exc()
        # Fall through to keyword-based fallback
    
    # Fallback: Keyword-based scoring (only if AI fails)
    return _validate_with_keywords_fallback(user_input, product_context, language, threshold)


def _validate_with_ai_enhanced(user_input: str, product_context: Optional[dict] = None, language: str = 'en') -> Optional[Tuple[float, str]]:
    """
    Use AI to automatically determine confidence score and intent.
    Returns (confidence_score, intent) or None if AI call fails.
    """
    try:
        openai_api_key = getattr(settings, 'OPENAI_API_KEY', None)
        if not openai_api_key:
            return None  # No API key, use fallback
        
        # Build product context summary
        product_summary = ""
        if product_context:
            if isinstance(product_context, dict):
                product_summary = f"Product: {product_context.get('title', 'Unknown')}, Description: {product_context.get('description', 'Unknown')}"
            elif isinstance(product_context, str):
                product_summary = product_context[:200]  # First 200 chars
        
        prompt = f"""
You are analyzing a user question to determine if it's about a product or service and what specific information they're asking for.

User question: "{user_input}"
Product context: {product_summary if product_summary else "Not available"}

Analyze this question and respond with TWO values separated by a pipe (|):
1. Confidence score (0.0 to 1.0): How confident are you this is a product-related question?
2. Intent (one word): What they're asking about - choose from: price, features, quality, compatibility, description, details, general, or non_product

Confidence Guidelines:
- 1.0 = Definitely about product with clear intent (e.g., "what's the price?", "what are the features?")
- 0.8-0.9 = Very likely about product (e.g., "tell me about the product", "is it reliable?")
- 0.5-0.7 = Possibly about product (e.g., "I'm interested", "can you help?")
- 0.3-0.4 = Unlikely about product (e.g., "what's the weather?", "how are you?")
- 0.0-0.2 = Definitely NOT about product (e.g., "what's the cricket score?", "tell me a joke")

Intent Guidelines:
- price: Questions about cost, price, amount, budget
- features: Questions about capabilities, features, specifications
- quality: Questions about reliability, quality, reviews
- compatibility: Questions about integration, fit, compatibility
- description: Questions asking for overview, details, information about the product
- details: Generic requests for more info
- general: General product interest, demo requests
- non_product: Not related to product at all

Examples:
- "what's the price?" → 1.0|price
- "what are the features?" → 1.0|features
- "is it compatible?" → 1.0|compatibility
- "tell me about it" → 0.8|description
- "I'm interested" → 0.6|general
- "what's the weather?" → 0.1|non_product
- "how are you?" → 0.2|non_product
- "price" → 0.9|price

Respond with ONLY: confidence|intent (e.g., "0.95|price" or "0.3|non_product"), nothing else.
"""
        
        result = get_completion(
            prompt=prompt,
            api_key=openai_api_key,
            model="gpt-3.5-turbo",
            max_tokens=15,
            temperature=0.1
        )
        
        print(f"[AI VALIDATION] Raw AI response: '{result}'")
        
        # Parse response: "confidence|intent"
        try:
            result_clean = result.strip()
            print(f"[AI VALIDATION] Cleaned response: '{result_clean}'")
            
            if '|' in result_clean:
                parts = result_clean.split('|')
                print(f"[AI VALIDATION] Split into parts: {parts}")
                if len(parts) == 2:
                    confidence_str = parts[0].strip()
                    intent = parts[1].strip().lower()
                    
                    print(f"[AI VALIDATION] Extracted - confidence_str: '{confidence_str}', intent: '{intent}'")
                    
                    # Extract confidence number
                    match = re.search(r'0?\.\d+|1\.0|\d+', confidence_str)
                    if match:
                        confidence = float(match.group())
                        # Ensure it's between 0 and 1
                        confidence = max(0.0, min(1.0, confidence))
                        
                        print(f"[AI VALIDATION] Parsed confidence: {confidence:.2%}")
                        
                        # Validate intent
                        valid_intents = ['price', 'features', 'quality', 'compatibility', 'description', 'details', 'general', 'non_product']
                        if intent not in valid_intents:
                            print(f"[AI VALIDATION] Invalid intent '{intent}', defaulting to 'general'")
                            intent = 'general'  # Default intent
                        
                        print(f"[AI VALIDATION] Final result: confidence={confidence:.2%}, intent={intent}")
                        return (confidence, intent)
                    else:
                        print(f"[AI VALIDATION] No confidence number found in '{confidence_str}'")
            else:
                print(f"[AI VALIDATION] No pipe separator found in response")
        except (ValueError, AttributeError, IndexError) as e:
            print(f"[AI VALIDATION] Error parsing AI response: {e}, response: '{result}'")
            import traceback
            traceback.print_exc()
        
        print(f"[AI VALIDATION] Returning None - parsing failed")
        return None
    except Exception as e:
        print(f"Error in AI validation: {e}")
        return None


def _validate_with_keywords_fallback(user_input: str, product_context: Optional[dict] = None, language: str = 'en', threshold: float = None) -> Tuple[bool, float, str]:
    """
    Fallback keyword-based validation (used when AI is unavailable).
    """
    user_input_lower = user_input.lower().strip()
    
    # Product-related keywords by category
    product_keywords = {
        'price': ['price', 'cost', 'how much', 'amount', 'pricing', 'afford', 'budget'],
        'features': ['feature', 'capability', 'specification', 'spec', 'tech', 'function'],
        'quality': ['quality', 'reliability', 'durability', 'performance', 'standard'],
        'compatibility': ['compatible', 'integration', 'works with', 'fit'],
        'description': ['describe', 'tell me about', 'details', 'overview', 'information', 'what is', 'explain'],
        'general': ['product', 'service', 'item', 'buy', 'purchase', 'interested', 'demo']
    }
    
    # Calculate confidence based on keyword matches
    confidence = 0.0
    detected_intents = []
    
    # Check each product category
    for category, keywords in product_keywords.items():
        matches = sum(1 for keyword in keywords if keyword in user_input_lower)
        if matches > 0:
            category_score = min(matches * 0.2, 0.4)  # Max 0.4 per category
            confidence += category_score
            detected_intents.append(category)
    
    # Boost confidence if multiple product-related keywords found
    if len(detected_intents) > 1:
        confidence = min(confidence * 1.3, 0.95)
    
    # Boost confidence if question contains question words
    question_words = ['what', 'where', 'how', 'when', 'which', 'who', 'why', 'tell me', 'can you', 'could you']
    has_question_word = any(word in user_input_lower for word in question_words)
    if has_question_word and confidence > 0.3:
        confidence = min(confidence * 1.3, 0.95)
    
    # Reduce confidence if input is too short (likely noise)
    if len(user_input.strip()) < 5:
        confidence *= 0.5
    
    # Determine primary intent
    primary_intent = detected_intents[0] if detected_intents else "general"
    if len(detected_intents) > 1:
        priority_intents = ['price', 'features', 'quality', 'compatibility']
        for intent in priority_intents:
            if intent in detected_intents:
                primary_intent = intent
                break
    
    # Use configurable threshold (default 0.3 = 30%)
    if threshold is None:
        threshold = getattr(settings, 'QUESTION_CONFIDENCE_THRESHOLD', 0.3)
    
    is_relevant = confidence >= threshold
    
    return is_relevant, confidence, primary_intent


def _validate_with_ai(user_input: str, product_context: Optional[dict] = None, language: str = 'en') -> float:
    """
    Use AI to validate question relevance when confidence is borderline.
    Returns confidence score (0.0 to 1.0).
    """
    try:
        openai_api_key = getattr(settings, 'OPENAI_API_KEY', None)
        if not openai_api_key:
            return 0.5  # Default to 50% if no API key
        
        # Build product context summary
        product_summary = ""
        if product_context:
            if isinstance(product_context, dict):
                product_summary = f"Product: {product_context.get('title', 'Unknown')}, Description: {product_context.get('description', 'Unknown')}"
            elif isinstance(product_context, str):
                product_summary = product_context[:200]  # First 200 chars
        
        prompt = f"""
Analyze if the following user question is relevant to product/service information.

User question: "{user_input}"
Product context: {product_summary if product_summary else "Not available"}

Respond with ONLY a number between 0.0 and 1.0 representing confidence that this question is about product/service:
- 1.0 = Definitely about product (e.g., "what's the price?", "what are the features?", "is it reliable?")
- 0.8-0.9 = Very likely about product (e.g., "tell me about the product", "is it compatible?")
- 0.5-0.7 = Possibly about product (e.g., "I'm interested", "can you help?")
- 0.3-0.4 = Unlikely about product (e.g., "what's the weather?", "how are you?")
- 0.0-0.2 = Definitely NOT about product (e.g., "what's the cricket score?", "tell me a joke")

Examples:
- "what's the price?" → 1.0
- "what are the features?" → 1.0
- "tell me about it" → 0.8
- "I'm interested" → 0.6
- "what's the weather?" → 0.1
- "how are you?" → 0.2

Respond with ONLY the number (e.g., "0.85" or "0.3"), nothing else.
"""
        
        result = get_completion(
            prompt=prompt,
            api_key=openai_api_key,
            model="gpt-3.5-turbo",
            max_tokens=10,
            temperature=0.1
        )
        
        # Extract number from response
        try:
            # Remove any whitespace and extract first number
            result_clean = result.strip()
            # Find first number (including decimals)
            match = re.search(r'0?\.\d+|1\.0|\d+', result_clean)
            if match:
                confidence = float(match.group())
                # Ensure it's between 0 and 1
                confidence = max(0.0, min(1.0, confidence))
                return confidence
        except (ValueError, AttributeError):
            pass
        
        # Fallback to 0.5 if parsing fails
        return 0.5
        
    except Exception as e:
        print(f"Error in AI validation: {e}")
        return 0.5  # Default to 50% on error


def get_clarification_message(language: str = 'en') -> str:
    """Get clarification message in the specified language"""
    messages = {
        'en': "I'm sorry, I didn't quite understand that. Could you please repeat your question?",
        'hi': "माफ करें, मैंने वह ठीक से नहीं समझा। क्या आप कृपया अपना प्रश्न दोहरा सकते हैं?",
        'zh': "抱歉，我没有完全理解。您能再重复一遍您的问题吗？"
    }
    return messages.get(language, messages['en'])

