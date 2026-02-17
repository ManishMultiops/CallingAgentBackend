"""
Product Conversation Agent using OpenAI Agents SDK
"""
import json
import re
from django.conf import settings
from .agent_helper import get_completion
from .db_helper import (
    search_products,
    get_product_details,
    format_product_summary
)


def validate_product_context(product_context):
    """Validate that product context has the required fields"""
    if not product_context or not isinstance(product_context, dict):
        return False
    
    # Check for essential fields
    required_fields = ['title']
    for field in required_fields:
        if not product_context.get(field):
            print(f"Warning: Missing required field '{field}' in product context")
            return False
    
    return True


def generate_product_response_sync(user_input, product_context=None, product_interest="products", language='en', conversation_history=None, user=None):
    """Generate a response using OpenAI API with product context"""
    try:
        openai_api_key = getattr(settings, 'OPENAI_API_KEY', None)
        
        # Parse product context
        parsed_product_context = None
        if product_context:
            if isinstance(product_context, str):
                try:
                    parsed_product_context = json.loads(product_context)
                except (json.JSONDecodeError, TypeError):
                    try:
                        parsed_product_context = eval(product_context)
                    except Exception:
                        parsed_product_context = None
            elif isinstance(product_context, dict):
                parsed_product_context = product_context
        
        # Build product context for the prompt
        product_info = ""
        if parsed_product_context and isinstance(parsed_product_context, dict):
            product_info = f"""
PRODUCT CONTEXT:
- Product Title: {parsed_product_context.get('title', 'the product')}
- Description: {parsed_product_context.get('description', 'modern product')}

Use this information to help answer the customer's questions.
"""
        else:
            product_info = """
PRODUCT CONTEXT:
No specific product details available, but you are a helpful agent who can:
- Provide general product information
- Answer questions about our offerings
- Help with product-related inquiries
"""
        
        user_text_lower = (user_input or "").lower()
        
        # Detect if user is asking about other products
        other_products_info = ""
        if user:
            intent_keywords = [
                "other products", "other options", "do you have", "any other", "other",
                "different", "alternatives", "another product", "more products",
                "what else", "show me", "list", "available"
            ]
            
            asking_about_others = any(keyword in user_text_lower for keyword in intent_keywords)
            
            if asking_about_others:
                try:
                    other_products = search_products(user, user_text_lower)
                    if other_products:
                        current_prod_title = parsed_product_context.get('title', '').lower() if parsed_product_context else ''
                        other_products = [p for p in other_products if p.get('title', '').lower() != current_prod_title]
                        
                        if other_products:
                            other_products_info = "\n\nOTHER AVAILABLE PRODUCTS:\n"
                            for i, prod in enumerate(other_products[:5], 1):
                                other_products_info += f"{i}. {format_product_summary(prod)}\n"
                except Exception as e:
                    print(f"Error querying database for other products: {e}")

        history_block = ""
        if conversation_history:
            try:
                lines = conversation_history.strip().splitlines()[-6:]
                history_text = "\n".join(lines)
                history_block = f"\nCONVERSATION HISTORY:\n{history_text}\n"
            except Exception:
                pass

        prompt = f"""
You are a friendly, knowledgeable sales agent. 

{product_info}
{other_products_info}
{history_block}
The customer just asked: "{user_input}"

YOUR ROLE:
- Be helpful, conversational, and engaging
- Answer their questions directly
- Share product information naturally
- Target Language: {language.upper()}

LANGUAGE:
- Respond in {language.upper()} language only
- If language is 'hi', respond in Hindi. IMPORTANT: Use FEMALE grammatical forms if appropriate.
"""
        
        response = get_completion(
            prompt=prompt,
            api_key=openai_api_key,
            model="gpt-3.5-turbo",
            max_tokens=200,
            temperature=0.3
        )
        
        return response.strip() if isinstance(response, str) else str(response).strip()
        
    except Exception as e:
        print(f"Error in generate_product_response_sync: {str(e)}")
        return "I'm here to help with your product questions! What would you like to know?"
