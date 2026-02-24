import json
import logging
import time
from typing import Optional
from django.utils import timezone
from asgiref.sync import sync_to_async
from django.conf import settings
from .models import BotSettings, Call
from .product_agent import validate_product_context

logger = logging.getLogger(__name__)

LANGUAGE_CONFIG = {
    "en": {
        "label": "English",
        "fallback_unrelated": (
            "I'm sorry, I'm here to help you with information about this product. Is there something specific about the product you'd like to know?"
        ),
        "fallback_clarify": (
            "I'm sorry, I didn't quite catch that. Could you please repeat or rephrase your question?"
        ),
        "clarify_rule": (
            "Only ask the caller to repeat themselves if the audio is unclear or silent. If the question is understood, answer it directly."
        ),
        "voice_hint": "Speak naturally. You MUST use fillers like 'hmm', 'ah', 'umm', 'okay' frequently to sound human. Do not speak perfectly. Pause slightly while thinking.",
        "voice": "verse",
    },
    "hi": {
        "label": "Hindi",
        "fallback_unknown": (
            "माफ करें, मेरे पास यह जानकारी उपलब्ध नहीं है। मैं आपको उत्पाद के विवरण, मूल्य और विशेषताओं के बारे में बता सकती हूं। क्या इस उत्पाद के बारे में कुछ विशिष्ट जानना चाहेंगे?"
        ),
        "fallback_unrelated": (
            "माफ करें, मैं यहां इस उत्पाद के बारे में जानकारी देने के लिए हूं। क्या आप उत्पाद के बारे में कुछ विशिष्ट जानना चाहेंगे?"
        ),
        "fallback_clarify": (
            "माफ करें, मैंने वह ठीक से नहीं सुना। क्या आप कृपया अपना प्रश्न दोहरा या दोबारा कह सकते हैं?"
        ),
        "clarify_rule": (
            "केवल तब ही कॉलर से दोहराने के लिए कहें जब ऑडियो अस्पष्ट या मौन हो। यदि प्रश्न समझ में आ जाए, तो सीधे उत्तर दें।"
        ),
        "voice_hint": "बातचीत बिल्कुल स्वाभाविक करें। बीच-बीच में 'हम्म', 'अच्छा', 'जी...', 'मतलब' जैसे शब्दों का प्रयोग जरूर करें। मशीनी न लगें। IMPORTANT: You are a FEMALE agent. Always use FEMALE grammatical forms (e.g., 'karti hu', 'aaungi', 'bataungi', 'kar rahi hu') instead of male forms ('karta hu', 'kar raha hu'). NEVER say 'kar raha hu'.",
        "voice": "sage",
    },
    "zh": {
        "label": "Chinese",
        "fallback_unknown": (
            "抱歉，我没有这些信息。我可以告诉您产品的价格、描述和特点。您想了解这个产品的什么具体信息吗？"
        ),
        "fallback_unrelated": (
            "抱歉，我在这里是为了帮您了解这个产品的信息。您想了解这个产品的什么具体信息吗？"
        ),
        "fallback_clarify": (
            "抱歉，我没听清楚。您能再说一遍或者换一种方式表达吗？"
        ),
        "clarify_rule": (
            "只有在音频不清晰或静音时，才请来电者重复。如果理解了问题，就直接回答。"
        ),
        "voice_hint": "说话要自然，像真人一样。必须使用“嗯”、“啊”、“那个”、“好的”等语气词。不要说得太完美。",
        "voice": "sage",
    },
    "fr": {
        "label": "French",
        "fallback_unknown": (
            "Je suis désolé, je n'ai pas cette information disponible. Je peux vous renseigner sur le prix du produit, sa description et ses caractéristiques. Y a-t-il quelque chose de spécifique que vous aimeriez savoir ?"
        ),
        "fallback_unrelated": (
            "Je suis désolé, je suis ici pour vous aider avec les informations sur ce produit. Y a-t-il quelque chose de spécifique que vous aimeriez savoir ?"
        ),
        "fallback_clarify": (
            "Je suis désolé, je n'ai pas bien compris. Pourriez-vous répéter ou reformuler votre question ?"
        ),
        "clarify_rule": (
            "Demandez à l'interlocuteur de répéter uniquement si l'audio est peu clair ou silencieux. Si la question est comprise, répondez-y directement."
        ),
        "voice_hint": "Parlez naturellement. Vous DEVEZ utiliser des mots de remplissage comme 'euh', 'ah', 'd'accord' fréquemment pour paraître humain. Ne parlez pas parfaitement. Marquez de légères pauses pendant que vous réfléchissez. IMPORTANT: Répondez TOUJOURS en français, même si l'utilisateur pose une question en anglais.",
        "voice": "coral",
    },
}

def _normalize_language(raw_language: Optional[str]) -> str:
    """Map database language value to one of the supported language keys."""
    if not raw_language:
        return "en"
    normalized = raw_language.strip().lower()
    if normalized in LANGUAGE_CONFIG:
        return normalized
    if normalized.startswith("en"):
        return "en"
    if normalized.startswith("hi") or "hindi" in normalized:
        return "hi"
    if normalized.startswith("zh") or "chinese" in normalized or normalized.startswith("cn") or normalized.startswith("chi"):
        return "zh"
    if normalized.startswith("fr") or "french" in normalized or normalized.startswith("fre"):
        return "fr"
    return "en"

def _parse_product_context(raw_context) -> Optional[dict]:
    if not raw_context:
        return None
    if isinstance(raw_context, dict):
        return raw_context
    try:
        return json.loads(raw_context)
    except (TypeError, ValueError, json.JSONDecodeError):
        try:
            return eval(raw_context)
        except Exception:
            return None

@sync_to_async
def _load_call(call_id: str) -> Call:
    return (
        Call.objects.select_related("lead", "lead__product", "user")
        .filter(id=call_id)
        .first()
    )


@sync_to_async
def _load_bot_settings(user_id) -> Optional[BotSettings]:
    try:
        return BotSettings.objects.get(user=user_id) # Fixed field name to 'user' instead of 'user_id' if needed, or keeping as is if it matches model
    except BotSettings.DoesNotExist:
        return None


@sync_to_async
def _append_transcription(call_id: str, role: str, text: str) -> None:
    if not text:
        return
    call = Call.objects.filter(id=call_id).first()
    if not call:
        return
    if not call.transcription:
        call.transcription = ""
    call.transcription += f"{role}: {text.strip()}\n"
    call.save(update_fields=["transcription"])


async def build_session_instructions(call: Call) -> str:
    """Generate system instructions for the realtime agent based on call context."""
    lead = getattr(call, "lead", None)
    product_block = ""
    current_product_title = ""

    product_obj = None
    if lead:
        if hasattr(lead, "product"):
            if lead.product:
                try:
                    product_obj = lead.product
                    current_product_title = product_obj.title.lower()
                except Exception:
                    pass
    
    if not product_obj:
        product_context = _parse_product_context(call.product_context)
        if product_context and validate_product_context(product_context):
            title = product_context.get("title", "Product")
            current_product_title = title.lower()
            description = product_context.get("description", "No description available")

            product_block = (
                "SPECIFIC PRODUCT INFORMATION (USE THIS EXACT DATA):\n"
                f"- Product Title: {title}\n"
                f"- Description: {description}\n\n"
                "IMPORTANT: When answering questions about this product, ALWAYS use the exact information provided above."
            )
        else:
            product_block = "ERROR: No product information available."
    else:
        try:
            product_details = [f"Product Title: {product_obj.title}"]
            if product_obj.description:
                product_details.append(f"Description: {product_obj.description}")
            if hasattr(product_obj, 'price_range') and product_obj.price_range:
                product_details.append(f"Price Range: {product_obj.price_range}")
            
            product_block = (
                "SPECIFIC PRODUCT INFORMATION (USE THIS EXACT DATA):\n"
                + "\n".join([f"- {detail}" for detail in product_details])
                + "\n\n"
                + "IMPORTANT: When answering questions about this product, ALWAYS use the exact information provided above."
            )
        except Exception:
            product_block = "ERROR: Could not load product information."

    greeting_name = lead.name if lead and lead.name else "there"
    company_name = getattr(call.user, "company_name", "our company") if call.user else "our company"
    language = _normalize_language(getattr(lead, "preferred_language", "en"))

    @sync_to_async
    def _get_bot_settings_greeting(user, lang):
        try:
            bot_settings = BotSettings.objects.get(user=user)
            field_map = {'en': 'greeting_english', 'hi': 'greeting_hindi', 'zh': 'greeting_chinese', 'fr': 'greeting_french'}
            field_name = field_map.get(lang, 'greeting_english')
            return getattr(bot_settings, field_name, None) or bot_settings.greeting_english
        except Exception:
            return None
    
    custom_greeting_template = await _get_bot_settings_greeting(call.user, language)
    
    default_base_greetings = {
        'en': "Hello! {name} I'm calling from {company_name}. How can I help you today?",
        'hi': "नमस्ते! {name} मैं {company_name} की तरफ से कॉल कर रही हूं। आज मैं आपकी कैसे मदद कर सकती हूं?",
        'zh': "你好！{name} 我是从{company_name}打来的电话。今天我能为您做些什么？",
        'fr': "Bonjour! {name} Je vous appelle de la part de {company_name}. Comment puis-je vous aider aujourd'hui ?"
    }
    
    greeting_msg = default_base_greetings.get(language, default_base_greetings['en']).replace("{name}", greeting_name).replace("{company_name}", company_name)
    
    if custom_greeting_template:
        greeting_msg = custom_greeting_template.replace("{name}", greeting_name).replace("{{name}}", greeting_name)
        if company_name:
            greeting_msg = greeting_msg.replace("{company_name}", company_name).replace("{{company_name}}", company_name)

    now_local = timezone.localtime(timezone.now())
    current_time_str = now_local.strftime("%A, %B %d, %Y at %I:%M %p")

    instructions = f"""You are an AI Agent for {company_name}.
    CURRENT DATE AND TIME: {current_time_str}
    Greeting: "{greeting_msg}"
    
    STYLE AND TONE:
    - You must sound like a REAL HUMAN agent, not an AI.
    - {LANGUAGE_CONFIG[language]['voice_hint']}
    - Be professional but conversational.
    
    CRITICAL INSTRUCTIONS:
    - **WAIT FOR USER**: After the greeting "{greeting_msg}", you MUST wait for the user to speak.
    - **CHECK CONTEXT**: ALWAYS answer from PRODUCT CONTEXT.
    
    PRODUCT CONTEXT:
    {product_block}
    """
    return instructions

def get_standard_tools():
    """Returns the set of tools common to all voice providers."""
    return [
        {
            "type": "function",
            "name": "end_call",
            "description": "End the call.",
            "parameters": {
                "type": "object",
                "properties": {
                    "reason": {"type": "string", "enum": ["user_hangup", "not_interested", "call_completed"]},
                    "lead_status": {"type": "string", "enum": ["interested", "not_interested", "no_response", "callback"]}
                },
                "required": ["reason"]
            }
        },
        {
            "type": "function",
            "name": "schedule_callback",
            "description": "Schedule a follow-up callback.",
            "parameters": {
                "type": "object",
                "properties": {
                    "datetime": {"type": "string", "description": "ISO 8601 formatted date and time."},
                    "notes": {"type": "string"}
                },
                "required": ["datetime"]
            }
        },
        {
            "type": "function",
            "name": "schedule_demo",
            "description": "Schedule a product demo.",
            "parameters": {
                "type": "object",
                "properties": {
                    "datetime": {"type": "string", "description": "ISO 8601 formatted date and time."},
                    "notes": {"type": "string"}
                },
                "required": ["datetime"]
            }
        },
        {
            "type": "function",
            "name": "get_product_details",
            "description": "Fetch detailed information about the product.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Specific detail to look up."}
                }
            }
        }
    ]

def format_tools_for_chat(tools: list) -> list:
    """
    Converts Realtime-style tools to Chat Completions-style tools.
    Realtime format: {"type": "function", "name": "...", "description": "...", "parameters": {...}}
    Chat format: {"type": "function", "function": {"name": "...", "description": "...", "parameters": {...}}}
    """
    chat_tools = []
    for tool in tools:
        if tool.get("type") == "function":
            chat_tools.append({
                "type": "function",
                "function": {
                    "name": tool.get("name"),
                    "description": tool.get("description"),
                    "parameters": tool.get("parameters")
                }
            })
        else:
            chat_tools.append(tool)
    return chat_tools
