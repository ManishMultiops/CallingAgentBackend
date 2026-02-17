# -*- coding: utf-8 -*-
"""
Realtime media bridge between Twilio Programmable Voice Streams and the OpenAI
Realtime API. This module is mounted as a WebSocket endpoint via FastAPI in
`calling_agent.asgi` so that live phone calls can stream audio to OpenAI and
receive synthesized responses with low latency.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
from dataclasses import dataclass, field
from typing import Optional

import time

import audioop
import io
import numpy as np
from asgiref.sync import sync_to_async
from starlette.websockets import WebSocket, WebSocketState, WebSocketDisconnect
from websockets.client import connect as ws_connect

from django.conf import settings

from .models import BotSettings, Call, ProductDemo
from data_management.models import Product
from .product_agent import validate_product_context
from .question_confidence import validate_question_relevance, get_clarification_message
from .callback_service import schedule_callback
from django.utils import timezone
from dateutil import parser as date_parser

logger = logging.getLogger(__name__)

# Local audio support (optional, for testing)
USE_LOCAL_AUDIO = getattr(settings, "USE_LOCAL_AUDIO", False)
logger.info("USE_LOCAL_AUDIO setting value: %s", USE_LOCAL_AUDIO)
_local_audio_available = False
_local_audio_lib = None
if USE_LOCAL_AUDIO:
    logger.info("Attempting to initialize local audio libraries...")
    try:
        import pyaudio
        _local_audio_available = True
        _local_audio_lib = "pyaudio"
        logger.info("✓ Local audio mode enabled - pyaudio available")
    except ImportError:
        try:
            import sounddevice as sd
            import numpy as np
            _local_audio_available = True
            _local_audio_lib = "sounddevice"
            logger.info("✓ Local audio mode enabled - sounddevice available")
        except ImportError:
            logger.warning("✗ USE_LOCAL_AUDIO=True but neither pyaudio nor sounddevice is installed. Install one: pip install pyaudio or pip install sounddevice")
else:
    logger.info("Local audio mode is DISABLED (USE_LOCAL_AUDIO=False or not set)")

# OpenAI Realtime API: accepts 16kHz input, outputs 24kHz PCM
OPENAI_INPUT_SAMPLE_RATE = 16000  # Input audio sent to OpenAI
OPENAI_OUTPUT_SAMPLE_RATE = 24000  # Output audio from OpenAI
# Twilio Media Streams use 8kHz μ-law
TWILIO_SAMPLE_RATE = 8000
SAMPLE_WIDTH = 2  # 16-bit linear PCM
CHANNELS = 1

LANGUAGE_CONFIG = {
    "en": {
        "label": "English",
        # "fallback_unknown": (
        #     "I'm sorry, I don't have that information available. I can tell you about the property's "
        #     "location, price, amenities, and features. Is there something specific about this property you'd like to know?"
        # ),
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
        "voice": "sage",  # Sage is sharper/lighter than Coral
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
        "voice": "sage",  # Sage is often good for Asian languages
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
        return BotSettings.objects.get(user_id=user_id)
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


def _parse_product_context(raw_context) -> Optional[dict]:
    if not raw_context:
        return None
    if isinstance(raw_context, dict):
        return raw_context
    try:
        return json.loads(raw_context)
    except (TypeError, ValueError, json.JSONDecodeError):
        try:
            # Fallback to literal evaluation (input controlled by us)
            return eval(raw_context)
        except Exception:  # pylint: disable=broad-except
            return None


async def build_session_instructions(call: Call) -> str:
    """Generate system instructions for the realtime agent based on call context,
    mirroring the non-realtime prompt structure (facts + strict rules)."""
    lead = getattr(call, "lead", None)
    product_block = ""
    current_product_title = ""

    # First, try to get product from Lead model (call.lead.product) - this is the selected product
    product_obj = None
    if lead:
        logger.info("Lead found for call %s: %s (ID: %s)", call.id, lead.name, lead.id)
        if hasattr(lead, "product"):
            logger.info("Lead has 'product' attribute for call %s", call.id)
            if lead.product:
                try:
                    product_obj = lead.product
                    current_product_title = product_obj.title.lower()
                    logger.info("✓ Using product from Lead model for call %s: %s (ID: %s)", 
                              call.id, product_obj.title, product_obj.id)
                except Exception as e:
                    logger.error("✗ Error accessing lead.product for call %s: %s", call.id, e)
            else:
                logger.warning("✗ Lead.product is None for call %s (lead ID: %s)", call.id, lead.id)
        else:
            logger.warning("✗ Lead does not have 'product' attribute for call %s", call.id)
    else:
        logger.warning("✗ No lead found for call %s", call.id)
    
    # If no product from Lead, try product_context (JSON string) as fallback
    if not product_obj:
        product_context = _parse_product_context(call.product_context)
        logger.info("Building session instructions for call %s. Product context type: %s, value: %s", 
                    call.id, type(call.product_context), str(call.product_context)[:100] if call.product_context else "None")
        
        if product_context and validate_product_context(product_context):
            logger.info("Product context validated for call %s: %s", call.id, product_context.get("title", "Unknown"))
            title = product_context.get("title", "Product")
            current_product_title = title.lower()
            description = product_context.get("description", "No description available")

            product_block = (
                "SPECIFIC PRODUCT INFORMATION (USE THIS EXACT DATA):\n"
                f"- Product Title: {title}\n"
                f"- Description: {description}\n\n"
                "IMPORTANT: When answering questions about this product, ALWAYS use the exact information provided above. Do not make up or generalize information."
            )
        else:
            logger.warning("No valid product context found for call %s. Product context: %s", 
                          call.id, str(call.product_context)[:200] if call.product_context else "None")
            # Set product_block to error message if no valid context found
            product_block = "ERROR: No product information available. If user asks about product details, inform them that product information is temporarily unavailable and you cannot provide specific details."
    else:
        # Use product from Lead model (selected product)
        try:
            # Build comprehensive product block with all available information
            product_details = []
            product_details.append(f"Product Title: {product_obj.title}")
            
            if product_obj.description:
                product_details.append(f"Description: {product_obj.description}")
            else:
                product_details.append("Description: No description available")

            if hasattr(product_obj, 'price_range') and product_obj.price_range:
                product_details.append(f"Price Range: {product_obj.price_range}")
            
            product_block = (
                "SPECIFIC PRODUCT INFORMATION (USE THIS EXACT DATA):\n"
                + "\n".join([f"- {detail}" for detail in product_details])
                + "\n\n"
                + "IMPORTANT: When answering questions about this product, ALWAYS use the exact information provided above. Do not make up or generalize information."
            )
            
            logger.info("✓ Product block created from Lead.product for call %s: %s", call.id, product_obj.title)
        except Exception as e:
            logger.error("✗ Error building product block from Lead.product for call %s: %s", call.id, e)
            import traceback
            logger.error("Traceback: %s", traceback.format_exc())
            product_block = "ERROR: Could not load product information. Please inform the user that product details are temporarily unavailable."

    # Ensure product_block is never empty - set default if still empty
    if not product_block or product_block.strip() == "":
        logger.error("✗ Product block is empty for call %s - setting error message", call.id)
        product_block = "ERROR: No product information available. If user asks about product details, inform them that product information is temporarily unavailable and you cannot provide specific details."
    
    greeting_name = lead.name if lead and lead.name else "there"
    company_name = getattr(call.user, "company_name", "our company") if call.user else "our company"
    product_interest = getattr(lead, "product_interested", "products") if lead else "products"
    language = _normalize_language(getattr(lead, "preferred_language", "en"))

    # Include brief conversation history (last few lines) to maintain context
    history_block = ""
    try:
        if call.transcription:
            lines = [ln for ln in call.transcription.strip().splitlines() if ln]
            history_text = "\n".join(lines[-6:])
            if history_text:
                history_block = f"CONVERSATION HISTORY (most recent last):\n{history_text}\n"
    except Exception:
        pass

    # Build personalized greeting message using same logic as generate_personalized_greeting
    @sync_to_async
    def _get_bot_settings_greeting(user, lang):
        try:
            from .models import BotSettings
            bot_settings = BotSettings.objects.get(user=user)
            
            # Map simple language codes to actual model field names
            field_map = {
                'en': 'greeting_english',
                'hi': 'greeting_hindi',
                'zh': 'greeting_chinese',
                'fr': 'greeting_french'
            }
            
            field_name = field_map.get(lang, 'greeting_english')
            return getattr(bot_settings, field_name, None) or bot_settings.greeting_english
        except Exception:
            return None
    
    custom_greeting_template = await _get_bot_settings_greeting(call.user, language)
    
    # Default greetings by language
    default_base_greetings = {
        'en': "Hello! {name} I'm calling from {company_name}. How can I help you today?",
        'hi': "नमस्ते! {name} मैं {company_name} की तरफ से कॉल कर रही हूं। आज मैं आपकी कैसे मदद कर सकती हूं?",
        'zh': "你好！{name} 我是从{company_name}打来的电话。今天我能为您做些什么？",
        'fr': "Bonjour! {name} Je vous appelle de la part de {company_name}. Comment puis-je vous aider aujourd'hui ?"
    }
    
    greeting_msg = default_base_greetings.get(language, default_base_greetings['en']).replace("{name}", greeting_name).replace("{company_name}", company_name)
    
    if custom_greeting_template:
        # Use the same replacement logic as generate_personalized_greeting
        greeting_msg = custom_greeting_template.replace("{name}", greeting_name).replace("{{name}}", greeting_name)
        if company_name:
            greeting_msg = greeting_msg.replace("{company_name}", company_name).replace("{{company_name}}", company_name)
        # Get product context for greeting replacements
        product_context_for_greeting = None
        if lead and hasattr(lead, "product") and lead.product:
            product_context_for_greeting = {
                "title": lead.product.title,
                "description": lead.product.description,
            }
        elif call.product_context:
            product_context_for_greeting = _parse_product_context(call.product_context)
        # Replace product/description if present
        if product_context_for_greeting and isinstance(product_context_for_greeting, dict):
            product_title = product_context_for_greeting.get('title', 'this product')
            greeting_msg = greeting_msg.replace("{product}", product_title).replace("{{product}}", product_title)

    language_config = LANGUAGE_CONFIG[language]

    # Current time for scheduling context
    now_local = timezone.localtime(timezone.now())
    current_time_str = now_local.strftime("%A, %B %d, %Y at %I:%M %p")

    # Build simple, focused instructions
    instructions = f"""You are an AI Agent for {company_name}.
    
    CURRENT DATE AND TIME: {current_time_str}
    (Use this to calculate relative times like "tomorrow" or "next Monday")

    Greeting: "{greeting_msg}"
    
    STYLE AND TONE:
    - You must sound like a REAL HUMAN agent, not an AI.
    - {language_config['voice_hint']}
    - Do not be too formal. Be professional but conversational.
    - Vary your pitch and tone naturally.
    
    CONVERSATION PRIORITY:
    1. **ANSWER THE USER'S QUESTION** (Highest Priority)
    2. Provide product details from context.
    3. ONLY ask for a schedule/callback if the user EXPLICITLY requests it or shows high interest.
    
    CONVERSATION FLOW:
    1. **GREET**: Start with the greeting above.
    2. **WAIT**: AFTER greeting, STOP talking and WAIT for the user to respond.
    3. **LISTEN & ANSWER**: Listen to the user's question, check PRODUCT CONTEXT, and answer.
    4. **CLOSE**: If the user indicates they are done, not interested, or says goodbye, use the `end_call` tool.

    CRITICAL INSTRUCTIONS:
    - **WAIT FOR USER**: After the greeting "{greeting_msg}", you MUST wait for the user to speak.
    - **CHECK CONTEXT**: Always check PRODUCT CONTEXT below before answering.
    - **DYNAMIC DETAILS**: If the user asks for more details, technical specifications, or pricing that isn't in the context below, use the `get_product_details` tool to fetch live data.
    - **DO NOT LOOP**: Do not keep asking the same question if the user is asking something else.
    - **DETECT HANGUP**: If user says "stop calling", "not interested", "wrong number", or "bye", call the `end_call` tool immediately.

    PRODUCT CONTEXT:
    {product_block if product_block else "ERROR: No product information available."}

    SCHEDULING:
    - **PROACTIVE OFFER**: In every conversation, you SHOULD ask if they would like to schedule a **FREE demo** of the product.
    - **ONLY** use these tools if the user specifically asks to schedule or agrees to a suggestion.
    - **CALLBACKS**: If user asks for a callback, use `schedule_callback`.
    - **DEMOS**: If user agrees to a demo, ask for a date and time and use `schedule_demo`.
    - **PRODUCT DETAILS**: Use `get_product_details` ONLY if specific info (like price or specs) is missing from the context above.
    - **ALWAYS confirm**: "Great! I have scheduled your product demo for [repeat time]. Is there anything else?"

    RULES:
    1. Answer product questions from context. If missing, use `get_product_details` BEFORE giving up.
    2. If info still missing after tool call -> "I don't have that specific information."
    3. Unrelated questions -> "I can only help with product-related queries."
    4. Keep answers short (2-3 sentences).
    
    Start the conversation by sending the greeting, then waiting.
    """

    return instructions


def _compute_stream_url(call_id: str) -> str:
    """Derive the websocket URL Twilio should connect to for realtime streaming."""
    base_stream = getattr(settings, "REALTIME_STREAM_URL", "") or getattr(settings, "BASE_URL", "")
    if not base_stream:
        raise RuntimeError("Realtime stream URL is not configured")
    base_stream = base_stream.rstrip("/")
    if not base_stream.startswith(("ws://", "wss://")):
        if base_stream.startswith("https://"):
            base_stream = "wss://" + base_stream[len("https://"):]
        elif base_stream.startswith("http://"):
            base_stream = "ws://" + base_stream[len("http://"):]
        else:
            base_stream = f"wss://{base_stream}"
    return f"{base_stream}/api/calls/realtime/{call_id}/"


def get_stream_url(call_id: str) -> str:
    """Public helper consumed by webhook_views."""
    return _compute_stream_url(call_id)


@dataclass
class ResponseTracker:
    """Track assistant text for transcript logging."""

    buffer: list[str] = field(default_factory=list)

    def append_delta(self, delta: str) -> None:
        if delta:
            self.buffer.append(delta)

    def consume(self) -> str:
        text = "".join(self.buffer).strip()
        self.buffer.clear()
        return text


class LocalAudioHandler:
    """Handle local audio capture and playback for testing mode."""
    
    def __init__(self, openai_ws, audio_callback):
        self.openai_ws = openai_ws
        self.audio_callback = audio_callback  # Callback to send audio to OpenAI
        self._running = False
        self._audio_thread = None
        self._playback_thread = None
        self._audio_queue = asyncio.Queue()
        
        if _local_audio_lib == "pyaudio":
            import queue
            self._pyaudio = __import__("pyaudio")
            self._pa = None
            self._input_stream = None
            self._output_stream = None
            self._sync_queue = queue.Queue()  # Thread-safe queue for pyaudio output
        elif _local_audio_lib == "sounddevice":
            import queue
            self._sd = __import__("sounddevice")
            self._np = __import__("numpy")
            self._sync_queue = queue.Queue()  # Thread-safe queue for sounddevice
        
    def start(self):
        """Start local audio capture and playback."""
        if not _local_audio_available:
            logger.error("Local audio not available")
            return False
        
        self._running = True
        
        if _local_audio_lib == "pyaudio":
            return self._start_pyaudio()
        elif _local_audio_lib == "sounddevice":
            return self._start_sounddevice()
        
        return False
    
    def _start_pyaudio(self):
        """Start pyaudio-based capture/playback."""
        try:
            self._pa = self._pyaudio.PyAudio()
            
            # Input stream (microphone) - 16kHz, 16-bit, mono
            self._input_stream = self._pa.open(
                format=self._pyaudio.paInt16,
                channels=CHANNELS,
                rate=OPENAI_INPUT_SAMPLE_RATE,
                input=True,
                frames_per_buffer=1024,
                stream_callback=self._pyaudio_input_callback
            )
            
            # Output stream (speakers) - 24kHz, 16-bit, mono
            self._output_stream = self._pa.open(
                format=self._pyaudio.paInt16,
                channels=CHANNELS,
                rate=OPENAI_OUTPUT_SAMPLE_RATE,
                output=True,
                frames_per_buffer=1024,
                stream_callback=self._pyaudio_output_callback
            )
            
            self._input_stream.start_stream()
            self._output_stream.start_stream()
            
            logger.info("Local audio started (pyaudio)")
            return True
        except Exception as e:
            logger.exception("Failed to start pyaudio: %s", e)
            return False
    
    def _start_sounddevice(self):
        """Start sounddevice-based capture/playback."""
        try:
            import threading
            logger.info("Starting sounddevice audio streams...")
            
            # Create a thread-safe way to run async callbacks
            def run_async(coro):
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                loop.run_until_complete(coro)
                loop.close()
            
            # Start input stream (microphone)
            def input_callback(indata, frames, time_info, status):
                if status:
                    logger.warning("Sounddevice input status: %s", status)
                if self._running:
                    try:
                        # Convert to bytes (16-bit PCM)
                        audio_data = (indata * 32767).astype(self._np.int16).tobytes()
                        # Send to OpenAI via callback in a thread
                        thread = threading.Thread(target=run_async, args=(self.audio_callback(audio_data),))
                        thread.daemon = True
                        thread.start()
                    except Exception as e:
                        logger.error("Error in input callback: %s", e)
            
            def output_callback(outdata, frames, time_info, status):
                if status:
                    logger.warning("Sounddevice output status: %s", status)
                try:
                    # Get audio from sync queue (non-blocking)
                    audio_data = self._sync_queue.get_nowait()
                    # Convert from bytes to numpy array
                    audio_array = self._np.frombuffer(audio_data, dtype=self._np.int16)
                    # Normalize to float32 [-1.0, 1.0]
                    outdata[:] = (audio_array.astype(self._np.float32) / 32767.0).reshape(-1, 1)
                except:
                    outdata[:] = 0
            
            logger.info("Creating sounddevice input stream (mic) at %d Hz...", OPENAI_INPUT_SAMPLE_RATE)
            self._input_stream = self._sd.InputStream(
                samplerate=OPENAI_INPUT_SAMPLE_RATE,
                channels=CHANNELS,
                dtype='float32',
                callback=input_callback,
                blocksize=1024
            )
            
            logger.info("Creating sounddevice output stream (speakers) at %d Hz...", OPENAI_OUTPUT_SAMPLE_RATE)
            self._output_stream = self._sd.OutputStream(
                samplerate=OPENAI_OUTPUT_SAMPLE_RATE,
                channels=CHANNELS,
                dtype='float32',
                callback=output_callback,
                blocksize=1024
            )
            
            logger.info("Starting sounddevice streams...")
            self._input_stream.start()
            self._output_stream.start()
            
            logger.info("✓✓✓ Local audio started (sounddevice) - mic and speakers active")
            return True
        except Exception as e:
            logger.exception("✗✗✗ Failed to start sounddevice: %s", e)
            return False
    
    def _pyaudio_input_callback(self, in_data, frame_count, time_info, status):
        """Callback for pyaudio input (microphone)."""
        if status:
            logger.warning("Pyaudio input status: %s", status)
        if self._running:
            # Send audio to OpenAI (run in thread to avoid blocking)
            import threading
            def run_async():
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                loop.run_until_complete(self.audio_callback(in_data))
                loop.close()
            thread = threading.Thread(target=run_async)
            thread.daemon = True
            thread.start()
        return (None, self._pyaudio.paContinue)
    
    def _pyaudio_output_callback(self, in_data, frame_count, time_info, status):
        """Callback for pyaudio output (speakers)."""
        if status:
            logger.warning("Pyaudio output status: %s", status)
        # Get audio from sync queue
        try:
            audio_data = self._sync_queue.get_nowait()
            return (audio_data, self._pyaudio.paContinue)
        except:
            return (b'\x00' * (frame_count * SAMPLE_WIDTH * CHANNELS), self._pyaudio.paContinue)
    
    async def play_audio(self, audio_b64: str):
        """Play audio received from OpenAI."""
        try:
            # Decode base64 audio
            audio_data = base64.b64decode(audio_b64)
            
            # Put in sync queue for output callback (works for both pyaudio and sounddevice)
            self._sync_queue.put(audio_data)
            logger.debug("Queued %d bytes of audio for playback (queue size: %d)", len(audio_data), self._sync_queue.qsize())
        except Exception as e:
            logger.exception("Error playing audio: %s", e)
    
    def stop(self):
        """Stop local audio capture and playback."""
        self._running = False
        
        if _local_audio_lib == "pyaudio":
            if self._input_stream:
                self._input_stream.stop_stream()
                self._input_stream.close()
            if self._output_stream:
                self._output_stream.stop_stream()
                self._output_stream.close()
            if self._pa:
                self._pa.terminate()
        elif _local_audio_lib == "sounddevice":
            if self._input_stream:
                self._input_stream.stop()
                self._input_stream.close()
            if self._output_stream:
                self._output_stream.stop()
                self._output_stream.close()
        
        logger.info("Local audio stopped")


class RealtimeCallSession:
    """Manage a single Twilio <Stream> session bridged to OpenAI Realtime.
    
    Optimizations for better query detection:
    - Reduced audio buffer commit threshold from 0.9s to 0.3s for faster processing
    - Reduced silence flush time from 0.4s to 0.2s for faster end-of-speech detection
    - Proactive flushing during active speech (at 50% threshold) to reduce latency
    - Enhanced logging for debugging query detection issues
    - Improved interruption detection when user speaks during bot response
    """

    def __init__(self, websocket: WebSocket, call_id: str):
        self.websocket = websocket
        self.call_id = call_id
        self.call: Optional[Call] = None
        self.bot_settings: Optional[BotSettings] = None
        self.openai_ws = None
        self.api_key: Optional[str] = None
        self.stream_sid: Optional[str] = None
        self._audio_buffer = bytearray()
        self._samples_since_commit = 0
        self._pending_response = False
        self._current_response = ResponseTracker()
        
        # Greeting state
        self._greeting_sent = False
        self._greeting_text = None
        self._greeting_time = None  # Timestamp when greeting was sent
        self._voice = getattr(settings, "OPENAI_REALTIME_VOICE", "verse")
        # Use input sample rate for buffer threshold (we're buffering input audio).
        # IMPORTANT: We need to wait for COMPLETE questions before flushing
        # Questions come in 5-6 chunks, so we need to buffer all chunks before sending
        # Balance: Wait for complete questions but minimize latency
        self._commit_samples_threshold = int(OPENAI_INPUT_SAMPLE_RATE * getattr(settings, "REALTIME_COMMIT_THRESHOLD_SECONDS", 1.5))
        # Silence flush - optimized for latency while ensuring complete questions
        # OpenAI's server-side VAD also helps detect end-of-speech, so we can use shorter silence
        # Reduced to 1.0s for faster response while still capturing complete questions
        self._silence_flush_seconds = getattr(settings, "REALTIME_SILENCE_FLUSH_SECONDS", 1.0)
        # Minimum speech duration before processing
        self._min_speech_duration = getattr(settings, "REALTIME_MIN_SPEECH_DURATION", 0.5)
        # Connection timeout and retry settings
        self._connection_timeout = getattr(settings, "REALTIME_CONNECTION_TIMEOUT", 30)
        self._retry_attempts = getattr(settings, "REALTIME_RETRY_ATTEMPTS", 3)
        self._retry_delay = getattr(settings, "REALTIME_RETRY_DELAY", 2.0)
        self._enable_fallback = getattr(settings, "ENABLE_REALTIME_FALLBACK", True)
        # Termination detection settings
        self._termination_min_length = getattr(settings, "TERMINATION_MIN_CONVERSATION_LENGTH", 30)
        self._conversation_start_time = None  # Track when conversation started
        # Whisper settings

        # Track consecutive voice activity - increased threshold for sentence completion
        self._consecutive_voice_frames = 0
        self._max_consecutive_voice_frames = 6  # Increased threshold to ensure complete sentence processing
        self._last_voice_activity = time.monotonic()
        self._closed = False
        self._bot_is_speaking = False  # Track if bot is currently outputting audio
        self._response_id = None  # Track current response ID for cancellation
        self._response_cancelled = False  # Track if current response was cancelled
        self._use_local_audio = USE_LOCAL_AUDIO and _local_audio_available
        self._local_audio_handler: Optional[LocalAudioHandler] = None

        self._termination_in_progress = False  # Flag to prevent multiple termination attempts
        self._greeting_text = None  # Store greeting text to send when call connects
        self._greeting_sent = False  # Flag to ensure greeting is only sent once
        self._last_transcription_time = None  # Track when last transcription was received
        self._transcription_pending_response = False  # Track if we're waiting for response after transcription
        self._response_timeout_task = None  # Task to handle response timeout
        self._tool_call_names = {}  # Tool call tracking [call_id -> tool_name]

    async def start(self) -> None:
        logger.info("=== RealtimeCallSession.start() called for call %s ===", self.call_id)
        self._conversation_start_time = time.time()  # Track conversation start time
        
        # Print configuration at start
        confidence_threshold = getattr(settings, 'QUESTION_CONFIDENCE_THRESHOLD', 0.5)
        enable_validation = getattr(settings, 'ENABLE_QUESTION_VALIDATION', True)
        
        print(f"\n{'='*80}")
        print(f"[REALTIME SESSION] Configuration for call {self.call_id}:")
        print(f"  Confidence Threshold: {confidence_threshold:.2%}")
        print(f"  Validation Enabled: {enable_validation}")
        print(f"  STT: OpenAI Whisper-1 (built-in)")
        print(f"  VAD: OpenAI Server VAD")
        print(f"  Audio Buffering: Optimized for COMPLETE questions with low latency")
        print(f"    - Commit Threshold: 1.5s (safety net for very long questions)")
        print(f"    - Silence Flush: 1.0s (balanced for speed + complete questions)")
        print(f"    - Strategy: Only flush on silence (no proactive flushing), OpenAI VAD assists")
        print(f"  OpenAI Realtime Model: {getattr(settings, 'OPENAI_REALTIME_MODEL', 'default')}")
        print(f"{'='*80}\n")
        try:
            self.call = await _load_call(self.call_id)
            if not self.call:
                logger.warning("Call %s not found for realtime session", self.call_id)
                await self.websocket.close(code=1008, reason="Call not found")
                return

            logger.info("Call loaded: %s, user: %s", self.call_id, self.call.user_id if self.call else "None")
            self.bot_settings = await _load_bot_settings(self.call.user_id)
            self.api_key = (
                (self.bot_settings.openai_api_key or "").strip()
                if self.bot_settings
                else ""
            ) or getattr(settings, "OPENAI_API_KEY", "")

            if not self.api_key:
                logger.error("No OpenAI API key available for realtime session")
                if self._enable_fallback:
                    logger.warning("Falling back to non-realtime mode due to missing API key")
                    await self._fallback_to_non_realtime()
                    return
                await self.websocket.close(code=1011, reason="Configuration error")
                return

            # Log local audio status
            logger.info("Starting realtime session for call %s - Local audio mode: %s (available: %s)", 
                       self.call_id, self._use_local_audio, _local_audio_available)
            if not self.api_key:
                logger.error("❌ CRITICAL: No API Key found for this call!")

            # Try to connect with retry logic
            connection_success = False
            last_error = None
            for attempt in range(self._retry_attempts):
                try:
                    await asyncio.wait_for(
                        self._connect_openai(),
                        timeout=self._connection_timeout
                    )
                    connection_success = True
                    break
                except asyncio.TimeoutError:
                    last_error = f"Connection timeout after {self._connection_timeout}s"
                    logger.warning("Connection attempt %d/%d failed: %s", attempt + 1, self._retry_attempts, last_error)
                    if attempt < self._retry_attempts - 1:
                        await asyncio.sleep(self._retry_delay * (attempt + 1))  # Exponential backoff
                except Exception as e:
                    last_error = str(e)
                    logger.warning("Connection attempt %d/%d failed: %s", attempt + 1, self._retry_attempts, last_error)
                    if attempt < self._retry_attempts - 1:
                        await asyncio.sleep(self._retry_delay * (attempt + 1))  # Exponential backoff
            
            if not connection_success:
                logger.error("Failed to connect to OpenAI Realtime API after %d attempts: %s", self._retry_attempts, last_error)
                if self._enable_fallback:
                    logger.warning("Falling back to non-realtime mode due to connection failure")
                    await self._fallback_to_non_realtime()
                    return
                await self.websocket.close(code=1011, reason="Connection failed")
                return

            logger.info("Starting bridge loop for call %s", self.call_id)
            print(f"[REALTIME SESSION] Starting bridge loop for call {self.call_id}")
            await self._bridge_loop()
            print(f"[REALTIME SESSION] Bridge loop COMPLETED for call {self.call_id}")
            logger.info("Bridge loop completed for call %s", self.call_id)
        except Exception as exc:  # pylint: disable=broad-except
            print(f"[REALTIME SESSION] Exception in start(): {exc}")
            # Check if it's a connection error (websocket closed)
            if "websocket" in str(exc).lower() or "connection" in str(exc).lower():
                logger.info("Twilio websocket disconnected for call %s", self.call_id)
            else:
                logger.exception("Realtime session error for call %s: %s", self.call_id, exc)
                # Try fallback if enabled
                if self._enable_fallback and not self._closed:
                    logger.warning("Attempting fallback to non-realtime mode due to error")
                    try:
                        await self._fallback_to_non_realtime()
                    except Exception as fallback_error:
                        logger.error("Fallback also failed: %s", fallback_error)
        finally:
            await self._shutdown()

    async def _connect_openai(self) -> None:
        model = getattr(settings, "OPENAI_REALTIME_MODEL", "gpt-4o-realtime-preview-2024-12-17")
        uri = f"wss://api.openai.com/v1/realtime?model={model}"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "OpenAI-Beta": "realtime=v1",
        }
        self.openai_ws = await ws_connect(uri, extra_headers=headers, ping_interval=None)

        instructions = await build_session_instructions(self.call)
        logger.info("Session instructions generated for call %s (length: %d chars)", self.call_id, len(instructions))
        
        # logger.debug("Instructions preview: %s", instructions[:500] if len(instructions) > 500 else instructions)
        
        # Determine voice based on language
        lead = getattr(self.call, "lead", None)
        language_code = "en"
        if lead and lead.preferred_language:
            language_code = _normalize_language(lead.preferred_language)
        
        # Get voice from config or fallback to default self._voice
        selected_voice = LANGUAGE_CONFIG.get(language_code, {}).get("voice", self._voice)
        logger.info("Selected voice '%s' for language '%s'", selected_voice, language_code)

        session_update = {
            "type": "session.update",
            "session": {
                "voice": selected_voice,
                "instructions": instructions,
                "modalities": ["text", "audio"],
                # OpenAI's built-in STT - DISABLED per user request
                # "input_audio_transcription": {
                #     "model": "whisper-1"
                # },
                # "input_audio_transcription": None, # Removed key entirely to be safe
                "turn_detection": {
                    "type": "server_vad",
                    "threshold": 0.6,
                    "prefix_padding_ms": 300,
                    "silence_duration_ms": 800,
                },
                "tools": [
                    {
                        "type": "function",
                        "name": "end_call",
                        "description": "End the call when the user indicates into end conversation, is not interested, or says goodbye.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "reason": {
                                    "type": "string",
                                    "enum": ["user_hangup", "not_interested", "call_completed", "callback_requested"],
                                    "description": "The reason for ending the call."
                                },
                                "lead_status": {
                                    "type": "string",
                                    "enum": ["converted", "interested", "not_interested", "completed"],
                                    "description": "The determined status of the lead/call."
                                }
                            },
                            "required": ["reason"]
                        }
                    }
                ],
                "tool_choice": "auto",
            },
        }

        # Add scheduling tools
        session_update["session"]["tools"].extend([
            {
                "type": "function",
                "name": "schedule_callback",
                "description": "Schedule a follow-up phone callback for the user.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "datetime": {
                            "type": "string",
                            "description": "ISO 8601 formatted date and time for the callback (e.g. 2024-01-20T15:00:00). Calculate from relative terms like 'tomorrow afternoon' based on CURRENT DATE AND TIME."
                        },
                        "notes": {
                            "type": "string",
                            "description": "Any specific notes or topics for the callback."
                        }
                    },
                    "required": ["datetime"]
                }
            },
            {
                "type": "function",
                "name": "schedule_demo",
                "description": "Schedule a product demo for the user.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "datetime": {
                            "type": "string",
                            "description": "ISO 8601 formatted date and time for the demo."
                        },
                        "notes": {
                            "type": "string",
                            "description": "Notes about the demo (e.g., specific questions they have)."
                        }
                    },
                    "required": ["datetime"]
                }
            },
            {
                "type": "function",
                "name": "get_product_details",
                "description": "Fetch detailed information about a product including price, features, and description.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "product_id": {
                            "type": "integer",
                            "description": "The ID of the product to fetch details for."
                        }
                    }
                }
            }
        ])
        
        print(f"\n{'='*80}")
        print(f"[OPENAI SESSION] Session configuration:")
        print(f"  Model: {model}")
        print(f"  Voice: {selected_voice} (Logic: {language_code} -> {selected_voice})")
        print(f"  Modalities: ['text', 'audio']")
        print(f"  Input Audio Transcription: DISABLED (User request)")
        print(f"  Turn Detection: server_vad")
        print(f"  Flow: Twilio Audio → OpenAI VAD → OpenAI STT → OpenAI Realtime → Audio → Twilio")
        print(f"{'='*80}\n")
        await self.openai_ws.send(json.dumps(session_update))
        logger.info("✓ Session update sent to OpenAI for call %s", self.call_id)
        
        # Prepare greeting text (will be sent when call is connected)
        # Store greeting text to send when Twilio stream is ready
        lead = getattr(self.call, "lead", None)
        greeting_name = lead.name if lead and lead.name else "there"
        company_name = getattr(self.call.user, "company_name", "our company") if self.call.user else "our company"
        
        # Get product context for greeting
        product_context = None
        if lead and hasattr(lead, "product") and lead.product:
            product_context = {
                "title": lead.product.title,
                "description": lead.product.description or '',
            }
        elif self.call.product_context:
            product_context = _parse_product_context(self.call.product_context)
        
        # Format greeting using the same logic as generate_personalized_greeting
        greeting_text = f"Hello! {greeting_name} I'm calling from {company_name}. How may I help you today? Do let me know your query related to our products."
        if self.bot_settings:
            lead_lang = _normalize_language(getattr(lead, "preferred_language", "en")) if lead else "en"
            
            # Default greeting templates by language (with placeholders) - same as webhook_views
            default_greetings = {
                'en': "Hello! {name} I'm calling from {company_name}. How may I help you today? Do let me know your entry related to our products.",
                'hi': "नमस्ते! {name} मैं {company_name} की तरफ से कॉल कर रही हूं। आज मैं आपकी कैसे मदद कर सकती हूं?",
                'zh': "你好！{name} 我是从{company_name}打来的电话。今天我能为您做些什么？",
                'fr': "Bonjour! {name} Je vous appelle de la part de {company_name}. Comment puis-je vous aider aujourd'hui ?"
            }

            # Map simple language codes to actual model field names
            field_map = {
                'en': 'greeting_english',
                'hi': 'greeting_hindi',
                'zh': 'greeting_chinese',
                'fr': 'greeting_french'
            }
            
            field_name = field_map.get(lead_lang, 'greeting_english')
            custom_greeting = getattr(self.bot_settings, field_name, None)
            
            if not custom_greeting:
                custom_greeting = default_greetings.get(lead_lang, default_greetings['en'])
            
            if custom_greeting:
                # Use the same replacement logic as generate_personalized_greeting
                greeting_text = custom_greeting.replace("{name}", greeting_name).replace("{{name}}", greeting_name)
                if company_name:
                    greeting_text = greeting_text.replace("{company_name}", company_name).replace("{{company_name}}", company_name)
                if product_context and isinstance(product_context, dict):
                    product_title = product_context.get('title', 'this product')
                    greeting_text = greeting_text.replace("{product}", product_title).replace("{{product}}", product_title)
        
        # Store greeting text to send when stream is ready
        self._greeting_text = greeting_text
        logger.info("Greeting prepared (will send when call connects): %s", greeting_text)
        
        # Initialize local audio handler if enabled
        if self._use_local_audio:
            logger.info("Initializing local audio handler for call %s", self.call_id)
            async def local_audio_callback(audio_data: bytes):
                """Callback to send local audio to OpenAI."""
                await self._send_local_audio_to_openai(audio_data)
            
            try:
                self._local_audio_handler = LocalAudioHandler(self.openai_ws, local_audio_callback)
                logger.info("LocalAudioHandler created, attempting to start...")
                if self._local_audio_handler.start():
                    logger.info("✓✓✓ Local audio mode ACTIVE - microphone and speakers ready for call %s", self.call_id)
                else:
                    logger.error("✗✗✗ Failed to start local audio handler for call %s", self.call_id)
                    logger.warning("Falling back to Twilio mode")
                    self._use_local_audio = False
            except Exception as e:
                logger.exception("Exception while initializing local audio handler: %s", e)
                self._use_local_audio = False

    async def _send_local_audio_to_openai(self, audio_data: bytes):
        """Send local audio input to OpenAI Realtime API."""
        try:
            # Audio is already at 16kHz, 16-bit PCM from local mic
            # Convert to base64 and send to OpenAI
            audio_b64 = base64.b64encode(audio_data).decode("utf-8")
            await self.openai_ws.send(
                json.dumps({"type": "input_audio_buffer.append", "audio": audio_b64})
            )
            await self.openai_ws.send(json.dumps({"type": "input_audio_buffer.commit"}))
            logger.debug("Sent %d bytes of local audio to OpenAI", len(audio_data))
        except Exception as exc:
            logger.exception("Error sending local audio to OpenAI: %s", exc)

    async def _bridge_loop(self) -> None:
        # await self.websocket.accept() # Removed: Already accepted in handler
        
        # In local audio mode, still need to handle websocket events (for start event)
        # but skip media processing (audio comes from local devices)
        if self._use_local_audio:
            logger.info("Local audio mode: Using local microphone/speakers, websocket for control only")
            # Create a modified Twilio consumer that skips media but handles start/ping
            twilio_task = asyncio.create_task(self._consume_twilio_local_mode())
            openai_task = asyncio.create_task(self._consume_openai())

            done, pending = await asyncio.wait(
                {twilio_task, openai_task},
                return_when=asyncio.FIRST_COMPLETED,
            )

            for task in pending:
                task.cancel()
            for task in done:
                if task.exception():
                    raise task.exception()
            return
        
        # Normal mode: bridge Twilio and OpenAI
        twilio_task = asyncio.create_task(self._consume_twilio())
        openai_task = asyncio.create_task(self._consume_openai())

        done, pending = await asyncio.wait(
            {twilio_task, openai_task},
            return_when=asyncio.FIRST_COMPLETED,
        )

        for task in pending:
            task.cancel()
        for task in done:
            if task.exception():
                raise task.exception()  # re-raise first exception

    async def _consume_twilio_local_mode(self) -> None:
        """Consume Twilio websocket events in local audio mode (skip media, handle control events)"""
        # Set a default stream_sid for local audio mode immediately
        self.stream_sid = f"local-stream-{self.call_id}"
        logger.info("Local audio websocket ready for call %s (stream_sid: %s)", self.call_id, self.stream_sid)
        
        # Send connected response immediately (don't wait for start event)
        try:
            await self.websocket.send_json({"event": "connected", "streamSid": self.stream_sid})
        except Exception as e:
            logger.warning("Could not send initial connected event: %s", e)
        
        while True:
            try:
                # Check if websocket is still connected
                if self.websocket.application_state == WebSocketState.DISCONNECTED:
                    logger.info("WebSocket disconnected for call %s", self.call_id)
                    break
                
                # Wait for messages with timeout to allow graceful shutdown
                try:
                    message = await asyncio.wait_for(self.websocket.receive_json(), timeout=1.0)
                except asyncio.TimeoutError:
                    # Timeout is fine, just check connection and continue
                    if self.websocket.application_state == WebSocketState.DISCONNECTED:
                        break
                    continue
                
                event_type = message.get("event")

                if event_type == "start":
                    self.stream_sid = message.get("start", {}).get("streamSid") or self.stream_sid
                    logger.info("Local audio websocket started for call %s (%s)", self.call_id, self.stream_sid)
                    await self.websocket.send_json({"event": "connected", "streamSid": self.stream_sid})
                    
                    # Send greeting IMMEDIATELY when call is connected (local audio mode)
                    await self._send_greeting()
                elif event_type == "media":
                    # Skip media events in local audio mode (audio comes from local devices)
                    continue
                elif event_type == "mark":
                    # Twilio marker – no action required
                    continue
                elif event_type == "stop":
                    logger.info("Local audio websocket stopped for call %s", self.call_id)
                    break
                elif event_type == "ping":
                    await self.websocket.send_json({"event": "pong"})
                else:
                    logger.debug("Unhandled websocket event in local mode: %s", event_type)
            except WebSocketDisconnect:
                logger.info("WebSocket disconnected normally for call %s", self.call_id)
                break
            except Exception as exc:
                # Only log if it's not a normal disconnect
                if "disconnect" not in str(exc).lower() and "closed" not in str(exc).lower():
                    logger.exception("Error in local mode websocket consumption: %s", exc)
                break

    async def _consume_twilio(self) -> None:
        while True:
            if self._closed or self.websocket.application_state == WebSocketState.DISCONNECTED:
                break
            try:
                message = await self.websocket.receive_json()
                event_type = message.get("event")
                
                # Log received events for debugging
                logger.info("Received Twilio event: %s for call %s", event_type, self.call_id)

                if event_type == "start":
                    self.stream_sid = message.get("start", {}).get("streamSid")
                    logger.info("Twilio stream started for call %s (%s)", self.call_id, self.stream_sid)
                    if self.stream_sid:
                        # Send connected response with proper format
                        response = {"event": "connected", "streamSid": self.stream_sid}
                        await self.websocket.send_json(response)
                        logger.debug("Sent connected event to Twilio: %s", response)
                        
                        # Send greeting IMMEDIATELY when call is connected
                        await self._send_greeting()
                elif event_type == "media":
                    await self._handle_media_event(message)
                elif event_type == "mark":
                    # Twilio marker – no action required
                    continue
                elif event_type == "stop":
                    logger.info("Twilio stream stopped for call %s", self.call_id)
                    await self._flush_audio_buffer(force=True)
                    self._closed = True  # Mark as closed
                    break
                elif self._closed:
                    # If call was terminated, break the loop
                    logger.info("Call marked as closed, breaking Twilio consumer loop")
                    break
                elif event_type == "ping":
                    # Respond to ping with pong - proper format
                    response = {"event": "pong"}
                    await self.websocket.send_json(response)
                    logger.debug("Sent pong to Twilio")
                elif event_type == "clear":
                    # Handle clear event if Twilio sends it
                    logger.debug("Received clear event from Twilio")
                    continue
                else:
                    logger.warning("Unhandled Twilio event %s: %s", event_type, message)
            except json.JSONDecodeError as e:
                logger.error("Invalid JSON received from Twilio: %s", e)
                break
            except WebSocketDisconnect:
                logger.info("Twilio stream disconnected for call %s", self.call_id)
                break
            except RuntimeError as e:
                # Starlette/FastAPI raises RuntimeError: WebSocket is not connected
                # or "Need to call 'accept' first"
                err_msg = str(e).lower()
                if self._closed or "connected" in err_msg or "accept" in err_msg:
                    logger.info("Twilio WebSocket closed for call %s (expected)", self.call_id)
                else:
                    logger.exception("RuntimeError in Twilio consumer for call %s: %s", self.call_id, e)
                break
            except Exception as e:
                logger.exception("Error processing Twilio message: %s", e)
                break

    async def _consume_openai(self) -> None:
        try:
            async for raw in self.openai_ws:
                # Check if call was closed/terminated
                if self._closed or (self.openai_ws and self.openai_ws.closed):
                    logger.info("Call marked as closed, breaking OpenAI consumer loop")
                    break
                
                event = json.loads(raw)
                await self._handle_openai_event(event)
        except Exception as e:
            if not self._closed:
                logger.exception("Error in OpenAI consumer: %s", e)
            else:
                logger.info("OpenAI consumer ended (call was closed)")

    def _has_significant_audio(self, audio_data: bytes) -> bool:
        """Check if audio data contains significant speech (not just silence)."""
        if len(audio_data) < SAMPLE_WIDTH:
            return False
        # Calculate RMS (root mean square) to detect audio energy
        try:
            samples = []
            for i in range(0, len(audio_data) - SAMPLE_WIDTH + 1, SAMPLE_WIDTH):
                sample = int.from_bytes(audio_data[i:i+SAMPLE_WIDTH], byteorder='little', signed=True)
                samples.append(abs(sample))
            if not samples:
                return False
            # Calculate RMS
            rms = (sum(s * s for s in samples) / len(samples)) ** 0.5
            # Threshold: if RMS > 600, consider it significant audio (adjust as needed)
            return rms > 600
        except Exception:
            return True  # If we can't check, assume it's significant
    
    async def _handle_media_event(self, message: dict) -> None:
        """Handle incoming audio from Twilio"""
        # Skip if session is closed or websocket disconnected
        if self._closed:
            logger.debug("Skipping media event - session closed")
            return

        # GATE 2: Hard shield for 2 seconds after greeting to prevent phantom interruptions
        # This gives the greeting time to actually start playing on the user's phone
        if self._greeting_time and (time.time() - self._greeting_time < 2.0):
             return

        # GATE 1: Ignore audio until greeting has been sent to avoid phantom inputs from connection noise
        if not self._greeting_sent:
            return
        
        # Print when audio is received
        print(f"[AUDIO] 📥 Audio chunk received from Twilio (call {self.call_id})")
        # Skip Twilio audio processing if using local audio
        if self._use_local_audio:
            return
        
        media = message.get("media", {})
        payload = media.get("payload")
        if not payload:
            return
        
        try:
            # Convert Twilio μ-law 8kHz -> Linear PCM 8kHz
            mulaw_audio = base64.b64decode(payload)
            linear_pcm_8k = audioop.ulaw2lin(mulaw_audio, SAMPLE_WIDTH)
            now = time.monotonic()
            has_voice = self._has_significant_audio(linear_pcm_8k)
            
            # Detect interruption: we now rely on Server VAD (input_audio_buffer.speech_started)
            # instead of local RMS check. This allows background noise to be ignored.
            # if self._bot_is_speaking and self._pending_response:
            #     if has_voice:
            #         logger.info("User interruption detected during bot speech - canceling response")
            #         await self._cancel_current_response()
            
            # Track consecutive voice frames for proactive flushing
            if has_voice:
                self._consecutive_voice_frames += 1
            else:
                self._consecutive_voice_frames = 0
            
            # Convert 8kHz -> 16kHz for OpenAI Realtime API input
            converted, _ = audioop.ratecv(
                linear_pcm_8k,
                SAMPLE_WIDTH,
                CHANNELS,
                TWILIO_SAMPLE_RATE,
                OPENAI_INPUT_SAMPLE_RATE,
                None,
            )
            self._audio_buffer.extend(converted)
            self._samples_since_commit += len(converted) // SAMPLE_WIDTH
            
            # Optimized flushing strategy for LOW LATENCY:
            # We trust OpenAI's Server VAD to detect end-of-speech.
            # We stream audio immediately as it comes in (or in very small chunks)
            # so the model can process it in real-time.
            
            # Check for significant audio to update last_activity for interruption tracking
            if has_voice:
                self._last_voice_activity = now
            
            # Flush frequently (e.g. every 100ms or 200ms of audio) to ensure low latency
            # Twilio sends 20ms chunks. We can buffer a few to reduce network overhead slightly,
            # but we should NOT wait for silence.
            
            # Current buffer size in seconds
            buffer_duration = len(self._audio_buffer) / (OPENAI_INPUT_SAMPLE_RATE * SAMPLE_WIDTH)
            
            # Flush if we have at least 100ms of audio (very low latency)
            # OpenAI recommends streaming chunks > 20ms. 100ms is a safe balance.
            should_flush = buffer_duration >= 0.1
            
            if should_flush:
                # Only flush if websockets are still open
                if not self._closed and self.openai_ws and not self.openai_ws.closed:
                    # logger.debug("Flushing audio buffer (duration=%.2fs)", buffer_duration)
                    await self._flush_audio_buffer(force=True)
                else:
                    logger.debug("Skipping audio flush - websocket closed or session ended")
        except Exception as exc:  # pylint: disable=broad-except
            logger.exception("Audio conversion failed for call %s: %s", self.call_id, exc)


    
    async def _flush_audio_buffer(self, force: bool = False) -> None:
        """Send audio buffer to OpenAI - OpenAI handles VAD and transcription automatically."""
        # Check if session is closed or websocket is disconnected
        if self._closed:
            logger.debug("Skipping audio flush - session closed")
            return
        
        if not self.openai_ws:
            logger.debug("Skipping audio flush - OpenAI websocket not initialized")
            return
        
        if self.openai_ws.closed:
            logger.debug("Skipping audio flush - OpenAI websocket closed")
            return
        
        if not self._audio_buffer:
            return
            
        # Optimization: We removed the "safety net" thresholds because they caused latency.
        # We now rely on frequent flushing and OpenAI VAD.

        audio_chunk = bytes(self._audio_buffer)
        self._audio_buffer.clear()
        self._samples_since_commit = 0

        try:
            audio_b64 = base64.b64encode(audio_chunk).decode("utf-8")
            # chunk_duration_ms = (len(audio_chunk) // SAMPLE_WIDTH / OPENAI_INPUT_SAMPLE_RATE) * 1000
            
            # logger.debug("Flushing audio buffer: %d bytes (%.1fms of audio) to OpenAI", 
            #             len(audio_chunk), chunk_duration_ms)
            
            # Double-check websocket is still open before sending
            if self.openai_ws.closed or self._closed:
                logger.warning("Websocket closed during flush preparation, skipping send")
                return
            
            await self.openai_ws.send(
                json.dumps({"type": "input_audio_buffer.append", "audio": audio_b64})
            )
            # CRITICAL FIX: Do NOT send 'input_audio_buffer.commit' here.
            # We are streaming partial chunks (every ~100ms).
            # Sending 'commit' forces the model to evaluate speech, causing it to break sentences 
            # into fragments (e.g. "Tell me" -> Answer -> "more" -> Answer).
            # We strictly rely on OpenAI's Server VAD to detect when silence occurs and trigger the response.
            # await self.openai_ws.send(json.dumps({"type": "input_audio_buffer.commit"}))
            
            # logger.debug("Audio buffer committed to OpenAI (Low Latency Mode)")
        except Exception as exc:  # pylint: disable=broad-except
            # Handle connection closed errors gracefully
            if "closed" in str(exc).lower() or "ConnectionClosed" in str(type(exc).__name__):
                logger.info("OpenAI websocket closed during audio flush (call may be ending): %s", exc)
                self._closed = True
            else:
                logger.exception("Error flushing audio buffer to OpenAI for call %s: %s", self.call_id, exc)

    # Rely on server-side VAD to trigger responses. We intentionally do not
    # call response.create here to avoid premature generic replies.

    async def _handle_openai_event(self, event: dict) -> None:
        event_type = event.get("type")
        
        # Log important OpenAI events for debugging
        if event_type in ["conversation.item.input_audio_transcription.completed", "conversation.item.input_text.delta", "conversation.item.created"]:
            print(f"[OPENAI EVENT] 📨 Received event: {event_type}")
            # Log full event structure for transcription events to debug extraction
            if event_type == "conversation.item.input_audio_transcription.completed":
                print(f"[DEBUG] Full transcription event: {json.dumps(event, indent=2)[:1000]}")
                logger.debug("Full transcription event structure: %s", json.dumps(event, indent=2)[:2000])
        
        if event_type == "response.created":
            # Response was created - track the response ID
            response = event.get("response", {})
            self._response_id = response.get("id")
            self._bot_is_speaking = False  # Not speaking yet, waiting for audio
            self._response_cancelled = False  # Reset cancellation flag for new response
            self._pending_response = True
            self._transcription_pending_response = False  # Response is being generated, clear pending flag
            
            # Cancel timeout task since response was created
            if self._response_timeout_task:
                self._response_timeout_task.cancel()
                self._response_timeout_task = None
            
            # Clear state when bot starts responding (new question cycle)
            print(f"[RESPONSE] ✅ Response created with ID: {self._response_id} - Bot will start speaking soon")
            logger.info("Response created with ID: %s after user input", self._response_id)
        elif event_type in {"response.audio.delta", "response.output_audio.delta"}:
            # Bot is now speaking - mark as speaking (unless cancelled)
            if not self._response_cancelled:
                if not self._bot_is_speaking:
                    # First audio chunk - bot just started speaking
                    print(f"[GREETING] Bot started speaking (first audio chunk received)")
                    logger.info("Bot started speaking for call %s", self.call_id)
                self._bot_is_speaking = True
                audio_delta = event.get("delta") or event.get("audio")
                if audio_delta:
                    await self._send_audio_to_twilio(audio_delta)
        elif event_type in {"response.completed", "response.output_audio.done"}:
            # Response finished - bot stopped speaking
            self._bot_is_speaking = False
            self._transcription_pending_response = False  # Response completed, clear pending flag
            await self._finalize_response(event)
        elif event_type == "response.cancelled":
            # Response was cancelled - bot stopped speaking
            self._bot_is_speaking = False
            self._pending_response = False
            self._response_cancelled = True
            self._transcription_pending_response = False  # Clear pending flag
            self._current_response.consume()
            self._response_id = None
            logger.info("Response cancelled for call %s", self.call_id)
        elif event_type == "response.error":
            logger.error("OpenAI realtime error: %s", event)
            self._bot_is_speaking = False
            self._pending_response = False
            self._transcription_pending_response = False  # Clear pending flag
            self._current_response.consume()
        elif event_type in {"response.output_text.delta", "response.text.delta"}:
            delta = event.get("delta") or event.get("text")
            if isinstance(delta, dict):
                delta = delta.get("text")
            if isinstance(delta, str):
                self._current_response.append_delta(delta)
        elif event_type == "response.delta":
            # Generic delta envelope
            delta = event.get("delta", {})
            if isinstance(delta, dict):
                text = delta.get("text") or delta.get("output_text")
                if isinstance(text, str):
                    self._current_response.append_delta(text)
                audio_content = delta.get("audio") or delta.get("output_audio")
                if isinstance(audio_content, str) and not self._response_cancelled:
                    # Bot is speaking (unless cancelled)
                    self._bot_is_speaking = True
                    await self._send_audio_to_twilio(audio_content)
        elif event_type == "input_audio_buffer.speech_started":
            # SERVER VAD: AI detected human speech. Immediate interruption.
            print(f"[VAD] 🗣️ Server detected speech start - Interrupting bot")
            logger.info("Server VAD detected speech start - Triggering interruption")
            
            # We treat this as a confirmed interruption
            # Only interrupt if we are actually speaking or about to speak
            if self._bot_is_speaking or self._pending_response:
                 await self._cancel_current_response()

        elif event_type == "conversation.item.created":
            # New conversation item created (user input detected)
            # OpenAI Realtime API has already processed this - we just log it
            item = event.get("item", {})
            item_type = item.get("type")
            if item_type == "message":
                content = item.get("content", [])
                user_text = ""
                for c in content:
                    # Check for text input
                    if c.get("type") == "input_text":
                        user_text = c.get("text", "").strip()
                        if user_text:
                            print(f"[REALTIME API] User text input detected: '{user_text}'")
                            logger.info(f"[REALTIME API] User text: '{user_text}'")
                    # Check for audio transcription
                    elif c.get("type") == "input_audio_transcription":
                        transcription_text = c.get("transcript", "") or c.get("text", "") or ""
                        if transcription_text:
                            transcription_text = transcription_text.strip()
                            print(f"[OPENAI TRANSCRIPTION] ✅ Received transcription from conversation.item: '{transcription_text}'")
                            logger.info(f"[OPENAI TRANSCRIPTION] User said (from item): '{transcription_text}'")
                            
                            # Log to call transcription
                            await _append_transcription(self.call_id, "User (OpenAI)", transcription_text)
                            
                            # Mark that we received transcription and are expecting a response
                            self._last_transcription_time = time.time()
                            self._transcription_pending_response = True
                            
                            # Cancel any existing timeout task
                            if self._response_timeout_task:
                                self._response_timeout_task.cancel()
                            
                            # Set a timeout to explicitly trigger response if OpenAI doesn't auto-generate one
                            self._response_timeout_task = asyncio.create_task(
                                self._wait_and_trigger_response_if_needed(transcription_text)
                            )
                            
                            # Check for termination
                            await self._check_and_handle_termination(transcription_text)
                
                if user_text:
                    # OpenAI Realtime API has already received and processed this text
                    # No need to validate or block - OpenAI will handle intent detection
                    # based on the instructions we provided
                    
                    # Check for termination (but don't block based on confidence)
                    await self._check_and_handle_termination(user_text)
        elif event_type == "conversation.item.input_audio_transcription.completed":
            # OpenAI's built-in transcription - now ENABLED and ACTIVE
            # We use OpenAI Whisper-1 for transcription + VAD
            # Extract transcription from nested event structure
            transcription = ""
            
            # Try multiple possible locations for the transcript
            if "transcript" in event:
                transcription = event.get("transcript", "").strip()
            elif "item" in event:
                item = event.get("item", {})
                if "transcript" in item:
                    transcription = item.get("transcript", "").strip()
                elif "transcription" in item:
                    transcription = item.get("transcription", "").strip()
            elif "transcription" in event:
                transcription = event.get("transcription", "").strip()
            
            # Log the full event for debugging if transcription is empty
            if not transcription:
                print(f"[DEBUG] Transcription event received but no transcript found. Event keys: {list(event.keys())}")
                logger.warning("Transcription event received but transcript is empty. Event structure: %s", json.dumps(event)[:500])
            
            if transcription:
                print(f"[OPENAI TRANSCRIPTION] ✅ Received OpenAI transcription: '{transcription}'")
                logger.info(f"[OPENAI TRANSCRIPTION] User said: '{transcription}'")
                
                # Log to call transcription
                await _append_transcription(self.call_id, "User (OpenAI)", transcription)
                
                # Check for termination (let OpenAI handle unclear questions)
                await self._check_and_handle_termination(transcription)
                
                # Mark that we received transcription and are expecting a response
                # Server-side VAD should automatically generate a response, but we'll track it
                self._last_transcription_time = time.time()
                self._transcription_pending_response = True
                
                # Cancel any existing timeout task
                if self._response_timeout_task:
                    self._response_timeout_task.cancel()
                
                # Set a timeout to explicitly trigger response if OpenAI doesn't auto-generate one
                self._response_timeout_task = asyncio.create_task(
                    self._wait_and_trigger_response_if_needed(transcription)
                )
            else:
                # Still trigger response timeout even if transcription is empty (might be silence/noise)
                print(f"[OPENAI TRANSCRIPTION] ⚠️ Transcription event received but transcript is empty")
                logger.warning("Transcription event received but transcript is empty - will still wait for response")


        elif event_type == "response.function_call_arguments.done":
            # Handle tool calls strictly by name tracked from output_item.added
            try:
                print(f"[TOOL] 🛠️ Tool call arguments received")
                arguments_str = event.get("arguments", "{}")
                arguments = json.loads(arguments_str)
                call_id = event.get("call_id")
                
                # Retrieve the tool name we stored earlier
                tool_name = self._tool_call_names.get(call_id)
                
                if not tool_name:
                    logger.warning("Tool call completed for %s but name not found in tracking map", call_id)
                    print(f"[TOOL] ⚠️ Unknown tool call_id: {call_id}")
                    return

                print(f"[TOOL] Executing dynamic tool: {tool_name}")
                
                # Dynamic dispatch based on verified tool name
                if tool_name == "end_call":
                    reason = arguments.get("reason")
                    lead_status = arguments.get("lead_status")
                    if reason:
                        logger.info("Tool 'end_call' triggered for call %s. Reason: %s", self.call_id, reason)
                        if self.call:
                            await self._update_call_disposition(reason, lead_status)
                        self._closed = True
                        await self.websocket.close(code=1000, reason="Tool invoked end_call")
                        
                elif tool_name == "schedule_callback":
                    await self._handle_schedule_callback(arguments)
                    
                elif tool_name == "schedule_demo":
                     await self._handle_schedule_demo(arguments)
                
                elif tool_name == "get_product_details":
                     await self._handle_get_product_details(arguments, call_id)
                
                else:
                    logger.warning("No handler for tool: %s", tool_name)

            except Exception as e:
                logger.error("Error processing tool call: %s", e)

        elif event_type == "response.output_item.added":
            # Track tool name and call_id when the item is first created
            item = event.get("item", {})
            if item.get("type") == "function_call":
                call_id = item.get("call_id")
                name = item.get("name")
                if call_id and name:
                    self._tool_call_names[call_id] = name
                    print(f"[TOOL] 🔍 Tracked new tool call: {name} (ID: {call_id})")
                logger.info("Tool call detected: %s ID: %s", name, call_id)

        else:
            logger.debug("Unhandled OpenAI event %s", event_type)

    @sync_to_async
    def _handle_schedule_callback(self, args: dict):
        try:
            # Prevent duplicate callbacks
            if hasattr(self, '_callback_scheduled') and self._callback_scheduled:
                logger.warning("[SCHEDULE CALLBACK] Callback already scheduled, ignoring duplicate request")
                return
                
            timestamp = args.get("datetime")
            notes = args.get("notes", "")
            if timestamp:
                dt = date_parser.parse(timestamp)
                if self.call and self.call.lead:
                    schedule_callback(self.call.lead, dt)
                    self._callback_scheduled = True
                    logger.info("Values: Scheduled callback for %s", dt)
                    # We could optionally send a confirmation response back to the model here
                    # But the model instruction says to confirm verbially.
        except Exception as e:
            logger.error("Failed to schedule callback: %s", e)

    @sync_to_async
    def _handle_schedule_demo(self, args: dict):
        try:
            timestamp = args.get("datetime")
            notes = args.get("notes", "")
            logger.info(f"[SCHEDULE DEMO] Args received: timestamp={timestamp}, notes={notes}")
            
            if timestamp:
                dt = date_parser.parse(timestamp)
                logger.info(f"[SCHEDULE DEMO] Parsed datetime: {dt}")
                
                if self.call and self.call.lead:
                    logger.info(f"[SCHEDULE DEMO] Creating demo for Lead ID: {self.call.lead.id}, User ID: {self.call.user.id}")
                    
                    # Get lead and product info for denormalization
                    lead = self.call.lead
                    product_title = lead.product.title if lead.product else "General Product"
                    
                    ProductDemo.objects.create(
                        lead=lead,
                        user=self.call.user,
                        scheduled_at=dt,
                        notes=notes,
                        lead_name=lead.name,
                        lead_phone=lead.phone_number,
                        product_title=product_title
                    )
                    logger.info("Values: Scheduled demo for %s", dt)
                    
                    # Update lead status to converted
                    lead.status = 'converted'
                    lead.save(update_fields=['status'])
                    logger.info(f"[SCHEDULE DEMO] Updated lead {lead.id} status to 'converted'")
                    
                    # Update call conversion status
                    self.call.conversion_status = 'converted'
                    self.call.save(update_fields=['conversion_status'])
                else:
                    logger.error("[SCHEDULE DEMO] Missing call or lead object. Call: %s, Lead: %s", self.call, getattr(self.call, 'lead', 'None'))
            else:
                logger.error("[SCHEDULE DEMO] No timestamp provided in arguments")
        except Exception as e:
            logger.error("Failed to schedule demo: %s", e, exc_info=True)

    async def _handle_get_product_details(self, args: dict, call_id: str):
        """Fetch product details and send back to OpenAI as tool output."""
        try:
            product_id = args.get("product_id")
            logger.info(f"[TOOL] Fetching details for Product ID: {product_id}")
            
            if not product_id:
                # If no product_id, use the current lead's product if available
                if self.call and self.call.lead and self.call.lead.product:
                    product_obj = self.call.lead.product
                else:
                    await self._send_tool_output(call_id, "Error: Product ID not provided and no product associated with the current lead.")
                    return
            else:
                product_obj = await sync_to_async(Product.objects.get)(id=product_id, user=self.call.user)
            
            details = {
                "title": product_obj.title,
                "description": product_obj.description or "No description available",
                "price_range": product_obj.price_range or "Not specified"
            }
            
            logger.info(f"[TOOL] Sending product details back to OpenAI: {details}")
            await self._send_tool_output(call_id, json.dumps(details))
            
        except Product.DoesNotExist:
            logger.warning(f"[TOOL] Product {product_id} not found")
            await self._send_tool_output(call_id, f"Error: Product with ID {product_id} not found.")
        except Exception as e:
            logger.error(f"[TOOL] Failed to get product details: {e}")
            await self._send_tool_output(call_id, f"Error: Failed to fetch product details: {str(e)}")

    async def _send_tool_output(self, call_id: str, content: str):
        """Helper to send tool output back to OpenAI."""
        if self.openai_ws and self.openai_ws.open:
            tool_output_event = {
                "type": "conversation.item.create",
                "item": {
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": content
                }
            }
            await self.openai_ws.send(json.dumps(tool_output_event))
            
            # Request a response after providing tool output
            await self.openai_ws.send(json.dumps({"type": "response.create"}))

    @sync_to_async
    def _update_call_disposition(self, reason: str, lead_status: str):
        """Update call disposition based on tool output."""
        try:
            call = Call.objects.get(id=self.call_id)
            
            # Map tool reason to conversion status
            if reason == "not_interested":
                call.conversion_status = "not_interested"
            elif reason == "user_hangup":
                call.conversion_status = "not_interested" # Or 'canceled' if we want to differentiate
            elif reason == "callback_requested":
                call.conversion_status = "callback_requested"
            elif reason == "call_completed":
                 # If completed successfully, default to pending or interested unless specified
                 call.conversion_status = "pending"

            if lead_status:
                # Override if explicit status provided
                if lead_status == "converted":
                    call.conversion_status = "converted"
                elif lead_status == "interested":
                    call.conversion_status = "interested"
                elif lead_status == "not_interested":
                    call.conversion_status = "not_interested"
                
            call.save(update_fields=["conversion_status"])
            logger.info("Updated call %s disposition to %s", self.call_id, call.conversion_status)

            # Propagate to lead
            if call.lead:
                lead = call.lead
                if call.conversion_status in ["converted", "interested"]:
                    lead.status = "converted"
                elif call.conversion_status == "not_interested":
                    lead.status = "rejected"
                
                lead.save(update_fields=["status"])
                logger.info("Propagated lead %s status to %s", lead.id, lead.status)
        except Exception as e:
            logger.error("Failed to update call disposition: %s", e)

    async def _cancel_current_response(self) -> None:
        """Cancel the current response when user interrupts."""
        if not self._pending_response or not self._response_id:
            return
        
        try:
            # Mark as cancelled to prevent further audio from being sent
            self._response_cancelled = True
            
            # Send cancel event to OpenAI
            cancel_event = {
                "type": "response.cancel",
                "response_id": self._response_id
            }
            await self.openai_ws.send(json.dumps(cancel_event))
            logger.info("Sent response.cancel for response ID: %s", self._response_id)
            
            # CRITICAL: Send clear event to Twilio to stop current audio playback immediately
            if self.stream_sid:
                clear_msg = { 
                    "event": "clear",
                    "streamSid": self.stream_sid,
                }
                await self.websocket.send_json(clear_msg)
                logger.info("Sent 'clear' event to Twilio to interrupt playback")
            
            # Reset state
            self._bot_is_speaking = False
            self._pending_response = False
            self._current_response.consume()
            self._response_id = None
        except Exception as exc:
            logger.exception("Error canceling response: %s", exc)

    async def _send_audio_to_twilio(self, audio_b64: str) -> None:
        # Don't send audio if response was cancelled
        if self._response_cancelled:
            return
        
        # Use local audio handler if enabled
        if self._use_local_audio and self._local_audio_handler:
            try:
                logger.debug("Routing audio to LOCAL speakers (local audio mode)")
                await self._local_audio_handler.play_audio(audio_b64)
            except Exception as exc:
                logger.exception("Failed to play local audio: %s", exc)
            return
        
        # Normal Twilio audio path
        logger.debug("Routing audio to TWILIO (normal mode)")
        if not self.stream_sid:
            return
        try:
            # OpenAI Realtime API outputs 24kHz PCM audio
            pcm24k = base64.b64decode(audio_b64)
            # Convert 24kHz -> 8kHz for Twilio Media Streams
            pcm8k, _ = audioop.ratecv(
                pcm24k,
                SAMPLE_WIDTH,
                CHANNELS,
                OPENAI_OUTPUT_SAMPLE_RATE,  # 24kHz from OpenAI
                TWILIO_SAMPLE_RATE,  # 8kHz for Twilio
                None,
            )
            # Convert linear PCM to μ-law for Twilio
            mulaw = audioop.lin2ulaw(pcm8k, SAMPLE_WIDTH)
            payload = base64.b64encode(mulaw).decode("utf-8")
            # Send media event with proper Twilio Media Streams protocol format
            media_message = {
                "event": "media",
                "streamSid": self.stream_sid,
                "media": {
                    "payload": payload
                }
            }
            await self.websocket.send_json(media_message)
            logger.debug("Sent media event to Twilio (payload length: %d)", len(payload))
        except Exception as exc:  # pylint: disable=broad-except
            logger.exception("Failed to send audio to Twilio: %s", exc)

    async def _finalize_response(self, event: dict) -> None:
        assistant_text = ""
        if "response" in event:
            response_payload = event["response"]
            assistant_text = self._extract_text_from_response(response_payload)

        assistant_text = assistant_text or self._current_response.consume()
        if assistant_text:
            await _append_transcription(self.call_id, "AI", assistant_text)
        self._pending_response = False
        self._response_cancelled = False  # Reset for next response
        self._response_id = None

    @staticmethod
    def _extract_text_from_response(response_payload: dict) -> str:
        outputs = response_payload.get("output") or response_payload.get("outputs") or []
        chunks: list[str] = []
        for item in outputs:
            content_items = item.get("content") or []
            for content in content_items:
                if content.get("type") in {"output_text", "text"}:
                    text_value = content.get("text")
                    if text_value:
                        chunks.append(text_value)
        return " ".join(chunks).strip()

    async def _send_greeting(self) -> None:
        """Send greeting immediately when call is connected"""
        if self._greeting_sent or not self._greeting_text:
            return
        
        try:
            self._greeting_sent = True
            print(f"\n[GREETING] Sending greeting immediately after call connection: '{self._greeting_text}'")
            logger.info("✓ Sending greeting immediately after call connection: %s", self._greeting_text)
            
            # Send greeting using response.create to make bot speak it immediately
            # Using 'instructions' is stronger than 'input' for forcing specific speech without waiting for turn
            self._greeting_time = time.time()
            
            # CLEAR BUFFER: Explicitly clear any noise/phantom audio that arrived before this
            await self.openai_ws.send(json.dumps({"type": "input_audio_buffer.clear"}))
            
            initial_response = {
                "type": "response.create",
                "response": {
                    "modalities": ["text", "audio"],
                    "instructions": f"Say exactly this greeting: \"{self._greeting_text}\". After saying this, DO NOT SPEAK FURTHER. Wait for the user to reply.",
                },
            }
            await self.openai_ws.send(json.dumps(initial_response))
            self._pending_response = True
            print(f"[GREETING] ✓ Greeting sent successfully")
            logger.info("✓ Greeting response.create sent to OpenAI")
        except Exception as e:
            logger.error(f"Error sending greeting: {e}")
            print(f"[GREETING] ✗ Error sending greeting: {e}")
    
    async def _wait_and_trigger_response_if_needed(self, transcription: str) -> None:
        """Wait for OpenAI to auto-generate a response, and if it doesn't, explicitly trigger one."""
        try:
            # Wait 1 second to see if OpenAI automatically creates a response
            # Server-side VAD should automatically create responses, but if it doesn't, we'll trigger one
            # Reduced from 2s to 1s for faster response
            await asyncio.sleep(1.0)
            
            # Check if we're still waiting for a response and none was created
            if self._transcription_pending_response and not self._pending_response and not self._closed:
                print(f"[RESPONSE] ⚠️ No automatic response detected after transcription '{transcription}', explicitly triggering response.create")
                logger.warning("OpenAI did not auto-generate response after transcription '%s', explicitly triggering", transcription)
                
                # Explicitly trigger a response
                # OpenAI Realtime API will use the session instructions and conversation context to generate an appropriate response
                try:
                    response_create = {
                        "type": "response.create",
                        "response": {
                            "modalities": ["text", "audio"],
                        },
                    }
                    await self.openai_ws.send(json.dumps(response_create))
                    print(f"[RESPONSE] ✅ Explicitly triggered response.create for user input: '{transcription}'")
                    logger.info("Explicitly triggered response.create for transcription: %s", transcription)
                    self._transcription_pending_response = False
                except Exception as e:
                    logger.error("Error explicitly triggering response: %s", e)
                    print(f"[RESPONSE] ✗ Error triggering response: {e}")
            elif not self._transcription_pending_response or self._pending_response:
                # Response was already created automatically, no action needed
                logger.debug("Response was auto-generated (pending=%s, has_response=%s)", 
                           self._transcription_pending_response, self._pending_response)
        except asyncio.CancelledError:
            # Task was cancelled because response was created, this is expected
            logger.debug("Response timeout task cancelled (response was created automatically)")
        except Exception as e:
            logger.error("Error in response timeout handler: %s", e)

    async def _check_and_handle_termination(self, user_text: str) -> None:
        """Check if user wants to end call and handle termination"""
        if not user_text or not user_text.strip():
            return
        
        # Skip if termination is already in progress
        if self._termination_in_progress:
            print(f"[TERMINATION] Already in progress, skipping check for: '{user_text}'")
            logger.debug("[TERMINATION] Already in progress, skipping")
            return
        
        try:
            from .termination_agent import detect_call_termination, generate_termination_response
            
            # Get language for termination response
            lead = getattr(self.call, "lead", None)
            language = _normalize_language(getattr(lead, "preferred_language", "en")) if lead else "en"
            
            # Check minimum conversation length before allowing termination
            conversation_duration = time.time() - self._conversation_start_time if self._conversation_start_time else 0
            if conversation_duration < self._termination_min_length:
                print(f"[TERMINATION] Conversation too short ({conversation_duration:.1f}s < {self._termination_min_length}s), skipping termination check")
                logger.debug("[TERMINATION] Conversation too short, skipping termination check")
                return
            
            # Check termination
            termination_detected = detect_call_termination(user_text)
            print(f"[TERMINATION CHECK] Text: '{user_text}' -> Detected: {termination_detected}")
            logger.info(f"[TERMINATION CHECK] Checking '{user_text}' -> {termination_detected}")
            
            if termination_detected:
                self._termination_in_progress = True  # Set flag to prevent multiple attempts
                print(f"\n{'='*80}")
                print(f"[TERMINATION] ✓ User wants to end call: '{user_text}'")
                print(f"{'='*80}\n")
                logger.info(f"[TERMINATION] Detected termination request: '{user_text}'")
                
                # Generate termination response
                termination_result = generate_termination_response(
                    user_text,
                    self.call.product_context,
                    language
                )
                termination_response = termination_result.get('response', 'Thank you for your time. Have a great day!')
                
                print(f"[TERMINATION] Termination response: '{termination_response}'")
                logger.info(f"[TERMINATION] Termination response: {termination_response}")
                
                # Send termination response using response.create to ensure it's spoken
                try:
                    # Send the termination response as a response.create to make bot speak it
                    termination_response_event = {
                        "type": "response.create",
                        "response": {
                            "modalities": ["text", "audio"],
                            "input": termination_response,
                        },
                    }
                    await self.openai_ws.send(json.dumps(termination_response_event))
                    print(f"[TERMINATION] Sent termination response.create event")
                    logger.info(f"[TERMINATION] Sent termination response.create event")
                    
                    # Wait for response to be spoken, then close
                    await asyncio.sleep(5)  # Give time for response to be spoken
                    
                    # End the call gracefully
                    print(f"[TERMINATION] Closing call after termination response...")
                    await self._end_call_gracefully()
                except Exception as e:
                    logger.error(f"Error sending termination response: {e}")
                    print(f"[TERMINATION] Error: {e}, closing call anyway...")
                    await self._end_call_gracefully()
        except Exception as e:
            logger.warning(f"Error checking termination: {e}")
            print(f"[TERMINATION] Error in termination check: {e}")
    
    async def _end_call_gracefully(self) -> None:
        """End the call gracefully"""
        try:
            print(f"[TERMINATION] Ending call {self.call_id} gracefully...")
            logger.info(f"[TERMINATION] Ending call {self.call_id} gracefully")
            
            # Mark as closed to stop processing
            self._closed = True
            
            # Update call status
            if self.call:
                try:
                    self.call.status = 'completed'
                    self.call.save()
                    print(f"[TERMINATION] Call status updated to 'completed'")
                except Exception as e:
                    logger.warning(f"Error updating call status: {e}")
            
            # Close websockets
            try:
                if self.openai_ws and not self.openai_ws.closed:
                    await self.openai_ws.close()
                    print(f"[TERMINATION] OpenAI websocket closed")
            except Exception as e:
                logger.warning(f"Error closing OpenAI websocket: {e}")
            
            try:
                if self.websocket.application_state != WebSocketState.DISCONNECTED:
                    await self.websocket.close()
                    print(f"[TERMINATION] Twilio websocket closed")
            except Exception as e:
                logger.warning(f"Error closing Twilio websocket: {e}")
            
            print(f"[TERMINATION] ✓ Call {self.call_id} ended successfully")
            logger.info(f"[TERMINATION] Call {self.call_id} ended successfully")
        except Exception as e:
            logger.error(f"Error ending call gracefully: {e}")
            print(f"[TERMINATION] ✗ Error ending call: {e}")
    
    async def _fallback_to_non_realtime(self) -> None:
        """Fallback to non-realtime mode when realtime fails"""
        logger.info("Falling back to non-realtime mode for call %s", self.call_id)
        try:
            # Close OpenAI connection
            if self.openai_ws and not self.openai_ws.closed:
                try:
                    await self.openai_ws.close()
                except Exception:
                    pass
            
            # Update call to disable realtime mode
            if self.call:
                # Mark that realtime failed, so webhook will use non-realtime path
                # We can't directly switch modes here, but we can close the websocket
                # and let Twilio retry with non-realtime TwiML
                logger.info("Closing websocket to trigger non-realtime fallback")
            
            # Close the websocket - Twilio will retry with non-realtime TwiML
            if self.websocket.application_state != WebSocketState.DISCONNECTED:
                await self.websocket.close(code=1000, reason="Realtime mode failed, falling back to non-realtime")
        except Exception as e:
            logger.error("Error in fallback to non-realtime: %s", e)

    async def _shutdown(self) -> None:
        if self._closed:
            return
        self._closed = True
        
        # Cancel any pending response timeout tasks
        if self._response_timeout_task:
            try:
                self._response_timeout_task.cancel()
                await self._response_timeout_task
            except asyncio.CancelledError:
                pass
            except Exception:  # pylint: disable=broad-except
                logger.debug("Error cancelling response timeout task", exc_info=True)
        
        # Stop local audio handler if active
        if self._local_audio_handler:
            try:
                self._local_audio_handler.stop()
            except Exception:  # pylint: disable=broad-except
                logger.debug("Error stopping local audio handler", exc_info=True)
        
        try:
            if self.openai_ws and not self.openai_ws.closed:
                await self.openai_ws.close()
        except Exception:  # pylint: disable=broad-except
            logger.debug("Error closing OpenAI websocket", exc_info=True)
        try:
            if self.websocket.application_state != WebSocketState.DISCONNECTED:
                await self.websocket.close()
        except Exception:  # pylint: disable=broad-except
            logger.debug("Error closing Twilio websocket", exc_info=True)


async def realtime_call_websocket(websocket: WebSocket):
    """Starlette WebSocket handler for Twilio Media Streams."""
    try:
        # Extract call_id from path parameters
        # In Starlette, path_params is a dict-like object
        call_id = websocket.path_params.get("call_id") if hasattr(websocket, "path_params") else None
        
        # Fallback: extract from URL path if path_params not available
        if not call_id:
            path = websocket.url.path
            # Extract call_id from path like /api/calls/realtime/{call_id}/
            parts = path.strip("/").split("/")
            if len(parts) >= 4 and parts[-2] == "realtime":
                call_id = parts[-1]
        
        if not call_id:
            logger.error("Could not extract call_id from WebSocket path: %s", websocket.url.path)
            await websocket.close(code=1008, reason="Missing call_id in path")
            return
        
        await websocket.accept() # Accept the connection first
        logger.info("WebSocket connection accepted for call_id: %s", call_id)
        session = RealtimeCallSession(websocket, call_id)
        await session.start()
    except Exception as exc:
        logger.exception("Error in realtime_call_websocket: %s", exc)
        try:
            await websocket.close(code=1011, reason="Internal server error")
        except Exception:
            pass



