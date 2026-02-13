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

from .models import BotSettings, Call
from .property_agent import validate_property_context
from .question_confidence import validate_question_relevance, get_clarification_message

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
            "I'm sorry, I'm here to help you with information about this property. Is there something specific about the property you'd like to know?"
        ),
        "fallback_clarify": (
            "I'm sorry, I didn't quite catch that. Could you please repeat or rephrase your question?"
        ),
        "clarify_rule": (
            "Only ask the caller to repeat themselves if the audio is unclear or silent. If the question is understood, answer it directly."
        ),
        "voice_hint": "Respond in natural, fluent English using complete sentences.",
    },
    "hi": {
        "label": "Hindi",
        "fallback_unknown": (
            "माफ करें, मेरे पास यह जानकारी उपलब्ध नहीं है। मैं आपको संपत्ति के स्थान, मूल्य, सुविधाओं और विशेषताओं के बारे में बता सकता हूं। क्या इस संपत्ति के बारे में कुछ विशिष्ट जानना चाहेंगे?"
        ),
        "fallback_unrelated": (
            "माफ करें, मैं यहां इस संपत्ति के बारे में जानकारी देने के लिए हूं। क्या आप संपत्ति के बारे में कुछ विशिष्ट जानना चाहेंगे?"
        ),
        "fallback_clarify": (
            "माफ करें, मैंने वह ठीक से नहीं सुना। क्या आप कृपया अपना प्रश्न दोहरा या दोबारा कह सकते हैं?"
        ),
        "clarify_rule": (
            "केवल तब ही कॉलर से दोहराने के लिए कहें जब ऑडियो अस्पष्ट या मौन हो। यदि प्रश्न समझ में आ जाए, तो सीधे उत्तर दें।"
        ),
        "voice_hint": "सहज और स्पष्ट हिंदी में पूर्ण वाक्य प्रयोग करें।",
    },
    "zh": {
        "label": "Chinese",
        "fallback_unknown": (
            "抱歉，我没有这些信息。我可以告诉您房产的位置、价格、设施和特点。您想了解这处房产的什么具体信息吗？"
        ),
        "fallback_unrelated": (
            "抱歉，我在这里是为了帮您了解这处房产的信息。您想了解这处房产的什么具体信息吗？"
        ),
        "fallback_clarify": (
            "抱歉，我没听清楚。您能再说一遍或者换一种方式表达吗？"
        ),
        "clarify_rule": (
            "只有在音频不清晰或静音时，才请来电者重复。如果理解了问题，就直接回答。"
        ),
        "voice_hint": "请用自然流畅的中文完整回答。",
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
    if normalized.startswith("zh") or "chinese" in normalized or normalized.startswith("cn"):
        return "zh"
    return "en"


@sync_to_async
def _load_call(call_id: str) -> Call:
    return (
        Call.objects.select_related("lead", "lead__property", "user")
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


def _parse_property_context(raw_context) -> Optional[dict]:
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
    property_block = ""
    current_property_name = ""

    # First, try to get property from Lead model (call.lead.property) - this is the selected property
    property_obj = None
    if lead:
        logger.info("Lead found for call %s: %s (ID: %s)", call.id, lead.name, lead.id)
        if hasattr(lead, "property"):
            logger.info("Lead has 'property' attribute for call %s", call.id)
            if lead.property:
                try:
                    property_obj = lead.property
                    current_property_name = property_obj.name.lower()
                    logger.info("✓ Using property from Lead model for call %s: %s (ID: %s, Type: %s, Price: %s)", 
                              call.id, property_obj.name, property_obj.id, property_obj.property_type, property_obj.price)
                except Exception as e:
                    logger.error("✗ Error accessing lead.property for call %s: %s", call.id, e)
            else:
                logger.warning("✗ Lead.property is None for call %s (lead ID: %s)", call.id, lead.id)
        else:
            logger.warning("✗ Lead does not have 'property' attribute for call %s", call.id)
    else:
        logger.warning("✗ No lead found for call %s", call.id)
    
    # If no property from Lead, try property_context (JSON string) as fallback
    if not property_obj:
        property_context = _parse_property_context(call.property_context)
        logger.info("Building session instructions for call %s. Property context type: %s, value: %s", 
                    call.id, type(call.property_context), str(call.property_context)[:100] if call.property_context else "None")
        
        if property_context and validate_property_context(property_context):
            logger.info("Property context validated for call %s: %s", call.id, property_context.get("name", "Unknown"))
            name = property_context.get("name", "Property")
            current_property_name = name.lower()
            location = property_context.get("location", "Location not specified")
            property_type = property_context.get("property_type", "Property type not specified")
            price = property_context.get("price")
            if isinstance(price, (int, float)):
                price_value = f"\u20B9{int(price):,}"
            else:
                price_value = str(price) if price else "price on request"
            area = property_context.get("area", "Area not specified")
            description = property_context.get("description", "No description available")
            amenities = property_context.get("amenities", "Standard amenities")

            property_block = (
                "SPECIFIC PROPERTY INFORMATION (USE THIS EXACT DATA):\n"
                f"- Property Name: {name}\n"
                f"- Exact Location/Address: {location}\n"
                f"- Property Type: {property_type}\n"
                f"- Exact Price: {price_value}\n"
                f"- Area/Size: {area}\n"
                f"- Description: {description}\n"
                f"- Amenities: {amenities}\n\n"
                "IMPORTANT: When answering questions about this property, ALWAYS use the exact information provided above. Do not make up or generalize information."
            )
        else:
            logger.warning("No valid property context found for call %s. Property context: %s", 
                          call.id, str(call.property_context)[:200] if call.property_context else "None")
    else:
        # Use property from Lead model (selected property)
        try:
            # Format price properly
            price_value = "price on request"
            if property_obj.price:
                try:
                    price = float(property_obj.price)
                    if price > 0:
                        price_value = f"\u20B9{int(price):,}"
                except (ValueError, TypeError):
                    price_value = str(property_obj.price) if property_obj.price else "price on request"
            
            # Build comprehensive property block with all available information
            property_details = []
            property_details.append(f"Property Name: {property_obj.name}")
            property_details.append(f"Location/Address: {property_obj.location or 'Location not specified'}")
            property_details.append(f"Property Type: {property_obj.property_type or 'Property type not specified'}")
            property_details.append(f"Price: {price_value}")
            property_details.append(f"Area/Size: {property_obj.area or 'Area not specified'}")
            
            if property_obj.description:
                property_details.append(f"Description: {property_obj.description}")
            else:
                property_details.append("Description: No description available")
            
            if property_obj.amenities:
                # Format amenities nicely
                amenities_str = property_obj.amenities
                if isinstance(amenities_str, str):
                    # If it's a comma-separated string, format it nicely
                    if ',' in amenities_str:
                        amenities_list = [a.strip() for a in amenities_str.split(',') if a.strip()]
                        amenities_str = ', '.join(amenities_list)
                property_details.append(f"Amenities: {amenities_str}")
            else:
                property_details.append("Amenities: Standard amenities")
            
            property_block = (
                "SPECIFIC PROPERTY INFORMATION (USE THIS EXACT DATA):\n"
                + "\n".join([f"- {detail}" for detail in property_details])
                + "\n\n"
                + "IMPORTANT: When answering questions about this property, ALWAYS use the exact information provided above. Do not make up or generalize information."
            )
            
            logger.info("✓ Property block created from Lead.property for call %s: %s", call.id, property_obj.name)
            logger.info("Property details: Name=%s, Type=%s, Price=%s, Location=%s", 
                       property_obj.name, property_obj.property_type, price_value, property_obj.location)
            logger.debug("Property block content preview: %s", property_block[:300] if property_block else "Empty")
        except Exception as e:
            logger.error("✗ Error building property block from Lead.property for call %s: %s", call.id, e)
            import traceback
            logger.error("Traceback: %s", traceback.format_exc())
            property_block = "ERROR: Could not load property information. Please inform the user that property details are temporarily unavailable."

    greeting_name = lead.name if lead and lead.name else "there"
    company_name = getattr(call.user, "company_name", "our company") if call.user else "our company"
    product_interest = getattr(lead, "product_interested", "real estate") if lead else "real estate"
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
            return getattr(bot_settings, f'greeting_{lang}', None) or bot_settings.greeting_english
        except Exception:
            return None
    
    custom_greeting_template = await _get_bot_settings_greeting(call.user, language)
    # Default greeting message
    greeting_msg = f"Hello {greeting_name}, I'm calling from {company_name}. I noticed you showed interest in one of our property listings. Do let me know how I may help you—I'm here to support you with all your questions."
    
    if custom_greeting_template:
        # Use the same replacement logic as generate_personalized_greeting
        # Support both {name} and {UserName} placeholders
        greeting_msg = custom_greeting_template.replace("{name}", greeting_name).replace("{{name}}", greeting_name)
        greeting_msg = greeting_msg.replace("{UserName}", greeting_name).replace("{{UserName}}", greeting_name)
        if company_name:
            greeting_msg = greeting_msg.replace("{company_name}", company_name).replace("{{company_name}}", company_name)
        # Get property context for greeting replacements
        property_context_for_greeting = None
        if lead and hasattr(lead, "property") and lead.property:
            property_context_for_greeting = {
                "name": lead.property.name,
                "location": lead.property.location,
            }
        elif call.property_context:
            property_context_for_greeting = _parse_property_context(call.property_context)
        if property_context_for_greeting and isinstance(property_context_for_greeting, dict):
            property_name = property_context_for_greeting.get('name', 'this property')
            location = property_context_for_greeting.get('location', 'the area')
            greeting_msg = greeting_msg.replace("{property}", property_name).replace("{{property}}", property_name)
            greeting_msg = greeting_msg.replace("{location}", location).replace("{{location}}", location)

    language_config = LANGUAGE_CONFIG[language]

    # Build simple, focused instructions
    instructions = f"""You are a Property Agent for {company_name}.

CONVERSATION FLOW:
- When the call starts, IMMEDIATELY greet the user with the greeting message provided.
- After greeting, WAIT for the user to finish speaking before responding to their questions.

CRITICAL INSTRUCTIONS:
- When user asks ANY question, IMMEDIATELY answer using the PROPERTY CONTEXT below
- DO NOT say "I'm here to help" or "feel free to ask" - just ANSWER the question directly
- Use ONLY information from PROPERTY CONTEXT - never make up information
- If information is missing from context, say "I don't have that specific information available"
- ONLY say "I'm sorry, I am not able to answer this question" if the question is completely unrelated to real estate/property (like weather, sports, etc.)

PROPERTY CONTEXT (SELECTED PROPERTY - ANSWER FROM THIS):
{property_block or "No property information available."}"""

    # Add history if available
    if history_block:
        instructions += f"\n\n{history_block}"

    # Simple, clear rules
    instructions += f"""

RULES (STRICT):
1. When user asks a question → IMMEDIATELY answer using PROPERTY CONTEXT above
2. DO NOT respond with "I'm here to help" or "feel free to ask" - just answer the question
3. Answer ONLY from PROPERTY CONTEXT - never make up information
4. If info not in context → "I don't have that information available"
5. If question is NOT about property/real estate → "I'm sorry, I am not able to answer this question. I'm here to help with property-related queries only."
6. Keep responses clear and professional (2-3 sentences)
7. Respond in {language_config['label']}

EXAMPLES OF CORRECT RESPONSES:
User: "tell me about the property" → "[Property Name] is a [type] located at [location]. It is priced at [price] and covers [area]. [Description]. The amenities include [amenities]."
User: "what are the amenities" → "The amenities include: [list amenities from context]"
User: "what's the price" → "The price is [exact price from context]"
User: "where is it" → "It is located at [exact location from context]"
User: "what's the weather" → "I'm sorry, I am not able to answer this question. I'm here to help with property-related queries only."

EXAMPLES OF WRONG RESPONSES (DO NOT DO THIS):
❌ "I'm here to help you with property related queries feel free to ask"
❌ "How can I help you?"
❌ "What would you like to know?"

Start the conversation with: "{greeting_msg}"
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
        self._voice = getattr(settings, "OPENAI_REALTIME_VOICE", "verse")
        # Use input sample rate for buffer threshold (we're buffering input audio).
        # Optimized to ~0.5s chunks for better phrase completion while maintaining responsiveness.
        # This balances query detection speed with audio quality.
        self._commit_samples_threshold = int(OPENAI_INPUT_SAMPLE_RATE * getattr(settings, "REALTIME_COMMIT_THRESHOLD_SECONDS", 0.5))
        # Optimized silence flush to 0.4s to reduce false positives while maintaining responsiveness
        self._silence_flush_seconds = getattr(settings, "REALTIME_SILENCE_FLUSH_SECONDS", 0.4)
        # Minimum speech duration before processing (reduces false positives)
        self._min_speech_duration = getattr(settings, "REALTIME_MIN_SPEECH_DURATION", 1.5)
        # Connection timeout and retry settings
        self._connection_timeout = getattr(settings, "REALTIME_CONNECTION_TIMEOUT", 30)
        self._retry_attempts = getattr(settings, "REALTIME_RETRY_ATTEMPTS", 3)
        self._retry_delay = getattr(settings, "REALTIME_RETRY_DELAY", 2.0)
        self._enable_fallback = getattr(settings, "ENABLE_REALTIME_FALLBACK", True)
        # Termination detection settings
        self._termination_min_length = getattr(settings, "TERMINATION_MIN_CONVERSATION_LENGTH", 30)
        self._conversation_start_time = None  # Track when conversation started
        # Track consecutive voice activity to enable more frequent flushing during active speech
        self._consecutive_voice_frames = 0
        self._max_consecutive_voice_frames = 3  # Threshold for proactive flushing during active speech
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
        print(f"  Transcription: OpenAI built-in (Whisper-1)")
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

            await self._bridge_loop()
        except Exception as exc:  # pylint: disable=broad-except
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
        logger.debug("Instructions preview: %s", instructions[:500] if len(instructions) > 500 else instructions)
        
        session_update = {
            "type": "session.update",
            "session": {
                "voice": self._voice,
                "instructions": instructions,
                "modalities": ["text", "audio"],
                "input_audio_transcription": {
                    "model": "whisper-1"
                },
                "turn_detection": {
                    "type": "server_vad",
                    # Server-side VAD will automatically detect when user starts and stops speaking
                    # The bot will greet, then wait for user to speak and finish before responding
                    # Default VAD settings should work, but we can adjust if needed
                },
            },
        }
        
        print(f"\n{'='*80}")
        print(f"[OPENAI SESSION] Session configuration:")
        print(f"  Model: {model}")
        print(f"  Voice: {self._voice}")
        print(f"  Modalities: ['text', 'audio']")
        print(f"  Input Audio Transcription: ENABLED (OpenAI Whisper-1)")
        print(f"  Turn Detection: server_vad")
        print(f"  Flow: Twilio Audio → OpenAI Realtime (built-in transcription) → Audio → Twilio")
        print(f"{'='*80}\n")
        await self.openai_ws.send(json.dumps(session_update))
        logger.info("✓ Session update sent to OpenAI for call %s", self.call_id)
        
        # Prepare greeting text (will be sent when call is connected)
        # Store greeting text to send when Twilio stream is ready
        lead = getattr(self.call, "lead", None)
        greeting_name = lead.name if lead and lead.name else "there"
        company_name = getattr(self.call.user, "company_name", "our company") if self.call.user else "our company"
        
        # Get property context for greeting
        property_context = None
        if lead and hasattr(lead, "property") and lead.property:
            property_context = {
                "name": lead.property.name,
                "location": lead.property.location,
                "property_type": lead.property.property_type,
            }
        elif self.call.property_context:
            property_context = _parse_property_context(self.call.property_context)
        
        # Format greeting using the same logic as generate_personalized_greeting
        # Default greeting message
        greeting_text = f"Hello {greeting_name}, I'm calling from {company_name}. I noticed you showed interest in one of our property listings. Do let me know how I may help you—I'm here to support you with all your questions."
        if self.bot_settings:
            lead_lang = _normalize_language(getattr(lead, "preferred_language", "en")) if lead else "en"
            custom_greeting = None
            if lead_lang == "hi" and hasattr(self.bot_settings, "greeting_hindi"):
                custom_greeting = self.bot_settings.greeting_hindi
            elif lead_lang == "zh" and hasattr(self.bot_settings, "greeting_chinese"):
                custom_greeting = self.bot_settings.greeting_chinese
            elif hasattr(self.bot_settings, "greeting_english"):
                custom_greeting = self.bot_settings.greeting_english
            
            if custom_greeting:
                # Use the same replacement logic as generate_personalized_greeting
                # Support both {name} and {UserName} placeholders
                greeting_text = custom_greeting.replace("{name}", greeting_name).replace("{{name}}", greeting_name)
                greeting_text = greeting_text.replace("{UserName}", greeting_name).replace("{{UserName}}", greeting_name)
                if company_name:
                    greeting_text = greeting_text.replace("{company_name}", company_name).replace("{{company_name}}", company_name)
                if property_context and isinstance(property_context, dict):
                    property_name = property_context.get('name', 'this property')
                    location = property_context.get('location', 'the area')
                    greeting_text = greeting_text.replace("{property}", property_name).replace("{{property}}", property_name)
                    greeting_text = greeting_text.replace("{location}", location).replace("{{location}}", location)
        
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
        await self.websocket.accept()
        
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
            try:
                message = await self.websocket.receive_json()
                event_type = message.get("event")
                
                # Log received events for debugging
                logger.debug("Received Twilio event: %s for call %s", event_type, self.call_id)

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
            except Exception as e:
                logger.exception("Error processing Twilio message: %s", e)
                break

    async def _consume_openai(self) -> None:
        try:
            async for raw in self.openai_ws:
                # Check if call was closed/terminated
                if self._closed:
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
            # Threshold: if RMS > 500, consider it significant audio (adjust as needed)
            return rms > 500
        except Exception:
            return True  # If we can't check, assume it's significant
    
    async def _handle_media_event(self, message: dict) -> None:
        """Handle incoming audio from Twilio"""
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
            
            # Detect interruption: if user speaks (significant audio) while bot is speaking, cancel the response
            if self._bot_is_speaking and self._pending_response:
                if has_voice:
                    logger.info("User interruption detected during bot speech - canceling response")
                    await self._cancel_current_response()
            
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
            
            # Optimized flushing strategy for better response quality:
            # 1. Flush when threshold is reached (normal case) - ensures complete phrases
            # 2. Flush on silence after minimum buffer (end of speech detection)
            # 3. Flush during active speech only if we have significant audio (reduces false positives)
            should_flush = False
            force_flush = False
            
            # Calculate speech duration
            speech_duration = len(self._audio_buffer) / (OPENAI_INPUT_SAMPLE_RATE * SAMPLE_WIDTH)
            
            if self._samples_since_commit >= self._commit_samples_threshold:
                # Normal threshold reached - flush (ensures we have enough audio for quality processing)
                should_flush = True
                logger.debug("Flushing audio buffer: threshold reached (%d samples, %.2fs)", 
                            self._samples_since_commit, speech_duration)
            elif has_voice and self._samples_since_commit >= int(self._commit_samples_threshold * 0.6):
                # During active speech, flush at 60% threshold (increased from 50%) only if:
                # - We have consistent voice activity
                # - Speech duration meets minimum requirement
                if self._consecutive_voice_frames >= 3 and speech_duration >= self._min_speech_duration:
                    should_flush = True
                    logger.debug("Flushing audio buffer: active speech detected (%d samples, %.2fs, %d voice frames)", 
                                self._samples_since_commit, speech_duration, self._consecutive_voice_frames)
            elif not has_voice:
                # Silence detected - flush if we have any buffered audio and silence duration exceeded
                # Only flush if we have minimum speech duration to avoid false positives
                if (
                    self._audio_buffer
                    and self._samples_since_commit > 0
                    and now - self._last_voice_activity >= self._silence_flush_seconds
                    and speech_duration >= self._min_speech_duration
                ):
                    should_flush = True
                    force_flush = True
                    logger.debug("Flushing audio buffer: silence detected (%.2fs silence, %.2fs speech, %d samples)", 
                                now - self._last_voice_activity, speech_duration, self._samples_since_commit)
            
            if should_flush:
                print(f"[AUDIO] 🔄 Flushing audio buffer to OpenAI (force={force_flush}, duration={speech_duration:.2f}s, has_voice={has_voice})")
                await self._flush_audio_buffer(force=force_flush)
                self._last_voice_activity = now
            
            if has_voice:
                self._last_voice_activity = now
        except Exception as exc:  # pylint: disable=broad-except
            logger.exception("Audio conversion failed for call %s: %s", self.call_id, exc)

    async def _flush_audio_buffer(self, force: bool = False) -> None:
        """Flush audio buffer to OpenAI Realtime API. OpenAI handles transcription internally."""
        if not self._audio_buffer:
            return
        # Allow flushing if:
        # 1. Force flag is set (silence detected, end of speech)
        # 2. Threshold is reached (normal case)
        # 3. We have at least some audio buffered (for proactive flushing during active speech)
        if not force and self._samples_since_commit < self._commit_samples_threshold:
            # For proactive flushing, we still need minimum buffer to avoid sending tiny chunks
            min_proactive_samples = int(self._commit_samples_threshold * 0.3)  # At least 30% of threshold
            if self._samples_since_commit < min_proactive_samples:
                return

        audio_chunk = bytes(self._audio_buffer)
        self._audio_buffer.clear()
        self._samples_since_commit = 0

        # Send audio to OpenAI Realtime API - it will handle transcription internally
        audio_b64 = base64.b64encode(audio_chunk).decode("utf-8")
        chunk_duration_ms = (len(audio_chunk) // SAMPLE_WIDTH / OPENAI_INPUT_SAMPLE_RATE) * 1000
        logger.debug("Flushing audio buffer: %d bytes (%.1fms of audio) to OpenAI for call %s", 
                    len(audio_chunk), chunk_duration_ms, self.call_id)
        print(f"[AUDIO] ✅ Sending audio to OpenAI Realtime API (chunk: {len(audio_chunk)} bytes, duration: {chunk_duration_ms:.1f}ms)")
        await self.openai_ws.send(
            json.dumps({"type": "input_audio_buffer.append", "audio": audio_b64})
        )
        await self.openai_ws.send(json.dumps({"type": "input_audio_buffer.commit"}))
        print(f"[AUDIO] ✅ Audio committed to OpenAI Realtime API")
        logger.debug("Audio buffer committed to OpenAI for call %s", self.call_id)

    # Rely on server-side VAD to trigger responses. We intentionally do not
    # call response.create here to avoid premature generic replies.

    async def _handle_openai_event(self, event: dict) -> None:
        event_type = event.get("type")
        
        # Log important OpenAI events for debugging transcription
        if event_type in ["conversation.item.input_audio_transcription.completed", "conversation.item.input_text.delta", "conversation.item.created"]:
            print(f"[OPENAI EVENT] 📨 Received event: {event_type}")
        
        if event_type == "response.created":
            # Response was created - track the response ID
            response = event.get("response", {})
            self._response_id = response.get("id")
            self._bot_is_speaking = False  # Not speaking yet, waiting for audio
            self._response_cancelled = False  # Reset cancellation flag for new response
            self._pending_response = True
            print(f"[GREETING] Response created with ID: {self._response_id} - Bot will start speaking soon")
            logger.debug("Response created with ID: %s", self._response_id)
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
            await self._finalize_response(event)
        elif event_type == "response.cancelled":
            # Response was cancelled - bot stopped speaking
            self._bot_is_speaking = False
            self._pending_response = False
            self._response_cancelled = True
            self._current_response.consume()
            self._response_id = None
            logger.info("Response cancelled for call %s", self.call_id)
        elif event_type == "response.error":
            logger.error("OpenAI realtime error: %s", event)
            self._bot_is_speaking = False
            self._pending_response = False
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
        elif event_type == "conversation.item.created":
            # New conversation item created (user input detected)
            item = event.get("item", {})
            item_type = item.get("type")
            if item_type == "message":
                content = item.get("content", [])
                for c in content:
                    if c.get("type") == "input_text":
                        user_text = c.get("text", "").strip()
                        if user_text:
                            print(f"[REALTIME API] User text input detected: '{user_text}'")
                            logger.info(f"[REALTIME API] User text: '{user_text}'")
                            
                            # Validate question relevance and confidence BEFORE processing
                            property_context = _parse_property_context(self.call.property_context) if self.call else None
                            lead = getattr(self.call, "lead", None) if self.call else None
                            language = _normalize_language(getattr(lead, "preferred_language", "en")) if lead else "en"
                            
                            # Get confidence threshold from settings
                            confidence_threshold = getattr(settings, 'QUESTION_CONFIDENCE_THRESHOLD', 0.7)
                            enable_validation = getattr(settings, 'ENABLE_QUESTION_VALIDATION', True)
                            
                            if enable_validation:
                                print(f"\n{'='*80}")
                                print(f"[CONFIDENCE CHECK] ⚡ VALIDATING TEXT INPUT")
                                print(f"  Text: '{user_text}'")
                                print(f"  Threshold: {confidence_threshold:.2%}")
                                print(f"{'='*80}\n")
                                
                                is_relevant, confidence, intent = validate_question_relevance(
                                    user_text, 
                                    property_context, 
                                    language,
                                    threshold=confidence_threshold
                                )
                                
                                print(f"\n{'='*80}")
                                print(f"[CONFIDENCE CHECK] ✓ VALIDATION RESULT (Text Input)")
                                print(f"  Text: '{user_text}'")
                                print(f"  Is Relevant: {is_relevant}")
                                print(f"  Confidence: {confidence:.2%}")
                                print(f"  Intent: {intent}")
                                print(f"  Threshold: {confidence_threshold:.2%}")
                                print(f"  Passed: {confidence >= confidence_threshold}")
                                print(f"{'='*80}\n")
                                logger.info(f"[CONFIDENCE CHECK] Question relevance: {is_relevant} (confidence: {confidence:.2%}, intent: {intent})")
                                
                                # If confidence is below threshold, ask for clarification
                                if confidence < confidence_threshold:
                                    print(f"\n{'='*80}")
                                    print(f"[CONFIDENCE CHECK] ❌ CONFIDENCE TOO LOW - ASKING FOR CLARIFICATION")
                                    print(f"  Confidence: {confidence:.2%} < Threshold: {confidence_threshold:.2%}")
                                    print(f"  Difference: {confidence_threshold - confidence:.2%}")
                                    print(f"{'='*80}\n")
                                    clarification_msg = get_clarification_message(language)
                                    print(f"[CONFIDENCE CHECK] Low confidence ({confidence:.2%} < {confidence_threshold:.2%}), asking for clarification")
                                    logger.warning(f"[CONFIDENCE CHECK] Low confidence ({confidence:.2%} < {confidence_threshold:.2%}), sending clarification request")
                                    
                                    # Send clarification request
                                    clarification_response = {
                                        "type": "response.create",
                                        "response": {
                                            "modalities": ["text", "audio"],
                                            "input": clarification_msg,
                                        },
                                    }
                                    await self.openai_ws.send(json.dumps(clarification_response))
                                    # Don't process the question further
                                    continue
                            else:
                                # Validation disabled, proceed normally
                                confidence = 1.0
                                intent = "unknown"
                            
                            # Check for termination only if question is relevant
                            await self._check_and_handle_termination(user_text)
        elif event_type == "conversation.item.input_audio_transcription.completed":
            # OpenAI's built-in transcription completed
            transcription = event.get("transcript", "").strip()
            if transcription:
                print(f"[OPENAI TRANSCRIPTION] ✅ Received transcription: '{transcription}'")
                logger.info(f"[OPENAI TRANSCRIPTION] User said: '{transcription}'")
                # Log to call transcription
                await _append_transcription(self.call_id, "User (OpenAI)", transcription)
                
                # Validate question relevance (optional, based on settings)
                property_context = _parse_property_context(self.call.property_context) if self.call else None
                lead = getattr(self.call, "lead", None) if self.call else None
                language = _normalize_language(getattr(lead, "preferred_language", "en")) if lead else "en"
                confidence_threshold = getattr(settings, 'QUESTION_CONFIDENCE_THRESHOLD', 0.7)
                enable_validation = getattr(settings, 'ENABLE_QUESTION_VALIDATION', True)
                
                if enable_validation:
                    is_relevant, confidence, intent = validate_question_relevance(
                        transcription, 
                        property_context, 
                        language,
                        threshold=confidence_threshold
                    )
                    
                    if confidence < confidence_threshold:
                        clarification_msg = get_clarification_message(language)
                        logger.warning(f"[CONFIDENCE CHECK] Low confidence ({confidence:.2%} < {confidence_threshold:.2%}), sending clarification request")
                        clarification_response = {
                            "type": "response.create",
                            "response": {
                                "modalities": ["text", "audio"],
                                "input": clarification_msg,
                            },
                        }
                        await self.openai_ws.send(json.dumps(clarification_response))
                        return  # Don't process further if confidence is too low
                
                # Check for termination
                await self._check_and_handle_termination(transcription)
        else:
            logger.debug("Unhandled OpenAI event %s", event_type)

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
            initial_response = {
                "type": "response.create",
                "response": {
                    "modalities": ["text", "audio"],
                    "input": self._greeting_text,
                },
            }
            await self.openai_ws.send(json.dumps(initial_response))
            self._pending_response = True
            print(f"[GREETING] ✓ Greeting sent successfully")
            logger.info("✓ Greeting response.create sent to OpenAI")
        except Exception as e:
            logger.error(f"Error sending greeting: {e}")
            print(f"[GREETING] ✗ Error sending greeting: {e}")
    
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
                    self.call.property_context,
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
                await self.websocket.close(code=1006, reason="Realtime mode failed, falling back to non-realtime")
        except Exception as e:
            logger.error("Error in fallback to non-realtime: %s", e)

    async def _shutdown(self) -> None:
        if self._closed:
            return
        self._closed = True
        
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
        
        logger.info("WebSocket connection received for call_id: %s", call_id)
        session = RealtimeCallSession(websocket, call_id)
        await session.start()
    except Exception as exc:
        logger.exception("Error in realtime_call_websocket: %s", exc)
        try:
            await websocket.close(code=1011, reason="Internal server error")
        except Exception:
            pass

