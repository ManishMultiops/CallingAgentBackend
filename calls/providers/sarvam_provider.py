import asyncio
import base64
import json
import logging
import aiohttp
import time
import wave
import io
from .base import BaseCallProvider
from django.conf import settings
from openai import AsyncOpenAI
from ..realtime_utils import build_session_instructions, _normalize_language, get_standard_tools, format_tools_for_chat

logger = logging.getLogger(__name__)

class SarvamProvider(BaseCallProvider):
    """
    Provider for Sarvam AI (ASR/TTS) + GPT-4o-mini.
    Optimized for Indian accents and languages (Hindi, etc.).
    """
    
    def __init__(self, session):
        super().__init__(session)
        self.api_key = session.bot_settings.sarvam_api_key or getattr(settings, "SARVAM_API_KEY", "")
        self.openai_key = session.bot_settings.openai_api_key or getattr(settings, "OPENAI_API_KEY", "")
        self.openai_client = AsyncOpenAI(api_key=self.openai_key)
        
        self.event_queue = asyncio.Queue()
        self._audio_buffer = bytearray()
        self._interrupt_event = asyncio.Event()
        self._is_processing = False
        self.sample_rate = 16000
        self.output_sample_rate = 16000

    def _wrap_wav(self, audio_data: bytes) -> bytes:
        """Wrap raw PCM data in a WAV container."""
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)  # 16-bit PCM
            wav_file.setframerate(self.sample_rate)
            wav_file.writeframes(audio_data)
        return buffer.getvalue()

    async def connect(self) -> bool:
        """Verify Sarvam configuration."""
        if not self.api_key:
            logger.error("✗ Sarvam API key missing")
            return False
        logger.info("✓ Sarvam AI Provider initialized")
        return True

    async def send_audio(self, audio_bytes: bytes) -> None:
        """Buffer audio and process STT when enough audio is collected."""
        self._audio_buffer.extend(audio_bytes)
        
        # Buffer at least 1.5 seconds of audio before sending to Sarvam REST STT
        # to ensure there's enough context for accurate transcription.
        # 1.5s * 16000 samples/s * 2 bytes/sample = 48000 bytes
        if len(self._audio_buffer) >= 48000:
            asyncio.create_task(self._process_stt())

    async def _process_stt(self):
        """Send buffered audio to Sarvam STT REST API."""
        if not self._audio_buffer:
            return
            
        audio_data = bytes(self._audio_buffer)
        self._audio_buffer.clear()
        
        try:
            url = "https://api.sarvam.ai/speech-to-text"
            headers = {"api-subscription-key": self.api_key}
            
            # Form data for Sarvam STT
            # Sarvam STT requires a valid WAV file with header
            wav_data = self._wrap_wav(audio_data)
            
            data = aiohttp.FormData()
            data.add_field('file', wav_data, filename='input.wav', content_type='audio/wav')
            data.add_field('model', 'saaras:v3')
            
            async with aiohttp.ClientSession() as http_session:
                async with http_session.post(url, headers=headers, data=data) as resp:
                    if resp.status == 200:
                        result = await resp.json()
                        transcript = result.get("transcript", "").strip()
                        if transcript:
                            logger.info("Sarvam STT: %s", transcript)
                            await self.event_queue.put({
                                "type": "conversation.item.input_audio_transcription.completed",
                                "transcript": transcript
                            })
                            await self._generate_response(transcript)
                    else:
                        logger.error("Sarvam STT Error: %d - %s", resp.status, await resp.text())
        except Exception as e:
            logger.error("Error in Sarvam STT processing: %s", e)

    async def _generate_response(self, text: str):
        """Chain STT -> LLM -> TTS with tool support."""
        self._interrupt_event.clear()
        try:
            instructions = await build_session_instructions(self.session.call)
            tools = format_tools_for_chat(get_standard_tools())
            
            # Determine language for TTS
            lead = getattr(self.session.call, "lead", None)
            pref_lang = _normalize_language(getattr(lead, "preferred_language", "en"))
            # Sarvam TTS language mapping (hi-IN, en-IN, etc.)
            sarvam_lang = "hi-IN" if pref_lang == "hi" else "en-IN"
            
            if text:
                self.message_history.append({"role": "user", "content": text})
            
            response = await self.openai_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": instructions}
                ] + self.message_history[-10:], # Keep last 10 messages for context
                tools=tools,
                tool_choice="auto",
                max_tokens=250
            )
            
            message = response.choices[0].message
            await self.event_queue.put({"type": "response.created", "response": {"id": f"sarvam_{int(time.time())}"}})

            # 1. Handle Tool Calls
            if message.tool_calls:
                for tool_call in message.tool_calls:
                    if self._interrupt_event.is_set():
                        break
                    
                    # Emit events that RealtimeCallSession expects (same as Deepgram/OpenAI)
                    await self.event_queue.put({
                        "type": "response.output_item.added",
                        "item": {
                            "type": "function_call",
                            "call_id": tool_call.id,
                            "name": tool_call.function.name
                        }
                    })
                    await self.event_queue.put({
                        "type": "response.function_call_arguments.done",
                        "call_id": tool_call.id,
                        "arguments": tool_call.function.arguments
                    })
                
                # Add the assistant's tool call message to history
                self.message_history.append(message.model_dump(exclude_none=True))
                return

            # 2. Handle Normal Response
            llm_text = message.content
            if llm_text and not self._interrupt_event.is_set():
                logger.info("Sarvam LLM: %s", llm_text)
                self.message_history.append({"role": "assistant", "content": llm_text})
                await self._synthesize_tts(llm_text, sarvam_lang)
            
            await self.event_queue.put({"type": "response.done"})
        except Exception as e:
            logger.error("Error in Sarvam LLM loop: %s", e)

    async def _synthesize_tts(self, text: str, lang_code: str):
        """Use Sarvam Bulbul:v1 for high-quality Indian voice synthesis."""
        try:
            url = "https://api.sarvam.ai/text-to-speech"
            headers = {
                "api-subscription-key": self.api_key,
                "Content-Type": "application/json"
            }
            # Bulbul:v1 supports Meera (Female) and other voices
            payload = {
                "inputs": [text],
                "target_language_code": lang_code,
                "speaker": "ritu",
                "model": "bulbul:v3",
                "speech_sample_rate": self.sample_rate,
                "enable_preprocessing": True
            }
            
            async with aiohttp.ClientSession() as http_session:
                async with http_session.post(url, headers=headers, json=payload) as resp:
                    if resp.status == 200:
                        result = await resp.json()
                        audios = result.get("audios", [])
                        if audios:
                            # Sarvam returns base64 string directly
                            await self.event_queue.put({
                                "type": "response.audio.delta",
                                "delta": audios[0]
                            })
                    else:
                        logger.error("Sarvam TTS Error: %d - %s", resp.status, await resp.text())
        except Exception as e:
            logger.error("Sarvam TTS synthesis failed: %s", e)

    async def send_text(self, text: str, role: str = "user") -> None:
        """Process direct text input."""
        if role == "assistant":
            # This is typically a greeting
            self.message_history.append({"role": "assistant", "content": text})
            # Determine language for TTS
            lead = getattr(self.session.call, "lead", None)
            pref_lang = _normalize_language(getattr(lead, "preferred_language", "en"))
            sarvam_lang = "hi-IN" if pref_lang == "hi" else "en-IN"
            await self._synthesize_tts(text, sarvam_lang)
        else:
            await self._generate_response(text)

    async def interrupt(self) -> None:
        """Stop current output."""
        self._interrupt_event.set()
        await self.event_queue.put({"type": "response.cancelled"})

    async def listen(self):
        """Standardized event iterator."""
        while True:
            event = await self.event_queue.get()
            yield event

    async def send_tool_output(self, call_id: str, content: str) -> None:
        """Handle tool output and trigger verbal confirmation."""
        logger.info("Sarvam Tool Output (%s): %s", call_id, content)
        self.message_history.append({
            "role": "tool",
            "tool_call_id": call_id,
            "content": content
        })
        # Trigger LLM to generate a verbal confirmation
        await self._generate_response("") # Empty string since user didn't speak

    async def trigger_response(self) -> None:
        """Sarvam typically auto-responds to STT transcription completion."""
        pass

    async def commit_audio(self) -> None:
        """Sarvam handles audio commit via buffer threshold."""
        pass

    async def close(self) -> None:
        """Cleanup."""
        self._audio_buffer.clear()
        logger.info("Sarvam Provider connection closed")
