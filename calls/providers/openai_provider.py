import asyncio
import base64
import json
import logging
from websockets.client import connect as ws_connect
from .base import BaseCallProvider
from django.conf import settings
from ..realtime_utils import build_session_instructions, LANGUAGE_CONFIG, _normalize_language, get_standard_tools

logger = logging.getLogger(__name__)

class OpenAIRealtimeProvider(BaseCallProvider):
    """Provider for OpenAI Realtime API."""
    
    def __init__(self, session):
        super().__init__(session)
        self.ws = None
        self.api_key = session.api_key
        self.voice = getattr(settings, "OPENAI_REALTIME_VOICE", "verse")

    async def connect(self) -> bool:
        """Connect to OpenAI Realtime API."""
        model = getattr(settings, "OPENAI_REALTIME_MODEL", "gpt-4o-realtime-preview-2024-12-17")
        url = f"wss://api.openai.com/v1/realtime?model={model}"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "OpenAI-Beta": "realtime=v1",
        }
        try:
            self.ws = await ws_connect(url, extra_headers=headers, ping_interval=None)
            logger.info("✓ Connected to OpenAI Realtime API")
            
            await self._update_session()
            return True
        except Exception as e:
            logger.error("✗ Failed to connect to OpenAI Realtime: %s", e)
            return False

    async def _update_session(self):
        """Send session.update to OpenAI with instructions and tools."""
        instructions = await build_session_instructions(self.session.call)
        
        # Determine voice based on language
        lead = getattr(self.session.call, "lead", None)
        language_code = "en"
        if lead and lead.preferred_language:
            language_code = _normalize_language(lead.preferred_language)
        
        selected_voice = LANGUAGE_CONFIG.get(language_code, {}).get("voice", self.voice)

        session_update = {
            "type": "session.update",
            "session": {
                "voice": selected_voice,
                "instructions": instructions,
                "modalities": ["text", "audio"],
                "turn_detection": {
                    "type": "server_vad",
                    "threshold": 0.6,
                    "prefix_padding_ms": 300,
                    "silence_duration_ms": 800,
                },
                "tools": get_standard_tools(),
                "tool_choice": "auto",
            },
        }
        await self.ws.send(json.dumps(session_update))


    async def send_audio(self, audio_bytes: bytes) -> None:
        if self.ws:
            audio_b64 = base64.b64encode(audio_bytes).decode("utf-8")
            await self.ws.send(json.dumps({
                "type": "input_audio_buffer.append",
                "audio": audio_b64
            }))

    async def send_text(self, text: str, role: str = "user") -> None:
        if self.ws:
            await self.ws.send(json.dumps({
                "type": "conversation.item.create",
                "item": {
                    "type": "message",
                    "role": role,
                    "content": [{"type": "input_text", "text": text}]
                }
            }))
            if role == "user":
                await self.ws.send(json.dumps({"type": "response.create"}))

    async def interrupt(self) -> None:
        if self.ws:
            await self.ws.send(json.dumps({"type": "response.cancel"}))

    async def listen(self):
        """Iterator for OpenAI messages."""
        if self.ws:
            async for message in self.ws:
                yield json.loads(message)

    async def send_tool_output(self, call_id: str, content: str) -> None:
        """Send tool output back to OpenAI to continue the conversation."""
        if self.ws and self.ws.open:
            tool_output_event = {
                "type": "conversation.item.create",
                "item": {
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": content,
                },
            }
            await self.ws.send(json.dumps(tool_output_event))
            await self.ws.send(json.dumps({"type": "response.create"}))

    async def trigger_response(self) -> None:
        """Explicitly trigger response generation."""
        if self.ws and self.ws.open:
            await self.ws.send(json.dumps({"type": "response.create"}))

    async def commit_audio(self) -> None:
        """Manual audio buffer commit."""
        if self.ws and self.ws.open:
            await self.ws.send(json.dumps({"type": "input_audio_buffer.commit"}))

    async def close(self) -> None:
        if self.ws:
            await self.ws.close()
            self.ws = None
