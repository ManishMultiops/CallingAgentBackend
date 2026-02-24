import asyncio
import base64
import json
import logging
import aiohttp
import time
from websockets.client import connect as ws_connect
from .base import BaseCallProvider
from django.conf import settings
from openai import AsyncOpenAI
from ..realtime_utils import build_session_instructions, _normalize_language, get_standard_tools, format_tools_for_chat

logger = logging.getLogger(__name__)

class DeepgramProvider(BaseCallProvider):
    """
    Provider for Deepgram (ASR/TTS) + GPT-4o-mini.
    This provider orchestrates three separate services to mimic the OpenAI Realtime API flow.
    """
    
    def __init__(self, session):
        super().__init__(session)
        self.api_key = session.bot_settings.deepgram_api_key or getattr(settings, "DEEPGRAM_API_KEY", "")
        self.openai_key = session.bot_settings.openai_api_key or getattr(settings, "OPENAI_API_KEY", "")
        self.openai_client = AsyncOpenAI(api_key=self.openai_key)
        
        self.asr_ws = None
        self.event_queue = asyncio.Queue()
        self._is_connected = False
        self._interrupt_event = asyncio.Event()
        self._current_sentence = ""
        self._last_speech_time = 0
        
        # Audio configuration
        self.sample_rate = 16000
        self.output_sample_rate = 16000
        
    async def connect(self) -> bool:
        """Connect to Deepgram ASR WebSocket."""
        try:
            # Query params: linear16, 16k, 1 channel, VAD enabled, low latency
            url = f"wss://api.deepgram.com/v1/listen?encoding=linear16&sample_rate={self.sample_rate}&channels=1&punctuate=true&interim_results=true&vad_turn_delay_ms=500"
            headers = {"Authorization": f"Token {self.api_key}"}
            
            self.asr_ws = await ws_connect(url, extra_headers=headers)
            self._is_connected = True
            logger.info("✓ Connected to Deepgram ASR")
            
            # Start background listener for ASR results
            asyncio.create_task(self._listen_asr())
            
            # Emit a mock "session.created" to satisfy Session initialization if needed
            return True
        except Exception as e:
            logger.error("✗ Failed to connect to Deepgram ASR: %s", e)
            return False

    async def _listen_asr(self):
        """Listen for transcripts from Deepgram and trigger LLM on speech finalization."""
        try:
            async for message in self.asr_ws:
                if self.session._closed:
                    break
                
                if isinstance(message, bytes):
                    continue
                    
                data = json.loads(message)
                channel = data.get("channel", {})
                alternatives = channel.get("alternatives", [])
                if not alternatives:
                    continue
                
                transcript = alternatives[0].get("transcript", "").strip()
                is_final = data.get("is_final", False)
                speech_final = data.get("speech_final", False)
                
                if transcript:
                    if not is_final:
                        logger.debug("DG Interim: %s", transcript)
                    else:
                        logger.info("DG Final: %s", transcript)
                        self._current_sentence += " " + transcript
                
                # If speech is finalized, trigger the LLM response
                if speech_final and self._current_sentence.strip():
                    final_text = self._current_sentence.strip()
                    self._current_sentence = ""
                    logger.info("DG Turn Complete: '%s'", final_text)
                    
                    # Notify Session about transcription
                    await self.event_queue.put({
                        "type": "conversation.item.input_audio_transcription.completed",
                        "transcript": final_text
                    })
                    
                    # Trigger LLM generation in background
                    asyncio.create_task(self._process_llm(final_text))
                    
        except Exception as e:
            if self._is_connected:
                logger.error("Error in Deepgram ASR listener: %s", e)

    async def _process_llm(self, text: str):
        """Send text to GPT-4o-mini and handle streaming text or tool calls."""
        self._interrupt_event.clear()
        try:
            instructions = await build_session_instructions(self.session.call)
            tools = format_tools_for_chat(get_standard_tools())
            
            if text:
                self.message_history.append({"role": "user", "content": text})
            
            # OpenAI call with tools
            response = await self.openai_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": instructions}
                ] + self.message_history[-10:], # Keep last 10 messages for context
                tools=tools,
                tool_choice="auto",
                stream=False, # Use non-streaming for easier tool handling in this provider
                max_tokens=300
            )
            
            message = response.choices[0].message
            await self.event_queue.put({"type": "response.created", "response": {"id": f"dg_{int(time.time())}"}})
            
            # 1. Handle Tool Calls
            if message.tool_calls:
                for tool_call in message.tool_calls:
                    if self._interrupt_event.is_set():
                        break
                    
                    # Emit events that RealtimeCallSession expects for tools
                    # First, register the tool name/id
                    await self.event_queue.put({
                        "type": "response.output_item.added",
                        "item": {
                            "type": "function_call",
                            "call_id": tool_call.id,
                            "name": tool_call.function.name
                        }
                    })
                    # Then, provide arguments to trigger execution
                    await self.event_queue.put({
                        "type": "response.function_call_arguments.done",
                        "call_id": tool_call.id,
                        "arguments": tool_call.function.arguments
                    })
                
                # Add the assistant's tool call message to history
                self.message_history.append(message.model_dump(exclude_none=True))
                return # Tool calls usually end the turn or lead to another response

            # 2. Handle Normal Response
            full_response = message.content
            if full_response and not self._interrupt_event.is_set():
                logger.info("Deepgram LLM Response: %s", full_response)
                self.message_history.append({"role": "assistant", "content": full_response})
                await self._synthesize_and_stream(full_response)
            
            await self.event_queue.put({"type": "response.done"})

        except Exception as e:
            logger.error("Error in Deepgram LLM/TTS orchestrator: %s", e)

    async def _synthesize_and_stream(self, text: str):
        """Synthesize speech using Deepgram Aura and stream to Session."""
        try:
            url = f"https://api.deepgram.com/v1/speak?model=aura-asteria-en&encoding=linear16&sample_rate={self.sample_rate}"
            headers = {
                "Authorization": f"Token {self.api_key}",
                "Content-Type": "application/json"
            }
            payload = {"text": text}
            
            async with aiohttp.ClientSession() as http_session:
                async with http_session.post(url, headers=headers, json=payload) as resp:
                    if resp.status == 200:
                        chunk_size = 4096
                        while True:
                            if self._interrupt_event.is_set():
                                break
                            chunk = await resp.content.read(chunk_size)
                            if not chunk:
                                break
                                
                            await self.event_queue.put({
                                "type": "response.audio.delta",
                                "delta": base64.b64encode(chunk).decode("utf-8")
                            })
                    else:
                        err_text = await resp.text()
                        logger.error("Deepgram TTS Error: %s - %s", resp.status, err_text)
        except Exception as e:
            logger.error("Deepgram TTS synthesis failed: %s", e)

    async def send_audio(self, audio_bytes: bytes) -> None:
        """Steam binary audio to Deepgram ASR."""
        if self.asr_ws and self._is_connected:
            try:
                await self.asr_ws.send(audio_bytes)
            except Exception as e:
                logger.error("Error sending audio to Deepgram: %s", e)

    async def send_text(self, text: str, role: str = "user") -> None:
        """Trigger a response from a text input."""
        if role == "assistant":
            # This is typically a greeting
            self.message_history.append({"role": "assistant", "content": text})
            await self._synthesize_and_stream(text)
        else:
            await self._process_llm(text)

    async def interrupt(self) -> None:
        """Interrupt current bot speech."""
        self._interrupt_event.set()
        await self.event_queue.put({"type": "response.cancelled"})
        logger.info("Deepgram Provider: Interruption triggered")

    async def listen(self):
        """Yield normalized events for the RealtimeCallSession."""
        while True:
            event = await self.event_queue.get()
            yield event

    async def send_tool_output(self, call_id: str, content: str) -> None:
        """Handle tool output and trigger verbal confirmation."""
        logger.info("Deepgram Tool Output (%s): %s", call_id, content)
        self.message_history.append({
            "role": "tool",
            "tool_call_id": call_id,
            "content": content
        })
        # Trigger LLM to generate a verbal confirmation
        await self._process_llm("") # Empty string since user didn't speak

    async def trigger_response(self) -> None:
        """Deepgram typically auto-responds to transcription completion."""
        pass

    async def commit_audio(self) -> None:
        """Deepgram handles audio commit via vad_turn_delay_ms."""
        pass

    async def close(self) -> None:
        """Cleanup connections."""
        self._is_connected = False
        if self.asr_ws:
            await self.asr_ws.close()
        logger.info("Deepgram Provider connection closed")
