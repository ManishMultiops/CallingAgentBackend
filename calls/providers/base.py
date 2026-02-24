import abc
from typing import Optional

class BaseCallProvider(abc.ABC):
    """Base class for all voice AI providers (OpenAI, Deepgram, Sarvam)."""
    
    def __init__(self, session):
        self.session = session
        self.output_sample_rate = 24000  # Default to OpenAI's 24kHz
        self.message_history = []

    @abc.abstractmethod
    async def connect(self) -> bool:
        """Establish connection to the provider's API."""
        pass

    @abc.abstractmethod
    async def send_audio(self, audio_bytes: bytes) -> None:
        """Send user audio bytes to the provider."""
        pass

    @abc.abstractmethod
    async def send_text(self, text: str, role: str = "user") -> None:
        """Send user text to the provider (for text-based interaction)."""
        pass

    @abc.abstractmethod
    async def interrupt(self) -> None:
        """Interrupt the current bot response."""
        pass

    @abc.abstractmethod
    async def send_tool_output(self, call_id: str, content: str) -> None:
        """Send the result of a tool execution back to the provider."""
        pass
    
    @abc.abstractmethod
    async def trigger_response(self) -> None:
        """Manually trigger a response from the provider."""
        pass
    
    @abc.abstractmethod
    async def commit_audio(self) -> None:
        """Commit the current audio buffer to the provider's STT/LLM."""
        pass

    @abc.abstractmethod
    async def listen(self):
        """Async iterator for incoming messages from the provider."""
        pass

    @abc.abstractmethod
    async def close(self) -> None:
        """Close the connection to the provider."""
        pass
