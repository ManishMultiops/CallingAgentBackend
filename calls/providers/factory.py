from .openai_provider import OpenAIRealtimeProvider
from .deepgram_provider import DeepgramProvider
from .sarvam_provider import SarvamProvider

class ProviderFactory:
    """Factory to create call providers based on settings."""
    
    @staticmethod
    def get_provider(session):
        """Returns the appropriate provider instance."""
        provider_type = session.bot_settings.voice_provider if session.bot_settings else 'openai'
        
        if provider_type == 'openai':
            return OpenAIRealtimeProvider(session)
        elif provider_type == 'deepgram':
            return DeepgramProvider(session)
        elif provider_type == 'sarvam':
            return SarvamProvider(session)
        else:
            return OpenAIRealtimeProvider(session)
