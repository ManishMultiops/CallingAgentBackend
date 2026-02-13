"""
Configuration Management System
Improved configuration handling for the realtime pipeline
"""

import asyncio
import json
import logging
from dataclasses import dataclass, field
from typing import Dict, Any, Optional, List, Callable
from django.conf import settings
from django.core.cache import cache

logger = logging.getLogger(__name__)

@dataclass
class AudioProcessingConfig:
    """Configuration for audio processing"""
    # Buffer settings
    commit_threshold_seconds: float = 0.5
    silence_flush_seconds: float = 0.4
    min_speech_duration: float = 1.5
    buffer_size_limit: int = 1024 * 1024  # 1MB
    
    # Audio quality settings
    enable_enhancement: bool = True
    noise_reduction: bool = True
    normalize_audio: bool = True
    enable_compression: bool = True
    
    # Sample rates (shouldn't change, but configurable)
    twilio_sample_rate: int = 8000
    openai_input_rate: int = 16000
    openai_output_rate: int = 24000


@dataclass
class ConnectionConfig:
    """Configuration for WebSocket connections"""
    # Timeouts and retries
    connection_timeout: float = 30.0
    max_retry_attempts: int = 3
    retry_delay: float = 2.0
    
    # Health monitoring
    enable_health_checks: bool = True
    health_check_interval: float = 30.0
    connection_timeout_threshold: float = 60.0
    
    # Backpressure handling
    max_queue_size: int = 1000
    enable_backpressure: bool = True


@dataclass
class QualityConfig:
    """Configuration for call quality features"""
    # Question confidence
    enable_question_validation: bool = True
    confidence_threshold: float = 0.7
    min_question_length: int = 3
    
    # Audio quality thresholds
    audio_energy_threshold: float = 500.0
    silence_detection_threshold: float = 0.01
    
    # Termination detection
    enable_termination_detection: bool = True
    min_conversation_length: int = 30  # seconds
    termination_keywords: List[str] = field(default_factory=lambda: [
        "goodbye", "bye", "thank you", "thanks", "that's all", 
        "no more questions", "end call", "hang up"
    ])


@dataclass
class RealtimePipelineConfig:
    """Complete configuration for realtime pipeline"""
    audio: AudioProcessingConfig = field(default_factory=AudioProcessingConfig)
    connection: ConnectionConfig = field(default_factory=ConnectionConfig)
    quality: QualityConfig = field(default_factory=QualityConfig)
    
    # Feature flags
    enable_local_audio: bool = False
    enable_fallback: bool = True
    enable_debug_logging: bool = False
    
    # Model settings
    openai_model: str = "gpt-4o-realtime-preview-2024-12-17"
    openai_voice: str = "verse"


class ConfigurationManager:
    """Manages configuration with caching and dynamic updates"""
    
    def __init__(self):
        self._configs: Dict[str, RealtimePipelineConfig] = {}
        self._listeners: List[Callable] = []
        self._config_lock = asyncio.Lock()
        self._cache_ttl = 300  # 5 minutes
    
    async def get_config(self, call_id: str) -> RealtimePipelineConfig:
        """Get configuration for a specific call"""
        async with self._config_lock:
            if call_id not in self._configs:
                self._configs[call_id] = await self._load_call_config(call_id)
            return self._configs[call_id]
    
    async def update_config(self, call_id: str, updates: Dict[str, Any]):
        """Update configuration at runtime"""
        async with self._config_lock:
            config = await self.get_config(call_id)
            
            # Apply updates
            self._deep_update(config, updates)
            
            # Notify listeners
            await self._notify_listeners(call_id, config)
            
            # Cache the updated config
            await self._cache_config(call_id, config)
            
            logger.info(f"Configuration updated for call {call_id}")
    
    async def remove_config(self, call_id: str):
        """Remove configuration for a call (cleanup)"""
        async with self._config_lock:
            if call_id in self._configs:
                del self._configs[call_id]
                logger.info(f"Configuration removed for call {call_id}")
    
    def register_listener(self, listener: Callable):
        """Register a configuration change listener"""
        self._listeners.append(listener)
    
    async def _load_call_config(self, call_id: str) -> RealtimePipelineConfig:
        """Load configuration from cache or defaults"""
        # Try cache first
        cached_config = await self._get_cached_config(call_id)
        if cached_config:
            return cached_config
        
        # Load from Django settings with fallbacks
        config = RealtimePipelineConfig()
        
        # Audio configuration
        config.audio.commit_threshold_seconds = getattr(
            settings, 'REALTIME_COMMIT_THRESHOLD_SECONDS', 0.5
        )
        config.audio.silence_flush_seconds = getattr(
            settings, 'REALTIME_SILENCE_FLUSH_SECONDS', 0.4
        )
        config.audio.min_speech_duration = getattr(
            settings, 'REALTIME_MIN_SPEECH_DURATION', 1.5
        )
        config.audio.buffer_size_limit = getattr(
            settings, 'REALTIME_BUFFER_SIZE_LIMIT', 1024*1024
        )
        config.audio.enable_enhancement = getattr(
            settings, 'REALTIME_ENABLE_AUDIO_ENHANCEMENT', True
        )
        
        # Connection configuration
        config.connection.connection_timeout = getattr(
            settings, 'REALTIME_CONNECTION_TIMEOUT', 30.0
        )
        config.connection.max_retry_attempts = getattr(
            settings, 'REALTIME_RETRY_ATTEMPTS', 3
        )
        config.connection.retry_delay = getattr(
            settings, 'REALTIME_RETRY_DELAY', 2.0
        )
        config.connection.enable_health_checks = getattr(
            settings, 'REALTIME_ENABLE_HEALTH_CHECKS', True
        )
        
        # Quality configuration
        config.quality.enable_question_validation = getattr(
            settings, 'ENABLE_QUESTION_VALIDATION', True
        )
        config.quality.confidence_threshold = getattr(
            settings, 'QUESTION_CONFIDENCE_THRESHOLD', 0.7
        )
        config.quality.min_conversation_length = getattr(
            settings, 'TERMINATION_MIN_CONVERSATION_LENGTH', 30
        )
        
        # Feature flags
        config.enable_local_audio = getattr(settings, 'USE_LOCAL_AUDIO', False)
        config.enable_fallback = getattr(settings, 'ENABLE_REALTIME_FALLBACK', True)
        config.enable_debug_logging = getattr(settings, 'DEBUG', False)
        
        # Model settings
        config.openai_model = getattr(settings, 'OPENAI_REALTIME_MODEL', 
                                    'gpt-4o-realtime-preview-2024-12-17')
        config.openai_voice = getattr(settings, 'OPENAI_REALTIME_VOICE', 'verse')
        
        # Apply call-specific adjustments
        config = await self._apply_call_specific_adjustments(config, call_id)
        
        # Cache the config
        await self._cache_config(call_id, config)
        
        return config
    
    async def _apply_call_specific_adjustments(self, config: RealtimePipelineConfig, call_id: str) -> RealtimePipelineConfig:
        """Apply call-specific configuration adjustments"""
        try:
            # Load call details to determine appropriate settings
            from .models import Call
            call = await self._load_call_async(call_id)
            
            if call:
                # Adjust settings based on call characteristics
                lead = getattr(call, 'lead', None)
                
                if lead:
                    # Adjust for user's preferred language
                    language = getattr(lead, 'preferred_language', 'en')
                    
                    # For non-English languages, adjust confidence threshold
                    if language != 'en':
                        config.quality.confidence_threshold = min(
                            config.quality.confidence_threshold * 1.2, 0.9
                        )  # More lenient for non-native speakers
                    
                    # Adjust buffer settings based on network quality
                    # This could be enhanced with actual network monitoring
                    if hasattr(lead, 'user'):
                        user_settings = await self._get_user_settings(lead.user.id)
                        if user_settings:
                            # Adjust based on user's previous call quality
                            avg_quality = user_settings.get('avg_call_quality', 0.8)
                            if avg_quality < 0.7:  # Poor quality calls
                                config.audio.commit_threshold_seconds *= 1.5
                                config.audio.silence_flush_seconds *= 1.3
                
                # Adjust for call duration expectations
                # Long calls might need different buffer management
                call_duration_expectation = getattr(call, 'expected_duration_minutes', 30)
                if call_duration_expectation > 60:  # Long calls
                    config.audio.buffer_size_limit *= 2  # Larger buffers for long calls
                    config.connection.health_check_interval *= 0.5  # More frequent checks
        
        except Exception as e:
            logger.warning(f"Failed to apply call-specific adjustments: {e}")
        
        return config
    
    async def _load_call_async(self, call_id: str):
        """Load call asynchronously using async ORM with proper relationships"""
        from .models import Call
        
        try:
            # Use async ORM with prefetched relationships
            call = await Call.objects.select_related('lead', 'lead__user').aget(id=call_id)
            return call
        except Call.DoesNotExist:
            logger.warning(f"Call {call_id} not found")
            return None
        except Exception as e:
            logger.error(f"Error loading call {call_id}: {e}")
            return None
    
    async def _get_user_settings(self, user_id: int) -> Optional[Dict[str, Any]]:
        """Get user-specific settings using async ORM"""
        try:
            from .models import BotSettings
            
            # Use async ORM directly (Django 3.1+)
            bot_settings = await BotSettings.objects.aget(user_id=user_id)
            
            # Convert to dict (you might want to cache this)
            return {
                'avg_call_quality': getattr(bot_settings, 'avg_call_quality', 0.8),
                'preferred_buffer_size': getattr(bot_settings, 'preferred_buffer_size', 'medium'),
                'audio_enhancement_enabled': getattr(bot_settings, 'audio_enhancement_enabled', True),
            }
        except BotSettings.DoesNotExist:
            logger.warning(f"BotSettings not found for user {user_id}")
            return None
        except Exception as e:
            logger.warning(f"Failed to load user settings for {user_id}: {e}")
            return None
    
    def _deep_update(self, config: Any, updates: Dict[str, Any]):
        """Deep update configuration object"""
        for key, value in updates.items():
            if hasattr(config, key):
                attr = getattr(config, key)
                if isinstance(value, dict) and hasattr(attr, '__dict__'):
                    # Nested configuration object
                    self._deep_update(attr, value)
                else:
                    # Simple attribute
                    setattr(config, key, value)
            else:
                # Add new attribute
                setattr(config, key, value)
    
    async def _notify_listeners(self, call_id: str, config: RealtimePipelineConfig):
        """Notify registered listeners of configuration changes"""
        for listener in self._listeners:
            try:
                if asyncio.iscoroutinefunction(listener):
                    await listener(call_id, config)
                else:
                    listener(call_id, config)
            except Exception as e:
                logger.error(f"Configuration listener error: {e}")
    
    async def _cache_config(self, call_id: str, config: RealtimePipelineConfig):
        """Cache configuration"""
        try:
            cache_key = f"realtime_config:{call_id}"
            config_dict = self._config_to_dict(config)
            cache.set(cache_key, config_dict, self._cache_ttl)
        except Exception as e:
            logger.warning(f"Failed to cache configuration: {e}")
    
    async def _get_cached_config(self, call_id: str) -> Optional[RealtimePipelineConfig]:
        """Get cached configuration"""
        try:
            cache_key = f"realtime_config:{call_id}"
            cached_dict = cache.get(cache_key)
            
            if cached_dict:
                return self._dict_to_config(cached_dict)
        except Exception as e:
            logger.warning(f"Failed to get cached configuration: {e}")
        
        return None
    
    def _config_to_dict(self, config: RealtimePipelineConfig) -> Dict[str, Any]:
        """Convert configuration object to dictionary"""
        return {
            'audio': {
                'commit_threshold_seconds': config.audio.commit_threshold_seconds,
                'silence_flush_seconds': config.audio.silence_flush_seconds,
                'min_speech_duration': config.audio.min_speech_duration,
                'buffer_size_limit': config.audio.buffer_size_limit,
                'enable_enhancement': config.audio.enable_enhancement,
                'noise_reduction': config.audio.noise_reduction,
                'normalize_audio': config.audio.normalize_audio,
                'enable_compression': config.audio.enable_compression,
                'twilio_sample_rate': config.audio.twilio_sample_rate,
                'openai_input_rate': config.audio.openai_input_rate,
                'openai_output_rate': config.audio.openai_output_rate,
            },
            'connection': {
                'connection_timeout': config.connection.connection_timeout,
                'max_retry_attempts': config.connection.max_retry_attempts,
                'retry_delay': config.connection.retry_delay,
                'enable_health_checks': config.connection.enable_health_checks,
                'health_check_interval': config.connection.health_check_interval,
                'connection_timeout_threshold': config.connection.connection_timeout_threshold,
                'max_queue_size': config.connection.max_queue_size,
                'enable_backpressure': config.connection.enable_backpressure,
            },
            'quality': {
                'enable_question_validation': config.quality.enable_question_validation,
                'confidence_threshold': config.quality.confidence_threshold,
                'min_question_length': config.quality.min_question_length,
                'audio_energy_threshold': config.quality.audio_energy_threshold,
                'silence_detection_threshold': config.quality.silence_detection_threshold,
                'enable_termination_detection': config.quality.enable_termination_detection,
                'min_conversation_length': config.quality.min_conversation_length,
                'termination_keywords': config.quality.termination_keywords,
            },
            'enable_local_audio': config.enable_local_audio,
            'enable_fallback': config.enable_fallback,
            'enable_debug_logging': config.enable_debug_logging,
            'openai_model': config.openai_model,
            'openai_voice': config.openai_voice,
        }
    
    def _dict_to_config(self, config_dict: Dict[str, Any]) -> RealtimePipelineConfig:
        """Convert dictionary to configuration object"""
        audio_config = AudioProcessingConfig(**config_dict['audio'])
        connection_config = ConnectionConfig(**config_dict['connection'])
        quality_config = QualityConfig(**config_dict['quality'])
        
        return RealtimePipelineConfig(
            audio=audio_config,
            connection=connection_config,
            quality=quality_config,
            enable_local_audio=config_dict['enable_local_audio'],
            enable_fallback=config_dict['enable_fallback'],
            enable_debug_logging=config_dict['enable_debug_logging'],
            openai_model=config_dict['openai_model'],
            openai_voice=config_dict['openai_voice'],
        )


# Global configuration manager instance
config_manager = ConfigurationManager()


# Utility functions for easy access
async def get_audio_config(call_id: str) -> AudioProcessingConfig:
    """Get audio configuration for a call"""
    config = await config_manager.get_config(call_id)
    return config.audio


async def get_connection_config(call_id: str) -> ConnectionConfig:
    """Get connection configuration for a call"""
    config = await config_manager.get_config(call_id)
    return config.connection


async def get_quality_config(call_id: str) -> QualityConfig:
    """Get quality configuration for a call"""
    config = await config_manager.get_config(call_id)
    return config.quality


async def update_call_config(call_id: str, updates: Dict[str, Any]):
    """Update configuration for a call"""
    await config_manager.update_config(call_id, updates)


# Example configuration update handlers
async def handle_quality_feedback(call_id: str, feedback_score: float):
    """Adjust configuration based on call quality feedback"""
    if feedback_score < 0.6:  # Poor quality
        updates = {
            'audio': {
                'commit_threshold_seconds': 'increase_by_50_percent',
                'buffer_size_limit': 'increase_by_25_percent',
            },
            'connection': {
                'health_check_interval': 'decrease_by_50_percent',
            }
        }
    elif feedback_score > 0.9:  # Excellent quality
        updates = {
            'audio': {
                'commit_threshold_seconds': 'decrease_by_25_percent',
                'enable_enhancement': False,  # Disable enhancement for perfect calls
            }
        }
    else:
        return  # No adjustment needed
    
    await config_manager.update_config(call_id, updates)


# Configuration change listener example
async def config_change_logger(call_id: str, config: RealtimePipelineConfig):
    """Log configuration changes"""
    logger.info(f"Configuration changed for call {call_id}: "
                f"threshold={config.audio.commit_threshold_seconds:.2f}s, "
                f"enhancement={'enabled' if config.audio.enable_enhancement else 'disabled'}")


# Register the listener
config_manager.register_listener(config_change_logger)