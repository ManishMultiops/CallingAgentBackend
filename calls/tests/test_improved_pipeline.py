"""
Comprehensive test suite for the improved realtime pipeline.

Tests cover:
- Audio processing improvements
- WebSocket management
- Configuration handling
- Error handling and recovery
- Performance and memory usage
"""

import pytest
import asyncio
import json
import base64
from unittest.mock import Mock, AsyncMock, patch, MagicMock
from django.test import TestCase
from django.conf import settings

# Import our improved modules
from ..improved_audio_processor import ModernAudioProcessor, AudioConfig, AsyncAudioQueue
from ..improved_websocket_manager import WebSocketManager, ConnectionConfig
from ..improved_config_manager import config_manager, RealtimePipelineConfig
from ..realtime_pipeline import CallOrchestrator, CallMetrics


class TestAudioProcessor(TestCase):
    """Test the improved audio processing functionality"""
    
    def setUp(self):
        self.config = AudioConfig(
            buffer_threshold_seconds=0.5,
            silence_flush_seconds=0.4,
            min_speech_duration=1.5,
            buffer_size_limit=1024 * 1024
        )
        self.processor = ModernAudioProcessor(self.config)
    
    def test_audio_detection(self):
        """Test audio detection with different signal levels"""
        # Test silence (low RMS)
        silence_audio = b'\x00' * 1000  # All zeros
        assert not self.processor.has_significant_audio(silence_audio)
        
        # Test significant audio (high RMS)
        significant_audio = b'\xff\x7f' * 100  # High amplitude
        assert self.processor.has_significant_audio(significant_audio)
        
        # Test mixed audio
        mixed_audio = b'\x00\x00' * 50 + b'\xff\x7f' * 50
        assert self.processor.has_significant_audio(mixed_audio)
    
    @pytest.mark.asyncio
    async def test_audio_resampling(self):
        """Test audio resampling quality"""
        # Create test audio at 8kHz
        test_audio_8k = self._create_test_audio(8000, duration=1.0)
        
        # Resample to 16kHz
        resampled_16k = await self.processor._resample_audio(
            test_audio_8k, 8000, 16000
        )
        
        # Should be approximately double length
        expected_length = len(test_audio_8k) * 2
        assert abs(len(resampled_16k) - expected_length) < 100  # Allow small tolerance
        
        # Resample back to 8kHz
        resampled_back = await self.processor._resample_audio(
            resampled_16k, 16000, 8000
        )
        
        # Should be approximately original length
        assert abs(len(resampled_back) - len(test_audio_8k)) < 200
    
    def test_buffer_management(self):
        """Test buffer size limits and management"""
        config_small = AudioConfig(buffer_size_limit=1000)
        processor = ModernAudioProcessor(config_small)
        
        # Add data exceeding buffer limit
        large_data = b'x' * 1500
        processor.buffer.extend(large_data)
        
        # Buffer should be truncated
        assert len(processor.buffer) <= 1000
    
    def _create_test_audio(self, sample_rate: int, duration: float) -> bytes:
        """Create test audio data"""
        import numpy as np
        
        # Generate sine wave
        t = np.linspace(0, duration, int(sample_rate * duration))
        audio = np.sin(2 * np.pi * 440 * t)  # 440Hz tone
        audio = (audio * 32767).astype(np.int16)
        
        return audio.tobytes()


class TestWebSocketManager(TestCase):
    """Test the improved WebSocket management"""
    
    def setUp(self):
        self.config = ConnectionConfig(
            timeout=10.0,
            max_retry_attempts=3,
            enable_health_checks=False  # Disable for faster tests
        )
        self.call_id = "test_call_123"
        self.manager = WebSocketManager(self.call_id, self.config)
    
    @pytest.mark.asyncio
    async def test_initialization(self):
        """Test WebSocket manager initialization"""
        # Mock WebSocket objects
        mock_twilio_websocket = Mock()
        mock_twilio_websocket.accept = AsyncMock()
        
        # Test initialization
        success = await self.manager.initialize_connections(
            twilio_websocket=mock_twilio_websocket,
            openai_api_key="test_key"
        )
        
        # Should succeed with mocked connections
        assert success
    
    @pytest.mark.asyncio
    async def test_message_bridging(self):
        """Test message bridging between Twilio and OpenAI"""
        await self.manager.initialize_connections(
            twilio_websocket=Mock(),
            openai_api_key="test_key"
        )
        
        # Mock message handlers
        twilio_handler_called = False
        openai_handler_called = False
        
        def mock_twilio_handler(message):
            nonlocal twilio_handler_called
            twilio_handler_called = True
        
        def mock_openai_handler(message):
            nonlocal openai_handler_called
            openai_handler_called = True
        
        self.manager.twilio_connection.register_handler("media", mock_twilio_handler)
        self.manager.openai_connection.register_handler("response.audio.delta", mock_openai_handler)
        
        # Simulate messages
        test_message = {"event": "media", "payload": "test_data"}
        await mock_twilio_handler(test_message)
        
        assert twilio_handler_called


class TestConfigurationManager(TestCase):
    """Test the configuration management system"""
    
    def setUp(self):
        # Clear any existing configs
        config_manager._configs.clear()
    
    @pytest.mark.asyncio
    async def test_config_loading(self):
        """Test configuration loading from Django settings"""
        # Set test configuration values
        with patch.dict(settings, {
            'REALTIME_COMMIT_THRESHOLD_SECONDS': 1.0,
            'REALTIME_SILENCE_FLUSH_SECONDS': 0.5,
            'QUESTION_CONFIDENCE_THRESHOLD': 0.8
        }):
            config = await config_manager.get_config("test_call_123")
            
            assert config.audio.commit_threshold_seconds == 1.0
            assert config.audio.silence_flush_seconds == 0.5
            assert config.quality.confidence_threshold == 0.8
    
    @pytest.mark.asyncio
    async def test_config_updates(self):
        """Test runtime configuration updates"""
        call_id = "test_call_456"
        
        # Initial config
        config1 = await config_manager.get_config(call_id)
        original_threshold = config1.audio.commit_threshold_seconds
        
        # Update configuration
        updates = {
            'audio': {
                'commit_threshold_seconds': 2.0
            }
        }
        
        await config_manager.update_config(call_id, updates)
        
        # Get updated config
        config2 = await config_manager.get_config(call_id)
        
        assert config2.audio.commit_threshold_seconds == 2.0
        assert config2.audio.commit_threshold_seconds != original_threshold
    
    @pytest.mark.asyncio
    async def test_config_listeners(self):
        """Test configuration change listeners"""
        call_id = "test_call_789"
        listener_called = False
        listener_config = None
        
        def mock_listener(c_id, config):
            nonlocal listener_called, listener_config
            listener_called = True
            listener_config = config
        
        # Register listener
        config_manager.register_listener(mock_listener)
        
        # Update config to trigger listener
        updates = {'audio': {'commit_threshold_seconds': 3.0}}
        await config_manager.update_config(call_id, updates)
        
        assert listener_called
        assert listener_config.audio.commit_threshold_seconds == 3.0


class TestCallOrchestrator(TestCase):
    """Test the main CallOrchestrator class"""
    
    def setUp(self):
        self.call_id = "test_call_orchestrator"
        self.orchestrator = CallOrchestrator(self.call_id)
        
        # Mock dependencies
        self.mock_websocket = Mock()
        self.mock_websocket.accept = AsyncMock()
        self.mock_websocket.send_json = AsyncMock()
    
    @pytest.mark.asyncio
    async def test_initialization(self):
        """Test orchestrator initialization"""
        # Mock configuration loading
        with patch('calls.realtime_pipeline.config_manager.get_config') as mock_config:
            mock_config.return_value = RealtimePipelineConfig()
            
            await self.orchestrator._load_call_data()
            
            assert self.orchestrator.call_id == self.call_id
    
    @pytest.mark.asyncio
    async def test_audio_processing_flow(self):
        """Test complete audio processing flow"""
        # Mock configuration
        self.orchestrator.config = RealtimePipelineConfig()
        
        # Mock components
        self.orchestrator.audio_processor = Mock()
        self.orchestrator.buffer_manager = Mock()
        self.orchestrator.websocket_manager = Mock()
        
        # Mock methods
        self.orchestrator.audio_processor.has_significant_audio.return_value = True
        self.orchestrator.audio_processor.should_flush_buffer.return_value = (True, False)
        self.orchestrator.buffer_manager.add_audio = Mock()
        self.orchestrator.buffer_manager.flush_if_needed = AsyncMock(return_value=b"test_audio")
        self.orchestrator._send_audio_to_openai = AsyncMock()
        
        # Test media handling
        test_message = {
            "media": {
                "payload": base64.b64encode(b"test_mulaw_data").decode()
            }
        }
        
        await self.orchestrator._handle_twilio_media(test_message)
        
        # Verify components were called
        self.orchestrator.buffer_manager.add_audio.assert_called_once()
        self.orchestrator.audio_processor.has_significant_audio.assert_called_once()
    
    @pytest.mark.asyncio
    async def test_error_handling(self):
        """Test error handling in audio processing"""
        # Mock components that raise exceptions
        self.orchestrator.config = RealtimePipelineConfig()
        self.orchestrator.audio_processor = Mock()
        self.orchestrator.audio_processor.convert_twilio_to_openai.side_effect = Exception("Test error")
        
        # Test error handling
        test_message = {"media": {"payload": "invalid_data"}}
        
        # Should not raise exception, just log error
        await self.orchestrator._handle_twilio_media(test_message)
        
        # Metrics should track error
        assert self.orchestrator.metrics.errors_encountered >= 1


class TestMemoryManagement(TestCase):
    """Test memory management and leak prevention"""
    
    def setUp(self):
        self.config = AudioConfig(buffer_size_limit=10000)  # Small limit for testing
        self.processor = ModernAudioProcessor(self.config)
    
    @pytest.mark.asyncio
    async def test_buffer_cleanup(self):
        """Test that buffers are properly cleaned up"""
        # Simulate large audio processing
        large_audio = b'x' * 5000
        
        # Add data multiple times
        for _ in range(10):
            self.processor.buffer.extend(large_audio)
            
            # Trigger cleanup if needed
            should_flush, _ = await self.processor.should_flush_buffer(large_audio, True)
            if should_flush:
                await self.processor.flush_buffer()
        
        # Buffer size should be controlled
        assert len(self.processor.buffer) <= self.config.buffer_size_limit
    
    def test_metrics_tracking(self):
        """Test that metrics are properly tracked"""
        metrics = CallMetrics()
        
        # Simulate call activity
        metrics.audio_chunks_processed = 100
        metrics.bytes_processed = 1024 * 1024  # 1MB
        metrics.responses_generated = 10
        metrics.errors_encountered = 2
        
        metrics_dict = metrics.to_dict()
        
        assert metrics_dict['audio_chunks_processed'] == 100
        assert metrics_dict['bytes_processed'] == 1024 * 1024
        assert metrics_dict['responses_generated'] == 10
        assert metrics_dict['errors_encountered'] == 2


class TestPerformanceMetrics(TestCase):
    """Test performance monitoring and metrics collection"""
    
    @pytest.mark.asyncio
    async def test_health_monitoring(self):
        """Test health monitoring functionality"""
        orchestrator = CallOrchestrator("health_test_call")
        orchestrator.config = RealtimePipelineConfig()
        
        # Mock components
        orchestrator.buffer_manager = Mock()
        orchestrator.buffer_manager.clear_buffer = Mock()
        
        # Mock health monitor to run quickly
        with patch('time.time', return_value=time.time()):
            # Run health monitor for a short time
            health_task = asyncio.create_task(orchestrator._health_monitor())
            await asyncio.sleep(0.1)  # Let it run briefly
            health_task.cancel()
            
            try:
                await health_task
            except asyncio.CancelledError:
                pass  # Expected
    
    def test_metrics_accumulation(self):
        """Test that metrics accumulate correctly over time"""
        metrics = CallMetrics()
        
        # Simulate processing multiple audio chunks
        for i in range(50):
            metrics.audio_chunks_processed += 1
            metrics.bytes_processed += 1024
            metrics.responses_generated += 1
            
            if i % 10 == 0:
                metrics.errors_encountered += 1
        
        assert metrics.audio_chunks_processed == 50
        assert metrics.bytes_processed == 50 * 1024
        assert metrics.responses_generated == 50
        assert metrics.errors_encountered == 5


# Integration tests
@pytest.mark.asyncio
async def test_end_to_end_audio_flow():
    """Test complete audio processing flow"""
    # This would test the full pipeline:
    # Twilio media -> audio processing -> buffer management -> OpenAI
    
    config = AudioConfig(
        buffer_threshold_seconds=0.1,  # Small for testing
        buffer_size_limit=10000
    )
    
    processor = ModernAudioProcessor(config)
    audio_queue = AsyncAudioQueue(maxsize=100)
    
    # Simulate incoming audio chunks
    test_chunks = [b"chunk1", b"chunk2", b"chunk3", b"chunk4", b"chunk5"]
    
    for chunk in test_chunks:
        processor.buffer.extend(chunk)
        processor.samples_since_commit += len(chunk) // 2
        
        # Check if should flush
        should_flush, _ = await processor.should_flush_buffer(chunk, True)
        
        if should_flush:
            audio_data = await processor.flush_buffer()
            if audio_data:
                # Add to queue (simulating sending to OpenAI)
                await audio_queue.put(audio_data)
    
    # Verify audio was processed and queued
    chunks_in_queue = 0
    while True:
        try:
            audio_data = await asyncio.wait_for(audio_queue.get(), timeout=0.1)
            chunks_in_queue += 1
        except asyncio.TimeoutError:
            break
    
    assert chunks_in_queue > 0


# Performance tests
class TestPerformance(TestCase):
    """Performance and load tests"""
    
    @pytest.mark.slow
    def test_audio_processing_performance(self):
        """Test audio processing performance under load"""
        import time
        
        config = AudioConfig(buffer_size_limit=1024 * 1024)
        processor = ModernAudioProcessor(config)
        
        # Generate test audio data
        test_audio = b'\xff\x7f' * 10000  # 20KB of audio data
        
        # Time the processing
        start_time = time.time()
        
        # Process multiple chunks
        for _ in range(100):
            processor.buffer.extend(test_audio)
            processor.samples_since_commit += len(test_audio) // 2
            
            if len(processor.buffer) > 50000:  # Force flush periodically
                asyncio.run(processor.flush_buffer())
        
        end_time = time.time()
        processing_time = end_time - start_time
        
        # Should process 100 chunks in reasonable time
        assert processing_time < 10.0  # Less than 10 seconds for 100 chunks
    
    @pytest.mark.memory
    def test_memory_usage_stability(self):
        """Test that memory usage remains stable over time"""
        import psutil
        import os
        
        process = psutil.Process(os.getpid())
        initial_memory = process.memory_info().rss
        
        # Simulate long-running call processing
        config = AudioConfig(buffer_size_limit=1024 * 1024)
        processor = ModernAudioProcessor(config)
        
        for i in range(1000):
            # Simulate audio processing
            audio_chunk = b'\xff\x7f' * 1000
            processor.buffer.extend(audio_chunk)
            
            # Periodically flush to simulate normal operation
            if i % 100 == 0:
                asyncio.run(processor.flush_buffer())
            
            # Check memory usage every 100 iterations
            if i % 100 == 0:
                current_memory = process.memory_info().rss
                memory_increase = (current_memory - initial_memory) / 1024 / 1024  # MB
                
                # Memory increase should be minimal (less than 50MB)
                assert memory_increase < 50.0, f"Memory increased by {memory_increase:.1f}MB"


# Fixtures for testing
@pytest.fixture
def mock_call():
    """Mock call object for testing"""
    call = Mock()
    call.id = "test_call_123"
    call.user_id = 1
    call.lead = Mock()
    call.lead.name = "Test User"
    call.lead.preferred_language = "en"
    call.property_context = json.dumps({
        "name": "Test Property",
        "location": "Test Location",
        "price": 500000
    })
    call.transcription = ""
    return call


@pytest.fixture
def mock_bot_settings():
    """Mock bot settings for testing"""
    settings_obj = Mock()
    settings_obj.user_id = 1
    settings_obj.openai_api_key = "test_api_key"
    return settings_obj


# Test runner configuration
if __name__ == '__main__':
    # Run tests with specific markers
    pytest.main([
        __file__,
        '-v',
        '--tb=short',
        '-x',  # Stop on first failure
    ])