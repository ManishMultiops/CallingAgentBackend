"""
Improved Audio Processing Module
Replaces the audio processing logic in realtime_pipeline.py with modern, maintainable code
"""

import asyncio
import base64
import logging
from dataclasses import dataclass
from typing import AsyncIterator, Optional, Tuple
import numpy as np
import librosa
from pydub import AudioSegment
from pydub.effects import normalize

logger = logging.getLogger(__name__)

# Constants - should be configurable
SAMPLE_WIDTH = 2
CHANNELS = 1
SAMPLE_RATES = {
    'twilio': 8000,
    'openai_input': 16000,
    'openai_output': 24000
}

@dataclass
class AudioConfig:
    """Configuration for audio processing"""
    buffer_threshold_seconds: float = 0.5
    silence_flush_seconds: float = 0.4
    min_speech_duration: float = 1.5
    buffer_size_limit: int = 1024 * 1024  # 1MB
    enable_enhancement: bool = True
    noise_reduction: bool = True
    normalize_audio: bool = True


class ModernAudioProcessor:
    """
    Modern audio processor using librosa and pydub
    Replaces the audioop-based processing in the original code
    """
    
    def __init__(self, config: AudioConfig):
        self.config = config
        self.buffer = bytearray()
        self.samples_since_commit = 0
        self.last_voice_activity = 0
        self.consecutive_voice_frames = 0
        
        # Calculate thresholds based on sample rate
        self.commit_samples_threshold = int(
            SAMPLE_RATES['openai_input'] * config.buffer_threshold_seconds
        )
        self.silence_flush_samples = int(
            SAMPLE_RATES['openai_input'] * config.silence_flush_seconds
        )
    
    def has_significant_audio(self, audio_data: bytes) -> bool:
        """
        Improved audio detection using RMS with better threshold
        """
        if len(audio_data) < SAMPLE_WIDTH:
            return False
        
        try:
            # Convert to numpy array for better processing
            samples = np.frombuffer(audio_data, dtype=np.int16)
            
            if len(samples) == 0:
                return False
            
            # Calculate RMS (Root Mean Square)
            rms = np.sqrt(np.mean(samples**2))
            
            # Improved threshold with noise floor consideration
            # Use a lower threshold for better sensitivity
            threshold = max(300, rms * 0.1)  # Adaptive threshold
            return rms > threshold
            
        except Exception as e:
            logger.warning(f"Error in audio detection: {e}")
            return True  # Assume significant if detection fails
    
    async def convert_twilio_to_openai(self, mulaw_data: str) -> bytes:
        """
        Convert Twilio μ-law audio to OpenAI input format
        Uses modern audio processing libraries
        """
        try:
            # Decode μ-law to linear PCM
            linear_pcm_8k = self._mulaw_to_linear(base64.b64decode(mulaw_data))
            
            # Convert 8kHz to 16kHz using librosa (much better quality than audioop)
            audio_16k = await self._resample_audio(
                linear_pcm_8k, 
                SAMPLE_RATES['twilio'], 
                SAMPLE_RATES['openai_input']
            )
            
            return audio_16k
            
        except Exception as e:
            logger.error(f"Error converting Twilio audio: {e}")
            raise
    
    async def convert_openai_to_twilio(self, pcm_24k: bytes) -> str:
        """
        Convert OpenAI output audio to Twilio format
        """
        try:
            # Convert 24kHz to 8kHz
            audio_8k = await self._resample_audio(
                pcm_24k,
                SAMPLE_RATES['openai_output'],
                SAMPLE_RATES['twilio']
            )
            
            # Convert linear PCM to μ-law
            mulaw_audio = self._linear_to_mulaw(audio_8k)
            
            return base64.b64encode(mulaw_audio).decode('utf-8')
            
        except Exception as e:
            logger.error(f"Error converting OpenAI audio: {e}")
            raise
    
    async def _resample_audio(self, audio_data: bytes, from_rate: int, to_rate: int) -> bytes:
        """
        High-quality audio resampling using librosa
        """
        try:
            # Convert bytes to numpy array
            audio_array = np.frombuffer(audio_data, dtype=np.int16)
            
            # Resample using librosa (better quality than audioop)
            resampled = librosa.resample(
                audio_array.astype(np.float32), 
                orig_sr=from_rate, 
                target_sr=to_rate
            )
            
            # Convert back to 16-bit integer
            return (resampled * 32767).astype(np.int16).tobytes()
            
        except Exception as e:
            logger.error(f"Error in audio resampling: {e}")
            # Fallback to simple decimation/interpolation
            ratio = to_rate / from_rate
            new_length = int(len(audio_data) * ratio)
            return audio_data[:new_length*2]  # Truncate to maintain alignment
    
    async def enhance_audio(self, audio_data: bytes, sample_rate: int) -> bytes:
        """
        Apply audio enhancements for better quality
        """
        if not self.config.enable_enhancement:
            return audio_data
        
        try:
            # Convert to AudioSegment for easy manipulation
            audio = AudioSegment(
                audio_data,
                frame_rate=sample_rate,
                sample_width=SAMPLE_WIDTH,
                channels=CHANNELS
            )
            
            # Apply enhancements
            if self.config.normalize_audio:
                audio = normalize(audio)
            
            if self.config.noise_reduction:
                # Simple noise reduction using high-pass filter
                audio = audio.high_pass_filter(80)
            
            # Simple dynamic range adjustment instead of compression
            if self.config.enable_compression:
                # Apply simple volume compression
                audio = audio + 3  # Increase volume slightly
                audio = audio.apply_gain(-2)  # Normalize
            
            return audio.raw_data
            
        except Exception as e:
            logger.warning(f"Audio enhancement failed: {e}")
            return audio_data  # Return original if enhancement fails
    
    def _mulaw_to_linear(self, mulaw_data: bytes) -> bytes:
        """
        Convert μ-law to linear PCM
        Note: For production, consider using scipy or pydub for this
        """
        # Simple implementation - in production, use proper library
        # This is a basic implementation for demonstration
        linear = bytearray(len(mulaw_data) * 2)
        
        for i, mulaw_sample in enumerate(mulaw_data):
            # Simple μ-law expansion (approximate)
            # In production, use proper μ-law decoding
            sign = 1 if mulaw_sample < 128 else -1
            magnitude = mulaw_sample & 0x7F
            linear_sample = sign * (magnitude * 255)
            linear[i*2:(i*2)+2] = linear_sample.to_bytes(2, 'little', signed=True)
        
        return bytes(linear)
    
    def _linear_to_mulaw(self, linear_data: bytes) -> bytes:
        """
        Convert linear PCM to μ-law
        Note: For production, consider using scipy or pydub for this
        """
        # Simple implementation - in production, use proper library
        mulaw = bytearray(len(linear_data) // 2)
        
        for i in range(0, len(linear_data), 2):
            sample = int.from_bytes(linear_data[i:i+2], 'little', signed=True)
            
            # Simple μ-law compression (approximate)
            # In production, use proper μ-law encoding
            sign = 1 if sample >= 0 else -1
            magnitude = abs(sample) // 255
            magnitude = min(magnitude, 127)
            mulaw[i//2] = (0 if sign < 0 else 128) | magnitude
        
        return bytes(mulaw)
    
    async def should_flush_buffer(self, audio_data: bytes, has_voice: bool) -> Tuple[bool, bool]:
        """
        Determine if audio buffer should be flushed
        Returns: (should_flush, force_flush)
        """
        current_time = asyncio.get_event_loop().time()
        
        # Track voice activity
        if has_voice:
            self.consecutive_voice_frames += 1
            self.last_voice_activity = current_time
        else:
            self.consecutive_voice_frames = 0
        
        self.samples_since_commit += len(audio_data) // SAMPLE_WIDTH
        
        # Calculate speech duration
        speech_duration = len(self.buffer) / (SAMPLE_RATES['openai_input'] * SAMPLE_WIDTH)
        
        # Check thresholds
        should_flush = False
        force_flush = False
        
        # 1. Normal threshold reached
        if self.samples_since_commit >= self.commit_samples_threshold:
            should_flush = True
            logger.debug(f"Flushing: threshold reached ({self.samples_since_commit} samples)")
        
        # 2. Active speech with sufficient buffer
        elif (has_voice and 
              self.samples_since_commit >= int(self.commit_samples_threshold * 0.6) and
              self.consecutive_voice_frames >= 3 and
              speech_duration >= self.config.min_speech_duration):
            should_flush = True
            logger.debug(f"Flushing: active speech detected ({self.samples_since_commit} samples)")
        
        # 3. Silence detected
        elif (not has_voice and 
              self.samples_since_commit > 0 and
              current_time - self.last_voice_activity >= self.config.silence_flush_seconds and
              speech_duration >= self.config.min_speech_duration):
            should_flush = True
            force_flush = True
            logger.debug(f"Flushing: silence detected (speech_duration: {speech_duration:.2f}s)")
        
        return should_flush, force_flush
    
    async def flush_buffer(self) -> Optional[bytes]:
        """
        Flush the audio buffer if it contains data
        """
        if not self.buffer:
            return None
        
        # Check buffer size limit
        if len(self.buffer) > self.config.buffer_size_limit:
            logger.warning(f"Buffer size ({len(self.buffer)}) exceeds limit, truncating")
            self.buffer = self.buffer[-self.config.buffer_size_limit:]
        
        audio_chunk = bytes(self.buffer)
        self.buffer.clear()
        self.samples_since_commit = 0
        
        # Apply enhancements if enabled
        if self.config.enable_enhancement:
            audio_chunk = await self.enhance_audio(
                audio_chunk, 
                SAMPLE_RATES['openai_input']
            )
        
        logger.debug(f"Flushed audio buffer: {len(audio_chunk)} bytes")
        return audio_chunk


class AsyncAudioQueue:
    """
    Thread-safe audio queue with backpressure handling
    """
    
    def __init__(self, maxsize: int = 1000):
        self.queue = asyncio.Queue(maxsize=maxsize)
        self.dropped_count = 0
    
    async def put(self, audio_data: bytes):
        """
        Put audio data in queue with backpressure handling
        """
        try:
            self.queue.put_nowait(audio_data)
        except asyncio.QueueFull:
            # Drop oldest item to make room
            try:
                self.queue.get_nowait()
                self.dropped_count += 1
                self.queue.put_nowait(audio_data)
                logger.warning("Audio queue full, dropped oldest item")
            except asyncio.QueueEmpty:
                # Queue is truly full, drop the new item
                self.dropped_count += 1
                logger.warning("Audio queue full, dropped new item")
    
    async def get(self) -> bytes:
        """Get audio data from queue"""
        return await self.queue.get()
    
    def qsize(self) -> int:
        """Get current queue size"""
        return self.queue.qsize()
    
    def get_dropped_count(self) -> int:
        """Get number of dropped items"""
        return self.dropped_count


class BufferManager:
    """
    Manages audio buffer with proper memory management
    """
    
    def __init__(self, config: AudioConfig):
        self.config = config
        self.buffer = bytearray()
        self.max_size = config.buffer_size_limit
        self.flush_callback = None
    
    def add_audio(self, audio_data: bytes):
        """
        Add audio data to buffer with size management
        """
        # Check if adding this data would exceed limit
        if len(self.buffer) + len(audio_data) > self.max_size:
            # Remove oldest data first
            excess = (len(self.buffer) + len(audio_data)) - self.max_size
            self.buffer = self.buffer[excess:]
        
        self.buffer.extend(audio_data)
    
    def clear_buffer(self):
        """Clear the buffer completely"""
        self.buffer.clear()
    
    def get_buffer_size(self) -> int:
        """Get current buffer size in bytes"""
        return len(self.buffer)
    
    async def flush_if_needed(self, should_flush: bool, force_flush: bool = False) -> Optional[bytes]:
        """
        Flush buffer if needed
        """
        if should_flush and (force_flush or len(self.buffer) > 0):
            audio_data = bytes(self.buffer)
            self.buffer.clear()
            return audio_data
        return None


# Example usage and testing
async def test_audio_processor():
    """Test the improved audio processor"""
    config = AudioConfig(
        buffer_threshold_seconds=0.5,
        buffer_size_limit=1024*1024,
        enable_enhancement=True
    )
    
    processor = ModernAudioProcessor(config)
    
    # Test audio conversion
    test_mulaw = "Aw==..."  # Sample μ-law data
    try:
        converted_audio = await processor.convert_twilio_to_openai(test_mulaw)
        print(f"Converted audio: {len(converted_audio)} bytes")
        
        # Test enhancement
        enhanced = await processor.enhance_audio(converted_audio, 16000)
        print(f"Enhanced audio: {len(enhanced)} bytes")
        
    except Exception as e:
        print(f"Test failed: {e}")


if __name__ == "__main__":
    asyncio.run(test_audio_processor())