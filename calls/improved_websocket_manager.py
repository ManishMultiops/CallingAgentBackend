"""
Improved WebSocket Manager
Refactored WebSocket handling for better maintainability and reliability
"""

import asyncio
import json
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, Optional, Any, Callable
from contextlib import asynccontextmanager
from starlette.websockets import WebSocket, WebSocketState
from websockets.client import connect as ws_connect

logger = logging.getLogger(__name__)

@dataclass
class ConnectionConfig:
    """Configuration for WebSocket connections"""
    timeout: float = 30.0
    max_retry_attempts: int = 3
    retry_delay: float = 2.0
    enable_health_checks: bool = True
    health_check_interval: float = 30.0


@dataclass
class WebSocketMetrics:
    """Metrics for WebSocket connections"""
    messages_sent: int = 0
    messages_received: int = 0
    bytes_sent: int = 0
    bytes_received: int = 0
    connection_time: float = 0.0
    last_activity: float = 0.0


class WebSocketConnection(ABC):
    """Abstract base class for WebSocket connections"""
    
    def __init__(self, config: ConnectionConfig):
        self.config = config
        self.metrics = WebSocketMetrics()
        self.is_connected = False
        self.message_handlers: Dict[str, Callable] = {}
        self.health_check_task = None
        self.connection_start_time = None
    
    @abstractmethod
    async def connect(self) -> bool:
        """Establish connection"""
        pass
    
    @abstractmethod
    async def disconnect(self):
        """Close connection"""
        pass
    
    @abstractmethod
    async def send_message(self, message: dict) -> bool:
        """Send a message"""
        pass
    
    @abstractmethod
    async def receive_message(self) -> Optional[dict]:
        """Receive a message"""
        pass
    
    async def start_health_monitoring(self):
        """Start health monitoring for this connection"""
        if not self.config.enable_health_checks:
            return
        
        self.health_check_task = asyncio.create_task(self._health_monitor())
    
    async def stop_health_monitoring(self):
        """Stop health monitoring"""
        if self.health_check_task:
            self.health_check_task.cancel()
            try:
                await self.health_check_task
            except asyncio.CancelledError:
                pass
    
    async def _health_monitor(self):
        """Monitor connection health"""
        while self.is_connected:
            try:
                await asyncio.sleep(self.config.health_check_interval)
                
                if not self.is_connected:
                    break
                
                # Check if connection is still alive
                time_since_activity = asyncio.get_event_loop().time() - self.metrics.last_activity
                
                if time_since_activity > self.config.health_check_interval * 2:
                    logger.warning(f"Connection appears inactive for {time_since_activity:.1f}s")
                
                # Send ping if supported
                await self._send_ping()
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Health check error: {e}")
    
    async def _send_ping(self):
        """Send ping to check connection status"""
        try:
            # Override in subclasses for protocol-specific ping
            pass
        except Exception as e:
            logger.warning(f"Ping failed: {e}")
    
    def register_handler(self, event_type: str, handler: Callable):
        """Register a message handler for specific event types"""
        self.message_handlers[event_type] = handler
    
    def get_metrics(self) -> WebSocketMetrics:
        """Get connection metrics"""
        return self.metrics


class TwilioWebSocketConnection(WebSocketConnection):
    """Manages Twilio Media Streams WebSocket connection"""
    
    def __init__(self, websocket: WebSocket, call_id: str, config: ConnectionConfig):
        super().__init__(config)
        self.websocket = websocket
        self.call_id = call_id
        self.stream_sid = None
    
    async def connect(self) -> bool:
        """Accept Twilio WebSocket connection (if not already accepted)"""
        try:
            self.connection_start_time = asyncio.get_event_loop().time()
            
            # Check if WebSocket is already accepted
            if self.websocket.application_state == WebSocketState.CONNECTED:
                logger.info(f"Twilio WebSocket already accepted for call {self.call_id}")
                self.is_connected = True
            elif self.websocket.application_state == WebSocketState.CONNECTING:
                logger.info(f"Accepting Twilio WebSocket for call {self.call_id}")
                await self.websocket.accept()
                logger.info(f"WebSocket accepted successfully for call {self.call_id}")
                self.is_connected = True
            else:
                logger.warning(f"WebSocket in unexpected state: {self.websocket.application_state}")
                return False
            
            # Start health monitoring
            await self.start_health_monitoring()
            
            logger.info(f"Twilio WebSocket connected for call {self.call_id}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to connect Twilio WebSocket: {e}")
            import traceback
            logger.error(f"Full traceback: {traceback.format_exc()}")
            return False
    
    async def disconnect(self):
        """Close Twilio WebSocket connection"""
        self.is_connected = False
        await self.stop_health_monitoring()
        
        try:
            if self.websocket.application_state != WebSocketState.DISCONNECTED:
                await self.websocket.close()
        except Exception as e:
            logger.warning(f"Error closing Twilio WebSocket: {e}")
        
        logger.info(f"Twilio WebSocket disconnected for call {self.call_id}")
    
    async def send_message(self, message: dict) -> bool:
        """Send message to Twilio"""
        if not self.is_connected:
            return False
        
        try:
            await self.websocket.send_json(message)
            self.metrics.messages_sent += 1
            self.metrics.bytes_sent += len(json.dumps(message))
            self.metrics.last_activity = asyncio.get_event_loop().time()
            return True
            
        except Exception as e:
            logger.error(f"Failed to send Twilio message: {e}")
            return False
    
    async def receive_message(self) -> Optional[dict]:
        """Receive message from Twilio"""
        if not self.is_connected:
            return None
        
        try:
            message = await self.websocket.receive_json()
            self.metrics.messages_received += 1
            self.metrics.bytes_received += len(json.dumps(message))
            self.metrics.last_activity = asyncio.get_event_loop().time()
            
            # Handle message with registered handler
            event_type = message.get("event")
            if event_type in self.message_handlers:
                await self.message_handlers[event_type](message)
            
            return message
            
        except Exception as e:
            logger.error(f"Failed to receive Twilio message: {e}")
            return None
    
    async def _send_ping(self):
        """Send ping to Twilio"""
        ping_message = {"event": "ping"}
        await self.send_message(ping_message)


class OpenAIWebSocketConnection(WebSocketConnection):
    """Manages OpenAI Realtime API WebSocket connection"""
    
    def __init__(self, api_key: str, model: str, config: ConnectionConfig):
        super().__init__(config)
        self.api_key = api_key
        self.model = model
        self.connection = None
        self.uri = f"wss://api.openai.com/v1/realtime?model={model}"
        self.headers = {
            "Authorization": f"Bearer {api_key}",
            "OpenAI-Beta": "realtime=v1",
        }
    
    async def connect(self) -> bool:
        """Connect to OpenAI Realtime API with retry logic"""
        for attempt in range(self.config.max_retry_attempts):
            try:
                self.connection = await asyncio.wait_for(
                    ws_connect(self.uri, extra_headers=self.headers, ping_interval=None),
                    timeout=self.config.timeout
                )
                
                self.connection_start_time = asyncio.get_event_loop().time()
                self.is_connected = True
                
                # Start health monitoring
                await self.start_health_monitoring()
                
                logger.info(f"OpenAI WebSocket connected (attempt {attempt + 1})")
                return True
                
            except Exception as e:
                logger.warning(f"OpenAI connection attempt {attempt + 1} failed: {e}")
                
                if attempt < self.config.max_retry_attempts - 1:
                    delay = self.config.retry_delay * (2 ** attempt)  # Exponential backoff
                    await asyncio.sleep(delay)
        
        logger.error(f"Failed to connect to OpenAI after {self.config.max_retry_attempts} attempts")
        return False
    
    async def disconnect(self):
        """Close OpenAI WebSocket connection"""
        self.is_connected = False
        await self.stop_health_monitoring()
        
        try:
            if self.connection and not self.connection.closed:
                await self.connection.close()
        except Exception as e:
            logger.warning(f"Error closing OpenAI WebSocket: {e}")
        
        logger.info("OpenAI WebSocket disconnected")
    
    async def send_message(self, message: dict) -> bool:
        """Send message to OpenAI"""
        if not self.is_connected or not self.connection:
            return False
        
        try:
            await self.connection.send(json.dumps(message))
            self.metrics.messages_sent += 1
            self.metrics.bytes_sent += len(json.dumps(message))
            self.metrics.last_activity = asyncio.get_event_loop().time()
            return True
            
        except Exception as e:
            logger.error(f"Failed to send OpenAI message: {e}")
            return False
    
    async def receive_message(self) -> Optional[dict]:
        """Receive message from OpenAI"""
        if not self.is_connected or not self.connection:
            return None
        
        try:
            raw_message = await self.connection.recv()
            message = json.loads(raw_message)
            self.metrics.messages_received += 1
            self.metrics.bytes_received += len(raw_message)
            self.metrics.last_activity = asyncio.get_event_loop().time()
            
            # Handle message with registered handler
            event_type = message.get("type")
            
            # Log all OpenAI events for debugging
            logger.info(f"[OPENAI EVENT] Received: {event_type}")
            if event_type in ["response.created", "response.audio.delta", "response.output_audio.delta", "response.completed"]:
                logger.info(f"[OPENAI EVENT] Full message: {json.dumps(message, indent=2)}")
            elif event_type == "error":
                # Log error details for debugging
                error_info = message.get("error", {})
                error_message = error_info.get("message", "Unknown error")
                error_type = error_info.get("type", "Unknown type")
                error_code = error_info.get("code", "Unknown code")
                logger.error(f"[OPENAI ERROR] Type: {error_type}, Code: {error_code}, Message: {error_message}")
                logger.error(f"[OPENAI ERROR] Full error message: {json.dumps(message, indent=2)}")
            
            if event_type in self.message_handlers:
                logger.debug(f"Calling handler for {event_type}")
                await self.message_handlers[event_type](message)
            else:
                logger.debug(f"No handler registered for event type: {event_type}")
            
            return message
            
        except Exception as e:
            logger.error(f"Failed to receive OpenAI message: {e}")
            return None


class WebSocketManager:
    """Manages multiple WebSocket connections and coordinates communication"""
    
    def __init__(self, call_id: str, config: Optional[ConnectionConfig] = None):
        self.call_id = call_id
        self.config = config or ConnectionConfig()
        self.twilio_connection: Optional[TwilioWebSocketConnection] = None
        self.openai_connection: Optional[OpenAIWebSocketConnection] = None
        self.message_bridges: Dict[str, str] = {}  # Event type mappings
        self.running_tasks = set()
        self.is_active = False
    
    async def initialize_connections(self, 
                                   twilio_websocket: WebSocket,
                                   openai_api_key: str,
                                   openai_model: str = "gpt-4o-realtime-preview-2024-12-17") -> bool:
        """Initialize both Twilio and OpenAI connections"""
        try:
            # Create Twilio connection
            self.twilio_connection = TwilioWebSocketConnection(
                twilio_websocket, 
                self.call_id, 
                self.config
            )
            
            # Create OpenAI connection
            self.openai_connection = OpenAIWebSocketConnection(
                openai_api_key,
                openai_model,
                self.config
            )
            
            # Set up message bridges
            self._setup_message_bridges()
            
            logger.info(f"WebSocket connections initialized for call {self.call_id}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to initialize WebSocket connections: {e}")
            return False
    
    def _setup_message_bridges(self):
        """Setup automatic message bridging between Twilio and OpenAI"""
        if not self.twilio_connection or not self.openai_connection:
            return
        
        # Bridge media events from Twilio to OpenAI
        self.twilio_connection.register_handler("media", self._bridge_twilio_to_openai)
        
        # Bridge audio events from OpenAI to Twilio
        self.openai_connection.register_handler("response.audio.delta", self._bridge_openai_to_twilio)
        self.openai_connection.register_handler("response.output_audio.delta", self._bridge_openai_to_twilio)
        
        # Handle connection events
        self.twilio_connection.register_handler("start", self._handle_twilio_start)
        self.openai_connection.register_handler("response.created", self._handle_openai_response_created)
    
    async def _bridge_twilio_to_openai(self, twilio_message: dict):
        """Bridge media events from Twilio to OpenAI"""
        # This would contain the audio processing logic
        logger.debug(f"Bridging Twilio media to OpenAI for call {self.call_id}")
    
    async def _bridge_openai_to_twilio(self, openai_message: dict):
        """Bridge audio events from OpenAI to Twilio"""
        # This would contain the audio processing logic
        logger.debug(f"Bridging OpenAI audio to Twilio for call {self.call_id}")
    
    async def _handle_twilio_start(self, message: dict):
        """Handle Twilio connection start event"""
        self.twilio_connection.stream_sid = message.get("start", {}).get("streamSid")
        logger.info(f"Twilio stream started: {self.twilio_connection.stream_sid}")
    
    async def _handle_openai_response_created(self, message: dict):
        """Handle OpenAI response creation"""
        logger.info("OpenAI response created")
    
    async def start_communication(self) -> bool:
        """Start bidirectional communication between connections"""
        if not self.twilio_connection or not self.openai_connection:
            logger.error("Connections not initialized")
            return False
        
        try:
            logger.info("Starting WebSocket communication tasks...")
            
            # Start both connection tasks
            twilio_task = asyncio.create_task(self._consume_twilio())
            openai_task = asyncio.create_task(self._consume_openai())
            
            self.running_tasks.add(twilio_task)
            self.running_tasks.add(openai_task)
            
            self.is_active = True
            
            logger.info("WebSocket communication started successfully")
            
            # Wait for first completion (either connection ends)
            done, pending = await asyncio.wait(
                {twilio_task, openai_task},
                return_when=asyncio.FIRST_COMPLETED
            )
            
            logger.info("WebSocket communication ended, cleaning up...")
            
            # Cancel remaining tasks
            for task in pending:
                task.cancel()
                self.running_tasks.discard(task)
            
            # Check for exceptions
            for task in done:
                if task.exception():
                    logger.error(f"WebSocket task failed: {task.exception()}")
                    # Don't re-raise, just log the error
                    # raise task.exception()
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to start WebSocket communication: {e}")
            import traceback
            logger.error(f"Communication traceback: {traceback.format_exc()}")
            return False
    
    async def _consume_twilio(self):
        """Consume messages from Twilio"""
        try:
            logger.info("Starting Twilio message consumption")
            while self.twilio_connection and self.twilio_connection.is_connected:
                try:
                    message = await self.twilio_connection.receive_message()
                    if message is None:
                        logger.info("Twilio message consumption ended (no more messages)")
                        break
                except Exception as e:
                    logger.error(f"Error receiving Twilio message: {e}")
                    # Continue consuming unless it's a critical error
                    if "websocket" in str(e).lower() and "close" in str(e).lower():
                        logger.info("Twilio WebSocket closed")
                        break
                    await asyncio.sleep(0.1)  # Brief pause before retrying
                    
        except Exception as e:
            logger.error(f"Twilio consumption error: {e}")
        finally:
            logger.info("Twilio consumption finished")
            if self.twilio_connection:
                self.twilio_connection.is_connected = False
    
    async def _consume_openai(self):
        """Consume messages from OpenAI"""
        try:
            logger.info("Starting OpenAI message consumption")
            while self.openai_connection and self.openai_connection.is_connected:
                try:
                    message = await self.openai_connection.receive_message()
                    if message is None:
                        logger.info("OpenAI message consumption ended (no more messages)")
                        break
                except Exception as e:
                    logger.error(f"Error receiving OpenAI message: {e}")
                    # Continue consuming unless it's a critical error
                    if "websocket" in str(e).lower() and "close" in str(e).lower():
                        logger.info("OpenAI WebSocket closed")
                        break
                    await asyncio.sleep(0.1)  # Brief pause before retrying
                    
        except Exception as e:
            logger.error(f"OpenAI consumption error: {e}")
        finally:
            logger.info("OpenAI consumption finished")
            if self.openai_connection:
                self.openai_connection.is_connected = False
    
    async def send_to_twilio(self, message: dict) -> bool:
        """Send message to Twilio"""
        if not self.twilio_connection:
            return False
        return await self.twilio_connection.send_message(message)
    
    async def send_to_openai(self, message: dict) -> bool:
        """Send message to OpenAI"""
        if not self.openai_connection:
            return False
        return await self.openai_connection.send_message(message)
    
    async def stop(self):
        """Stop all WebSocket activities"""
        self.is_active = False
        
        # Cancel running tasks
        for task in self.running_tasks:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        self.running_tasks.clear()
        
        # Close connections
        if self.twilio_connection:
            await self.twilio_connection.disconnect()
        
        if self.openai_connection:
            await self.openai_connection.disconnect()
        
        logger.info(f"WebSocket manager stopped for call {self.call_id}")
    
    def get_metrics(self) -> Dict[str, WebSocketMetrics]:
        """Get metrics from all connections"""
        metrics = {}
        
        if self.twilio_connection:
            metrics['twilio'] = self.twilio_connection.get_metrics()
        
        if self.openai_connection:
            metrics['openai'] = self.openai_connection.get_metrics()
        
        return metrics


@asynccontextmanager
async def web_socket_manager(call_id: str, 
                           twilio_websocket: WebSocket,
                           openai_api_key: str,
                           config: Optional[ConnectionConfig] = None):
    """Context manager for WebSocket operations"""
    manager = WebSocketManager(call_id, config)
    
    try:
        # Initialize connections
        if not await manager.initialize_connections(twilio_websocket, openai_api_key):
            raise RuntimeError("Failed to initialize WebSocket connections")
        
        yield manager
        
    finally:
        await manager.stop()


# Example usage
async def example_usage():
    """Example of how to use the improved WebSocket manager"""
    
    # Configuration
    config = ConnectionConfig(
        timeout=30.0,
        max_retry_attempts=3,
        enable_health_checks=True
    )
    
    # Create manager (would be called from your WebSocket handler)
    # manager = WebSocketManager(call_id="123", config=config)
    
    # Initialize connections
    # success = await manager.initialize_connections(
    #     websocket=websocket,
    #     openai_api_key="your-api-key"
    # )
    
    # if success:
    #     # Start communication
    #     await manager.start_communication()


if __name__ == "__main__":
    asyncio.run(example_usage())