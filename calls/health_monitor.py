"""
Health Monitor and Performance Dashboard
Real-time monitoring and alerting for the improved realtime pipeline
"""

import asyncio
import json
import logging
import time
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Any
from datetime import datetime, timedelta
from django.core.cache import cache
from django.conf import settings
import psutil
import structlog

logger = structlog.get_logger(__name__)

@dataclass
class SystemMetrics:
    """System-level metrics"""
    timestamp: float
    cpu_percent: float
    memory_usage_mb: float
    memory_percent: float
    active_calls: int
    total_bytes_processed: int
    total_audio_chunks: int
    error_rate: float

@dataclass
class CallHealthMetrics:
    """Per-call health metrics"""
    call_id: str
    start_time: float
    duration: float
    audio_chunks_processed: int
    bytes_processed: int
    responses_generated: int
    errors_encountered: int
    memory_usage_mb: float
    buffer_size_max: int
    audio_queue_size: int
    connection_status: str
    last_activity: float

@dataclass
class Alert:
    """Alert configuration and status"""
    alert_id: str
    alert_type: str
    severity: str  # INFO, WARNING, ERROR, CRITICAL
    message: str
    call_id: Optional[str] = None
    timestamp: float = None
    resolved: bool = False
    
    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = time.time()

class HealthMonitor:
    """
    Main health monitoring system for the realtime pipeline.
    Tracks system health, call-level metrics, and provides alerting.
    """
    
    def __init__(self):
        self.active_monitors: Dict[str, CallHealthMetrics] = {}
        self.alert_history: List[Alert] = []
        self.monitoring_tasks: Dict[str, asyncio.Task] = {}
        self.is_running = False
        
        # Configuration from settings
        self.config = {
            'memory_threshold_mb': getattr(settings, 'HEALTH_MEMORY_THRESHOLD', 500),
            'error_rate_threshold': getattr(settings, 'HEALTH_ERROR_RATE_THRESHOLD', 0.1),
            'call_duration_threshold': getattr(settings, 'HEALTH_CALL_DURATION_THRESHOLD', 3600),  # 1 hour
            'buffer_size_threshold': getattr(settings, 'HEALTH_BUFFER_SIZE_THRESHOLD', 10 * 1024 * 1024),  # 10MB
            'health_check_interval': getattr(settings, 'HEALTH_CHECK_INTERVAL', 30),
            'enable_alerts': getattr(settings, 'HEALTH_ENABLE_ALERTS', True),
        }
    
    async def start_monitoring(self):
        """Start the health monitoring system"""
        if self.is_running:
            return
        
        self.is_running = True
        
        # Start system health monitoring
        self.monitoring_tasks['system'] = asyncio.create_task(self._monitor_system_health())
        
        # Start alert processing
        self.monitoring_tasks['alerts'] = asyncio.create_task(self._process_alerts())
        
        logger.info("Health monitoring system started")
    
    async def stop_monitoring(self):
        """Stop the health monitoring system"""
        self.is_running = False
        
        # Cancel all monitoring tasks
        for task in self.monitoring_tasks.values():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        
        self.monitoring_tasks.clear()
        logger.info("Health monitoring system stopped")
    
    def register_call(self, call_id: str, initial_metrics: CallHealthMetrics):
        """Register a new call for monitoring"""
        self.active_monitors[call_id] = initial_metrics
        logger.info(f"Call {call_id} registered for monitoring")
    
    def update_call_metrics(self, call_id: str, metrics: CallHealthMetrics):
        """Update metrics for a monitored call"""
        if call_id in self.active_monitors:
            self.active_monitors[call_id] = metrics
        else:
            logger.warning(f"Received metrics for unregistered call: {call_id}")
    
    def unregister_call(self, call_id: str):
        """Unregister a call from monitoring"""
        if call_id in self.active_monitors:
            del self.active_monitors[call_id]
            logger.info(f"Call {call_id} unregistered from monitoring")
    
    async def _monitor_system_health(self):
        """Monitor overall system health"""
        while self.is_running:
            try:
                # Collect system metrics
                metrics = await self._collect_system_metrics()
                
                # Check for alerts
                await self._check_system_health_alerts(metrics)
                
                # Cache metrics for dashboard
                await self._cache_system_metrics(metrics)
                
                # Clean up old data
                await self._cleanup_old_data()
                
                await asyncio.sleep(self.config['health_check_interval'])
                
            except Exception as e:
                logger.error(f"Error in system health monitoring: {e}")
                await asyncio.sleep(self.config['health_check_interval'])
    
    async def _collect_system_metrics(self) -> SystemMetrics:
        """Collect current system metrics"""
        # Get system metrics
        cpu_percent = psutil.cpu_percent(interval=1)
        memory = psutil.virtual_memory()
        
        # Get aggregate call metrics
        active_calls = len(self.active_monitors)
        total_audio_chunks = sum(m.audio_chunks_processed for m in self.active_monitors.values())
        total_bytes = sum(m.bytes_processed for m in self.active_monitors.values())
        
        # Calculate error rate
        total_errors = sum(m.errors_encountered for m in self.active_monitors.values())
        total_operations = sum(m.audio_chunks_processed + m.responses_generated for m in self.active_monitors.values())
        error_rate = total_errors / max(total_operations, 1)
        
        return SystemMetrics(
            timestamp=time.time(),
            cpu_percent=cpu_percent,
            memory_usage_mb=memory.used / 1024 / 1024,
            memory_percent=memory.percent,
            active_calls=active_calls,
            total_bytes_processed=total_bytes,
            total_audio_chunks=total_audio_chunks,
            error_rate=error_rate
        )
    
    async def _check_system_health_alerts(self, metrics: SystemMetrics):
        """Check system health and generate alerts if needed"""
        alerts = []
        
        # High memory usage
        if metrics.memory_usage_mb > self.config['memory_threshold_mb']:
            alerts.append(Alert(
                alert_id=f"memory_high_{int(time.time())}",
                alert_type="MEMORY_HIGH",
                severity="WARNING",
                message=f"High memory usage: {metrics.memory_usage_mb:.1f}MB"
            ))
        
        # High error rate
        if metrics.error_rate > self.config['error_rate_threshold']:
            alerts.append(Alert(
                alert_id=f"error_rate_high_{int(time.time())}",
                alert_type="ERROR_RATE_HIGH",
                severity="ERROR",
                message=f"High error rate: {metrics.error_rate:.2%}"
            ))
        
        # High CPU usage
        if metrics.cpu_percent > 80:
            alerts.append(Alert(
                alert_id=f"cpu_high_{int(time.time())}",
                alert_type="CPU_HIGH",
                severity="WARNING",
                message=f"High CPU usage: {metrics.cpu_percent:.1f}%"
            ))
        
        # Many active calls
        if metrics.active_calls > 100:
            alerts.append(Alert(
                alert_id=f"high_call_volume_{int(time.time())}",
                alert_type="HIGH_CALL_VOLUME",
                severity="INFO",
                message=f"High call volume: {metrics.active_calls} active calls"
            ))
        
        # Process alerts
        for alert in alerts:
            await self._handle_alert(alert)
    
    async def _check_call_health_alerts(self, call_metrics: CallHealthMetrics):
        """Check individual call health and generate alerts"""
        alerts = []
        
        # Long-running call
        if call_metrics.duration > self.config['call_duration_threshold']:
            alerts.append(Alert(
                alert_id=f"long_call_{call_metrics.call_id}",
                alert_type="LONG_CALL",
                severity="WARNING",
                message=f"Call running for {call_metrics.duration/60:.1f} minutes",
                call_id=call_metrics.call_id
            ))
        
        # High error count
        if call_metrics.errors_encountered > 10:
            alerts.append(Alert(
                alert_id=f"high_errors_{call_metrics.call_id}",
                alert_type="HIGH_ERRORS",
                severity="ERROR",
                message=f"Call has {call_metrics.errors_encountered} errors",
                call_id=call_metrics.call_id
            ))
        
        # Large buffer size
        if call_metrics.buffer_size_max > self.config['buffer_size_threshold']:
            alerts.append(Alert(
                alert_id=f"large_buffer_{call_metrics.call_id}",
                alert_type="LARGE_BUFFER",
                severity="WARNING",
                message=f"Call buffer reached {call_metrics.buffer_size_max/1024/1024:.1f}MB",
                call_id=call_metrics.call_id
            ))
        
        # Process alerts
        for alert in alerts:
            await self._handle_alert(alert)
    
    async def _handle_alert(self, alert: Alert):
        """Handle an alert (log, notify, etc.)"""
        self.alert_history.append(alert)
        
        # Log the alert
        log_level = {
            'INFO': logging.INFO,
            'WARNING': logging.WARNING,
            'ERROR': logging.ERROR,
            'CRITICAL': logging.Critical
        }.get(alert.severity, logging.INFO)
        
        logger.log(log_level, f"ALERT: {alert.message}", extra={
            'alert_id': alert.alert_id,
            'alert_type': alert.alert_type,
            'call_id': alert.call_id
        })
        
        # Cache recent alerts for dashboard
        await self._cache_alert(alert)
        
        # Here you could add additional notification methods:
        # - Send to monitoring service (Datadog, New Relic, etc.)
        # - Send email/SMS for critical alerts
        # - Send to Slack/Teams webhook
        # - etc.
    
    async def _process_alerts(self):
        """Process alert lifecycle (cleanup old alerts, check for resolution)"""
        while self.is_running:
            try:
                # Check for alert resolution
                current_time = time.time()
                
                for alert in self.alert_history:
                    if not alert.resolved:
                        # Check if conditions are still met
                        resolved = await self._check_alert_resolution(alert)
                        if resolved:
                            alert.resolved = True
                            logger.info(f"Alert resolved: {alert.alert_id}")
                
                # Clean up old alerts (keep last 100)
                if len(self.alert_history) > 100:
                    self.alert_history = self.alert_history[-100:]
                
                await asyncio.sleep(60)  # Check every minute
                
            except Exception as e:
                logger.error(f"Error in alert processing: {e}")
                await asyncio.sleep(60)
    
    async def _check_alert_resolution(self, alert: Alert) -> bool:
        """Check if an alert condition has been resolved"""
        current_time = time.time()
        
        # Memory alerts resolve when memory drops
        if alert.alert_type == "MEMORY_HIGH":
            memory = psutil.virtual_memory()
            return memory.used / 1024 / 1024 < self.config['memory_threshold_mb'] * 0.8
        
        # CPU alerts resolve when CPU drops
        elif alert.alert_type == "CPU_HIGH":
            cpu_percent = psutil.cpu_percent(interval=1)
            return cpu_percent < 70
        
        # Error rate alerts resolve when error rate drops
        elif alert.alert_type == "ERROR_RATE_HIGH":
            total_errors = sum(m.errors_encountered for m in self.active_monitors.values())
            total_operations = sum(m.audio_chunks_processed + m.responses_generated for m in self.active_monitors.values())
            current_error_rate = total_errors / max(total_operations, 1)
            return current_error_rate < self.config['error_rate_threshold'] * 0.5
        
        # Call-specific alerts resolve when call ends
        elif alert.call_id:
            return alert.call_id not in self.active_monitors
        
        return False
    
    async def _cache_system_metrics(self, metrics: SystemMetrics):
        """Cache system metrics for dashboard access"""
        cache_key = "health:system_metrics"
        cache.set(cache_key, asdict(metrics), 300)  # Cache for 5 minutes
        
        # Also cache individual metrics for trend analysis
        timestamp = int(metrics.timestamp)
        
        # Store in time-series format
        cache_key = f"health:metrics:{timestamp}"
        cache.set(cache_key, asdict(metrics), 3600)  # Keep for 1 hour
    
    async def _cache_alert(self, alert: Alert):
        """Cache recent alerts for dashboard"""
        cache_key = "health:recent_alerts"
        
        # Get existing alerts
        existing_alerts = cache.get(cache_key, [])
        
        # Add new alert
        existing_alerts.append(asdict(alert))
        
        # Keep only last 50 alerts
        existing_alerts = existing_alerts[-50:]
        
        cache.set(cache_key, existing_alerts, 3600)  # Cache for 1 hour
    
    async def _cleanup_old_data(self):
        """Clean up old monitoring data"""
        current_time = time.time()
        cutoff_time = current_time - 3600  # 1 hour ago
        
        # Clean up old metric cache entries
        pattern = "health:metrics:"
        
        # This is a simplified cleanup - in production you might use Redis
        # or a proper time-series database
        
        # Remove old call registrations (calls that haven't been updated)
        dead_calls = []
        for call_id, metrics in self.active_monitors.items():
            if current_time - metrics.last_activity > 1800:  # 30 minutes
                dead_calls.append(call_id)
        
        for call_id in dead_calls:
            logger.info(f"Removing inactive call from monitoring: {call_id}")
            self.unregister_call(call_id)
    
    def get_dashboard_data(self) -> Dict[str, Any]:
        """Get current dashboard data"""
        current_time = time.time()
        
        # System metrics
        system_metrics = cache.get("health:system_metrics")
        
        # Active calls
        active_calls = []
        for call_id, metrics in self.active_monitors.items():
            call_data = asdict(metrics)
            call_data['duration_minutes'] = metrics.duration / 60
            active_calls.append(call_data)
        
        # Recent alerts
        recent_alerts = cache.get("health:recent_alerts", [])
        
        # Calculate trends
        trends = self._calculate_trends()
        
        return {
            'system_metrics': system_metrics,
            'active_calls': active_calls,
            'recent_alerts': recent_alerts,
            'trends': trends,
            'monitoring_status': 'running' if self.is_running else 'stopped',
            'total_active_calls': len(active_calls),
            'last_updated': current_time
        }
    
    def _calculate_trends(self) -> Dict[str, Any]:
        """Calculate trends from recent metrics"""
        # Get recent metrics (last 10 data points)
        current_time = time.time()
        recent_metrics = []
        
        for i in range(10):
            timestamp = int(current_time - (i * 300))  # Every 5 minutes
            cache_key = f"health:metrics:{timestamp}"
            metrics = cache.get(cache_key)
            if metrics:
                recent_metrics.append(metrics)
        
        if len(recent_metrics) < 2:
            return {}
        
        # Calculate trends
        memory_values = [m['memory_usage_mb'] for m in recent_metrics]
        cpu_values = [m['cpu_percent'] for m in recent_metrics]
        error_rate_values = [m['error_rate'] for m in recent_metrics]
        
        return {
            'memory_trend': 'increasing' if memory_values[-1] > memory_values[0] else 'decreasing',
            'cpu_trend': 'increasing' if cpu_values[-1] > cpu_values[0] else 'decreasing',
            'error_rate_trend': 'increasing' if error_rate_values[-1] > error_rate_values[0] else 'decreasing',
            'data_points': len(recent_metrics)
        }


# Global health monitor instance
health_monitor = HealthMonitor()


# API endpoints for dashboard
async def get_health_status():
    """Get current health status for API endpoint"""
    return health_monitor.get_dashboard_data()


async def get_call_health(call_id: str):
    """Get health status for specific call"""
    if call_id in health_monitor.active_monitors:
        return asdict(health_monitor.active_monitors[call_id])
    else:
        return {"error": "Call not found in monitoring"}


async def get_alerts(limit: int = 20):
    """Get recent alerts"""
    recent_alerts = cache.get("health:recent_alerts", [])
    return recent_alerts[-limit:]


# Context manager for call monitoring
@asynccontextmanager
async def monitor_call(call_id: str):
    """Context manager for monitoring a call lifecycle"""
    try:
        # Register call for monitoring
        initial_metrics = CallHealthMetrics(
            call_id=call_id,
            start_time=time.time(),
            duration=0,
            audio_chunks_processed=0,
            bytes_processed=0,
            responses_generated=0,
            errors_encountered=0,
            memory_usage_mb=0,
            buffer_size_max=0,
            audio_queue_size=0,
            connection_status="connecting",
            last_activity=time.time()
        )
        
        health_monitor.register_call(call_id, initial_metrics)
        
        yield
        
    finally:
        # Unregister call when done
        health_monitor.unregister_call(call_id)


# Utility functions for integration
def create_call_metrics(call_id: str, **kwargs) -> CallHealthMetrics:
    """Create call health metrics with defaults"""
    defaults = {
        'call_id': call_id,
        'start_time': time.time(),
        'duration': 0,
        'audio_chunks_processed': 0,
        'bytes_processed': 0,
        'responses_generated': 0,
        'errors_encountered': 0,
        'memory_usage_mb': 0,
        'buffer_size_max': 0,
        'audio_queue_size': 0,
        'connection_status': 'active',
        'last_activity': time.time()
    }
    
    defaults.update(kwargs)
    return CallHealthMetrics(**defaults)


# Auto-start monitoring when module is imported
async def initialize_health_monitoring():
    """Initialize health monitoring system"""
    await health_monitor.start_monitoring()
    logger.info("Health monitoring initialized")


# For Django management command
class HealthMonitoringCommand:
    """Django management command for health monitoring"""
    
    @staticmethod
    async def start():
        """Start health monitoring"""
        await initialize_health_monitoring()
        print("Health monitoring started. Press Ctrl+C to stop.")
        
        try:
            while True:
                await asyncio.sleep(10)
        except KeyboardInterrupt:
            await health_monitor.stop_monitoring()
            print("Health monitoring stopped.")


if __name__ == "__main__":
    # Run health monitoring as standalone script
    asyncio.run(HealthMonitoringCommand.start())