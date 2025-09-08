#!/usr/bin/env python3
"""
Performance monitoring and alerting system for CryptoML trading system.

This module provides comprehensive monitoring of:
- System performance metrics
- Trading performance metrics
- Model performance metrics
- Real-time alerting capabilities
"""

import logging
import time
import psutil
import threading
from datetime import datetime, timedelta
from typing import Dict, Any, List, Optional, Callable
from dataclasses import dataclass, asdict
from enum import Enum
import json


class AlertLevel(Enum):
    """Alert severity levels."""
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"


@dataclass
class SystemMetrics:
    """System performance metrics."""
    timestamp: datetime
    cpu_percent: float
    memory_percent: float
    disk_usage_percent: float
    network_io: Dict[str, int]
    process_count: int
    load_average: List[float]


@dataclass
class TradingMetrics:
    """Trading performance metrics."""
    timestamp: datetime
    portfolio_value: float
    daily_pnl: float
    total_pnl: float
    drawdown: float
    sharpe_ratio: float
    win_rate: float
    total_trades: int
    active_positions: int
    api_latency: float


@dataclass
class ModelMetrics:
    """ML model performance metrics."""
    timestamp: datetime
    model_name: str
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    prediction_latency: float
    memory_usage: float
    last_training_time: datetime


@dataclass
class Alert:
    """Performance alert."""
    timestamp: datetime
    level: AlertLevel
    category: str
    message: str
    metrics: Dict[str, Any]
    resolved: bool = False


class PerformanceMonitor:
    """
    Comprehensive performance monitoring system.
    
    Features:
    - Real-time system metrics collection
    - Trading performance tracking
    - ML model performance monitoring
    - Configurable alerting thresholds
    - Alert history and management
    """
    
    def __init__(self, 
                 collection_interval: int = 60,
                 alert_handlers: Optional[List[Callable]] = None):
        """
        Initialize performance monitor.
        
        Args:
            collection_interval: Metrics collection interval in seconds
            alert_handlers: List of alert handler functions
        """
        self.collection_interval = collection_interval
        self.alert_handlers = alert_handlers or []
        self.is_running = False
        self.metrics_history: Dict[str, List] = {
            'system': [],
            'trading': [],
            'model': []
        }
        self.alerts: List[Alert] = []
        self.alert_thresholds = self._get_default_thresholds()
        self.logger = logging.getLogger(__name__)
        self._monitor_thread = None
        
    def _get_default_thresholds(self) -> Dict[str, Dict[str, float]]:
        """Get default alerting thresholds."""
        return {
            'system': {
                'cpu_percent': 80.0,
                'memory_percent': 85.0,
                'disk_usage_percent': 90.0
            },
            'trading': {
                'max_drawdown': -0.15,  # 15% max drawdown
                'daily_loss_limit': -0.10,  # 10% daily loss limit
                'min_sharpe_ratio': 0.5,
                'api_latency_ms': 1000.0
            },
            'model': {
                'min_accuracy': 0.55,
                'min_precision': 0.50,
                'max_prediction_latency_ms': 500.0,
                'max_memory_mb': 1024.0
            }
        }
    
    def start_monitoring(self):
        """Start the performance monitoring system."""
        if self.is_running:
            self.logger.warning("Performance monitor already running")
            return
            
        self.is_running = True
        self._monitor_thread = threading.Thread(target=self._monitoring_loop, daemon=True)
        self._monitor_thread.start()
        self.logger.info("Performance monitoring started")
        
    def stop_monitoring(self):
        """Stop the performance monitoring system."""
        self.is_running = False
        if self._monitor_thread:
            self._monitor_thread.join(timeout=5.0)
        self.logger.info("Performance monitoring stopped")
        
    def _monitoring_loop(self):
        """Main monitoring loop."""
        while self.is_running:
            try:
                # Collect system metrics
                system_metrics = self._collect_system_metrics()
                self.metrics_history['system'].append(system_metrics)
                self._check_system_alerts(system_metrics)
                
                # Keep only last 1000 entries to prevent memory growth
                if len(self.metrics_history['system']) > 1000:
                    self.metrics_history['system'] = self.metrics_history['system'][-1000:]
                
                time.sleep(self.collection_interval)
                
            except Exception as e:
                self.logger.error(f"Error in monitoring loop: {e}")
                time.sleep(self.collection_interval)
    
    def _collect_system_metrics(self) -> SystemMetrics:
        """Collect current system performance metrics."""
        try:
            # Get CPU usage
            cpu_percent = psutil.cpu_percent(interval=1)
            
            # Get memory usage
            memory = psutil.virtual_memory()
            memory_percent = memory.percent
            
            # Get disk usage
            disk = psutil.disk_usage('/')
            disk_usage_percent = (disk.used / disk.total) * 100
            
            # Get network I/O
            network = psutil.net_io_counters()
            network_io = {
                'bytes_sent': network.bytes_sent,
                'bytes_recv': network.bytes_recv
            }
            
            # Get process count
            process_count = len(psutil.pids())
            
            # Get load average (Unix-like systems only)
            try:
                load_average = list(psutil.getloadavg())
            except (AttributeError, OSError):
                load_average = [0.0, 0.0, 0.0]  # Fallback for Windows
                
            return SystemMetrics(
                timestamp=datetime.now(),
                cpu_percent=cpu_percent,
                memory_percent=memory_percent,
                disk_usage_percent=disk_usage_percent,
                network_io=network_io,
                process_count=process_count,
                load_average=load_average
            )
            
        except Exception as e:
            self.logger.error(f"Error collecting system metrics: {e}")
            return SystemMetrics(
                timestamp=datetime.now(),
                cpu_percent=0.0,
                memory_percent=0.0,
                disk_usage_percent=0.0,
                network_io={'bytes_sent': 0, 'bytes_recv': 0},
                process_count=0,
                load_average=[0.0, 0.0, 0.0]
            )
    
    def add_trading_metrics(self, metrics: TradingMetrics):
        """Add trading performance metrics."""
        self.metrics_history['trading'].append(metrics)
        self._check_trading_alerts(metrics)
        
        # Keep only last 1000 entries
        if len(self.metrics_history['trading']) > 1000:
            self.metrics_history['trading'] = self.metrics_history['trading'][-1000:]
    
    def add_model_metrics(self, metrics: ModelMetrics):
        """Add model performance metrics."""
        self.metrics_history['model'].append(metrics)
        self._check_model_alerts(metrics)
        
        # Keep only last 1000 entries  
        if len(self.metrics_history['model']) > 1000:
            self.metrics_history['model'] = self.metrics_history['model'][-1000:]
    
    def _check_system_alerts(self, metrics: SystemMetrics):
        """Check system metrics against alert thresholds."""
        thresholds = self.alert_thresholds['system']
        
        # CPU usage alert
        if metrics.cpu_percent > thresholds['cpu_percent']:
            self._create_alert(
                AlertLevel.WARNING,
                'system',
                f'High CPU usage: {metrics.cpu_percent:.1f}%',
                {'cpu_percent': metrics.cpu_percent}
            )
        
        # Memory usage alert
        if metrics.memory_percent > thresholds['memory_percent']:
            self._create_alert(
                AlertLevel.WARNING,
                'system',
                f'High memory usage: {metrics.memory_percent:.1f}%',
                {'memory_percent': metrics.memory_percent}
            )
        
        # Disk usage alert
        if metrics.disk_usage_percent > thresholds['disk_usage_percent']:
            self._create_alert(
                AlertLevel.ERROR,
                'system',
                f'High disk usage: {metrics.disk_usage_percent:.1f}%',
                {'disk_usage_percent': metrics.disk_usage_percent}
            )
    
    def _check_trading_alerts(self, metrics: TradingMetrics):
        """Check trading metrics against alert thresholds."""
        thresholds = self.alert_thresholds['trading']
        
        # Drawdown alert
        if metrics.drawdown < thresholds['max_drawdown']:
            self._create_alert(
                AlertLevel.ERROR,
                'trading',
                f'High drawdown: {metrics.drawdown:.2%}',
                {'drawdown': metrics.drawdown}
            )
        
        # Daily loss alert
        if metrics.daily_pnl < thresholds['daily_loss_limit']:
            self._create_alert(
                AlertLevel.WARNING,
                'trading',
                f'Daily loss limit reached: {metrics.daily_pnl:.2%}',
                {'daily_pnl': metrics.daily_pnl}
            )
        
        # Low Sharpe ratio alert
        if metrics.sharpe_ratio < thresholds['min_sharpe_ratio']:
            self._create_alert(
                AlertLevel.INFO,
                'trading',
                f'Low Sharpe ratio: {metrics.sharpe_ratio:.2f}',
                {'sharpe_ratio': metrics.sharpe_ratio}
            )
        
        # API latency alert
        if metrics.api_latency > thresholds['api_latency_ms']:
            self._create_alert(
                AlertLevel.WARNING,
                'trading',
                f'High API latency: {metrics.api_latency:.0f}ms',
                {'api_latency': metrics.api_latency}
            )
    
    def _check_model_alerts(self, metrics: ModelMetrics):
        """Check model metrics against alert thresholds."""
        thresholds = self.alert_thresholds['model']
        
        # Low accuracy alert
        if metrics.accuracy < thresholds['min_accuracy']:
            self._create_alert(
                AlertLevel.WARNING,
                'model',
                f'Low model accuracy for {metrics.model_name}: {metrics.accuracy:.2%}',
                {'model_name': metrics.model_name, 'accuracy': metrics.accuracy}
            )
        
        # Low precision alert
        if metrics.precision < thresholds['min_precision']:
            self._create_alert(
                AlertLevel.INFO,
                'model',
                f'Low precision for {metrics.model_name}: {metrics.precision:.2%}',
                {'model_name': metrics.model_name, 'precision': metrics.precision}
            )
        
        # High prediction latency alert
        if metrics.prediction_latency > thresholds['max_prediction_latency_ms']:
            self._create_alert(
                AlertLevel.WARNING,
                'model',
                f'High prediction latency for {metrics.model_name}: {metrics.prediction_latency:.0f}ms',
                {'model_name': metrics.model_name, 'prediction_latency': metrics.prediction_latency}
            )
        
        # High memory usage alert
        if metrics.memory_usage > thresholds['max_memory_mb']:
            self._create_alert(
                AlertLevel.WARNING,
                'model',
                f'High memory usage for {metrics.model_name}: {metrics.memory_usage:.0f}MB',
                {'model_name': metrics.model_name, 'memory_usage': metrics.memory_usage}
            )
    
    def _create_alert(self, level: AlertLevel, category: str, message: str, metrics: Dict[str, Any]):
        """Create and handle a new alert."""
        alert = Alert(
            timestamp=datetime.now(),
            level=level,
            category=category,
            message=message,
            metrics=metrics
        )
        
        self.alerts.append(alert)
        
        # Keep only last 1000 alerts
        if len(self.alerts) > 1000:
            self.alerts = self.alerts[-1000:]
        
        # Log the alert
        if level == AlertLevel.CRITICAL:
            self.logger.critical(f"[{category.upper()}] {message}")
        elif level == AlertLevel.ERROR:
            self.logger.error(f"[{category.upper()}] {message}")
        elif level == AlertLevel.WARNING:
            self.logger.warning(f"[{category.upper()}] {message}")
        else:
            self.logger.info(f"[{category.upper()}] {message}")
        
        # Call alert handlers
        for handler in self.alert_handlers:
            try:
                handler(alert)
            except Exception as e:
                self.logger.error(f"Error calling alert handler: {e}")
    
    def get_current_metrics(self) -> Dict[str, Any]:
        """Get current performance metrics summary."""
        summary = {}
        
        # System metrics
        if self.metrics_history['system']:
            latest_system = self.metrics_history['system'][-1]
            summary['system'] = asdict(latest_system)
        
        # Trading metrics
        if self.metrics_history['trading']:
            latest_trading = self.metrics_history['trading'][-1]
            summary['trading'] = asdict(latest_trading)
        
        # Model metrics
        if self.metrics_history['model']:
            latest_models = {}
            for metrics in reversed(self.metrics_history['model']):
                if metrics.model_name not in latest_models:
                    latest_models[metrics.model_name] = asdict(metrics)
            summary['models'] = latest_models
        
        return summary
    
    def get_recent_alerts(self, hours: int = 24) -> List[Alert]:
        """Get alerts from the last N hours."""
        cutoff_time = datetime.now() - timedelta(hours=hours)
        return [alert for alert in self.alerts if alert.timestamp >= cutoff_time]
    
    def get_metrics_history(self, 
                           metric_type: str, 
                           hours: int = 24) -> List[Dict[str, Any]]:
        """Get metrics history for the last N hours."""
        if metric_type not in self.metrics_history:
            return []
        
        cutoff_time = datetime.now() - timedelta(hours=hours)
        return [
            asdict(metrics) for metrics in self.metrics_history[metric_type]
            if metrics.timestamp >= cutoff_time
        ]
    
    def update_alert_thresholds(self, thresholds: Dict[str, Dict[str, float]]):
        """Update alert thresholds."""
        for category, values in thresholds.items():
            if category in self.alert_thresholds:
                self.alert_thresholds[category].update(values)
            else:
                self.alert_thresholds[category] = values
        
        self.logger.info("Alert thresholds updated")
    
    def export_metrics(self, 
                      filepath: str, 
                      metric_type: Optional[str] = None,
                      hours: int = 24):
        """Export metrics to JSON file."""
        try:
            if metric_type:
                data = self.get_metrics_history(metric_type, hours)
            else:
                data = {
                    'system': self.get_metrics_history('system', hours),
                    'trading': self.get_metrics_history('trading', hours),
                    'model': self.get_metrics_history('model', hours),
                    'alerts': [asdict(alert) for alert in self.get_recent_alerts(hours)]
                }
            
            with open(filepath, 'w') as f:
                json.dump(data, f, indent=2, default=str)
            
            self.logger.info(f"Metrics exported to {filepath}")
            
        except Exception as e:
            self.logger.error(f"Error exporting metrics: {e}")


# Alert handler examples
def email_alert_handler(alert: Alert):
    """Example email alert handler."""
    # This would integrate with an email service
    print(f"EMAIL ALERT: [{alert.level.value.upper()}] {alert.message}")


def slack_alert_handler(alert: Alert):
    """Example Slack alert handler."""
    # This would integrate with Slack API
    print(f"SLACK ALERT: [{alert.level.value.upper()}] {alert.message}")


def webhook_alert_handler(alert: Alert):
    """Example webhook alert handler."""
    # This would send HTTP POST to a webhook URL
    print(f"WEBHOOK ALERT: [{alert.level.value.upper()}] {alert.message}")


if __name__ == '__main__':
    # Example usage
    logging.basicConfig(level=logging.INFO)
    
    # Create monitor with alert handlers
    monitor = PerformanceMonitor(
        collection_interval=10,  # 10 second intervals for demo
        alert_handlers=[email_alert_handler, slack_alert_handler]
    )
    
    # Start monitoring
    monitor.start_monitoring()
    
    try:
        # Simulate some trading metrics
        trading_metrics = TradingMetrics(
            timestamp=datetime.now(),
            portfolio_value=10000.0,
            daily_pnl=-0.12,  # This will trigger an alert
            total_pnl=500.0,
            drawdown=-0.05,
            sharpe_ratio=1.2,
            win_rate=0.65,
            total_trades=50,
            active_positions=3,
            api_latency=800.0
        )
        monitor.add_trading_metrics(trading_metrics)
        
        # Wait a bit for system metrics collection
        time.sleep(15)
        
        # Get current metrics
        current = monitor.get_current_metrics()
        print(f"Current metrics: {json.dumps(current, indent=2, default=str)}")
        
        # Get recent alerts
        alerts = monitor.get_recent_alerts(1)
        print(f"Recent alerts: {len(alerts)}")
        for alert in alerts:
            print(f"  - {alert.level.value}: {alert.message}")
        
    finally:
        monitor.stop_monitoring()