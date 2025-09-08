#!/usr/bin/env python3
"""
Comprehensive logging configuration for CryptoML trading system.

This module provides centralized logging setup with:
- Multi-level logging (DEBUG, INFO, WARNING, ERROR, CRITICAL)
- File rotation and retention
- Structured logging with JSON format
- Performance monitoring
- Error tracking and alerting
- Audit trail for trading decisions
"""

import os
import logging
import logging.handlers
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any, Optional
from dataclasses import dataclass, asdict
import traceback

from config.yaml_config import get_yaml_config


@dataclass
class LogEntry:
    """Structured log entry for JSON logging."""
    timestamp: str
    level: str
    logger_name: str
    message: str
    module: str
    function: str
    line_number: int
    thread_id: int
    process_id: int
    extra_data: Dict[str, Any] = None
    exception_info: Optional[str] = None
    stack_trace: Optional[str] = None


class JSONFormatter(logging.Formatter):
    """Custom JSON formatter for structured logging."""
    
    def format(self, record: logging.LogRecord) -> str:
        """Format log record as JSON."""
        # Create base log entry
        log_entry = LogEntry(
            timestamp=datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            level=record.levelname,
            logger_name=record.name,
            message=record.getMessage(),
            module=record.module,
            function=record.funcName,
            line_number=record.lineno,
            thread_id=record.thread,
            process_id=record.process
        )
        
        # Add extra data if present
        extra_data = {}
        for key, value in record.__dict__.items():
            if key not in ['name', 'msg', 'args', 'levelname', 'levelno', 'pathname', 
                          'filename', 'module', 'lineno', 'funcName', 'created', 
                          'msecs', 'relativeCreated', 'thread', 'threadName', 
                          'processName', 'process', 'getMessage', 'exc_info', 'exc_text', 'stack_info']:
                extra_data[key] = value
        
        if extra_data:
            log_entry.extra_data = extra_data
        
        # Add exception info if present
        if record.exc_info:
            log_entry.exception_info = str(record.exc_info[1])
            log_entry.stack_trace = traceback.format_exception(*record.exc_info)
        
        return json.dumps(asdict(log_entry), default=str, ensure_ascii=False)


class TradingLogFilter(logging.Filter):
    """Custom filter for trading-specific log records."""
    
    def __init__(self, include_trading_only: bool = False):
        super().__init__()
        self.include_trading_only = include_trading_only
    
    def filter(self, record: logging.LogRecord) -> bool:
        """Filter log records based on trading context."""
        if not self.include_trading_only:
            return True
        
        # Only include records from trading-related modules
        trading_modules = [
            'trading', 'models', 'data', 'backtest', 'ensemble'
        ]
        
        return any(module in record.name for module in trading_modules)


class PerformanceLogger:
    """Logger for performance monitoring."""
    
    def __init__(self, logger_name: str = "performance"):
        self.logger = logging.getLogger(logger_name)
        self.timers: Dict[str, datetime] = {}
    
    def start_timer(self, operation: str) -> None:
        """Start timing an operation."""
        self.timers[operation] = datetime.now()
    
    def end_timer(self, operation: str, **extra_data) -> float:
        """End timing and log duration."""
        if operation not in self.timers:
            self.logger.warning(f"Timer for operation '{operation}' was not started")
            return 0.0
        
        start_time = self.timers.pop(operation)
        duration = (datetime.now() - start_time).total_seconds()
        
        self.logger.info(
            f"Operation '{operation}' completed in {duration:.3f}s",
            extra={
                'operation': operation,
                'duration_seconds': duration,
                'performance_metric': True,
                **extra_data
            }
        )
        
        return duration
    
    def log_metric(self, metric_name: str, value: float, unit: str = None, **extra_data):
        """Log a performance metric."""
        self.logger.info(
            f"Metric {metric_name}: {value}" + (f" {unit}" if unit else ""),
            extra={
                'metric_name': metric_name,
                'metric_value': value,
                'metric_unit': unit,
                'performance_metric': True,
                **extra_data
            }
        )


class AuditLogger:
    """Logger for audit trail of trading decisions."""
    
    def __init__(self, logger_name: str = "audit"):
        self.logger = logging.getLogger(logger_name)
    
    def log_trade_decision(self, symbol: str, action: str, reason: str, 
                          prediction: float = None, confidence: float = None,
                          position_size: float = None, price: float = None,
                          **extra_data):
        """Log trading decision with full context."""
        self.logger.info(
            f"Trade Decision: {action} {symbol} - {reason}",
            extra={
                'audit_type': 'trade_decision',
                'symbol': symbol,
                'action': action,
                'reason': reason,
                'prediction': prediction,
                'confidence': confidence,
                'position_size': position_size,
                'price': price,
                'timestamp': datetime.now(timezone.utc).isoformat(),
                **extra_data
            }
        )
    
    def log_model_prediction(self, symbol: str, model_type: str, prediction: float,
                           confidence: float, features_used: list = None, **extra_data):
        """Log ML model prediction."""
        self.logger.info(
            f"Model Prediction: {model_type} for {symbol} = {prediction:.6f} (confidence: {confidence:.3f})",
            extra={
                'audit_type': 'model_prediction',
                'symbol': symbol,
                'model_type': model_type,
                'prediction': prediction,
                'confidence': confidence,
                'features_used': features_used,
                'timestamp': datetime.now(timezone.utc).isoformat(),
                **extra_data
            }
        )
    
    def log_risk_event(self, event_type: str, severity: str, description: str,
                      portfolio_value: float = None, drawdown: float = None,
                      **extra_data):
        """Log risk management event."""
        self.logger.warning(
            f"Risk Event: {event_type} - {description}",
            extra={
                'audit_type': 'risk_event',
                'event_type': event_type,
                'severity': severity,
                'description': description,
                'portfolio_value': portfolio_value,
                'drawdown': drawdown,
                'timestamp': datetime.now(timezone.utc).isoformat(),
                **extra_data
            }
        )


class ErrorHandler:
    """Centralized error handling and reporting."""
    
    def __init__(self, logger_name: str = "error_handler"):
        self.logger = logging.getLogger(logger_name)
        self.error_counts: Dict[str, int] = {}
    
    def handle_exception(self, exception: Exception, context: str = None,
                        **extra_data) -> None:
        """Handle and log exception with context."""
        exception_type = type(exception).__name__
        
        # Track error frequency
        self.error_counts[exception_type] = self.error_counts.get(exception_type, 0) + 1
        
        # Log error with full context
        self.logger.error(
            f"Exception in {context}: {exception_type}: {str(exception)}",
            extra={
                'exception_type': exception_type,
                'exception_message': str(exception),
                'context': context,
                'error_count': self.error_counts[exception_type],
                'timestamp': datetime.now(timezone.utc).isoformat(),
                **extra_data
            },
            exc_info=True
        )
        
        # Check if error frequency is concerning
        if self.error_counts[exception_type] > 10:
            self.logger.critical(
                f"High frequency error detected: {exception_type} occurred {self.error_counts[exception_type]} times",
                extra={
                    'alert_type': 'high_frequency_error',
                    'exception_type': exception_type,
                    'error_count': self.error_counts[exception_type]
                }
            )
    
    def handle_api_error(self, api_name: str, status_code: int, response_text: str,
                        endpoint: str = None, **extra_data):
        """Handle API-specific errors."""
        self.logger.error(
            f"API Error - {api_name}: HTTP {status_code}",
            extra={
                'error_type': 'api_error',
                'api_name': api_name,
                'status_code': status_code,
                'response_text': response_text[:1000],  # Limit response text
                'endpoint': endpoint,
                'timestamp': datetime.now(timezone.utc).isoformat(),
                **extra_data
            }
        )
    
    def handle_data_quality_error(self, data_source: str, error_type: str,
                                 description: str, affected_records: int = None,
                                 **extra_data):
        """Handle data quality issues."""
        self.logger.warning(
            f"Data Quality Issue - {data_source}: {error_type}",
            extra={
                'error_type': 'data_quality',
                'data_source': data_source,
                'quality_error_type': error_type,
                'description': description,
                'affected_records': affected_records,
                'timestamp': datetime.now(timezone.utc).isoformat(),
                **extra_data
            }
        )


def setup_logging(
    log_level: str = "INFO",
    log_dir: str = "logs",
    enable_json_logging: bool = True,
    enable_console_logging: bool = True,
    max_file_size: int = 10 * 1024 * 1024,  # 10MB
    backup_count: int = 5,
    enable_performance_logging: bool = True,
    enable_audit_logging: bool = True
) -> Dict[str, logging.Logger]:
    """
    Setup comprehensive logging configuration.
    
    Returns:
        Dict of specialized loggers (main, performance, audit, error)
    """
    
    # Create logs directory
    log_path = Path(log_dir)
    log_path.mkdir(exist_ok=True)
    
    # Configure root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, log_level.upper()))
    
    # Clear existing handlers
    root_logger.handlers.clear()
    
    # Setup formatters
    console_formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    json_formatter = JSONFormatter()
    
    # Console handler
    if enable_console_logging:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(getattr(logging, log_level.upper()))
        console_handler.setFormatter(console_formatter)
        root_logger.addHandler(console_handler)
    
    # Main application log file
    main_handler = logging.handlers.RotatingFileHandler(
        log_path / "cryptoml_main.log",
        maxBytes=max_file_size,
        backupCount=backup_count
    )
    main_handler.setLevel(logging.INFO)
    main_handler.setFormatter(json_formatter if enable_json_logging else console_formatter)
    root_logger.addHandler(main_handler)
    
    # Error-only log file
    error_handler = logging.handlers.RotatingFileHandler(
        log_path / "cryptoml_errors.log",
        maxBytes=max_file_size,
        backupCount=backup_count
    )
    error_handler.setLevel(logging.ERROR)
    error_handler.setFormatter(json_formatter if enable_json_logging else console_formatter)
    root_logger.addHandler(error_handler)
    
    # Trading-specific log file
    trading_handler = logging.handlers.RotatingFileHandler(
        log_path / "cryptoml_trading.log",
        maxBytes=max_file_size,
        backupCount=backup_count
    )
    trading_handler.setLevel(logging.INFO)
    trading_handler.setFormatter(json_formatter if enable_json_logging else console_formatter)
    trading_handler.addFilter(TradingLogFilter(include_trading_only=True))
    root_logger.addHandler(trading_handler)
    
    # Setup specialized loggers
    loggers = {
        'main': logging.getLogger('cryptoml'),
        'error': logging.getLogger('error_handler'),
    }
    
    # Performance logging
    if enable_performance_logging:
        perf_handler = logging.handlers.RotatingFileHandler(
            log_path / "cryptoml_performance.log",
            maxBytes=max_file_size,
            backupCount=backup_count
        )
        perf_handler.setLevel(logging.INFO)
        perf_handler.setFormatter(json_formatter if enable_json_logging else console_formatter)
        
        perf_logger = logging.getLogger('performance')
        perf_logger.addHandler(perf_handler)
        perf_logger.setLevel(logging.INFO)
        loggers['performance'] = perf_logger
    
    # Audit logging
    if enable_audit_logging:
        audit_handler = logging.handlers.RotatingFileHandler(
            log_path / "cryptoml_audit.log",
            maxBytes=max_file_size,
            backupCount=backup_count
        )
        audit_handler.setLevel(logging.INFO)
        audit_handler.setFormatter(json_formatter if enable_json_logging else console_formatter)
        
        audit_logger = logging.getLogger('audit')
        audit_logger.addHandler(audit_handler)
        audit_logger.setLevel(logging.INFO)
        loggers['audit'] = audit_logger
    
    # Log startup message
    main_logger = loggers['main']
    main_logger.info(
        "CryptoML logging system initialized",
        extra={
            'log_level': log_level,
            'log_directory': str(log_path.absolute()),
            'json_logging': enable_json_logging,
            'console_logging': enable_console_logging,
            'performance_logging': enable_performance_logging,
            'audit_logging': enable_audit_logging
        }
    )
    
    return loggers


def get_logger(name: str = None) -> logging.Logger:
    """Get a logger instance with proper configuration."""
    if name is None:
        name = 'cryptoml'
    return logging.getLogger(name)


def get_performance_logger() -> PerformanceLogger:
    """Get performance logger instance."""
    return PerformanceLogger()


def get_audit_logger() -> AuditLogger:
    """Get audit logger instance."""
    return AuditLogger()


def get_error_handler() -> ErrorHandler:
    """Get error handler instance."""
    return ErrorHandler()


# Context manager for performance logging
class LogPerformance:
    """Context manager for automatic performance logging."""
    
    def __init__(self, operation_name: str, logger: PerformanceLogger = None, **extra_data):
        self.operation_name = operation_name
        self.logger = logger or get_performance_logger()
        self.extra_data = extra_data
    
    def __enter__(self):
        self.logger.start_timer(self.operation_name)
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.logger.end_timer(self.operation_name, **self.extra_data)
        
        if exc_type is not None:
            error_handler = get_error_handler()
            error_handler.handle_exception(
                exc_val,
                context=f"Performance logged operation: {self.operation_name}",
                **self.extra_data
            )


# Decorator for automatic function performance logging
def log_performance(operation_name: str = None, **extra_data):
    """Decorator to automatically log function performance."""
    def decorator(func):
        def wrapper(*args, **kwargs):
            op_name = operation_name or f"{func.__module__}.{func.__name__}"
            
            with LogPerformance(op_name, **extra_data):
                return func(*args, **kwargs)
        
        return wrapper
    return decorator


if __name__ == '__main__':
    # Example usage
    loggers = setup_logging(
        log_level="INFO",
        enable_json_logging=True,
        enable_console_logging=True
    )
    
    # Test different logging types
    main_logger = loggers['main']
    main_logger.info("Application started")
    main_logger.warning("This is a warning")
    main_logger.error("This is an error")
    
    # Test performance logging
    perf_logger = get_performance_logger()
    perf_logger.start_timer("test_operation")
    import time
    time.sleep(0.1)
    perf_logger.end_timer("test_operation", test_param="test_value")
    
    # Test audit logging
    audit_logger = get_audit_logger()
    audit_logger.log_trade_decision(
        symbol="BTC-USD",
        action="buy",
        reason="ML model prediction",
        prediction=0.05,
        confidence=0.8,
        position_size=0.1
    )
    
    # Test error handling
    error_handler = get_error_handler()
    try:
        raise ValueError("Test exception")
    except Exception as e:
        error_handler.handle_exception(e, context="Test context")
    
    print("Logging test completed. Check logs directory for output files.")