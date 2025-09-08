"""
Utility modules for CryptoML trading system.

This package provides:
- Comprehensive logging configuration
- Error handling and recovery
- Performance monitoring
- System utilities
"""

from .logging_config import (
    setup_logging,
    get_logger,
    get_performance_logger,
    get_audit_logger,
    get_error_handler,
    LogPerformance,
    log_performance
)

from .error_handling import (
    CryptoMLError,
    APIError,
    DataQualityError,
    ModelError,
    TradingError,
    ConfigurationError,
    ErrorSeverity,
    ErrorCategory,
    ErrorContext,
    CircuitBreaker,
    RetryStrategy,
    AsyncRetryStrategy,
    ErrorRateMonitor,
    ErrorRecoveryManager,
    GracefulDegradation,
    handle_api_errors,
    handle_trading_errors,
    with_error_recovery,
    recovery_manager
)

__all__ = [
    # Logging
    'setup_logging',
    'get_logger',
    'get_performance_logger',
    'get_audit_logger',
    'get_error_handler',
    'LogPerformance',
    'log_performance',
    
    # Error handling
    'CryptoMLError',
    'APIError',
    'DataQualityError',
    'ModelError',
    'TradingError',
    'ConfigurationError',
    'ErrorSeverity',
    'ErrorCategory',
    'ErrorContext',
    'CircuitBreaker',
    'RetryStrategy',
    'AsyncRetryStrategy',
    'ErrorRateMonitor',
    'ErrorRecoveryManager',
    'GracefulDegradation',
    'handle_api_errors',
    'handle_trading_errors',
    'with_error_recovery',
    'recovery_manager'
]