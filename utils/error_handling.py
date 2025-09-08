#!/usr/bin/env python3
"""
Comprehensive error handling utilities for CryptoML trading system.

This module provides:
- Custom exception classes
- Error recovery strategies
- Circuit breaker patterns
- Retry mechanisms with backoff
- Error reporting and alerting
"""

import time
import asyncio
import functools
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Callable, Union
from enum import Enum
from dataclasses import dataclass
import logging
from collections import defaultdict, deque

from utils.logging_config import get_error_handler, get_logger


class ErrorSeverity(Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class ErrorCategory(Enum):
    API_ERROR = "api_error"
    DATA_ERROR = "data_error"
    MODEL_ERROR = "model_error"
    TRADING_ERROR = "trading_error"
    NETWORK_ERROR = "network_error"
    DATABASE_ERROR = "database_error"
    CONFIGURATION_ERROR = "configuration_error"
    VALIDATION_ERROR = "validation_error"


@dataclass
class ErrorContext:
    """Context information for error handling."""
    operation: str
    component: str
    symbol: Optional[str] = None
    timestamp: datetime = None
    additional_data: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.now()
        if self.additional_data is None:
            self.additional_data = {}


# Custom Exception Classes
class CryptoMLError(Exception):
    """Base exception class for CryptoML system."""
    
    def __init__(self, message: str, category: ErrorCategory = ErrorCategory.API_ERROR,
                 severity: ErrorSeverity = ErrorSeverity.MEDIUM, context: ErrorContext = None):
        super().__init__(message)
        self.message = message
        self.category = category
        self.severity = severity
        self.context = context or ErrorContext("unknown", "unknown")
        self.timestamp = datetime.now()


class APIError(CryptoMLError):
    """API-related errors."""
    
    def __init__(self, message: str, api_name: str, status_code: int = None,
                 response_data: str = None, context: ErrorContext = None):
        super().__init__(message, ErrorCategory.API_ERROR, ErrorSeverity.HIGH, context)
        self.api_name = api_name
        self.status_code = status_code
        self.response_data = response_data


class DataQualityError(CryptoMLError):
    """Data quality and validation errors."""
    
    def __init__(self, message: str, data_source: str, validation_type: str,
                 affected_records: int = None, context: ErrorContext = None):
        super().__init__(message, ErrorCategory.DATA_ERROR, ErrorSeverity.MEDIUM, context)
        self.data_source = data_source
        self.validation_type = validation_type
        self.affected_records = affected_records


class ModelError(CryptoMLError):
    """ML model-related errors."""
    
    def __init__(self, message: str, model_type: str, model_version: str = None,
                 context: ErrorContext = None):
        super().__init__(message, ErrorCategory.MODEL_ERROR, ErrorSeverity.HIGH, context)
        self.model_type = model_type
        self.model_version = model_version


class TradingError(CryptoMLError):
    """Trading execution errors."""
    
    def __init__(self, message: str, trade_type: str, symbol: str = None,
                 order_id: str = None, context: ErrorContext = None):
        super().__init__(message, ErrorCategory.TRADING_ERROR, ErrorSeverity.CRITICAL, context)
        self.trade_type = trade_type
        self.symbol = symbol
        self.order_id = order_id


class ConfigurationError(CryptoMLError):
    """Configuration and setup errors."""
    
    def __init__(self, message: str, config_section: str, context: ErrorContext = None):
        super().__init__(message, ErrorCategory.CONFIGURATION_ERROR, ErrorSeverity.HIGH, context)
        self.config_section = config_section


# Circuit Breaker Pattern
class CircuitBreakerState(Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreaker:
    """Circuit breaker for handling repeated failures."""
    
    def __init__(self, failure_threshold: int = 5, timeout: int = 60,
                 expected_exception: type = Exception):
        self.failure_threshold = failure_threshold
        self.timeout = timeout
        self.expected_exception = expected_exception
        
        self.failure_count = 0
        self.last_failure_time = None
        self.state = CircuitBreakerState.CLOSED
        
        self.logger = get_logger(f"{__name__}.CircuitBreaker")
    
    def __call__(self, func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            if self.state == CircuitBreakerState.OPEN:
                if self._should_attempt_reset():
                    self.state = CircuitBreakerState.HALF_OPEN
                    self.logger.info("Circuit breaker moving to HALF_OPEN state")
                else:
                    raise CryptoMLError(
                        f"Circuit breaker is OPEN for function {func.__name__}",
                        ErrorCategory.API_ERROR,
                        ErrorSeverity.HIGH
                    )
            
            try:
                result = func(*args, **kwargs)
                self._on_success()
                return result
                
            except self.expected_exception as e:
                self._on_failure(e, func.__name__)
                raise
        
        return wrapper
    
    def _should_attempt_reset(self) -> bool:
        """Check if circuit breaker should attempt reset."""
        if self.last_failure_time is None:
            return True
        
        return datetime.now() - self.last_failure_time > timedelta(seconds=self.timeout)
    
    def _on_success(self):
        """Handle successful operation."""
        self.failure_count = 0
        if self.state == CircuitBreakerState.HALF_OPEN:
            self.state = CircuitBreakerState.CLOSED
            self.logger.info("Circuit breaker reset to CLOSED state")
    
    def _on_failure(self, exception: Exception, function_name: str):
        """Handle failed operation."""
        self.failure_count += 1
        self.last_failure_time = datetime.now()
        
        self.logger.warning(
            f"Circuit breaker failure {self.failure_count}/{self.failure_threshold} for {function_name}: {exception}"
        )
        
        if self.failure_count >= self.failure_threshold:
            self.state = CircuitBreakerState.OPEN
            self.logger.error(f"Circuit breaker OPENED for {function_name}")


# Retry Mechanism with Backoff
class RetryStrategy:
    """Configurable retry strategy with various backoff algorithms."""
    
    def __init__(self, max_attempts: int = 3, base_delay: float = 1.0,
                 max_delay: float = 60.0, backoff_factor: float = 2.0,
                 jitter: bool = True, exceptions: tuple = (Exception,)):
        self.max_attempts = max_attempts
        self.base_delay = base_delay
        self.max_delay = max_delay
        self.backoff_factor = backoff_factor
        self.jitter = jitter
        self.exceptions = exceptions
        
        self.logger = get_logger(f"{__name__}.RetryStrategy")
    
    def __call__(self, func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            last_exception = None
            
            for attempt in range(1, self.max_attempts + 1):
                try:
                    result = func(*args, **kwargs)
                    if attempt > 1:
                        self.logger.info(f"Function {func.__name__} succeeded on attempt {attempt}")
                    return result
                    
                except self.exceptions as e:
                    last_exception = e
                    
                    if attempt == self.max_attempts:
                        self.logger.error(
                            f"Function {func.__name__} failed after {self.max_attempts} attempts: {e}"
                        )
                        break
                    
                    delay = self._calculate_delay(attempt)
                    self.logger.warning(
                        f"Function {func.__name__} failed on attempt {attempt}, retrying in {delay:.2f}s: {e}"
                    )
                    time.sleep(delay)
            
            # Re-raise the last exception
            raise last_exception
        
        return wrapper
    
    def _calculate_delay(self, attempt: int) -> float:
        """Calculate delay for given attempt using exponential backoff."""
        delay = self.base_delay * (self.backoff_factor ** (attempt - 1))
        delay = min(delay, self.max_delay)
        
        if self.jitter:
            import random
            delay *= (0.5 + random.random() * 0.5)  # Add 0-50% jitter
        
        return delay


# Async versions
class AsyncRetryStrategy:
    """Async version of retry strategy."""
    
    def __init__(self, max_attempts: int = 3, base_delay: float = 1.0,
                 max_delay: float = 60.0, backoff_factor: float = 2.0,
                 jitter: bool = True, exceptions: tuple = (Exception,)):
        self.max_attempts = max_attempts
        self.base_delay = base_delay
        self.max_delay = max_delay
        self.backoff_factor = backoff_factor
        self.jitter = jitter
        self.exceptions = exceptions
        
        self.logger = get_logger(f"{__name__}.AsyncRetryStrategy")
    
    def __call__(self, func):
        @functools.wraps(func)
        async def wrapper(*args, **kwargs):
            last_exception = None
            
            for attempt in range(1, self.max_attempts + 1):
                try:
                    result = await func(*args, **kwargs)
                    if attempt > 1:
                        self.logger.info(f"Async function {func.__name__} succeeded on attempt {attempt}")
                    return result
                    
                except self.exceptions as e:
                    last_exception = e
                    
                    if attempt == self.max_attempts:
                        self.logger.error(
                            f"Async function {func.__name__} failed after {self.max_attempts} attempts: {e}"
                        )
                        break
                    
                    delay = self._calculate_delay(attempt)
                    self.logger.warning(
                        f"Async function {func.__name__} failed on attempt {attempt}, retrying in {delay:.2f}s: {e}"
                    )
                    await asyncio.sleep(delay)
            
            raise last_exception
        
        return wrapper
    
    def _calculate_delay(self, attempt: int) -> float:
        """Calculate delay for given attempt using exponential backoff."""
        delay = self.base_delay * (self.backoff_factor ** (attempt - 1))
        delay = min(delay, self.max_delay)
        
        if self.jitter:
            import random
            delay *= (0.5 + random.random() * 0.5)
        
        return delay


# Error Rate Monitor
class ErrorRateMonitor:
    """Monitor error rates and trigger alerts."""
    
    def __init__(self, window_size: int = 60, max_error_rate: float = 0.1):
        self.window_size = window_size  # Time window in seconds
        self.max_error_rate = max_error_rate
        
        self.error_times: deque = deque()
        self.total_operations = 0
        self.logger = get_logger(f"{__name__}.ErrorRateMonitor")
    
    def record_operation(self, success: bool):
        """Record an operation result."""
        self.total_operations += 1
        
        if not success:
            current_time = time.time()
            self.error_times.append(current_time)
            
            # Clean old errors outside window
            cutoff_time = current_time - self.window_size
            while self.error_times and self.error_times[0] < cutoff_time:
                self.error_times.popleft()
            
            # Check error rate
            error_rate = len(self.error_times) / min(self.total_operations, 100)  # Normalize to last 100 ops
            
            if error_rate > self.max_error_rate:
                self.logger.critical(
                    f"High error rate detected: {error_rate:.2%} ({len(self.error_times)} errors in {self.window_size}s window)",
                    extra={
                        'error_rate': error_rate,
                        'error_count': len(self.error_times),
                        'window_size': self.window_size,
                        'alert_type': 'high_error_rate'
                    }
                )
    
    def get_current_error_rate(self) -> float:
        """Get current error rate."""
        if not self.error_times:
            return 0.0
        
        current_time = time.time()
        cutoff_time = current_time - self.window_size
        
        # Count recent errors
        recent_errors = sum(1 for error_time in self.error_times if error_time >= cutoff_time)
        
        return recent_errors / min(self.total_operations, 100)


# Error Recovery Manager
class ErrorRecoveryManager:
    """Manage error recovery strategies."""
    
    def __init__(self):
        self.recovery_strategies: Dict[ErrorCategory, List[Callable]] = defaultdict(list)
        self.logger = get_logger(f"{__name__}.ErrorRecoveryManager")
    
    def register_recovery_strategy(self, category: ErrorCategory, strategy: Callable):
        """Register a recovery strategy for an error category."""
        self.recovery_strategies[category].append(strategy)
        self.logger.info(f"Registered recovery strategy for {category.value}")
    
    def attempt_recovery(self, error: CryptoMLError) -> bool:
        """Attempt to recover from an error."""
        strategies = self.recovery_strategies.get(error.category, [])
        
        if not strategies:
            self.logger.warning(f"No recovery strategies available for {error.category.value}")
            return False
        
        for i, strategy in enumerate(strategies):
            try:
                self.logger.info(f"Attempting recovery strategy {i+1}/{len(strategies)} for {error.category.value}")
                success = strategy(error)
                
                if success:
                    self.logger.info(f"Recovery successful using strategy {i+1}")
                    return True
                    
            except Exception as recovery_error:
                self.logger.error(f"Recovery strategy {i+1} failed: {recovery_error}")
        
        self.logger.error(f"All recovery strategies failed for {error.category.value}")
        return False


# Graceful Degradation
class GracefulDegradation:
    """Implement graceful degradation patterns."""
    
    def __init__(self, fallback_func: Callable, fallback_conditions: List[type] = None):
        self.fallback_func = fallback_func
        self.fallback_conditions = fallback_conditions or [Exception]
        self.logger = get_logger(f"{__name__}.GracefulDegradation")
    
    def __call__(self, func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            try:
                return func(*args, **kwargs)
            except tuple(self.fallback_conditions) as e:
                self.logger.warning(
                    f"Function {func.__name__} failed, using fallback: {e}",
                    extra={'original_error': str(e), 'fallback_used': True}
                )
                return self.fallback_func(*args, **kwargs)
        
        return wrapper


# Predefined recovery strategies
def api_connection_recovery(error: APIError) -> bool:
    """Recovery strategy for API connection issues."""
    logger = get_logger(f"{__name__}.api_recovery")
    
    if "connection" in error.message.lower() or "timeout" in error.message.lower():
        logger.info("Attempting API connection recovery - waiting 30 seconds")
        time.sleep(30)
        return True
    
    return False


def data_quality_recovery(error: DataQualityError) -> bool:
    """Recovery strategy for data quality issues."""
    logger = get_logger(f"{__name__}.data_recovery")
    
    if error.validation_type == "missing_data":
        logger.info("Attempting to use cached data for missing data recovery")
        # Implementation would load cached data
        return True
    
    return False


# Global error recovery manager instance
recovery_manager = ErrorRecoveryManager()
recovery_manager.register_recovery_strategy(ErrorCategory.API_ERROR, api_connection_recovery)
recovery_manager.register_recovery_strategy(ErrorCategory.DATA_ERROR, data_quality_recovery)


# Convenience decorators
def handle_api_errors(api_name: str, max_attempts: int = 3):
    """Decorator for handling API errors with retry."""
    def decorator(func):
        retry_strategy = RetryStrategy(
            max_attempts=max_attempts,
            exceptions=(APIError, ConnectionError, TimeoutError)
        )
        
        @retry_strategy
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                if "api" in str(e).lower():
                    raise APIError(str(e), api_name)
                raise
        
        return wrapper
    return decorator


def handle_trading_errors(symbol: str = None):
    """Decorator for handling trading errors."""
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                context = ErrorContext(
                    operation=func.__name__,
                    component="trading",
                    symbol=symbol
                )
                raise TradingError(str(e), "execution", symbol, context=context)
        
        return wrapper
    return decorator


def with_error_recovery(category: ErrorCategory):
    """Decorator that attempts error recovery."""
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            try:
                return func(*args, **kwargs)
            except CryptoMLError as e:
                if e.category == category:
                    if recovery_manager.attempt_recovery(e):
                        # Retry the operation after successful recovery
                        return func(*args, **kwargs)
                raise
        
        return wrapper
    return decorator


if __name__ == '__main__':
    # Example usage
    from utils.logging_config import setup_logging
    
    setup_logging()
    
    # Test circuit breaker
    @CircuitBreaker(failure_threshold=2, timeout=5)
    def failing_function():
        raise ValueError("This always fails")
    
    # Test retry strategy
    @RetryStrategy(max_attempts=3, base_delay=0.1)
    def sometimes_failing_function():
        import random
        if random.random() < 0.7:
            raise ConnectionError("Random failure")
        return "Success!"
    
    # Test error rate monitor
    monitor = ErrorRateMonitor()
    
    print("Testing error handling components...")
    
    # Test circuit breaker
    for i in range(5):
        try:
            failing_function()
        except Exception as e:
            print(f"Circuit breaker test {i+1}: {e}")
    
    # Test retry strategy
    try:
        result = sometimes_failing_function()
        print(f"Retry test result: {result}")
    except Exception as e:
        print(f"Retry test failed: {e}")
    
    # Test error rate monitor
    for i in range(20):
        monitor.record_operation(success=i % 4 != 0)  # 25% failure rate
    
    print(f"Current error rate: {monitor.get_current_error_rate():.2%}")
    print("Error handling test completed.")