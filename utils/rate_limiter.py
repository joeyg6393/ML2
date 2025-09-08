"""
Rate limiting utilities for API calls and resource management.

This module provides flexible rate limiting classes that can be used
across the application to respect API limits and manage resource usage.
"""

import time
import threading
from typing import Optional, Dict, Any
from collections import deque
from dataclasses import dataclass
import logging


logger = logging.getLogger(__name__)


@dataclass
class RateLimitConfig:
    """Configuration for rate limiting."""
    max_calls: int
    time_window: float  # in seconds
    burst_limit: Optional[int] = None  # Allow burst up to this many calls
    
    
class TokenBucketLimiter:
    """Token bucket rate limiter implementation.
    
    This is a more sophisticated rate limiter that allows for burst traffic
    while maintaining an overall rate limit.
    """
    
    def __init__(self, max_tokens: int, refill_rate: float, burst_limit: Optional[int] = None):
        """Initialize token bucket rate limiter.
        
        Args:
            max_tokens: Maximum number of tokens in bucket
            refill_rate: Tokens per second refill rate
            burst_limit: Optional burst limit (defaults to max_tokens)
        """
        self.max_tokens = max_tokens
        self.refill_rate = refill_rate
        self.burst_limit = burst_limit or max_tokens
        
        self.tokens = max_tokens
        self.last_refill = time.time()
        self.lock = threading.Lock()
        
        # Statistics
        self.total_requests = 0
        self.rejected_requests = 0
        self.average_wait_time = 0.0
        self._wait_times = deque(maxlen=100)  # Keep last 100 wait times
    
    def acquire(self, tokens: int = 1, timeout: Optional[float] = None) -> bool:
        """Acquire tokens from the bucket.
        
        Args:
            tokens: Number of tokens to acquire
            timeout: Maximum time to wait for tokens (None = wait indefinitely)
            
        Returns:
            True if tokens acquired, False if timeout exceeded
        """
        start_time = time.time()
        
        with self.lock:
            self._refill_tokens()
            
            if self.tokens >= tokens:
                self.tokens -= tokens
                self.total_requests += 1
                return True
            
            if timeout == 0:
                self.rejected_requests += 1
                return False
        
        # Wait for tokens to become available
        wait_start = time.time()
        
        while True:
            with self.lock:
                self._refill_tokens()
                
                if self.tokens >= tokens:
                    self.tokens -= tokens
                    self.total_requests += 1
                    
                    # Update wait time statistics
                    wait_time = time.time() - wait_start
                    self._wait_times.append(wait_time)
                    if self._wait_times:
                        self.average_wait_time = sum(self._wait_times) / len(self._wait_times)
                    
                    return True
            
            # Check timeout
            if timeout is not None:
                elapsed = time.time() - start_time
                if elapsed >= timeout:
                    self.rejected_requests += 1
                    return False
            
            # Wait a short time before checking again
            time.sleep(0.01)
    
    def _refill_tokens(self) -> None:
        """Refill tokens based on elapsed time."""
        current_time = time.time()
        elapsed = current_time - self.last_refill
        
        if elapsed > 0:
            tokens_to_add = elapsed * self.refill_rate
            self.tokens = min(self.max_tokens, self.tokens + tokens_to_add)
            self.last_refill = current_time
    
    def get_available_tokens(self) -> int:
        """Get current number of available tokens."""
        with self.lock:
            self._refill_tokens()
            return int(self.tokens)
    
    def get_stats(self) -> Dict[str, Any]:
        """Get rate limiter statistics."""
        with self.lock:
            return {
                'total_requests': self.total_requests,
                'rejected_requests': self.rejected_requests,
                'success_rate': (self.total_requests - self.rejected_requests) / max(1, self.total_requests),
                'average_wait_time': self.average_wait_time,
                'current_tokens': int(self.tokens),
                'max_tokens': self.max_tokens,
                'refill_rate': self.refill_rate
            }


class SlidingWindowLimiter:
    """Sliding window rate limiter implementation.
    
    This rate limiter tracks requests in a sliding time window and
    enforces limits based on that window.
    """
    
    def __init__(self, max_calls: int, window_size: float):
        """Initialize sliding window rate limiter.
        
        Args:
            max_calls: Maximum calls allowed in window
            window_size: Window size in seconds
        """
        self.max_calls = max_calls
        self.window_size = window_size
        
        self.calls = deque()  # Store timestamps of calls
        self.lock = threading.Lock()
        
        # Statistics
        self.total_requests = 0
        self.rejected_requests = 0
    
    def acquire(self, timeout: Optional[float] = None) -> bool:
        """Acquire permission to make a call.
        
        Args:
            timeout: Maximum time to wait (None = don't wait)
            
        Returns:
            True if permission granted, False otherwise
        """
        start_time = time.time()
        current_time = start_time
        
        while True:
            with self.lock:
                # Remove old calls outside the window
                while self.calls and self.calls[0] <= current_time - self.window_size:
                    self.calls.popleft()
                
                # Check if we can make the call
                if len(self.calls) < self.max_calls:
                    self.calls.append(current_time)
                    self.total_requests += 1
                    return True
                
                # If no timeout specified, reject immediately
                if timeout == 0 or timeout is None:
                    self.rejected_requests += 1
                    return False
            
            # Check timeout
            if timeout is not None:
                elapsed = time.time() - start_time
                if elapsed >= timeout:
                    self.rejected_requests += 1
                    return False
            
            # Wait before trying again
            time.sleep(0.01)
            current_time = time.time()
    
    def get_current_usage(self) -> int:
        """Get current number of calls in the window."""
        current_time = time.time()
        
        with self.lock:
            # Remove old calls
            while self.calls and self.calls[0] <= current_time - self.window_size:
                self.calls.popleft()
            
            return len(self.calls)
    
    def get_stats(self) -> Dict[str, Any]:
        """Get rate limiter statistics."""
        with self.lock:
            return {
                'total_requests': self.total_requests,
                'rejected_requests': self.rejected_requests,
                'success_rate': (self.total_requests - self.rejected_requests) / max(1, self.total_requests),
                'current_usage': len(self.calls),
                'max_calls': self.max_calls,
                'window_size': self.window_size
            }


class RateLimiter:
    """Main rate limiter class that can use different strategies."""
    
    def __init__(self, strategy: str = 'token_bucket', **kwargs):
        """Initialize rate limiter with specified strategy.
        
        Args:
            strategy: Rate limiting strategy ('token_bucket' or 'sliding_window')
            **kwargs: Strategy-specific parameters
        """
        self.strategy = strategy
        
        if strategy == 'token_bucket':
            max_tokens = kwargs.get('max_tokens', 10)
            refill_rate = kwargs.get('refill_rate', 1.0)
            burst_limit = kwargs.get('burst_limit')
            
            self.limiter = TokenBucketLimiter(max_tokens, refill_rate, burst_limit)
            
        elif strategy == 'sliding_window':
            max_calls = kwargs.get('max_calls', 10)
            window_size = kwargs.get('window_size', 60.0)
            
            self.limiter = SlidingWindowLimiter(max_calls, window_size)
            
        else:
            raise ValueError(f"Unknown rate limiting strategy: {strategy}")
        
        logger.info(f"Initialized {strategy} rate limiter with parameters: {kwargs}")
    
    def acquire(self, tokens: int = 1, timeout: Optional[float] = None) -> bool:
        """Acquire permission for operation.
        
        Args:
            tokens: Number of tokens/calls to acquire
            timeout: Maximum wait time
            
        Returns:
            True if permission granted
        """
        if self.strategy == 'token_bucket':
            return self.limiter.acquire(tokens, timeout)
        else:  # sliding_window
            return self.limiter.acquire(timeout)
    
    def wait_if_needed(self, tokens: int = 1) -> None:
        """Wait if necessary to acquire permission (blocking)."""
        self.acquire(tokens, timeout=None)
    
    def get_stats(self) -> Dict[str, Any]:
        """Get rate limiter statistics."""
        stats = self.limiter.get_stats()
        stats['strategy'] = self.strategy
        return stats


class AdaptiveRateLimiter:
    """Adaptive rate limiter that adjusts based on response times and errors.
    
    This limiter automatically adjusts its rate based on the success rate
    and response times of the protected operations.
    """
    
    def __init__(self, initial_rate: float = 1.0, min_rate: float = 0.1, max_rate: float = 10.0):
        """Initialize adaptive rate limiter.
        
        Args:
            initial_rate: Initial requests per second
            min_rate: Minimum requests per second
            max_rate: Maximum requests per second
        """
        self.current_rate = initial_rate
        self.min_rate = min_rate
        self.max_rate = max_rate
        
        # Create underlying token bucket limiter
        self.limiter = TokenBucketLimiter(
            max_tokens=int(max_rate * 2),  # Allow some burst
            refill_rate=initial_rate
        )
        
        # Adaptation parameters
        self.success_count = 0
        self.error_count = 0
        self.response_times = deque(maxlen=100)
        self.last_adaptation = time.time()
        self.adaptation_interval = 30.0  # Adapt every 30 seconds
        
        self.lock = threading.Lock()
    
    def acquire(self, timeout: Optional[float] = None) -> bool:
        """Acquire permission to make request."""
        return self.limiter.acquire(1, timeout)
    
    def report_success(self, response_time: float) -> None:
        """Report successful operation.
        
        Args:
            response_time: Response time in seconds
        """
        with self.lock:
            self.success_count += 1
            self.response_times.append(response_time)
            self._maybe_adapt()
    
    def report_error(self, error_type: str = 'generic') -> None:
        """Report error in operation.
        
        Args:
            error_type: Type of error (e.g., 'timeout', 'rate_limit', 'server_error')
        """
        with self.lock:
            self.error_count += 1
            
            # Be more aggressive in reducing rate for rate limit errors
            if error_type == 'rate_limit':
                self._reduce_rate(0.5)  # Reduce by 50%
            
            self._maybe_adapt()
    
    def _maybe_adapt(self) -> None:
        """Check if we should adapt the rate and do so if needed."""
        current_time = time.time()
        
        if current_time - self.last_adaptation < self.adaptation_interval:
            return
        
        total_requests = self.success_count + self.error_count
        if total_requests < 10:  # Need minimum data points
            return
        
        # Calculate metrics
        error_rate = self.error_count / total_requests
        avg_response_time = sum(self.response_times) / len(self.response_times) if self.response_times else 0
        
        # Adaptation logic
        if error_rate > 0.1:  # More than 10% errors
            self._reduce_rate(0.8)  # Reduce by 20%
        elif error_rate < 0.02 and avg_response_time < 1.0:  # Low errors and fast responses
            self._increase_rate(1.1)  # Increase by 10%
        elif avg_response_time > 3.0:  # Slow responses
            self._reduce_rate(0.9)  # Reduce by 10%
        
        # Reset counters
        self.success_count = 0
        self.error_count = 0
        self.response_times.clear()
        self.last_adaptation = current_time
    
    def _reduce_rate(self, factor: float) -> None:
        """Reduce the current rate by a factor."""
        new_rate = max(self.min_rate, self.current_rate * factor)
        if new_rate != self.current_rate:
            self.current_rate = new_rate
            self.limiter.refill_rate = new_rate
            logger.info(f"Reduced rate to {new_rate:.2f} requests/second")
    
    def _increase_rate(self, factor: float) -> None:
        """Increase the current rate by a factor."""
        new_rate = min(self.max_rate, self.current_rate * factor)
        if new_rate != self.current_rate:
            self.current_rate = new_rate
            self.limiter.refill_rate = new_rate
            logger.info(f"Increased rate to {new_rate:.2f} requests/second")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get adaptive rate limiter statistics."""
        base_stats = self.limiter.get_stats()
        base_stats.update({
            'strategy': 'adaptive',
            'current_rate': self.current_rate,
            'min_rate': self.min_rate,
            'max_rate': self.max_rate,
            'recent_success_count': self.success_count,
            'recent_error_count': self.error_count,
            'avg_response_time': sum(self.response_times) / len(self.response_times) if self.response_times else 0
        })
        return base_stats


# Utility functions

def create_coinbase_rate_limiter() -> RateLimiter:
    """Create a rate limiter configured for Coinbase API."""
    return RateLimiter(
        strategy='token_bucket',
        max_tokens=10,     # Allow up to 10 rapid requests
        refill_rate=2.0,   # 2 requests per second sustainable
        burst_limit=10     # Max burst of 10 requests
    )


def create_adaptive_limiter(service_name: str) -> AdaptiveRateLimiter:
    """Create an adaptive rate limiter for a service.
    
    Args:
        service_name: Name of the service being rate limited
        
    Returns:
        Configured AdaptiveRateLimiter
    """
    # Service-specific configurations
    configs = {
        'coinbase': {'initial_rate': 2.0, 'min_rate': 0.5, 'max_rate': 5.0},
        'news_api': {'initial_rate': 1.0, 'min_rate': 0.1, 'max_rate': 2.0},
        'default': {'initial_rate': 1.0, 'min_rate': 0.1, 'max_rate': 5.0}
    }
    
    config = configs.get(service_name, configs['default'])
    return AdaptiveRateLimiter(**config)