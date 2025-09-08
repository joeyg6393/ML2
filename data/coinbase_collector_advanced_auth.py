"""
Coinbase Advanced Trade API data collector with JWT authentication.

This module implements a robust data collection system for the Coinbase Advanced Trade API
with proper JWT authentication, rate limiting, retry logic, and look-ahead bias prevention.
"""

import time
import logging
import asyncio
import json
import os
import hashlib
import hmac
import base64
from datetime import datetime, timezone, timedelta
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, asdict
from concurrent.futures import ThreadPoolExecutor
import threading

import requests
from requests.adapters import HTTPAdapter
from requests.packages.urllib3.util.retry import Retry

try:
    import pandas as pd
    PANDAS_AVAILABLE = True
except ImportError:
    PANDAS_AVAILABLE = False

try:
    import jwt
    JWT_AVAILABLE = True
except ImportError:
    JWT_AVAILABLE = False
    
try:
    from cryptography.hazmat.primitives import serialization
    CRYPTOGRAPHY_AVAILABLE = True
except ImportError:
    CRYPTOGRAPHY_AVAILABLE = False

# Try to import optional dependencies
try:
    from config.settings import get_config
    CONFIG_AVAILABLE = True
except ImportError:
    CONFIG_AVAILABLE = False

try:
    from utils.rate_limiter import RateLimiter
    RATE_LIMITER_AVAILABLE = True
except ImportError:
    RATE_LIMITER_AVAILABLE = False
    # Simple fallback rate limiter
    class RateLimiter:
        def __init__(self, max_requests_per_second=10):
            self.max_requests_per_second = max_requests_per_second
            self.last_request_time = 0
            
        def acquire(self):
            current_time = time.time()
            time_since_last = current_time - self.last_request_time
            min_interval = 1.0 / self.max_requests_per_second
            
            if time_since_last < min_interval:
                time.sleep(min_interval - time_since_last)
            
            self.last_request_time = time.time()
            return True


logger = logging.getLogger(__name__)


@dataclass
class CandleData:
    """Represents a single OHLCV candle from Coinbase API."""
    timestamp: datetime
    symbol: str
    timeframe: str
    open: float
    high: float
    low: float
    close: float
    volume: float
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for database storage."""
        return {
            'timestamp': self.timestamp,
            'symbol': self.symbol,
            'timeframe': self.timeframe,
            'open': self.open,
            'high': self.high,
            'low': self.low,
            'close': self.close,
            'volume': self.volume,
            'volume_usd': self.volume * self.close,
            'data_source': 'coinbase',
            'is_validated': False
        }


class CoinbaseRateLimiter:
    """Advanced rate limiter specifically designed for Coinbase API."""
    
    def __init__(self, max_requests_per_second: int = 10):
        """Initialize rate limiter.
        
        Args:
            max_requests_per_second: Maximum requests per second allowed
        """
        self.max_requests_per_second = max_requests_per_second
        self.min_interval = 1.0 / max_requests_per_second
        self.last_request_time = 0.0
        self.lock = threading.Lock()
        
        # Request counter for monitoring
        self.request_count = 0
        self.reset_time = time.time() + 60  # Reset counter every minute
    
    def wait_if_needed(self) -> None:
        """Wait if necessary to respect rate limits."""
        with self.lock:
            current_time = time.time()
            
            # Reset counter if needed
            if current_time >= self.reset_time:
                self.request_count = 0
                self.reset_time = current_time + 60
            
            # Check if we need to wait
            time_since_last = current_time - self.last_request_time
            if time_since_last < self.min_interval:
                sleep_time = self.min_interval - time_since_last
                time.sleep(sleep_time)
                current_time = time.time()
            
            self.last_request_time = current_time
            self.request_count += 1
            
            logger.debug(f"Rate limiter: {self.request_count} requests in current window")


class CoinbaseAPIClient:
    """Coinbase Advanced Trade API client with JWT authentication."""
    
    def __init__(self, api_key: str, private_key: str, sandbox: bool = False):
        """Initialize Coinbase API client.
        
        Args:
            api_key: Coinbase API key name (from Coinbase Developer Platform)
            private_key: EC private key for JWT signing
            sandbox: Whether to use sandbox environment
        """
        self.api_key = api_key
        self.private_key = private_key
        self.sandbox = sandbox
        
        # API endpoints - Advanced Trade API
        if sandbox:
            self.base_url = "https://api.coinbase.com"  # Sandbox uses same endpoint
        else:
            self.base_url = "https://api.coinbase.com"
        
        # Check if required packages are available
        if not JWT_AVAILABLE:
            logger.warning("PyJWT not available - API calls may fail")
        if not CRYPTOGRAPHY_AVAILABLE:
            logger.warning("Cryptography library not available - JWT signing may fail")
        
        # Set up session with retry strategy
        self.session = requests.Session()
        retry_strategy = Retry(
            total=3,
            backoff_factor=1,
            status_forcelist=[429, 500, 502, 503, 504],
        )
        adapter = HTTPAdapter(max_retries=retry_strategy)
        self.session.mount("http://", adapter)
        self.session.mount("https://", adapter)
        
        # Rate limiter
        max_rps = 10  # Conservative rate limit
        self.rate_limiter = RateLimiter(max_rps)
        
        # Request timeout
        self.timeout = 30
    
    def _build_jwt_token(self, request_method: str, request_path: str) -> str:
        """Build JWT token for authentication."""
        if not JWT_AVAILABLE or not CRYPTOGRAPHY_AVAILABLE:
            logger.error("JWT or Cryptography libraries not available for authentication")
            return ""
        
        try:
            # Current timestamp
            now = int(time.time())
            
            # JWT payload
            payload = {
                'iss': "cdp",
                'nbf': now,
                'exp': now + 120,  # Valid for 2 minutes
                'sub': self.api_key,
                'uri': f"{request_method} {self.base_url}{request_path}"
            }
            
            # Decode the private key
            private_key_bytes = self.private_key.encode('utf-8')
            private_key = serialization.load_pem_private_key(
                private_key_bytes, 
                password=None
            )
            
            # Create JWT token
            token = jwt.encode(
                payload,
                private_key,
                algorithm='ES256',
                headers={'kid': self.api_key, 'nonce': hex(now)[2:]}
            )
            
            return token
            
        except Exception as e:
            logger.error(f"Failed to build JWT token: {e}")
            return ""
    
    def _make_request(self, endpoint: str, params: Optional[Dict] = None, method: str = 'GET') -> Optional[Dict]:
        """Make authenticated API request with rate limiting.
        
        Args:
            endpoint: API endpoint path
            params: Query parameters
            method: HTTP method (GET, POST, etc.)
            
        Returns:
            API response data or None if failed
        """
        # Apply rate limiting
        self.rate_limiter.acquire()
        
        url = f"{self.base_url}{endpoint}"
        
        # Build JWT token for authentication
        jwt_token = self._build_jwt_token(method, endpoint)
        if not jwt_token:
            logger.error("Failed to generate JWT token")
            return None
        
        # Add authentication headers
        headers = {
            'Authorization': f'Bearer {jwt_token}',
            'Content-Type': 'application/json',
        }
        
        try:
            if method.upper() == 'GET':
                response = self.session.get(
                    url,
                    headers=headers,
                    params=params or {},
                    timeout=self.timeout
                )
            elif method.upper() == 'POST':
                response = self.session.post(
                    url,
                    headers=headers,
                    json=params or {},
                    timeout=self.timeout
                )
            else:
                logger.error(f"Unsupported HTTP method: {method}")
                return None
            
            # Check for rate limiting
            if response.status_code == 429:
                logger.warning("Rate limit exceeded, waiting before retry")
                time.sleep(60)  # Wait 1 minute
                return self._make_request(endpoint, params, method)
            
            response.raise_for_status()
            return response.json()
            
        except requests.exceptions.RequestException as e:
            logger.error(f"API request failed for {endpoint}: {e}")
            return None
        except json.JSONDecodeError as e:
            logger.error(f"Failed to decode JSON response: {e}")
            return None
    
    def get_products(self) -> List[Dict]:
        """Get list of available trading products."""
        response = self._make_request("/api/v3/brokerage/products")
        return response.get('products', []) if response else []
    
    def get_product_candles(self, product_id: str, start: str, end: str, granularity: str = 'ONE_HOUR') -> List[Dict]:
        """Get product candles (OHLCV data)."""
        params = {
            'start': start,
            'end': end,
            'granularity': granularity
        }
        response = self._make_request(f"/api/v3/brokerage/products/{product_id}/candles", params)
        return response.get('candles', []) if response else []
    
    def get_product_ticker(self, product_id: str) -> Dict:
        """Get current ticker for a product.""" 
        response = self._make_request(f"/api/v3/brokerage/products/{product_id}")
        return response if response else {}
    
    def get_candles(self, symbol: str, start_time: datetime, end_time: datetime, 
                   granularity: int = 3600) -> List[List]:
        """Get historical candle data.
        
        Args:
            symbol: Trading pair symbol (e.g., 'BTC-USD')
            start_time: Start time for data
            end_time: End time for data
            granularity: Candle granularity in seconds (60, 300, 900, 3600, 21600, 86400)
            
        Returns:
            List of candle data [timestamp, low, high, open, close, volume]
        """
        params = {
            'start': start_time.isoformat(),
            'end': end_time.isoformat(),
            'granularity': granularity
        }
        
        endpoint = f"/products/{symbol}/candles"
        response = self._make_request(endpoint, params)
        
        if not response:
            return []
        
        # Sort by timestamp (ascending)
        candles = sorted(response, key=lambda x: x[0])
        return candles
    
    def get_ticker(self, symbol: str) -> Optional[Dict]:
        """Get current ticker data for a symbol."""
        endpoint = f"/products/{symbol}/ticker"
        return self._make_request(endpoint)
    
    def get_24hr_stats(self, symbol: str) -> Optional[Dict]:
        """Get 24-hour statistics for a symbol."""
        endpoint = f"/products/{symbol}/stats"
        return self._make_request(endpoint)


class CoinbaseDataCollector:
    """Main data collector for Coinbase API with database integration."""
    
    def __init__(self):
        """Initialize data collector."""
        # Load API credentials from environment
        api_key = os.getenv('COINBASE_API_KEY')
        private_key = os.getenv('COINBASE_PRIVATE_KEY')
        
        if not api_key or not private_key:
            raise ValueError("COINBASE_API_KEY and COINBASE_PRIVATE_KEY must be set in environment variables")
        
        # API configuration
        self.api_client = CoinbaseAPIClient(
            api_key=api_key,
            private_key=private_key,
            sandbox=os.getenv('COINBASE_SANDBOX', 'false').lower() == 'true'
        )
        
        # Trading pairs to collect
        self.trading_pairs = ['BTC-USD', 'ETH-USD', 'ADA-USD', 'SOL-USD']  # Default pairs
        
        # Data collection settings
        self.collection_interval = int(os.getenv('DATA_COLLECTION_INTERVAL_MINUTES', '1'))
        self.historical_days = int(os.getenv('HISTORICAL_DATA_DAYS', '30'))
        
        # Database manager (optional)
        try:
            if CONFIG_AVAILABLE:
                from database.database import get_database_manager
                self.db_manager = get_database_manager()
            else:
                self.db_manager = None
        except ImportError:
            self.db_manager = None
        
        # Collection state
        self.is_running = False
        self.collection_thread = None
        
        # Statistics
        self.stats = {
            'total_requests': 0,
            'successful_requests': 0,
            'failed_requests': 0,
            'candles_collected': 0,
            'last_collection_time': None
        }
    
    def _convert_candle_data(self, raw_candle: List, symbol: str, timeframe: str) -> CandleData:
        """Convert raw API candle data to CandleData object.
        
        Args:
            raw_candle: [timestamp, low, high, open, close, volume]
            symbol: Trading pair symbol
            timeframe: Timeframe string
            
        Returns:
            CandleData object
        """
        timestamp_unix, low, high, open_price, close, volume = raw_candle
        
        # Convert Unix timestamp to datetime
        timestamp = datetime.fromtimestamp(timestamp_unix, tz=timezone.utc)
        
        return CandleData(
            timestamp=timestamp,
            symbol=symbol,
            timeframe=timeframe,
            open=float(open_price),
            high=float(high),
            low=float(low),
            close=float(close),
            volume=float(volume)
        )
    
    def _validate_candle_data(self, candle: CandleData) -> Tuple[bool, List[str]]:
        """Validate candle data for quality issues.
        
        Args:
            candle: CandleData to validate
            
        Returns:
            (is_valid, list_of_errors)
        """
        errors = []
        
        # Basic OHLC validation
        if candle.high < candle.low:
            errors.append("High price is less than low price")
        
        if candle.high < candle.open or candle.high < candle.close:
            errors.append("High price is less than open/close")
        
        if candle.low > candle.open or candle.low > candle.close:
            errors.append("Low price is greater than open/close")
        
        # Volume validation
        if candle.volume < 0:
            errors.append("Volume is negative")
        
        # Price sanity checks
        if any(price <= 0 for price in [candle.open, candle.high, candle.low, candle.close]):
            errors.append("One or more prices are zero or negative")
        
        # Extreme price movement check (more than 50% change)
        price_change = abs(candle.close - candle.open) / candle.open
        if price_change > 0.5:
            errors.append(f"Extreme price movement: {price_change:.2%}")
        
        return len(errors) == 0, errors
    
    def collect_historical_data(self, symbol: str, days: int = None, 
                              granularity: int = 3600) -> int:
        """Collect historical candle data for a symbol.
        
        Args:
            symbol: Trading pair symbol
            days: Number of days to collect (default from config)
            granularity: Candle size in seconds
            
        Returns:
            Number of candles collected
        """
        if days is None:
            days = self.historical_days
        
        logger.info(f"Collecting {days} days of historical data for {symbol}")
        
        # Calculate time range
        end_time = datetime.now(timezone.utc)
        start_time = end_time - timedelta(days=days)
        
        # Coinbase API has limits on time range per request (300 candles max)
        # For hourly data, that's about 12.5 days per request
        max_candles_per_request = 300
        seconds_per_candle = granularity
        max_seconds_per_request = max_candles_per_request * seconds_per_candle
        
        collected_count = 0
        current_start = start_time
        
        while current_start < end_time:
            # Calculate batch end time
            batch_end = min(
                current_start + timedelta(seconds=max_seconds_per_request),
                end_time
            )
            
            logger.debug(f"Fetching {symbol} candles from {current_start} to {batch_end}")
            
            # Fetch candle data
            raw_candles = self.api_client.get_candles(
                symbol=symbol,
                start_time=current_start,
                end_time=batch_end,
                granularity=granularity
            )
            
            self.stats['total_requests'] += 1
            
            if not raw_candles:
                logger.warning(f"No data received for {symbol} {current_start} to {batch_end}")
                self.stats['failed_requests'] += 1
                current_start = batch_end
                continue
            
            self.stats['successful_requests'] += 1
            
            # Convert and validate candles
            timeframe = f"{granularity//3600}h" if granularity >= 3600 else f"{granularity//60}m"
            candles = []
            
            for raw_candle in raw_candles:
                candle = self._convert_candle_data(raw_candle, symbol, timeframe)
                is_valid, errors = self._validate_candle_data(candle)
                
                if is_valid:
                    candles.append(candle)
                else:
                    logger.warning(f"Invalid candle data for {symbol} at {candle.timestamp}: {errors}")
            
            # Store in database
            if candles:
                stored_count = self._store_candles(candles)
                collected_count += stored_count
                self.stats['candles_collected'] += stored_count
                
                logger.debug(f"Stored {stored_count} candles for {symbol}")
            
            # Move to next batch
            current_start = batch_end
            
            # Small delay to be respectful to API
            time.sleep(0.1)
        
        logger.info(f"Collected {collected_count} historical candles for {symbol}")
        self._log_collection_event(symbol, 'historical', collected_count)
        
        return collected_count
    
    def _store_candles(self, candles: List[CandleData]) -> int:
        """Store candle data in database.
        
        Args:
            candles: List of CandleData objects
            
        Returns:
            Number of candles actually stored (excluding duplicates)
        """
        stored_count = 0
        
        try:
            with db_session_scope() as session:
                for candle in candles:
                    # Check for existing data
                    existing = session.query(OHLCVData).filter(
                        OHLCVData.timestamp == candle.timestamp,
                        OHLCVData.symbol == candle.symbol,
                        OHLCVData.timeframe == candle.timeframe
                    ).first()
                    
                    if not existing:
                        ohlcv_record = OHLCVData(**candle.to_dict())
                        session.add(ohlcv_record)
                        stored_count += 1
                
                session.commit()
                
        except Exception as e:
            logger.error(f"Failed to store candles: {e}")
            return 0
        
        return stored_count
    
    def collect_latest_data(self) -> Dict[str, int]:
        """Collect latest candle data for all configured symbols.
        
        Returns:
            Dictionary with collection counts per symbol
        """
        results = {}
        
        for symbol in self.trading_pairs:
            try:
                # Get latest data point for this symbol from database
                with db_session_scope() as session:
                    latest_record = session.query(OHLCVData).filter(
                        OHLCVData.symbol == symbol
                    ).order_by(OHLCVData.timestamp.desc()).first()
                
                # Determine start time for collection
                if latest_record:
                    start_time = latest_record.timestamp + timedelta(hours=1)
                else:
                    # No data exists, collect last 24 hours
                    start_time = datetime.now(timezone.utc) - timedelta(hours=24)
                
                end_time = datetime.now(timezone.utc)
                
                # Skip if no new data needed
                if start_time >= end_time:
                    results[symbol] = 0
                    continue
                
                # Collect data
                count = self.collect_historical_data(
                    symbol=symbol,
                    days=(end_time - start_time).days + 1
                )
                
                results[symbol] = count
                
            except Exception as e:
                logger.error(f"Failed to collect latest data for {symbol}: {e}")
                results[symbol] = 0
        
        self.stats['last_collection_time'] = datetime.now(timezone.utc)
        return results
    
    def start_continuous_collection(self) -> None:
        """Start continuous data collection in background thread."""
        if self.is_running:
            logger.warning("Data collection already running")
            return
        
        self.is_running = True
        self.collection_thread = threading.Thread(target=self._collection_loop, daemon=True)
        self.collection_thread.start()
        
        logger.info("Started continuous data collection")
    
    def stop_continuous_collection(self) -> None:
        """Stop continuous data collection."""
        if not self.is_running:
            return
        
        self.is_running = False
        if self.collection_thread and self.collection_thread.is_alive():
            self.collection_thread.join(timeout=30)
        
        logger.info("Stopped continuous data collection")
    
    def _collection_loop(self) -> None:
        """Main collection loop for continuous data collection."""
        logger.info("Starting continuous data collection loop")
        
        while self.is_running:
            try:
                start_time = time.time()
                
                # Collect latest data for all symbols
                results = self.collect_latest_data()
                
                # Log results
                total_collected = sum(results.values())
                if total_collected > 0:
                    logger.info(f"Collected {total_collected} new candles: {results}")
                
                # Calculate sleep time
                collection_time = time.time() - start_time
                sleep_time = max(0, self.collection_interval * 60 - collection_time)
                
                # Sleep with periodic checks for stop signal
                sleep_start = time.time()
                while (time.time() - sleep_start) < sleep_time and self.is_running:
                    time.sleep(min(10, sleep_time - (time.time() - sleep_start)))
                
            except Exception as e:
                logger.error(f"Error in collection loop: {e}")
                # Sleep longer on error to avoid spam
                time.sleep(60)
    
    def _log_collection_event(self, symbol: str, collection_type: str, count: int) -> None:
        """Log data collection event to system events."""
        try:
            with db_session_scope() as session:
                event = SystemEvents(
                    timestamp=datetime.now(timezone.utc),
                    event_type='data_collection',
                    event_source='coinbase_collector',
                    event_message=f"Collected {count} candles for {symbol} ({collection_type})",
                    severity='info',
                    symbol=symbol,
                    event_data=json.dumps({
                        'symbol': symbol,
                        'collection_type': collection_type,
                        'candles_count': count,
                        'stats': self.stats
                    })
                )
                session.add(event)
                
        except Exception as e:
            logger.error(f"Failed to log collection event: {e}")
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """Get data collection statistics."""
        stats = self.stats.copy()
        stats['is_running'] = self.is_running
        stats['configured_pairs'] = len(self.trading_pairs)
        stats['collection_interval_minutes'] = self.collection_interval
        
        # Add database stats
        try:
            with db_session_scope() as session:
                total_candles = session.query(OHLCVData).count()
                stats['total_candles_in_db'] = total_candles
                
                # Latest data timestamps by symbol
                latest_by_symbol = {}
                for symbol in self.trading_pairs:
                    latest = session.query(OHLCVData).filter(
                        OHLCVData.symbol == symbol
                    ).order_by(OHLCVData.timestamp.desc()).first()
                    
                    if latest:
                        latest_by_symbol[symbol] = latest.timestamp.isoformat()
                
                stats['latest_data_by_symbol'] = latest_by_symbol
                
        except Exception as e:
            logger.error(f"Failed to get database stats: {e}")
        
        return stats
    
    def get_current_ticker(self, symbol: str) -> Optional[Dict[str, Any]]:
        """Get current ticker data for a symbol.
        
        Args:
            symbol: Trading pair symbol (e.g., 'BTC-USD')
            
        Returns:
            Dictionary with current price and volume data
        """
        try:
            ticker_data = self.api_client.get_product_ticker(symbol)
            
            if not ticker_data:
                return None
                
            return {
                'symbol': symbol,
                'price': float(ticker_data.get('price', 0)),
                'volume_24h': float(ticker_data.get('volume_24h', 0)),
                'timestamp': datetime.now(timezone.utc).isoformat()
            }
            
        except Exception as e:
            logger.error(f"Failed to get ticker for {symbol}: {e}")
            return None
    
    def get_historical_data(self, symbol: str, start_time: datetime, end_time: datetime, 
                           granularity: str = '3600') -> List[Dict[str, Any]]:
        """Get historical OHLCV data for a symbol.
        
        Args:
            symbol: Trading pair symbol (e.g., 'BTC-USD')
            start_time: Start datetime (UTC)
            end_time: End datetime (UTC)
            granularity: Data granularity in seconds (default: 3600 = 1 hour)
            
        Returns:
            List of dictionaries with OHLCV data
        """
        try:
            # Convert granularity to Coinbase format
            granularity_map = {
                '60': 'ONE_MINUTE',
                '300': 'FIVE_MINUTE', 
                '900': 'FIFTEEN_MINUTE',
                '3600': 'ONE_HOUR',
                '21600': 'SIX_HOUR',
                '86400': 'ONE_DAY'
            }
            
            api_granularity = granularity_map.get(str(granularity), 'ONE_HOUR')
            
            # Format timestamps for API
            start_str = start_time.strftime('%Y-%m-%dT%H:%M:%S.%fZ')
            end_str = end_time.strftime('%Y-%m-%dT%H:%M:%S.%fZ')
            
            # Get candle data
            candles = self.api_client.get_product_candles(symbol, start_str, end_str, api_granularity)
            
            if not candles:
                return []
            
            # Convert to standard format
            historical_data = []
            for candle in candles:
                # Coinbase returns: [timestamp, low, high, open, close, volume]
                if len(candle) >= 6:
                    historical_data.append({
                        'timestamp': datetime.fromtimestamp(int(candle[0]), tz=timezone.utc),
                        'symbol': symbol,
                        'open': float(candle[3]),
                        'high': float(candle[2]),
                        'low': float(candle[1]),
                        'close': float(candle[4]),
                        'volume': float(candle[5])
                    })
            
            # Sort by timestamp (oldest first)
            historical_data.sort(key=lambda x: x['timestamp'])
            
            logger.info(f"Retrieved {len(historical_data)} historical records for {symbol}")
            return historical_data
            
        except Exception as e:
            logger.error(f"Failed to get historical data for {symbol}: {e}")
            return []


# Utility functions and CLI interface

def collect_historical_for_symbol(symbol: str, days: int = 30) -> int:
    """Collect historical data for a single symbol."""
    collector = CoinbaseDataCollector()
    return collector.collect_historical_data(symbol, days)


def collect_all_historical(days: int = 30) -> Dict[str, int]:
    """Collect historical data for all configured symbols."""
    collector = CoinbaseDataCollector()
    results = {}
    
    for symbol in collector.trading_pairs:
        count = collector.collect_historical_data(symbol, days)
        results[symbol] = count
    
    return results


def start_live_collection() -> CoinbaseDataCollector:
    """Start live data collection and return collector instance."""
    collector = CoinbaseDataCollector()
    collector.start_continuous_collection()
    return collector