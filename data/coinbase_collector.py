#!/usr/bin/env python3
"""
Coinbase Public API data collector (no authentication required).

This collector uses the public Coinbase Pro API endpoints to gather
real-time and historical market data without requiring API credentials.
"""

import time
import logging
import json
import os
from datetime import datetime, timezone, timedelta
from typing import Dict, List, Optional, Any

import requests
from requests.adapters import HTTPAdapter
from requests.packages.urllib3.util.retry import Retry

logger = logging.getLogger(__name__)

class CoinbasePublicCollector:
    """Public Coinbase API collector (no authentication required)."""
    
    def __init__(self):
        """Initialize the public API collector."""
        self.base_url = "https://api.exchange.coinbase.com"
        self.session = requests.Session()
        
        # Set up session with retry strategy
        retry_strategy = Retry(
            total=3,
            backoff_factor=1,
            status_forcelist=[429, 500, 502, 503, 504],
        )
        adapter = HTTPAdapter(max_retries=retry_strategy)
        self.session.mount("http://", adapter)
        self.session.mount("https://", adapter)
        
        self.timeout = 30
        self.last_request_time = 0
        self.min_request_interval = 0.1  # 100ms between requests
        
        # Available trading pairs
        self.trading_pairs = ['BTC-USD', 'ETH-USD', 'ADA-USD', 'SOL-USD', 'MATIC-USD']
        
        logger.info("[OK] Coinbase Public API collector initialized")
    
    def _rate_limit(self):
        """Simple rate limiting to be respectful to the API."""
        current_time = time.time()
        time_since_last = current_time - self.last_request_time
        
        if time_since_last < self.min_request_interval:
            sleep_time = self.min_request_interval - time_since_last
            time.sleep(sleep_time)
        
        self.last_request_time = time.time()
    
    def _make_request(self, endpoint: str, params: Optional[Dict] = None) -> Optional[Dict]:
        """Make API request with rate limiting."""
        self._rate_limit()
        
        url = f"{self.base_url}{endpoint}"
        
        try:
            response = self.session.get(
                url,
                params=params or {},
                timeout=self.timeout
            )
            
            if response.status_code == 429:
                logger.warning("Rate limit exceeded, waiting before retry")
                time.sleep(60)
                return self._make_request(endpoint, params)
            
            response.raise_for_status()
            return response.json()
            
        except requests.exceptions.RequestException as e:
            logger.error(f"API request failed for {endpoint}: {e}")
            return None
        except json.JSONDecodeError as e:
            logger.error(f"Failed to decode JSON response: {e}")
            return None
    
    def get_current_ticker(self, symbol: str) -> Optional[Dict[str, Any]]:
        """Get current ticker data for a symbol.
        
        Args:
            symbol: Trading pair symbol (e.g., 'BTC-USD')
            
        Returns:
            Dictionary with current price and volume data
        """
        try:
            endpoint = f"/products/{symbol}/ticker"
            ticker_data = self._make_request(endpoint)
            
            if not ticker_data:
                return None
                
            return {
                'symbol': symbol,
                'price': float(ticker_data.get('price', 0)),
                'volume_24h': float(ticker_data.get('volume', 0)),
                'bid': float(ticker_data.get('bid', 0)),
                'ask': float(ticker_data.get('ask', 0)),
                'timestamp': datetime.now(timezone.utc).isoformat(),
                'source': 'coinbase_pro_public'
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
            granularity: Data granularity in seconds (60, 300, 900, 3600, 21600, 86400)
            
        Returns:
            List of dictionaries with OHLCV data
        """
        try:
            # Format timestamps for API (ISO 8601)
            start_str = start_time.strftime('%Y-%m-%dT%H:%M:%S.%fZ')
            end_str = end_time.strftime('%Y-%m-%dT%H:%M:%S.%fZ')
            
            params = {
                'start': start_str,
                'end': end_str,
                'granularity': int(granularity)
            }
            
            endpoint = f"/products/{symbol}/candles"
            candles = self._make_request(endpoint, params)
            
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
                        'volume': float(candle[5]),
                        'source': 'coinbase_pro_public'
                    })
            
            # Sort by timestamp (oldest first)
            historical_data.sort(key=lambda x: x['timestamp'])
            
            logger.info(f"Retrieved {len(historical_data)} historical records for {symbol}")
            return historical_data
            
        except Exception as e:
            logger.error(f"Failed to get historical data for {symbol}: {e}")
            return []
    
    def get_products(self) -> List[Dict]:
        """Get list of available trading products."""
        try:
            products = self._make_request("/products")
            if products:
                # Filter to USD pairs only
                usd_products = [p for p in products if p.get('quote_currency') == 'USD']
                logger.info(f"Found {len(usd_products)} USD trading pairs")
                return usd_products
            return []
        except Exception as e:
            logger.error(f"Failed to get products: {e}")
            return []
    
    def get_24h_stats(self, symbol: str) -> Optional[Dict[str, Any]]:
        """Get 24-hour trading statistics for a symbol."""
        try:
            endpoint = f"/products/{symbol}/stats"
            stats = self._make_request(endpoint)
            
            if not stats:
                return None
                
            return {
                'symbol': symbol,
                'open': float(stats.get('open', 0)),
                'high': float(stats.get('high', 0)),
                'low': float(stats.get('low', 0)),
                'volume': float(stats.get('volume', 0)),
                'volume_30day': float(stats.get('volume_30day', 0)),
                'timestamp': datetime.now(timezone.utc).isoformat(),
                'source': 'coinbase_pro_public'
            }
            
        except Exception as e:
            logger.error(f"Failed to get 24h stats for {symbol}: {e}")
            return None
    
    def test_connection(self) -> bool:
        """Test the API connection."""
        logger.info("[TEST] Testing Coinbase Public API connection...")
        
        try:
            # Test with BTC-USD ticker
            ticker = self.get_current_ticker('BTC-USD')
            
            if ticker and ticker.get('price', 0) > 0:
                logger.info(f"[OK] Connection successful! BTC-USD: ${ticker['price']:.2f}")
                return True
            else:
                logger.error("[ERROR] Connection failed - no valid ticker data")
                return False
                
        except Exception as e:
            logger.error(f"[ERROR] Connection test failed: {e}")
            return False
    
    def collect_all_tickers(self) -> Dict[str, Dict]:
        """Collect current ticker data for all configured symbols."""
        results = {}
        
        logger.info(f"[DATA] Collecting tickers for {len(self.trading_pairs)} symbols...")
        
        for symbol in self.trading_pairs:
            ticker = self.get_current_ticker(symbol)
            if ticker:
                results[symbol] = ticker
                logger.info(f"   {symbol}: ${ticker['price']:.2f}")
            else:
                logger.warning(f"   {symbol}: Failed to get data")
        
        logger.info(f"[SUCCESS] Collected tickers for {len(results)}/{len(self.trading_pairs)} symbols")
        return results


# Compatibility class for existing code
class CoinbaseDataCollector(CoinbasePublicCollector):
    """Compatibility wrapper for existing code."""
    
    def __init__(self):
        super().__init__()
        logger.info("[OK] Using Coinbase Public API (no authentication required)")


if __name__ == '__main__':
    # Test the collector
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    
    collector = CoinbasePublicCollector()
    
    # Test connection
    if collector.test_connection():
        print("🎉 Coinbase Public API is working!")
        
        # Test collecting all tickers
        tickers = collector.collect_all_tickers()
        print(f"📊 Collected data for {len(tickers)} symbols")
        
        # Test historical data
        end_time = datetime.now(timezone.utc)
        start_time = end_time - timedelta(hours=6)
        
        historical = collector.get_historical_data('BTC-USD', start_time, end_time, '3600')
        print(f"📈 Historical data: {len(historical)} hourly records")
        
    else:
        print("❌ API connection failed")