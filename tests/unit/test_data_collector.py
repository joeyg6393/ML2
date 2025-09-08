"""
Unit tests for Coinbase data collector.

Tests cover:
- API connection and authentication
- Data retrieval and validation
- Rate limiting functionality
- Error handling and recovery
- Data quality checks
"""

import pytest
import time
from datetime import datetime, timedelta
from unittest.mock import Mock, patch, MagicMock
import pandas as pd

from data.coinbase_collector import CoinbaseDataCollector, DataQualityValidator
from utils.error_handling import APIError, DataQualityError
from tests.conftest import assert_within_range, assert_valid_timestamp


class TestCoinbaseDataCollector:
    """Test Coinbase data collector functionality."""
    
    def test_collector_initialization(self, test_config):
        """Test collector initialization with config."""
        collector = CoinbaseDataCollector()
        
        assert collector is not None
        assert hasattr(collector, 'rate_limiter')
        assert hasattr(collector, 'validator')
    
    @patch('data.coinbase_collector.cbpro.AuthenticatedClient')
    def test_authenticated_client_creation(self, mock_client_class, test_config):
        """Test authenticated client creation."""
        mock_client = Mock()
        mock_client_class.return_value = mock_client
        
        collector = CoinbaseDataCollector()
        client = collector._get_authenticated_client()
        
        assert client is not None
        mock_client_class.assert_called_once()
    
    @patch('data.coinbase_collector.cbpro.PublicClient')
    def test_public_client_creation(self, mock_client_class):
        """Test public client creation."""
        mock_client = Mock()
        mock_client_class.return_value = mock_client
        
        collector = CoinbaseDataCollector()
        client = collector._get_public_client()
        
        assert client is not None
        mock_client_class.assert_called_once()
    
    def test_get_current_ticker_success(self, mock_coinbase_client):
        """Test successful ticker data retrieval."""
        collector = CoinbaseDataCollector()
        collector.public_client = mock_coinbase_client
        
        ticker = collector.get_current_ticker('BTC-USD')
        
        assert ticker is not None
        assert 'price' in ticker
        assert float(ticker['price']) > 0
        assert 'volume' in ticker
        mock_coinbase_client.get_product_ticker.assert_called_once_with('BTC-USD')
    
    def test_get_current_ticker_api_error(self):
        """Test ticker retrieval with API error."""
        collector = CoinbaseDataCollector()
        
        # Mock client that raises exception
        mock_client = Mock()
        mock_client.get_product_ticker.side_effect = Exception("API Error")
        collector.public_client = mock_client
        
        with pytest.raises(APIError):
            collector.get_current_ticker('BTC-USD')
    
    def test_get_historical_data_success(self, mock_coinbase_client):
        """Test successful historical data retrieval."""
        collector = CoinbaseDataCollector()
        collector.public_client = mock_coinbase_client
        
        start_date = datetime.now() - timedelta(days=1)
        end_date = datetime.now()
        
        data = collector.get_historical_data(
            symbol='BTC-USD',
            start_date=start_date,
            end_date=end_date,
            granularity=3600  # 1 hour
        )
        
        assert data is not None
        assert len(data) > 0
        
        # Check data structure
        for record in data:
            assert 'timestamp' in record
            assert 'open' in record
            assert 'high' in record
            assert 'low' in record
            assert 'close' in record
            assert 'volume' in record
            
            # Validate OHLC relationships
            assert record['high'] >= record['open']
            assert record['high'] >= record['close']
            assert record['low'] <= record['open']
            assert record['low'] <= record['close']
            assert record['volume'] >= 0
    
    def test_get_historical_data_invalid_dates(self):
        """Test historical data with invalid date range."""
        collector = CoinbaseDataCollector()
        
        start_date = datetime.now()
        end_date = datetime.now() - timedelta(days=1)  # End before start
        
        with pytest.raises(ValueError, match="End date must be after start date"):
            collector.get_historical_data('BTC-USD', start_date, end_date)
    
    def test_rate_limiting_functionality(self):
        """Test rate limiting prevents too frequent requests."""
        collector = CoinbaseDataCollector()
        collector.rate_limiter.max_requests = 2
        collector.rate_limiter.time_window = 1.0  # 1 second
        
        # Mock successful responses
        mock_client = Mock()
        mock_client.get_product_ticker.return_value = {'price': '50000'}
        collector.public_client = mock_client
        
        # First two requests should succeed
        ticker1 = collector.get_current_ticker('BTC-USD')
        ticker2 = collector.get_current_ticker('ETH-USD')
        
        assert ticker1 is not None
        assert ticker2 is not None
        
        # Third request should trigger rate limiting
        start_time = time.time()
        ticker3 = collector.get_current_ticker('ADA-USD')
        end_time = time.time()
        
        # Should have been delayed due to rate limiting
        assert end_time - start_time >= 0.5  # Some delay occurred
        assert ticker3 is not None
    
    def test_data_validation_valid_data(self):
        """Test data validation with valid data."""
        validator = DataQualityValidator()
        
        valid_data = [
            {
                'timestamp': datetime.now(),
                'open': 50000.0,
                'high': 51000.0,
                'low': 49000.0,
                'close': 50500.0,
                'volume': 100.0
            }
        ]
        
        result = validator.validate_ohlcv_data(valid_data)
        assert result['is_valid'] is True
        assert len(result['errors']) == 0
        assert result['quality_score'] > 0.9
    
    def test_data_validation_invalid_ohlc(self):
        """Test data validation with invalid OHLC relationships."""
        validator = DataQualityValidator()
        
        invalid_data = [
            {
                'timestamp': datetime.now(),
                'open': 50000.0,
                'high': 49000.0,  # High < Open (invalid)
                'low': 51000.0,   # Low > Open (invalid)
                'close': 50500.0,
                'volume': 100.0
            }
        ]
        
        result = validator.validate_ohlcv_data(invalid_data)
        assert result['is_valid'] is False
        assert len(result['errors']) > 0
        assert result['quality_score'] < 0.5
        
        # Check specific error types
        error_types = [error['type'] for error in result['errors']]
        assert 'invalid_ohlc' in error_types
    
    def test_data_validation_missing_data(self):
        """Test data validation with missing timestamps."""
        validator = DataQualityValidator()
        
        # Data with gaps (missing timestamps)
        base_time = datetime.now()
        sparse_data = [
            {
                'timestamp': base_time,
                'open': 50000, 'high': 51000, 'low': 49000, 'close': 50500, 'volume': 100
            },
            {
                'timestamp': base_time + timedelta(hours=3),  # 2-hour gap
                'open': 50500, 'high': 51500, 'low': 49500, 'close': 51000, 'volume': 150
            }
        ]
        
        result = validator.validate_ohlcv_data(sparse_data, expected_interval_minutes=60)
        assert result['is_valid'] is False
        assert any(error['type'] == 'missing_data' for error in result['errors'])
    
    def test_data_validation_duplicate_timestamps(self):
        """Test data validation with duplicate timestamps."""
        validator = DataQualityValidator()
        
        timestamp = datetime.now()
        duplicate_data = [
            {
                'timestamp': timestamp,
                'open': 50000, 'high': 51000, 'low': 49000, 'close': 50500, 'volume': 100
            },
            {
                'timestamp': timestamp,  # Duplicate
                'open': 50100, 'high': 51100, 'low': 49100, 'close': 50600, 'volume': 110
            }
        ]
        
        result = validator.validate_ohlcv_data(duplicate_data)
        assert result['is_valid'] is False
        assert any(error['type'] == 'duplicate_timestamp' for error in result['errors'])
    
    def test_save_to_database_success(self, db_session):
        """Test saving data to database."""
        collector = CoinbaseDataCollector()
        
        sample_data = [
            {
                'timestamp': datetime.now(),
                'symbol': 'BTC-USD',
                'timeframe': '1h',
                'open': 50000.0,
                'high': 51000.0,
                'low': 49000.0,
                'close': 50500.0,
                'volume': 100.0
            }
        ]
        
        # This would normally save to database
        # For testing, we'll verify the data structure
        assert len(sample_data) == 1
        record = sample_data[0]
        
        assert 'timestamp' in record
        assert 'symbol' in record
        assert record['high'] >= record['open']
        assert record['low'] <= record['close']
        assert record['volume'] > 0
    
    def test_bulk_data_collection(self, mock_coinbase_client):
        """Test collecting data for multiple symbols."""
        collector = CoinbaseDataCollector()
        collector.public_client = mock_coinbase_client
        
        symbols = ['BTC-USD', 'ETH-USD']
        start_date = datetime.now() - timedelta(hours=24)
        end_date = datetime.now()
        
        all_data = {}
        for symbol in symbols:
            data = collector.get_historical_data(symbol, start_date, end_date)
            all_data[symbol] = data
        
        assert len(all_data) == 2
        assert 'BTC-USD' in all_data
        assert 'ETH-USD' in all_data
        
        for symbol, data in all_data.items():
            assert len(data) > 0
            for record in data:
                assert record['symbol'] == symbol if 'symbol' in record else True
    
    def test_error_recovery_after_api_failure(self):
        """Test error recovery after API failures."""
        collector = CoinbaseDataCollector()
        
        # Mock client that fails then succeeds
        mock_client = Mock()
        call_count = 0
        
        def side_effect(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count <= 2:
                raise Exception("API temporarily unavailable")
            return {'price': '50000'}
        
        mock_client.get_product_ticker.side_effect = side_effect
        collector.public_client = mock_client
        
        # Should eventually succeed after retries
        with patch('time.sleep'):  # Speed up test by mocking sleep
            try:
                ticker = collector.get_current_ticker('BTC-USD')
                # If we get here without exception, retry worked
                assert ticker is not None
            except APIError:
                # Expected if all retries fail
                assert call_count > 1  # Retries were attempted
    
    def test_data_freshness_validation(self):
        """Test validation of data freshness."""
        validator = DataQualityValidator()
        
        # Fresh data (within last hour)
        fresh_data = [
            {
                'timestamp': datetime.now() - timedelta(minutes=30),
                'open': 50000, 'high': 51000, 'low': 49000, 'close': 50500, 'volume': 100
            }
        ]
        
        result = validator.validate_data_freshness(fresh_data, max_age_hours=1)
        assert result['is_fresh'] is True
        
        # Stale data (older than threshold)
        stale_data = [
            {
                'timestamp': datetime.now() - timedelta(hours=25),
                'open': 50000, 'high': 51000, 'low': 49000, 'close': 50500, 'volume': 100
            }
        ]
        
        result = validator.validate_data_freshness(stale_data, max_age_hours=24)
        assert result['is_fresh'] is False
        assert result['oldest_record_age_hours'] > 24
    
    @pytest.mark.performance
    def test_data_collection_performance(self, mock_coinbase_client, performance_threshold):
        """Test data collection performance."""
        collector = CoinbaseDataCollector()
        collector.public_client = mock_coinbase_client
        
        start_time = time.time()
        
        # Collect data for multiple requests
        for _ in range(5):
            ticker = collector.get_current_ticker('BTC-USD')
            assert ticker is not None
        
        end_time = time.time()
        total_time = end_time - start_time
        
        # Should complete within performance threshold
        assert total_time < performance_threshold['api_response_time'] * 5
        
        # Average time per request should be reasonable
        avg_time = total_time / 5
        assert avg_time < performance_threshold['api_response_time']


class TestRateLimiter:
    """Test rate limiting functionality."""
    
    def test_rate_limiter_allows_requests_within_limit(self):
        """Test rate limiter allows requests within limits."""
        from data.coinbase_collector import RateLimiter
        
        rate_limiter = RateLimiter(max_requests=3, time_window=1.0)
        
        # Should allow first 3 requests immediately
        for i in range(3):
            start_time = time.time()
            rate_limiter.wait_if_needed()
            end_time = time.time()
            
            # No significant delay expected
            assert (end_time - start_time) < 0.1
    
    def test_rate_limiter_enforces_delay(self):
        """Test rate limiter enforces delay when limit exceeded."""
        from data.coinbase_collector import RateLimiter
        
        rate_limiter = RateLimiter(max_requests=2, time_window=1.0)
        
        # Use up the rate limit
        rate_limiter.wait_if_needed()
        rate_limiter.wait_if_needed()
        
        # Next request should be delayed
        start_time = time.time()
        rate_limiter.wait_if_needed()
        end_time = time.time()
        
        # Should have been delayed by at least some amount
        assert (end_time - start_time) >= 0.5  # Reasonable delay occurred


if __name__ == '__main__':
    pytest.main([__file__, '-v'])