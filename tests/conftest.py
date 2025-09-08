"""
Pytest configuration and shared fixtures for CryptoML testing.

This module provides:
- Common test fixtures
- Database setup/teardown
- Mock configurations
- Test utilities
"""

import pytest
import tempfile
import os
from datetime import datetime, timedelta
from pathlib import Path
import pandas as pd
import numpy as np
from unittest.mock import Mock, MagicMock
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from database.models import Base, OHLCVData, Features, Predictions
from config.yaml_config import YAMLConfig
from utils.logging_config import setup_logging


@pytest.fixture(scope="session")
def test_config():
    """Create test configuration."""
    config = {
        'database': {
            'path': 'sqlite:///test_cryptoml.db'
        },
        'coinbase': {
            'api_key': 'test_api_key',
            'secret': 'test_secret',
            'passphrase': 'test_passphrase'
        },
        'trading': {
            'symbols': ['BTC-USD', 'ETH-USD'],
            'base_currency': 'USD',
            'initial_capital': 10000.0
        },
        'models': {
            'lstm': {
                'sequence_length': 60,
                'epochs': 10,
                'batch_size': 32
            },
            'gru': {
                'sequence_length': 60,
                'epochs': 10,
                'batch_size': 32
            },
            'lightgbm': {
                'n_estimators': 100,
                'learning_rate': 0.1
            }
        },
        'features': {
            'technical_indicators': ['sma_5', 'sma_20', 'rsi_14', 'macd']
        }
    }
    return config


@pytest.fixture(scope="session")
def test_database(test_config):
    """Create test database with tables."""
    # Use in-memory SQLite for testing
    engine = create_engine('sqlite:///:memory:', echo=False)
    Base.metadata.create_all(engine)
    
    Session = sessionmaker(bind=engine)
    
    yield engine, Session
    
    # Cleanup
    Base.metadata.drop_all(engine)
    engine.dispose()


@pytest.fixture
def db_session(test_database):
    """Create database session for each test."""
    engine, Session = test_database
    session = Session()
    
    yield session
    
    session.rollback()
    session.close()


@pytest.fixture
def sample_ohlcv_data():
    """Generate sample OHLCV data for testing."""
    np.random.seed(42)  # For reproducible tests
    
    dates = pd.date_range(
        start=datetime.now() - timedelta(days=30),
        end=datetime.now(),
        freq='H'
    )
    
    # Generate realistic price data
    base_price = 50000.0
    prices = []
    current_price = base_price
    
    for i in range(len(dates)):
        # Random walk with slight upward bias
        change = np.random.normal(0, 0.02) + 0.0001
        current_price *= (1 + change)
        prices.append(current_price)
    
    data = []
    for i, (date, close_price) in enumerate(zip(dates, prices)):
        # Generate OHLC from close price
        high = close_price * (1 + abs(np.random.normal(0, 0.01)))
        low = close_price * (1 - abs(np.random.normal(0, 0.01)))
        open_price = prices[i-1] if i > 0 else close_price
        volume = np.random.uniform(100, 1000)
        
        data.append({
            'timestamp': date,
            'symbol': 'BTC-USD',
            'timeframe': '1h',
            'open': open_price,
            'high': high,
            'low': low,
            'close': close_price,
            'volume': volume
        })
    
    return data


@pytest.fixture
def sample_features_data():
    """Generate sample feature data for testing."""
    np.random.seed(42)
    
    dates = pd.date_range(
        start=datetime.now() - timedelta(days=30),
        end=datetime.now(),
        freq='H'
    )
    
    data = []
    for date in dates:
        data.append({
            'timestamp': date,
            'symbol': 'BTC-USD',
            'returns_1': np.random.normal(0, 0.02),
            'returns_4': np.random.normal(0, 0.04),
            'returns_24': np.random.normal(0, 0.08),
            'sma_5': np.random.uniform(49000, 51000),
            'sma_20': np.random.uniform(48000, 52000),
            'rsi_14': np.random.uniform(20, 80),
            'macd': np.random.normal(0, 100),
            'volatility_20': np.random.uniform(0.01, 0.05)
        })
    
    return data


@pytest.fixture
def sample_predictions_data():
    """Generate sample prediction data for testing."""
    np.random.seed(42)
    
    dates = pd.date_range(
        start=datetime.now() - timedelta(days=7),
        end=datetime.now(),
        freq='H'
    )
    
    data = []
    for date in dates:
        data.append({
            'timestamp': date,
            'symbol': 'BTC-USD',
            'lstm_prediction': np.random.normal(0.01, 0.02),
            'lstm_confidence': np.random.uniform(0.6, 0.95),
            'gru_prediction': np.random.normal(0.01, 0.02),
            'gru_confidence': np.random.uniform(0.6, 0.95),
            'lightgbm_prediction': np.random.normal(0.01, 0.02),
            'lightgbm_confidence': np.random.uniform(0.6, 0.95),
            'ensemble_prediction': np.random.normal(0.01, 0.015),
            'ensemble_confidence': np.random.uniform(0.7, 0.95),
            'models_in_agreement': np.random.randint(1, 4)
        })
    
    return data


@pytest.fixture
def mock_coinbase_client():
    """Mock Coinbase API client."""
    client = Mock()
    
    # Mock ticker response
    client.get_product_ticker.return_value = {
        'price': '50000.00',
        'size': '0.01',
        'bid': '49995.00',
        'ask': '50005.00',
        'volume': '1234.56',
        'time': datetime.now().isoformat()
    }
    
    # Mock historical data response
    client.get_product_historic_rates.return_value = [
        [1640995200, 49000, 51000, 48000, 50000, 100],  # [timestamp, low, high, open, close, volume]
        [1640998800, 50000, 51500, 49500, 51000, 150],
        [1641002400, 51000, 52000, 50000, 51500, 200]
    ]
    
    # Mock order placement
    client.place_order.return_value = {
        'id': 'test-order-id',
        'status': 'pending',
        'side': 'buy',
        'size': '0.01',
        'price': '50000.00'
    }
    
    return client


@pytest.fixture
def mock_model():
    """Mock ML model for testing."""
    model = Mock()
    model.predict.return_value = np.array([[0.01]])  # 1% price increase prediction
    model.predict_proba = Mock(return_value=np.array([[0.3, 0.7]]))  # 70% confidence
    model.feature_importances_ = np.random.random(10)
    
    return model


@pytest.fixture
def mock_ensemble_predictor():
    """Mock ensemble predictor."""
    predictor = Mock()
    
    predictor.predict.return_value = {
        'prediction': 0.015,
        'confidence': 0.8,
        'models_agreeing': 3,
        'strategy': 'conservative',
        'individual_predictions': {
            'lstm': {'prediction': 0.012, 'confidence': 0.75},
            'gru': {'prediction': 0.018, 'confidence': 0.82},
            'lightgbm': {'prediction': 0.015, 'confidence': 0.85}
        }
    }
    
    return predictor


@pytest.fixture
def sample_portfolio():
    """Sample portfolio data for testing."""
    return {
        'portfolio_value': 10500.0,
        'initial_capital': 10000.0,
        'daily_pnl': 250.0,
        'total_unrealized_pnl': 150.0,
        'positions_count': 2,
        'positions': {
            'BTC-USD': {
                'side': 'buy',
                'size': 0.01,
                'entry_price': 49000.0,
                'unrealized_pnl': 100.0,
                'entry_time': datetime.now().isoformat()
            },
            'ETH-USD': {
                'side': 'buy',
                'size': 0.1,
                'entry_price': 3000.0,
                'unrealized_pnl': 50.0,
                'entry_time': datetime.now().isoformat()
            }
        },
        'max_drawdown': 0.05,
        'is_running': True
    }


@pytest.fixture
def sample_backtest_results():
    """Sample backtest results for testing."""
    return {
        'backtest_id': 'test-backtest-123',
        'strategy_name': 'EnsembleMLStrategy',
        'symbol': 'BTC-USD',
        'start_date': datetime.now() - timedelta(days=30),
        'end_date': datetime.now(),
        'initial_capital': 10000.0,
        'final_portfolio_value': 11500.0,
        'total_return': 0.15,
        'annual_return': 1.8,  # Annualized
        'sharpe_ratio': 2.1,
        'max_drawdown': 0.08,
        'total_trades': 25,
        'winning_trades': 18,
        'losing_trades': 7,
        'win_rate': 0.72,
        'avg_win': 0.035,
        'avg_loss': -0.025,
        'profit_factor': 2.52
    }


@pytest.fixture
def temp_log_dir():
    """Create temporary directory for logs."""
    with tempfile.TemporaryDirectory() as temp_dir:
        yield temp_dir


@pytest.fixture(scope="session", autouse=True)
def setup_test_logging():
    """Setup logging for tests."""
    setup_logging(
        log_level="WARNING",  # Reduce log noise during testing
        log_dir="test_logs",
        enable_console_logging=False
    )


@pytest.fixture
def mock_flask_app():
    """Mock Flask application for testing."""
    from flask import Flask
    app = Flask(__name__)
    app.config['TESTING'] = True
    app.config['SECRET_KEY'] = 'test-secret-key'
    
    return app


@pytest.fixture
def client(mock_flask_app):
    """Flask test client."""
    return mock_flask_app.test_client()


# Utility functions for tests
def create_test_ohlcv_records(session, data):
    """Create OHLCV records in test database."""
    records = []
    for item in data:
        record = OHLCVData(**item)
        records.append(record)
    
    session.add_all(records)
    session.commit()
    return records


def create_test_feature_records(session, data):
    """Create feature records in test database."""
    records = []
    for item in data:
        # Create individual feature records
        for feature_name, feature_value in item.items():
            if feature_name not in ['timestamp', 'symbol']:
                record = Features(
                    timestamp=item['timestamp'],
                    symbol=item['symbol'],
                    feature_name=feature_name,
                    feature_value=feature_value,
                    calculation_timestamp=item['timestamp'],
                    feature_type='technical'
                )
                records.append(record)
    
    session.add_all(records)
    session.commit()
    return records


def assert_within_range(value, expected, tolerance=0.1):
    """Assert that a value is within a tolerance range of expected."""
    assert abs(value - expected) <= tolerance * abs(expected), \
        f"Value {value} not within {tolerance*100}% of expected {expected}"


def assert_valid_timestamp(timestamp):
    """Assert that timestamp is valid and recent."""
    if isinstance(timestamp, str):
        timestamp = datetime.fromisoformat(timestamp.replace('Z', '+00:00'))
    
    assert isinstance(timestamp, datetime)
    assert timestamp <= datetime.now()
    assert timestamp >= datetime.now() - timedelta(days=365)  # Within last year


# Performance testing helpers
@pytest.fixture
def performance_threshold():
    """Performance thresholds for testing."""
    return {
        'prediction_time': 1.0,  # seconds
        'feature_calculation_time': 5.0,  # seconds
        'database_query_time': 0.1,  # seconds
        'api_response_time': 2.0  # seconds
    }


# Cleanup utilities
def cleanup_test_files():
    """Clean up test files and databases."""
    test_files = [
        'test_cryptoml.db',
        'test_logs',
        'test_models'
    ]
    
    for file_path in test_files:
        path = Path(file_path)
        if path.exists():
            if path.is_file():
                path.unlink()
            elif path.is_dir():
                import shutil
                shutil.rmtree(path)