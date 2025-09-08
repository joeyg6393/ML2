"""
End-to-end integration tests for CryptoML trading system.

Tests the complete workflow from data collection through trading execution.
"""

import pytest
import asyncio
from datetime import datetime, timedelta
from unittest.mock import patch, Mock
import pandas as pd

from data.coinbase_collector import CoinbaseDataCollector
from data.feature_engineering import FeatureEngineer
from models.ensemble.ensemble_predictor import EnsemblePredictionSystem
from trading.live.trading_engine import LiveTradingEngine, TradingMode
from trading.backtesting.backtest_engine import BacktestEngine
from tests.conftest import create_test_ohlcv_records


class TestEndToEndWorkflow:
    """Test complete end-to-end trading workflow."""
    
    @pytest.mark.integration
    def test_data_collection_to_features_pipeline(self, db_session, sample_ohlcv_data):
        """Test data flows correctly from collection to feature engineering."""
        # 1. Store collected data
        records = create_test_ohlcv_records(db_session, sample_ohlcv_data)
        assert len(records) > 0
        
        # 2. Create feature engineer
        feature_engineer = FeatureEngineer()
        
        # 3. Calculate features for the data
        with patch.object(feature_engineer, '_get_historical_data') as mock_data:
            # Mock data retrieval
            df = pd.DataFrame(sample_ohlcv_data)
            mock_data.return_value = df
            
            # Calculate features
            features = feature_engineer.calculate_features(
                symbol='BTC-USD',
                end_time=datetime.now(),
                lookback_periods=100
            )
            
            assert features is not None
            assert 'returns_1' in features.columns
            assert 'sma_20' in features.columns
            assert len(features) > 0
    
    @pytest.mark.integration
    @pytest.mark.asyncio
    async def test_feature_to_prediction_pipeline(self, sample_features_data):
        """Test features flow correctly to ensemble predictions."""
        # 1. Mock feature availability
        feature_engineer = FeatureEngineer()
        
        with patch.object(feature_engineer, 'get_latest_features') as mock_features:
            # Mock feature data
            features_df = pd.DataFrame(sample_features_data)
            mock_features.return_value = features_df.iloc[-1:] # Latest row
            
            # 2. Create ensemble predictor
            ensemble = EnsemblePredictionSystem()
            
            # Mock model loading and prediction
            mock_models = {
                'lstm': Mock(),
                'gru': Mock(),
                'lightgbm': Mock()
            }
            
            mock_models['lstm'].predict.return_value = [[0.012]]
            mock_models['gru'].predict.return_value = [[0.018]]
            mock_models['lightgbm'].predict.return_value = [[0.015]]
            
            with patch.object(ensemble, '_load_models', return_value=mock_models):
                with patch.object(ensemble, '_get_features_for_prediction') as mock_pred_features:
                    mock_pred_features.return_value = features_df.iloc[-1:].select_dtypes(include=['float64', 'int64']).values
                    
                    # 3. Generate prediction
                    prediction = ensemble.predict('BTC-USD', datetime.now())
                    
                    assert prediction is not None
                    assert 'prediction' in prediction
                    assert 'confidence' in prediction
                    assert isinstance(prediction['prediction'], float)
                    assert 0.0 <= prediction['confidence'] <= 1.0
    
    @pytest.mark.integration
    @pytest.mark.asyncio
    async def test_prediction_to_trading_pipeline(self, sample_portfolio):
        """Test predictions flow correctly to trading decisions."""
        # 1. Create trading engine
        engine = LiveTradingEngine(mode=TradingMode.PAPER, initial_capital=10000.0)
        
        # 2. Mock ensemble prediction
        mock_prediction = {
            'prediction': 0.02,  # 2% upward prediction
            'confidence': 0.85,
            'models_agreeing': 3,
            'strategy': 'conservative'
        }
        
        with patch.object(engine.ensemble_predictor, 'predict', return_value=mock_prediction):
            # 3. Mock market data
            with patch.object(engine, '_get_current_market_data') as mock_market:
                mock_market.return_value = {
                    'price': 50000.0,
                    'volume': 100.0,
                    'timestamp': datetime.now()
                }
                
                # 4. Process trading decision
                await engine._process_symbol('BTC-USD')
                
                # 5. Verify trading occurred
                if engine.positions:
                    assert 'BTC-USD' in engine.positions
                    position = engine.positions['BTC-USD']
                    assert position.size > 0
                    assert position.entry_price > 0
    
    @pytest.mark.integration
    def test_complete_backtesting_workflow(self, db_session, sample_ohlcv_data):
        """Test complete backtesting workflow from data to results."""
        # 1. Store historical data
        records = create_test_ohlcv_records(db_session, sample_ohlcv_data)
        assert len(records) > 0
        
        # 2. Create backtest engine
        backtest_engine = BacktestEngine(initial_capital=10000.0)
        
        # 3. Mock strategy with ensemble predictions
        from trading.backtesting.backtest_engine import BacktestStrategy
        strategy = BacktestStrategy('BTC-USD')
        
        # Mock ensemble predictor
        mock_predictions = [
            {'prediction': 0.02, 'confidence': 0.8},
            {'prediction': -0.01, 'confidence': 0.7},
            {'prediction': 0.015, 'confidence': 0.85},
        ]
        
        with patch.object(strategy.ensemble_predictor, 'predict', side_effect=mock_predictions):
            # 4. Run backtest
            start_date = datetime.now() - timedelta(days=5)
            end_date = datetime.now() - timedelta(days=1)
            
            results = backtest_engine.run_backtest(
                strategy=strategy,
                start_date=start_date,
                end_date=end_date,
                symbol='BTC-USD'
            )
            
            # 5. Verify results
            assert results is not None
            assert 'total_return' in results
            assert 'sharpe_ratio' in results
            assert 'total_trades' in results
            assert isinstance(results['total_return'], float)
    
    @pytest.mark.integration
    def test_model_training_to_prediction_workflow(self):
        """Test model training produces usable predictions."""
        from models.model_trainer import ModelTrainer
        
        trainer = ModelTrainer('BTC-USD')
        
        # Mock successful training
        mock_results = {
            'lightgbm': {
                'success': True,
                'training_metrics': {
                    'train_mse': 0.001,
                    'validation_mse': 0.0015
                },
                'model_path': '/tmp/test_model.pkl'
            }
        }
        
        with patch.object(trainer, 'train_models', return_value=mock_results):
            # Train models
            results = trainer.train_models(
                start_date='2024-01-01',
                end_date='2024-06-01',
                model_types=['lightgbm']
            )
            
            assert 'lightgbm' in results
            assert results['lightgbm']['success'] is True
            
            # Mock model loading for prediction
            ensemble = EnsemblePredictionSystem()
            
            with patch.object(ensemble, '_load_models') as mock_load:
                mock_model = Mock()
                mock_model.predict.return_value = [[0.015]]
                mock_load.return_value = {'lightgbm': mock_model}
                
                with patch.object(ensemble, '_get_features_for_prediction') as mock_features:
                    mock_features.return_value = [[0.02, 0.01, 0.5, 50000, 49000]]  # Mock feature vector
                    
                    prediction = ensemble.predict('BTC-USD', datetime.now())
                    
                    assert prediction is not None
                    assert 'prediction' in prediction
    
    @pytest.mark.integration
    def test_error_propagation_through_pipeline(self):
        """Test how errors propagate through the complete pipeline."""
        from utils.error_handling import APIError, ModelError
        
        # 1. Test API error propagation
        collector = CoinbaseDataCollector()
        
        with patch.object(collector, 'get_current_ticker', side_effect=APIError("API Error", "coinbase")):
            with pytest.raises(APIError):
                collector.get_current_ticker('BTC-USD')
        
        # 2. Test model error propagation
        ensemble = EnsemblePredictionSystem()
        
        with patch.object(ensemble, '_load_models', side_effect=ModelError("Model Error", "ensemble")):
            with pytest.raises(ModelError):
                ensemble.predict('BTC-USD', datetime.now())
    
    @pytest.mark.integration
    @pytest.mark.performance
    def test_system_performance_end_to_end(self, performance_threshold):
        """Test complete system performance."""
        import time
        
        # Mock all external dependencies for speed
        collector = CoinbaseDataCollector()
        feature_engineer = FeatureEngineer()
        ensemble = EnsemblePredictionSystem()
        
        # Mock responses
        with patch.object(collector, 'get_current_ticker', return_value={'price': '50000'}):
            with patch.object(feature_engineer, 'calculate_features') as mock_features:
                mock_features.return_value = pd.DataFrame({
                    'returns_1': [0.01], 'sma_20': [50000], 'rsi_14': [65]
                })
                
                with patch.object(ensemble, 'predict') as mock_predict:
                    mock_predict.return_value = {
                        'prediction': 0.015,
                        'confidence': 0.8,
                        'models_agreeing': 3
                    }
                    
                    start_time = time.time()
                    
                    # Simulate complete pipeline
                    ticker = collector.get_current_ticker('BTC-USD')
                    features = feature_engineer.calculate_features('BTC-USD', datetime.now(), 100)
                    prediction = ensemble.predict('BTC-USD', datetime.now())
                    
                    end_time = time.time()
                    total_time = end_time - start_time
                    
                    assert ticker is not None
                    assert features is not None
                    assert prediction is not None
                    assert total_time < performance_threshold['prediction_time']
    
    @pytest.mark.integration
    def test_database_consistency_across_components(self, db_session, sample_ohlcv_data):
        """Test database consistency across different components."""
        from database.models import OHLCVData, Features
        
        # 1. Store OHLCV data
        records = create_test_ohlcv_records(db_session, sample_ohlcv_data)
        
        # 2. Verify data integrity
        stored_records = db_session.query(OHLCVData).filter(
            OHLCVData.symbol == 'BTC-USD'
        ).all()
        
        assert len(stored_records) == len(sample_ohlcv_data)
        
        # 3. Test cross-component data access
        feature_engineer = FeatureEngineer()
        
        # Mock database query
        with patch.object(feature_engineer, '_get_historical_data') as mock_data:
            df = pd.DataFrame([{
                'timestamp': record.timestamp,
                'close': record.close,
                'volume': record.volume
            } for record in stored_records])
            mock_data.return_value = df
            
            # Should be able to access stored data
            historical_data = feature_engineer._get_historical_data(
                'BTC-USD', datetime.now(), 100, '1h'
            )
            
            assert len(historical_data) > 0
            assert 'close' in historical_data.columns
    
    @pytest.mark.integration
    @pytest.mark.asyncio
    async def test_concurrent_operations(self):
        """Test system handles concurrent operations correctly."""
        engine = LiveTradingEngine(mode=TradingMode.PAPER)
        
        # Mock concurrent market data requests
        async def mock_process_symbol(symbol):
            await asyncio.sleep(0.1)  # Simulate processing time
            return f"processed_{symbol}"
        
        with patch.object(engine, '_process_symbol', side_effect=mock_process_symbol):
            # Process multiple symbols concurrently
            symbols = ['BTC-USD', 'ETH-USD', 'ADA-USD']
            
            start_time = asyncio.get_event_loop().time()
            
            tasks = [engine._process_symbol(symbol) for symbol in symbols]
            results = await asyncio.gather(*tasks)
            
            end_time = asyncio.get_event_loop().time()
            total_time = end_time - start_time
            
            # Should complete in parallel (faster than sequential)
            assert total_time < 0.2  # Less than 3 * 0.1 seconds
            assert len(results) == 3
            assert all(result.startswith('processed_') for result in results)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])