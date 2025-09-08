"""
Unit tests for ensemble prediction system.

Tests cover:
- Individual model predictions
- Ensemble voting strategies
- Confidence calculation
- Prediction validation
- Strategy selection logic
"""

import pytest
import numpy as np
from datetime import datetime, timedelta
from unittest.mock import Mock, patch, MagicMock

from models.ensemble.ensemble_predictor import (
    EnsemblePredictionSystem,
    VotingStrategy,
    ModelAgreementChecker,
    ConfidenceCalculator
)
from utils.error_handling import ModelError
from tests.conftest import assert_within_range


class TestEnsemblePredictionSystem:
    """Test ensemble prediction system functionality."""
    
    def test_ensemble_initialization(self, test_config):
        """Test ensemble predictor initialization."""
        predictor = EnsemblePredictionSystem()
        
        assert predictor is not None
        assert hasattr(predictor, 'models')
        assert hasattr(predictor, 'voting_strategy')
        assert hasattr(predictor, 'confidence_calculator')
    
    def test_load_models_success(self):
        """Test successful model loading."""
        predictor = EnsemblePredictionSystem()
        
        # Mock model loading
        with patch.object(predictor, '_load_individual_model') as mock_load:
            mock_model = Mock()
            mock_model.predict.return_value = np.array([[0.01]])
            mock_load.return_value = mock_model
            
            result = predictor._load_models('BTC-USD')
            
            assert 'lstm' in result
            assert 'gru' in result
            assert 'lightgbm' in result
            assert mock_load.call_count == 3
    
    def test_load_models_partial_failure(self):
        """Test model loading with some models unavailable."""
        predictor = EnsemblePredictionSystem()
        
        # Mock partial model loading (LSTM fails, others succeed)
        def mock_load_side_effect(model_type, symbol):
            if model_type == 'lstm':
                raise FileNotFoundError("LSTM model not found")
            
            mock_model = Mock()
            mock_model.predict.return_value = np.array([[0.01]])
            return mock_model
        
        with patch.object(predictor, '_load_individual_model', side_effect=mock_load_side_effect):
            result = predictor._load_models('BTC-USD')
            
            assert 'lstm' not in result or result['lstm'] is None
            assert 'gru' in result and result['gru'] is not None
            assert 'lightgbm' in result and result['lightgbm'] is not None
    
    def test_individual_model_prediction(self):
        """Test individual model prediction."""
        predictor = EnsemblePredictionSystem()
        
        # Mock model
        mock_model = Mock()
        mock_model.predict.return_value = np.array([[0.015]])
        
        # Mock feature data
        features = np.random.random((1, 20))
        
        prediction = predictor._get_individual_prediction(mock_model, features)
        
        assert prediction is not None
        assert isinstance(prediction, float)
        assert prediction == 0.015
        mock_model.predict.assert_called_once()
    
    def test_confidence_calculation_lstm(self):
        """Test confidence calculation for LSTM model."""
        calculator = ConfidenceCalculator()
        
        # Mock LSTM model with dropout
        mock_model = Mock()
        
        # Multiple predictions for uncertainty estimation
        predictions = [0.012, 0.015, 0.018, 0.013, 0.016]
        mock_model.predict.side_effect = [np.array([[p]]) for p in predictions]
        
        features = np.random.random((1, 20))
        
        confidence = calculator.calculate_lstm_confidence(mock_model, features)
        
        assert confidence is not None
        assert 0.0 <= confidence <= 1.0
        assert mock_model.predict.call_count > 1  # Multiple calls for uncertainty
    
    def test_confidence_calculation_lightgbm(self):
        """Test confidence calculation for LightGBM model."""
        calculator = ConfidenceCalculator()
        
        # Mock LightGBM model
        mock_model = Mock()
        mock_model.predict.return_value = np.array([0.015])
        
        # Mock feature importance (simulates well-trained model)
        mock_model.feature_importances_ = np.random.random(20)
        mock_model.feature_importances_[0] = 0.8  # One very important feature
        
        features = np.random.random((1, 20))
        
        confidence = calculator.calculate_lightgbm_confidence(mock_model, features)
        
        assert confidence is not None
        assert 0.0 <= confidence <= 1.0
        # Should have high confidence due to feature importance concentration
        assert confidence > 0.5
    
    def test_conservative_voting_strategy(self):
        """Test conservative voting strategy (requires all models to agree)."""
        strategy = VotingStrategy()
        
        # All models agree (similar predictions)
        predictions = {
            'lstm': 0.012,
            'gru': 0.015,
            'lightgbm': 0.018
        }
        
        confidences = {
            'lstm': 0.8,
            'gru': 0.75,
            'lightgbm': 0.85
        }
        
        result = strategy.apply_conservative_strategy(predictions, confidences)
        
        assert result is not None
        assert 'final_prediction' in result
        assert 'confidence' in result
        assert 'models_agreeing' in result
        
        # Should use all models since they agree
        assert result['models_agreeing'] == 3
        assert 0.012 <= result['final_prediction'] <= 0.018  # Within range of predictions
    
    def test_conservative_voting_disagreement(self):
        """Test conservative voting when models disagree."""
        strategy = VotingStrategy()
        
        # Models disagree (different signs)
        predictions = {
            'lstm': 0.020,    # Strong buy
            'gru': -0.015,    # Sell
            'lightgbm': 0.005 # Weak buy
        }
        
        confidences = {
            'lstm': 0.8,
            'gru': 0.9,
            'lightgbm': 0.6
        }
        
        result = strategy.apply_conservative_strategy(predictions, confidences)
        
        # Conservative strategy should reject conflicting signals
        assert result['models_agreeing'] < 3
        assert result['confidence'] < 0.7  # Lower confidence due to disagreement
    
    def test_moderate_voting_strategy(self):
        """Test moderate voting strategy (requires 2/3 agreement)."""
        strategy = VotingStrategy()
        
        # 2 out of 3 models agree
        predictions = {
            'lstm': 0.015,
            'gru': 0.018,
            'lightgbm': -0.005  # Disagrees
        }
        
        confidences = {
            'lstm': 0.8,
            'gru': 0.85,
            'lightgbm': 0.7
        }
        
        result = strategy.apply_moderate_strategy(predictions, confidences)
        
        assert result['models_agreeing'] >= 2
        assert result['final_prediction'] > 0  # Should follow majority (positive)
        assert result['confidence'] > 0.6
    
    def test_aggressive_voting_strategy(self):
        """Test aggressive voting strategy (weighted average)."""
        strategy = VotingStrategy()
        
        predictions = {
            'lstm': 0.010,
            'gru': 0.020,
            'lightgbm': 0.030
        }
        
        confidences = {
            'lstm': 0.6,
            'gru': 0.8,   # Higher confidence
            'lightgbm': 0.9  # Highest confidence
        }
        
        result = strategy.apply_aggressive_strategy(predictions, confidences)
        
        assert result['models_agreeing'] == 3  # Uses all models
        
        # Should be weighted toward higher confidence predictions
        # LightGBM (0.030) has highest confidence (0.9)
        assert result['final_prediction'] > 0.020  # Should be closer to LightGBM prediction
    
    def test_model_agreement_checker(self):
        """Test model agreement checking logic."""
        checker = ModelAgreementChecker()
        
        # Test strong agreement (same direction, similar magnitude)
        predictions_agree = {
            'lstm': 0.015,
            'gru': 0.018,
            'lightgbm': 0.012
        }
        
        agreement = checker.check_agreement(predictions_agree, threshold=0.01)
        assert agreement['models_agreeing'] == 3
        assert agreement['agreement_strength'] > 0.8
        
        # Test disagreement (different directions)
        predictions_disagree = {
            'lstm': 0.020,
            'gru': -0.015,
            'lightgbm': 0.002
        }
        
        disagreement = checker.check_agreement(predictions_disagree, threshold=0.01)
        assert disagreement['models_agreeing'] < 3
        assert disagreement['agreement_strength'] < 0.5
    
    def test_full_ensemble_prediction(self, mock_ensemble_predictor):
        """Test complete ensemble prediction workflow."""
        predictor = EnsemblePredictionSystem()
        
        # Mock the individual components
        with patch.object(predictor, '_load_models') as mock_load:
            # Mock loaded models
            mock_models = {
                'lstm': Mock(),
                'gru': Mock(),
                'lightgbm': Mock()
            }
            
            mock_models['lstm'].predict.return_value = np.array([[0.012]])
            mock_models['gru'].predict.return_value = np.array([[0.018]])
            mock_models['lightgbm'].predict.return_value = np.array([[0.015]])
            
            mock_load.return_value = mock_models
            
            # Mock feature loading
            with patch.object(predictor, '_get_features_for_prediction') as mock_features:
                mock_features.return_value = np.random.random((1, 20))
                
                result = predictor.predict('BTC-USD', datetime.now())
                
                assert result is not None
                assert 'prediction' in result
                assert 'confidence' in result
                assert 'models_agreeing' in result
                assert 'strategy' in result
                assert 'individual_predictions' in result
                
                # Validate prediction range
                assert -0.1 <= result['prediction'] <= 0.1  # Reasonable prediction range
                assert 0.0 <= result['confidence'] <= 1.0
                assert 1 <= result['models_agreeing'] <= 3
    
    def test_ensemble_prediction_with_missing_models(self):
        """Test ensemble prediction when some models are missing."""
        predictor = EnsemblePredictionSystem()
        
        # Only 2 out of 3 models available
        mock_models = {
            'lstm': None,  # Missing
            'gru': Mock(),
            'lightgbm': Mock()
        }
        
        mock_models['gru'].predict.return_value = np.array([[0.018]])
        mock_models['lightgbm'].predict.return_value = np.array([[0.015]])
        
        with patch.object(predictor, '_load_models', return_value=mock_models):
            with patch.object(predictor, '_get_features_for_prediction') as mock_features:
                mock_features.return_value = np.random.random((1, 20))
                
                result = predictor.predict('BTC-USD', datetime.now())
                
                assert result is not None
                assert result['models_agreeing'] <= 2  # Only 2 models available
                
                # Should still provide prediction with available models
                assert 'prediction' in result
                assert 'confidence' in result
    
    def test_ensemble_prediction_all_models_missing(self):
        """Test ensemble prediction when all models are missing."""
        predictor = EnsemblePredictionSystem()
        
        # No models available
        mock_models = {
            'lstm': None,
            'gru': None,
            'lightgbm': None
        }
        
        with patch.object(predictor, '_load_models', return_value=mock_models):
            result = predictor.predict('BTC-USD', datetime.now())
            
            # Should return error when no models available
            assert 'error' in result
            assert 'no models available' in result['error'].lower()
    
    def test_prediction_caching(self):
        """Test prediction result caching."""
        predictor = EnsemblePredictionSystem()
        predictor.enable_caching = True
        
        timestamp = datetime.now()
        symbol = 'BTC-USD'
        
        # Mock successful prediction
        with patch.object(predictor, '_generate_prediction') as mock_predict:
            mock_predict.return_value = {
                'prediction': 0.015,
                'confidence': 0.8,
                'models_agreeing': 3
            }
            
            # First call should invoke prediction
            result1 = predictor.predict(symbol, timestamp)
            assert mock_predict.call_count == 1
            
            # Second call with same parameters should use cache
            result2 = predictor.predict(symbol, timestamp)
            assert mock_predict.call_count == 1  # No additional call
            
            # Results should be identical
            assert result1 == result2
    
    def test_strategy_selection_logic(self):
        """Test automatic strategy selection based on market conditions."""
        predictor = EnsemblePredictionSystem()
        
        # High volatility scenario - should prefer conservative
        market_conditions = {
            'volatility': 0.08,  # High volatility
            'trend_strength': 0.3,
            'volume_ratio': 1.5
        }
        
        strategy = predictor._select_optimal_strategy(market_conditions)
        assert strategy in ['conservative', 'moderate']  # Should avoid aggressive
        
        # Low volatility, strong trend - could use aggressive
        stable_conditions = {
            'volatility': 0.02,  # Low volatility
            'trend_strength': 0.8,  # Strong trend
            'volume_ratio': 1.2
        }
        
        strategy = predictor._select_optimal_strategy(stable_conditions)
        assert strategy in ['moderate', 'aggressive']
    
    @pytest.mark.performance
    def test_ensemble_prediction_performance(self, performance_threshold):
        """Test ensemble prediction performance."""
        predictor = EnsemblePredictionSystem()
        
        # Mock fast model responses
        mock_models = {
            'lstm': Mock(),
            'gru': Mock(),
            'lightgbm': Mock()
        }
        
        for model in mock_models.values():
            model.predict.return_value = np.array([[0.015]])
        
        with patch.object(predictor, '_load_models', return_value=mock_models):
            with patch.object(predictor, '_get_features_for_prediction') as mock_features:
                mock_features.return_value = np.random.random((1, 20))
                
                import time
                start_time = time.time()
                
                result = predictor.predict('BTC-USD', datetime.now())
                
                end_time = time.time()
                prediction_time = end_time - start_time
                
                assert result is not None
                assert prediction_time < performance_threshold['prediction_time']
    
    def test_prediction_validation(self):
        """Test prediction result validation."""
        predictor = EnsemblePredictionSystem()
        
        # Valid prediction result
        valid_result = {
            'prediction': 0.015,
            'confidence': 0.8,
            'models_agreeing': 3,
            'strategy': 'conservative'
        }
        
        assert predictor._validate_prediction_result(valid_result) is True
        
        # Invalid prediction results
        invalid_results = [
            {'prediction': 1.5, 'confidence': 0.8},  # Prediction too large
            {'prediction': 0.015, 'confidence': 1.5},  # Confidence > 1.0
            {'prediction': 0.015, 'confidence': -0.1},  # Negative confidence
            {'prediction': float('nan'), 'confidence': 0.8},  # NaN prediction
        ]
        
        for invalid_result in invalid_results:
            assert predictor._validate_prediction_result(invalid_result) is False


if __name__ == '__main__':
    pytest.main([__file__, '-v'])