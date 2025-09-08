"""
Ensemble prediction system with voting-based consensus for cryptocurrency trading.

This module implements a sophisticated ensemble system that combines predictions
from LSTM, GRU, and LightGBM models using various voting strategies based on 
current research in ensemble methods for cryptocurrency trading.
"""

import logging
import numpy as np
import pandas as pd
from datetime import datetime, timezone, timedelta
from typing import Dict, List, Tuple, Optional, Any, Union
from pathlib import Path
import joblib
from dataclasses import dataclass

from config.yaml_config import get_yaml_config
from database.database import get_database_manager, db_session_scope
from database.models import Predictions, ModelPerformance
from models.lstm.lstm_model import LSTMModel
from models.gru.gru_model import GRUModel
from models.lightgbm.lightgbm_model import LightGBMModel
from data.preprocessing import DatasetBuilder


logger = logging.getLogger(__name__)


@dataclass
class PredictionResult:
    """Result of ensemble prediction."""
    ensemble_prediction: float
    ensemble_confidence: float
    individual_predictions: Dict[str, float]
    individual_confidences: Dict[str, float]
    models_in_agreement: int
    voting_strategy: str
    prediction_timestamp: datetime
    target_timestamp: datetime


class EnsemblePredictor:
    """Ensemble prediction system combining multiple ML models."""
    
    def __init__(self, symbol: str, ensemble_name: str = "ensemble_v1"):
        """Initialize ensemble predictor.
        
        Args:
            symbol: Trading pair symbol (e.g., 'BTC-USD')
            ensemble_name: Ensemble identifier for tracking
        """
        self.symbol = symbol
        self.ensemble_name = ensemble_name
        self.db_manager = get_database_manager()
        
        # Load ensemble configuration
        yaml_config = get_yaml_config()
        self.ensemble_config = yaml_config.get_ensemble_strategy('moderate')  # Default strategy
        
        # Model instances
        self.lstm_model = None
        self.gru_model = None
        self.lightgbm_model = None
        
        # Model weights for weighted voting
        self.model_weights = {
            'lstm': self.ensemble_config.weight_lstm,
            'gru': self.ensemble_config.weight_gru,
            'lightgbm': self.ensemble_config.weight_lightgbm
        }
        
        # Ensemble state
        self.is_ready = False
        self.last_prediction_time = None
        self.prediction_history = []
        
        # Performance tracking
        self.ensemble_metrics = {}
        
        logger.info(f"Initialized ensemble predictor for {symbol}")
    
    def load_models(self, lstm_path: str = None, gru_path: str = None, 
                   lightgbm_path: str = None) -> None:
        """Load trained models for ensemble prediction.
        
        Args:
            lstm_path: Path to LSTM model (optional)
            gru_path: Path to GRU model (optional)
            lightgbm_path: Path to LightGBM model (optional)
        """
        models_loaded = 0
        
        # Load LSTM model
        if lstm_path and Path(lstm_path).exists():
            try:
                self.lstm_model = LSTMModel(self.symbol)
                self.lstm_model.load_model(lstm_path)
                models_loaded += 1
                logger.info(f"Loaded LSTM model from {lstm_path}")
            except Exception as e:
                logger.error(f"Failed to load LSTM model: {e}")
        
        # Load GRU model
        if gru_path and Path(gru_path).exists():
            try:
                self.gru_model = GRUModel(self.symbol)
                self.gru_model.load_model(gru_path)
                models_loaded += 1
                logger.info(f"Loaded GRU model from {gru_path}")
            except Exception as e:
                logger.error(f"Failed to load GRU model: {e}")
        
        # Load LightGBM model
        if lightgbm_path and Path(lightgbm_path).exists():
            try:
                self.lightgbm_model = LightGBMModel(self.symbol)
                self.lightgbm_model.load_model(lightgbm_path)
                models_loaded += 1
                logger.info(f"Loaded LightGBM model from {lightgbm_path}")
            except Exception as e:
                logger.error(f"Failed to load LightGBM model: {e}")
        
        self.is_ready = models_loaded >= 2  # Need at least 2 models for ensemble
        
        if self.is_ready:
            logger.info(f"Ensemble ready with {models_loaded} models")
        else:
            logger.warning(f"Ensemble not ready - only {models_loaded} models loaded")
    
    def auto_load_latest_models(self) -> None:
        """Automatically load the latest trained models for this symbol."""
        models_dir = Path("models/saved")
        
        # Find latest model files
        model_paths = {}
        
        for model_type in ['lstm', 'gru', 'lightgbm']:
            model_dir = models_dir / model_type / self.symbol
            
            if model_dir.exists():
                # Find the most recent model file
                if model_type in ['lstm', 'gru']:
                    pattern = "*.h5"
                else:  # lightgbm
                    pattern = "*.txt"
                
                model_files = list(model_dir.glob(pattern))
                if model_files:
                    # Get most recent file
                    latest_file = max(model_files, key=lambda x: x.stat().st_mtime)
                    model_paths[f'{model_type}_path'] = str(latest_file.with_suffix(''))
        
        # Load models
        self.load_models(**model_paths)
    
    def predict(self, timestamp: datetime, prediction_horizon_hours: int = 1,
               voting_strategy: str = None) -> PredictionResult:
        """Make ensemble prediction for a specific timestamp.
        
        Args:
            timestamp: Prediction timestamp (when prediction is made)
            prediction_horizon_hours: How many hours ahead to predict
            voting_strategy: Voting strategy ('conservative', 'moderate', 'aggressive')
            
        Returns:
            PredictionResult with ensemble prediction and metadata
        """
        if not self.is_ready:
            raise ValueError("Ensemble not ready - load models first")
        
        # Set voting strategy
        if voting_strategy:
            yaml_config = get_yaml_config()
            self.ensemble_config = yaml_config.get_ensemble_strategy(voting_strategy)
        
        target_timestamp = timestamp + timedelta(hours=prediction_horizon_hours)
        
        # Prepare features for prediction
        dataset_builder = DatasetBuilder([self.symbol])
        
        individual_predictions = {}
        individual_confidences = {}
        
        # Get predictions from each model
        if self.lstm_model and self.lstm_model.is_trained:
            pred, conf = self._get_lstm_prediction(dataset_builder, timestamp)
            if pred is not None:
                individual_predictions['lstm'] = pred
                individual_confidences['lstm'] = conf
        
        if self.gru_model and self.gru_model.is_trained:
            pred, conf = self._get_gru_prediction(dataset_builder, timestamp)
            if pred is not None:
                individual_predictions['gru'] = pred
                individual_confidences['gru'] = conf
        
        if self.lightgbm_model and self.lightgbm_model.is_trained:
            pred, conf = self._get_lightgbm_prediction(dataset_builder, timestamp)
            if pred is not None:
                individual_predictions['lightgbm'] = pred
                individual_confidences['lightgbm'] = conf
        
        if len(individual_predictions) == 0:
            raise ValueError("No models produced valid predictions")
        
        # Apply ensemble voting strategy
        ensemble_pred, ensemble_conf, models_agreed = self._apply_voting_strategy(
            individual_predictions, individual_confidences
        )
        
        # Create prediction result
        result = PredictionResult(
            ensemble_prediction=ensemble_pred,
            ensemble_confidence=ensemble_conf,
            individual_predictions=individual_predictions,
            individual_confidences=individual_confidences,
            models_in_agreement=models_agreed,
            voting_strategy=voting_strategy or 'moderate',
            prediction_timestamp=timestamp,
            target_timestamp=target_timestamp
        )
        
        # Store prediction in database
        self._store_prediction(result, prediction_horizon_hours)
        
        # Update tracking
        self.last_prediction_time = timestamp
        self.prediction_history.append(result)
        
        # Keep only recent history
        if len(self.prediction_history) > 1000:
            self.prediction_history = self.prediction_history[-1000:]
        
        logger.info(f"Ensemble prediction: {ensemble_pred:.6f} (confidence: {ensemble_conf:.3f}, "
                   f"{models_agreed} models agreed)")
        
        return result
    
    def _get_lstm_prediction(self, dataset_builder: DatasetBuilder, 
                           timestamp: datetime) -> Tuple[Optional[float], Optional[float]]:
        """Get LSTM model prediction."""
        try:
            # Build features for LSTM (sequence data)
            features = dataset_builder.build_prediction_features(
                self.symbol, timestamp, lookback_periods=self.lstm_model.sequence_length
            )
            
            if features is None:
                return None, None
            
            # Reshape for LSTM (add sequence dimension)
            # This is simplified - in practice would need proper sequence preparation
            if features.ndim == 2:
                features = features.reshape(1, features.shape[0], features.shape[1])
            
            pred, conf = self.lstm_model.predict_single(features)
            return pred, conf
            
        except Exception as e:
            logger.error(f"LSTM prediction failed: {e}")
            return None, None
    
    def _get_gru_prediction(self, dataset_builder: DatasetBuilder, 
                          timestamp: datetime) -> Tuple[Optional[float], Optional[float]]:
        """Get GRU model prediction."""
        try:
            # Build features for GRU (sequence data)
            features = dataset_builder.build_prediction_features(
                self.symbol, timestamp, lookback_periods=self.gru_model.sequence_length
            )
            
            if features is None:
                return None, None
            
            # Reshape for GRU (add sequence dimension)
            if features.ndim == 2:
                features = features.reshape(1, features.shape[0], features.shape[1])
            
            pred, conf = self.gru_model.predict_single(features)
            return pred, conf
            
        except Exception as e:
            logger.error(f"GRU prediction failed: {e}")
            return None, None
    
    def _get_lightgbm_prediction(self, dataset_builder: DatasetBuilder, 
                               timestamp: datetime) -> Tuple[Optional[float], Optional[float]]:
        """Get LightGBM model prediction."""
        try:
            # Build features for LightGBM (tabular data)
            features = dataset_builder.build_prediction_features(
                self.symbol, timestamp, lookback_periods=1  # Only need latest features
            )
            
            if features is None:
                return None, None
            
            pred, conf = self.lightgbm_model.predict_single(features)
            return pred, conf
            
        except Exception as e:
            logger.error(f"LightGBM prediction failed: {e}")
            return None, None
    
    def _apply_voting_strategy(self, predictions: Dict[str, float], 
                             confidences: Dict[str, float]) -> Tuple[float, float, int]:
        """Apply ensemble voting strategy to combine predictions.
        
        Args:
            predictions: Individual model predictions
            confidences: Individual model confidences
            
        Returns:
            Tuple of (ensemble_prediction, ensemble_confidence, models_in_agreement)
        """
        if not predictions:
            raise ValueError("No predictions to combine")
        
        strategy = self.ensemble_config
        min_agreement = strategy.min_agreement
        
        # Convert predictions to numpy arrays
        model_names = list(predictions.keys())
        pred_values = np.array([predictions[name] for name in model_names])
        conf_values = np.array([confidences[name] for name in model_names])
        
        # Determine agreement based on prediction direction
        pred_directions = np.sign(pred_values)
        
        # Count models in agreement for each direction
        positive_count = np.sum(pred_directions > 0)
        negative_count = np.sum(pred_directions < 0)
        neutral_count = np.sum(pred_directions == 0)
        
        # Determine dominant direction
        if positive_count >= min_agreement:
            dominant_direction = 1
            models_agreed = positive_count
        elif negative_count >= min_agreement:
            dominant_direction = -1
            models_agreed = negative_count
        else:
            # Not enough agreement - use all models
            dominant_direction = 0
            models_agreed = len(predictions)
        
        # Apply strategy-specific combination
        if dominant_direction != 0 and models_agreed >= min_agreement:
            # Filter predictions by dominant direction
            mask = pred_directions == dominant_direction
            filtered_preds = pred_values[mask]
            filtered_confs = conf_values[mask]
        else:
            # Use all predictions if not enough agreement
            filtered_preds = pred_values
            filtered_confs = conf_values
            models_agreed = len(predictions)
        
        # Combine predictions using weighted average
        weights = np.array([self.model_weights.get(name, 1.0) for name in model_names])
        
        # Filter weights to match filtered predictions
        if len(filtered_preds) < len(weights):
            if dominant_direction != 0:
                mask = pred_directions == dominant_direction
                weights = weights[mask]
            else:
                weights = weights[:len(filtered_preds)]
        
        # Normalize weights
        weights = weights / np.sum(weights)
        
        # Calculate weighted ensemble prediction
        ensemble_prediction = np.average(filtered_preds, weights=weights)
        
        # Calculate ensemble confidence
        # Higher confidence when models agree and individual confidences are high
        base_confidence = np.average(filtered_confs, weights=weights)
        
        # Agreement bonus (more models agreeing = higher confidence)
        agreement_bonus = models_agreed / len(predictions)
        
        # Confidence penalty if not enough models in agreement
        if models_agreed < min_agreement:
            agreement_bonus *= 0.5
        
        ensemble_confidence = min(1.0, base_confidence * agreement_bonus)
        
        return float(ensemble_prediction), float(ensemble_confidence), int(models_agreed)
    
    def _store_prediction(self, result: PredictionResult, 
                         prediction_horizon_hours: int) -> None:
        """Store prediction result in database."""
        try:
            with db_session_scope() as session:
                # Generate unique prediction ID
                prediction_id = f"{self.symbol}_{result.prediction_timestamp.strftime('%Y%m%d_%H%M%S')}"
                
                prediction_record = Predictions(
                    prediction_id=prediction_id,
                    timestamp=result.prediction_timestamp,
                    symbol=self.symbol,
                    target_timestamp=result.target_timestamp,
                    
                    # Individual model predictions
                    lstm_prediction=result.individual_predictions.get('lstm'),
                    lstm_confidence=result.individual_confidences.get('lstm'),
                    gru_prediction=result.individual_predictions.get('gru'),
                    gru_confidence=result.individual_confidences.get('gru'),
                    lightgbm_prediction=result.individual_predictions.get('lightgbm'),
                    lightgbm_confidence=result.individual_confidences.get('lightgbm'),
                    
                    # Ensemble results
                    ensemble_prediction=result.ensemble_prediction,
                    ensemble_confidence=result.ensemble_confidence,
                    ensemble_strategy=result.voting_strategy,
                    models_in_agreement=result.models_in_agreement,
                    
                    # Metadata
                    prediction_horizon_hours=prediction_horizon_hours,
                    feature_version="1.0",
                    model_versions='{"lstm": "1.0", "gru": "1.0", "lightgbm": "1.0"}'
                )
                
                session.add(prediction_record)
                session.commit()
                
                logger.debug(f"Stored prediction {prediction_id} in database")
                
        except Exception as e:
            logger.error(f"Failed to store prediction: {e}")
    
    def validate_prediction(self, prediction_id: str, actual_value: float) -> Dict[str, float]:
        """Validate a stored prediction against actual outcome.
        
        Args:
            prediction_id: ID of prediction to validate
            actual_value: Actual observed value
            
        Returns:
            Dictionary with validation metrics
        """
        try:
            with db_session_scope() as session:
                prediction = session.query(Predictions).filter(
                    Predictions.prediction_id == prediction_id
                ).first()
                
                if not prediction:
                    raise ValueError(f"Prediction {prediction_id} not found")
                
                # Update prediction with actual value
                prediction.validate_prediction(actual_value)
                
                session.commit()
                
                # Calculate ensemble accuracy metrics
                ensemble_error = abs(prediction.ensemble_prediction - actual_value)
                direction_correct = (
                    np.sign(prediction.ensemble_prediction) == np.sign(actual_value)
                )
                
                metrics = {
                    'ensemble_error': ensemble_error,
                    'ensemble_direction_correct': float(direction_correct),
                    'ensemble_confidence': prediction.ensemble_confidence,
                    'actual_value': actual_value
                }
                
                logger.info(f"Validated prediction {prediction_id}: error={ensemble_error:.6f}")
                return metrics
                
        except Exception as e:
            logger.error(f"Failed to validate prediction: {e}")
            return {}
    
    def get_prediction_accuracy(self, days: int = 30) -> Dict[str, float]:
        """Get prediction accuracy metrics for recent predictions.
        
        Args:
            days: Number of days to analyze
            
        Returns:
            Dictionary with accuracy metrics
        """
        try:
            with db_session_scope() as session:
                cutoff_date = datetime.now(timezone.utc) - timedelta(days=days)
                
                validated_predictions = session.query(Predictions).filter(
                    Predictions.symbol == self.symbol,
                    Predictions.timestamp >= cutoff_date,
                    Predictions.actual_value.isnot(None)
                ).all()
                
                if not validated_predictions:
                    return {'error': 'No validated predictions found'}
                
                # Calculate metrics
                errors = []
                direction_correct = []
                confidences = []
                
                for pred in validated_predictions:
                    if pred.ensemble_prediction is not None and pred.actual_value is not None:
                        error = abs(pred.ensemble_prediction - pred.actual_value)
                        errors.append(error)
                        
                        direction_match = (
                            np.sign(pred.ensemble_prediction) == np.sign(pred.actual_value)
                        )
                        direction_correct.append(direction_match)
                        
                        confidences.append(pred.ensemble_confidence)
                
                if not errors:
                    return {'error': 'No valid predictions for analysis'}
                
                metrics = {
                    'mean_absolute_error': float(np.mean(errors)),
                    'median_absolute_error': float(np.median(errors)),
                    'direction_accuracy': float(np.mean(direction_correct)),
                    'mean_confidence': float(np.mean(confidences)),
                    'total_predictions': len(errors),
                    'analysis_period_days': days
                }
                
                return metrics
                
        except Exception as e:
            logger.error(f"Failed to get prediction accuracy: {e}")
            return {'error': str(e)}
    
    def get_model_contribution_analysis(self) -> Dict[str, Any]:
        """Analyze individual model contributions to ensemble performance."""
        if not self.prediction_history:
            return {'error': 'No prediction history available'}
        
        recent_predictions = self.prediction_history[-100:]  # Last 100 predictions
        
        model_stats = {
            'lstm': {'predictions': 0, 'avg_confidence': 0, 'contribution_weight': self.model_weights['lstm']},
            'gru': {'predictions': 0, 'avg_confidence': 0, 'contribution_weight': self.model_weights['gru']},
            'lightgbm': {'predictions': 0, 'avg_confidence': 0, 'contribution_weight': self.model_weights['lightgbm']}
        }
        
        for pred_result in recent_predictions:
            for model_name in ['lstm', 'gru', 'lightgbm']:
                if model_name in pred_result.individual_predictions:
                    model_stats[model_name]['predictions'] += 1
                    conf = pred_result.individual_confidences.get(model_name, 0)
                    model_stats[model_name]['avg_confidence'] += conf
        
        # Calculate averages
        for model_name in model_stats:
            if model_stats[model_name]['predictions'] > 0:
                model_stats[model_name]['avg_confidence'] /= model_stats[model_name]['predictions']
            else:
                model_stats[model_name]['avg_confidence'] = 0
        
        return {
            'model_statistics': model_stats,
            'total_predictions_analyzed': len(recent_predictions),
            'ensemble_strategy': self.ensemble_config.__dict__ if hasattr(self.ensemble_config, '__dict__') else str(self.ensemble_config)
        }
    
    def save_ensemble(self, save_path: str) -> None:
        """Save ensemble configuration and state.
        
        Args:
            save_path: Path to save ensemble state
        """
        save_data = {
            'symbol': self.symbol,
            'ensemble_name': self.ensemble_name,
            'model_weights': self.model_weights,
            'ensemble_config': self.ensemble_config.__dict__ if hasattr(self.ensemble_config, '__dict__') else str(self.ensemble_config),
            'is_ready': self.is_ready,
            'last_prediction_time': self.last_prediction_time.isoformat() if self.last_prediction_time else None,
            'ensemble_metrics': self.ensemble_metrics,
            'created_at': datetime.now(timezone.utc).isoformat()
        }
        
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(save_data, save_path)
        
        logger.info(f"Saved ensemble state to {save_path}")


def create_ensemble_predictor(symbol: str, voting_strategy: str = 'moderate') -> EnsemblePredictor:
    """Create and configure an ensemble predictor.
    
    Args:
        symbol: Trading pair symbol
        voting_strategy: Voting strategy to use
        
    Returns:
        Configured EnsemblePredictor instance
    """
    ensemble_name = f"ensemble_{symbol}_{voting_strategy}_{datetime.now().strftime('%Y%m%d')}"
    predictor = EnsemblePredictor(symbol, ensemble_name)
    
    # Set voting strategy
    yaml_config = get_yaml_config()
    predictor.ensemble_config = yaml_config.get_ensemble_strategy(voting_strategy)
    
    # Auto-load latest models
    predictor.auto_load_latest_models()
    
    return predictor