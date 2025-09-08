"""
Base model class for all ML models in the CryptoML system.

This module provides a common interface and shared functionality for all
machine learning models, ensuring consistency and proper integration
with the database and performance tracking systems.
"""

import logging
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Dict, List, Tuple, Optional, Any
import numpy as np

from database.database import db_session_scope
from database.models import ModelPerformance


logger = logging.getLogger(__name__)


class BaseModel(ABC):
    """Abstract base class for all ML models."""
    
    def __init__(self, symbol: str, model_name: str):
        """Initialize base model.
        
        Args:
            symbol: Trading pair symbol (e.g., 'BTC-USD')
            model_name: Model identifier for tracking
        """
        self.symbol = symbol
        self.model_name = model_name
        self.model_version = "1.0"
        self.created_at = datetime.now(timezone.utc)
        self.last_trained_at = None
        self.last_prediction_at = None
        
        # Model state
        self.is_trained = False
        self.performance_metrics = {}
        
        logger.info(f"Initialized {self.__class__.__name__} for {symbol}")
    
    @abstractmethod
    def train(self, X_train: np.ndarray, y_train: np.ndarray,
             X_val: np.ndarray = None, y_val: np.ndarray = None,
             **kwargs) -> Dict[str, Any]:
        """Train the model.
        
        Args:
            X_train: Training features
            y_train: Training targets
            X_val: Validation features (optional)
            y_val: Validation targets (optional)
            **kwargs: Additional training parameters
            
        Returns:
            Training results and metrics
        """
        pass
    
    @abstractmethod
    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, Dict[str, float]]:
        """Make predictions with confidence scores.
        
        Args:
            X: Input features
            
        Returns:
            Tuple of (predictions, confidence_scores)
        """
        pass
    
    @abstractmethod
    def save_model(self, save_path: str) -> None:
        """Save the trained model.
        
        Args:
            save_path: Path to save the model
        """
        pass
    
    @abstractmethod
    def load_model(self, load_path: str) -> None:
        """Load a trained model.
        
        Args:
            load_path: Path to load the model from
        """
        pass
    
    def _log_performance_metrics(self, metrics: Dict[str, float]) -> None:
        """Log performance metrics to database.
        
        Args:
            metrics: Dictionary of metric name -> value pairs
        """
        try:
            with db_session_scope() as session:
                for metric_name, metric_value in metrics.items():
                    # Determine dataset type from metric name
                    dataset_type = 'train'
                    if 'validation' in metric_name or 'val' in metric_name:
                        dataset_type = 'validation'
                    elif 'test' in metric_name:
                        dataset_type = 'test'
                    
                    # Clean metric name (remove dataset prefix)
                    clean_metric_name = metric_name
                    for prefix in ['train_', 'validation_', 'val_', 'test_']:
                        if metric_name.startswith(prefix):
                            clean_metric_name = metric_name[len(prefix):]
                            break
                    
                    # Create performance record
                    perf_record = ModelPerformance(
                        model_name=self.model_name,
                        timestamp=datetime.now(timezone.utc),
                        metric_name=clean_metric_name,
                        metric_value=float(metric_value),
                        dataset_type=dataset_type,
                        model_version=self.model_version,
                        symbol=self.symbol
                    )
                    
                    session.add(perf_record)
                
                session.commit()
                logger.debug(f"Logged {len(metrics)} performance metrics for {self.model_name}")
                
        except Exception as e:
            logger.error(f"Failed to log performance metrics: {e}")
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get basic model information.
        
        Returns:
            Dictionary with model metadata
        """
        return {
            'model_name': self.model_name,
            'model_type': self.__class__.__name__,
            'symbol': self.symbol,
            'model_version': self.model_version,
            'created_at': self.created_at.isoformat(),
            'last_trained_at': self.last_trained_at.isoformat() if self.last_trained_at else None,
            'last_prediction_at': self.last_prediction_at.isoformat() if self.last_prediction_at else None,
            'is_trained': self.is_trained,
            'performance_metrics': self.performance_metrics
        }
    
    def get_latest_metrics(self, dataset_type: str = 'validation') -> Dict[str, float]:
        """Get latest performance metrics from database.
        
        Args:
            dataset_type: Type of dataset ('train', 'validation', 'test')
            
        Returns:
            Dictionary of latest metrics
        """
        metrics = {}
        
        try:
            with db_session_scope() as session:
                # Get latest metrics for this model
                latest_metrics = session.query(ModelPerformance).filter(
                    ModelPerformance.model_name == self.model_name,
                    ModelPerformance.dataset_type == dataset_type
                ).order_by(ModelPerformance.timestamp.desc()).limit(10).all()
                
                for metric in latest_metrics:
                    metrics[metric.metric_name] = metric.metric_value
                
        except Exception as e:
            logger.error(f"Failed to get latest metrics: {e}")
        
        return metrics
    
    def get_performance_history(self, metric_name: str, days: int = 30) -> List[Dict[str, Any]]:
        """Get performance history for a specific metric.
        
        Args:
            metric_name: Name of the metric to retrieve
            days: Number of days of history to retrieve
            
        Returns:
            List of metric records
        """
        history = []
        
        try:
            with db_session_scope() as session:
                cutoff_date = datetime.now(timezone.utc) - timezone.timedelta(days=days)
                
                records = session.query(ModelPerformance).filter(
                    ModelPerformance.model_name == self.model_name,
                    ModelPerformance.metric_name == metric_name,
                    ModelPerformance.timestamp >= cutoff_date
                ).order_by(ModelPerformance.timestamp.desc()).all()
                
                for record in records:
                    history.append({
                        'timestamp': record.timestamp.isoformat(),
                        'metric_value': record.metric_value,
                        'dataset_type': record.dataset_type
                    })
                
        except Exception as e:
            logger.error(f"Failed to get performance history: {e}")
        
        return history
    
    def update_prediction_timestamp(self) -> None:
        """Update the last prediction timestamp."""
        self.last_prediction_at = datetime.now(timezone.utc)
    
    def update_training_timestamp(self) -> None:
        """Update the last training timestamp."""
        self.last_trained_at = datetime.now(timezone.utc)
        self.is_trained = True
    
    def validate_input_data(self, X: np.ndarray, y: np.ndarray = None) -> None:
        """Validate input data format and quality.
        
        Args:
            X: Input features
            y: Target values (optional)
            
        Raises:
            ValueError: If data validation fails
        """
        if not isinstance(X, np.ndarray):
            raise ValueError("X must be a numpy array")
        
        if len(X) == 0:
            raise ValueError("X cannot be empty")
        
        if np.any(np.isnan(X)):
            raise ValueError("X contains NaN values")
        
        if np.any(np.isinf(X)):
            raise ValueError("X contains infinite values")
        
        if y is not None:
            if not isinstance(y, np.ndarray):
                raise ValueError("y must be a numpy array")
            
            if len(y) != len(X):
                raise ValueError("X and y must have the same number of samples")
            
            if np.any(np.isnan(y)):
                raise ValueError("y contains NaN values")
            
            if np.any(np.isinf(y)):
                raise ValueError("y contains infinite values")
        
        logger.debug(f"Input data validation passed: X shape {X.shape}" + 
                    (f", y shape {y.shape}" if y is not None else ""))
    
    def get_training_status(self) -> Dict[str, Any]:
        """Get current training status.
        
        Returns:
            Dictionary with training status information
        """
        return {
            'is_trained': self.is_trained,
            'last_trained_at': self.last_trained_at.isoformat() if self.last_trained_at else None,
            'last_prediction_at': self.last_prediction_at.isoformat() if self.last_prediction_at else None,
            'model_age_hours': (
                (datetime.now(timezone.utc) - self.last_trained_at).total_seconds() / 3600
                if self.last_trained_at else None
            ),
            'has_recent_metrics': len(self.performance_metrics) > 0
        }


class ModelEvaluator:
    """Utility class for model evaluation and comparison."""
    
    def __init__(self):
        """Initialize model evaluator."""
        pass
    
    @staticmethod
    def compare_models(models: List[BaseModel], X_test: np.ndarray, y_test: np.ndarray,
                      metrics: List[str] = None) -> Dict[str, Dict[str, float]]:
        """Compare multiple models on test data.
        
        Args:
            models: List of trained models to compare
            X_test: Test features
            y_test: Test targets
            metrics: List of metrics to calculate (default: ['mse', 'mae', 'r2'])
            
        Returns:
            Dictionary with model comparisons
        """
        if metrics is None:
            metrics = ['mse', 'mae', 'r2']
        
        results = {}
        
        for model in models:
            if not model.is_trained:
                logger.warning(f"Skipping untrained model: {model.model_name}")
                continue
            
            try:
                # Make predictions
                predictions, _ = model.predict(X_test)
                
                # Calculate metrics
                model_metrics = {}
                
                if 'mse' in metrics:
                    from sklearn.metrics import mean_squared_error
                    model_metrics['mse'] = float(mean_squared_error(y_test, predictions))
                
                if 'mae' in metrics:
                    from sklearn.metrics import mean_absolute_error
                    model_metrics['mae'] = float(mean_absolute_error(y_test, predictions))
                
                if 'r2' in metrics:
                    from sklearn.metrics import r2_score
                    try:
                        model_metrics['r2'] = float(r2_score(y_test, predictions))
                    except:
                        model_metrics['r2'] = 0.0
                
                if 'direction_accuracy' in metrics:
                    direction_accuracy = np.mean(np.sign(y_test) == np.sign(predictions))
                    model_metrics['direction_accuracy'] = float(direction_accuracy)
                
                results[model.model_name] = model_metrics
                
            except Exception as e:
                logger.error(f"Failed to evaluate model {model.model_name}: {e}")
                results[model.model_name] = {'error': str(e)}
        
        return results
    
    @staticmethod
    def get_best_model(models: List[BaseModel], metric: str = 'validation_mse',
                      minimize: bool = True) -> Optional[BaseModel]:
        """Get the best model based on a specific metric.
        
        Args:
            models: List of models to compare
            metric: Metric name to use for comparison
            minimize: Whether to minimize the metric (True) or maximize (False)
            
        Returns:
            Best model or None if no valid models
        """
        best_model = None
        best_score = float('inf') if minimize else float('-inf')
        
        for model in models:
            if not model.is_trained:
                continue
            
            latest_metrics = model.get_latest_metrics()
            
            if metric in latest_metrics:
                score = latest_metrics[metric]
                
                if minimize and score < best_score:
                    best_score = score
                    best_model = model
                elif not minimize and score > best_score:
                    best_score = score
                    best_model = model
        
        if best_model:
            logger.info(f"Best model: {best_model.model_name} with {metric}={best_score}")
        
        return best_model


def validate_model_predictions(predictions: np.ndarray, 
                             expected_shape: Optional[Tuple] = None,
                             value_range: Optional[Tuple[float, float]] = None) -> bool:
    """Validate model predictions.
    
    Args:
        predictions: Model predictions to validate
        expected_shape: Expected shape of predictions (optional)
        value_range: Expected value range as (min, max) (optional)
        
    Returns:
        True if valid, False otherwise
    """
    try:
        # Check basic properties
        if not isinstance(predictions, np.ndarray):
            logger.error("Predictions must be numpy array")
            return False
        
        if len(predictions) == 0:
            logger.error("Predictions cannot be empty")
            return False
        
        # Check for invalid values
        if np.any(np.isnan(predictions)):
            logger.error("Predictions contain NaN values")
            return False
        
        if np.any(np.isinf(predictions)):
            logger.error("Predictions contain infinite values")
            return False
        
        # Check expected shape
        if expected_shape and predictions.shape != expected_shape:
            logger.error(f"Unexpected prediction shape: {predictions.shape}, expected {expected_shape}")
            return False
        
        # Check value range
        if value_range:
            min_val, max_val = value_range
            if np.any(predictions < min_val) or np.any(predictions > max_val):
                logger.error(f"Predictions outside expected range [{min_val}, {max_val}]")
                return False
        
        return True
        
    except Exception as e:
        logger.error(f"Prediction validation failed: {e}")
        return False