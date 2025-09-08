"""
LightGBM model implementation for cryptocurrency price prediction.

This module implements a LightGBM gradient boosting model optimized for
time-series prediction with feature importance analysis and hyperparameter tuning.
"""

import logging
import numpy as np
import pandas as pd
from datetime import datetime, timezone
from typing import Dict, List, Tuple, Optional, Any
from pathlib import Path
import joblib

import lightgbm as lgb
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
import optuna

from config.yaml_config import get_yaml_config
from database.database import db_session_scope
from database.models import ModelPerformance
from models.utils.model_base import BaseModel


logger = logging.getLogger(__name__)


class LightGBMModel(BaseModel):
    """LightGBM model for cryptocurrency price prediction."""
    
    def __init__(self, symbol: str, model_name: str = "lightgbm_v1"):
        """Initialize LightGBM model.
        
        Args:
            symbol: Trading pair symbol (e.g., 'BTC-USD')
            model_name: Model identifier for tracking
        """
        super().__init__(symbol, model_name)
        
        # Load hyperparameters
        yaml_config = get_yaml_config()
        self.hyperparams = yaml_config.get_model_hyperparameters().lightgbm
        
        # Model parameters
        self.params = {
            'objective': 'regression',
            'metric': 'rmse',
            'boosting_type': 'gbdt',
            'num_leaves': self.hyperparams.get('num_leaves', 31),
            'learning_rate': self.hyperparams.get('learning_rate', 0.05),
            'feature_fraction': self.hyperparams.get('feature_fraction', 0.9),
            'bagging_fraction': self.hyperparams.get('bagging_fraction', 0.8),
            'bagging_freq': self.hyperparams.get('bagging_freq', 5),
            'verbose': self.hyperparams.get('verbose', -1),
            'random_state': 42,
            'n_jobs': -1
        }
        
        self.n_estimators = self.hyperparams.get('n_estimators', 100)
        
        # Model components
        self.model = None
        self.feature_names = None
        self.feature_importance = None
        
        # Training history
        self.training_history = None
        self.is_trained = False
        
        # Performance tracking
        self.performance_metrics = {}
        
        logger.info(f"Initialized LightGBM model for {symbol} with {self.n_estimators} estimators")
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray,
             X_val: np.ndarray = None, y_val: np.ndarray = None,
             feature_names: List[str] = None,
             optimize_hyperparams: bool = False) -> Dict[str, Any]:
        """Train the LightGBM model.
        
        Args:
            X_train: Training features
            y_train: Training targets
            X_val: Validation features (optional)
            y_val: Validation targets (optional)
            feature_names: Names of input features
            optimize_hyperparams: Whether to optimize hyperparameters with Optuna
            
        Returns:
            Training history and metrics
        """
        logger.info(f"Training LightGBM model on {len(X_train)} samples")
        
        # Validate input data
        self.validate_input_data(X_train, y_train)
        
        if X_train.ndim != 2:
            raise ValueError(f"X_train must be 2D, got shape {X_train.shape}")
        
        n_features = X_train.shape[1]
        self.feature_names = feature_names or [f'feature_{i}' for i in range(n_features)]
        
        # Optimize hyperparameters if requested
        if optimize_hyperparams and X_val is not None and y_val is not None:
            logger.info("Optimizing hyperparameters with Optuna...")
            self.params = self._optimize_hyperparameters(X_train, y_train, X_val, y_val)
        
        # Prepare training data
        train_data = lgb.Dataset(
            X_train, 
            label=y_train,
            feature_name=self.feature_names,
            free_raw_data=False
        )
        
        # Prepare validation data
        valid_sets = [train_data]
        valid_names = ['train']
        
        if X_val is not None and y_val is not None:
            val_data = lgb.Dataset(
                X_val, 
                label=y_val,
                reference=train_data,
                feature_name=self.feature_names,
                free_raw_data=False
            )
            valid_sets.append(val_data)
            valid_names.append('valid')
        
        # Train model
        try:
            callbacks = []
            if len(valid_sets) > 1:
                # Early stopping only if we have validation data
                callbacks.append(lgb.early_stopping(stopping_rounds=50, verbose=True))
            
            # Track training history
            eval_result = {}
            callbacks.append(lgb.record_evaluation(eval_result))
            
            self.model = lgb.train(
                params=self.params,
                train_set=train_data,
                num_boost_round=self.n_estimators,
                valid_sets=valid_sets,
                valid_names=valid_names,
                callbacks=callbacks
            )
            
            self.training_history = eval_result
            self.is_trained = True
            
            # Store feature importance
            self.feature_importance = dict(zip(
                self.feature_names,
                self.model.feature_importance(importance_type='gain')
            ))
            
            # Calculate training metrics
            train_predictions = self.model.predict(X_train, num_iteration=self.model.best_iteration)
            train_metrics = self._calculate_metrics(y_train, train_predictions, 'train')
            
            # Calculate validation metrics if available
            val_metrics = {}
            if X_val is not None and y_val is not None:
                val_predictions = self.model.predict(X_val, num_iteration=self.model.best_iteration)
                val_metrics = self._calculate_metrics(y_val, val_predictions, 'validation')
            
            # Combine metrics
            all_metrics = {**train_metrics, **val_metrics}
            self.performance_metrics = all_metrics
            
            # Log metrics to database
            self._log_performance_metrics(all_metrics)
            
            logger.info("LightGBM training completed successfully")
            logger.info(f"Training MSE: {train_metrics.get('train_mse', 'N/A'):.6f}")
            if val_metrics:
                logger.info(f"Validation MSE: {val_metrics.get('validation_mse', 'N/A'):.6f}")
            logger.info(f"Best iteration: {self.model.best_iteration}")
            
            return {
                'training_history': self.training_history,
                'metrics': all_metrics,
                'feature_importance': self.feature_importance,
                'model_summary': self._get_model_summary()
            }
            
        except Exception as e:
            logger.error(f"LightGBM training failed: {e}")
            raise
    
    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, Dict[str, float]]:
        """Make predictions with the trained model.
        
        Args:
            X: Input features
            
        Returns:
            Tuple of (predictions, confidence_scores)
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        self.validate_input_data(X)
        
        if X.ndim != 2:
            raise ValueError(f"X must be 2D, got shape {X.shape}")
        
        # Make predictions
        predictions = self.model.predict(X, num_iteration=self.model.best_iteration)
        
        # Calculate confidence scores based on tree variance
        confidence_scores = self._calculate_confidence_scores(X, predictions)
        
        self.update_prediction_timestamp()
        
        return predictions, confidence_scores
    
    def predict_single(self, X: np.ndarray) -> Tuple[float, float]:
        """Make a single prediction.
        
        Args:
            X: Single input sample (1, n_features)
            
        Returns:
            Tuple of (prediction, confidence)
        """
        if X.shape[0] != 1:
            raise ValueError("predict_single expects batch size of 1")
        
        predictions, confidence_scores = self.predict(X)
        return float(predictions[0]), float(confidence_scores['mean_confidence'])
    
    def _optimize_hyperparameters(self, X_train: np.ndarray, y_train: np.ndarray,
                                 X_val: np.ndarray, y_val: np.ndarray,
                                 n_trials: int = 50) -> Dict[str, Any]:
        """Optimize hyperparameters using Optuna.
        
        Args:
            X_train: Training features
            y_train: Training targets
            X_val: Validation features
            y_val: Validation targets
            n_trials: Number of optimization trials
            
        Returns:
            Optimized parameters dictionary
        """
        def objective(trial):
            # Define hyperparameter search space
            params = {
                'objective': 'regression',
                'metric': 'rmse',
                'boosting_type': 'gbdt',
                'num_leaves': trial.suggest_int('num_leaves', 10, 100),
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
                'feature_fraction': trial.suggest_float('feature_fraction', 0.4, 1.0),
                'bagging_fraction': trial.suggest_float('bagging_fraction', 0.4, 1.0),
                'bagging_freq': trial.suggest_int('bagging_freq', 1, 7),
                'min_child_samples': trial.suggest_int('min_child_samples', 5, 100),
                'lambda_l1': trial.suggest_float('lambda_l1', 0, 10),
                'lambda_l2': trial.suggest_float('lambda_l2', 0, 10),
                'verbose': -1,
                'random_state': 42,
                'n_jobs': -1
            }
            
            # Train model with trial parameters
            train_data = lgb.Dataset(X_train, label=y_train)
            val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
            
            model = lgb.train(
                params=params,
                train_set=train_data,
                num_boost_round=200,
                valid_sets=[val_data],
                callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)]
            )
            
            # Make predictions and calculate validation score
            val_predictions = model.predict(X_val, num_iteration=model.best_iteration)
            rmse = np.sqrt(mean_squared_error(y_val, val_predictions))
            
            return rmse
        
        # Create and run study
        study = optuna.create_study(direction='minimize')
        study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
        
        # Get best parameters
        best_params = study.best_params
        best_params.update({
            'objective': 'regression',
            'metric': 'rmse',
            'boosting_type': 'gbdt',
            'verbose': -1,
            'random_state': 42,
            'n_jobs': -1
        })
        
        logger.info(f"Best validation RMSE: {study.best_value:.6f}")
        logger.info(f"Best parameters: {best_params}")
        
        return best_params
    
    def _calculate_metrics(self, y_true: np.ndarray, y_pred: np.ndarray, 
                         dataset_type: str) -> Dict[str, float]:
        """Calculate performance metrics.
        
        Args:
            y_true: True values
            y_pred: Predicted values
            dataset_type: 'train', 'validation', or 'test'
            
        Returns:
            Dictionary of metrics
        """
        metrics = {}
        
        # Basic regression metrics
        metrics[f'{dataset_type}_mse'] = float(mean_squared_error(y_true, y_pred))
        metrics[f'{dataset_type}_rmse'] = float(np.sqrt(metrics[f'{dataset_type}_mse']))
        metrics[f'{dataset_type}_mae'] = float(mean_absolute_error(y_true, y_pred))
        
        # R-squared
        try:
            metrics[f'{dataset_type}_r2'] = float(r2_score(y_true, y_pred))
        except:
            metrics[f'{dataset_type}_r2'] = 0.0
        
        # Directional accuracy (for returns prediction)
        if len(y_true) > 1:
            y_true_direction = np.sign(y_true)
            y_pred_direction = np.sign(y_pred)
            direction_accuracy = np.mean(y_true_direction == y_pred_direction)
            metrics[f'{dataset_type}_direction_accuracy'] = float(direction_accuracy)
        
        # Mean absolute percentage error (MAPE)
        non_zero_mask = y_true != 0
        if np.any(non_zero_mask):
            mape = np.mean(np.abs((y_true[non_zero_mask] - y_pred[non_zero_mask]) / y_true[non_zero_mask])) * 100
            metrics[f'{dataset_type}_mape'] = float(mape)
        
        return metrics
    
    def _calculate_confidence_scores(self, X: np.ndarray, predictions: np.ndarray) -> Dict[str, float]:
        """Calculate confidence scores based on tree prediction variance.
        
        Args:
            X: Input features
            predictions: Model predictions
            
        Returns:
            Dictionary with confidence metrics
        """
        if not hasattr(self.model, 'predict'):
            return {'mean_confidence': 0.5, 'min_confidence': 0.5, 'max_confidence': 0.5, 'std_confidence': 0.0}
        
        # Get predictions from individual trees
        try:
            # Predict with different numbers of trees to estimate variance
            n_trees = min(100, self.model.best_iteration)
            tree_predictions = []
            
            for i in range(10, n_trees, max(1, n_trees // 10)):
                pred = self.model.predict(X, num_iteration=i)
                tree_predictions.append(pred)
            
            if len(tree_predictions) > 1:
                tree_predictions = np.array(tree_predictions)
                prediction_std = np.std(tree_predictions, axis=0)
                
                # Confidence as inverse of prediction standard deviation
                confidence = 1.0 / (1.0 + prediction_std)
                
                return {
                    'mean_confidence': float(np.mean(confidence)),
                    'min_confidence': float(np.min(confidence)),
                    'max_confidence': float(np.max(confidence)),
                    'std_confidence': float(np.std(confidence))
                }
            
        except Exception as e:
            logger.debug(f"Could not calculate tree-based confidence: {e}")
        
        # Fallback: use feature importance-based confidence
        if self.feature_importance:
            # Higher feature importance suggests more confident predictions
            importance_scores = list(self.feature_importance.values())
            mean_importance = np.mean(importance_scores)
            confidence = min(1.0, mean_importance / 1000.0)  # Normalize
        else:
            confidence = 0.5  # Default neutral confidence
        
        return {
            'mean_confidence': float(confidence),
            'min_confidence': float(confidence),
            'max_confidence': float(confidence),
            'std_confidence': 0.0
        }
    
    def save_model(self, save_path: str) -> None:
        """Save the trained model.
        
        Args:
            save_path: Path to save the model
        """
        if not self.is_trained:
            raise ValueError("Cannot save untrained model")
        
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Save LightGBM model
        model_path = save_path.with_suffix('.txt')
        self.model.save_model(str(model_path))
        
        # Save metadata
        metadata = {
            'symbol': self.symbol,
            'model_name': self.model_name,
            'hyperparams': self.hyperparams,
            'params': self.params,
            'feature_names': self.feature_names,
            'feature_importance': self.feature_importance,
            'performance_metrics': self.performance_metrics,
            'training_history': self.training_history,
            'model_version': self.model_version,
            'trained_at': datetime.now(timezone.utc).isoformat(),
            'best_iteration': self.model.best_iteration
        }
        
        metadata_path = save_path.with_suffix('.joblib')
        joblib.dump(metadata, str(metadata_path))
        
        logger.info(f"Saved LightGBM model to {save_path}")
    
    def load_model(self, load_path: str) -> None:
        """Load a trained model.
        
        Args:
            load_path: Path to load the model from
        """
        load_path = Path(load_path)
        
        # Load LightGBM model
        model_path = load_path.with_suffix('.txt')
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        self.model = lgb.Booster(model_file=str(model_path))
        
        # Load metadata
        metadata_path = load_path.with_suffix('.joblib')
        if metadata_path.exists():
            metadata = joblib.load(str(metadata_path))
            
            self.symbol = metadata.get('symbol', self.symbol)
            self.model_name = metadata.get('model_name', self.model_name)
            self.hyperparams = metadata.get('hyperparams', self.hyperparams)
            self.params = metadata.get('params', self.params)
            self.feature_names = metadata.get('feature_names', self.feature_names)
            self.feature_importance = metadata.get('feature_importance', self.feature_importance)
            self.performance_metrics = metadata.get('performance_metrics', {})
            self.training_history = metadata.get('training_history', None)
            self.model_version = metadata.get('model_version', self.model_version)
        
        self.is_trained = True
        logger.info(f"Loaded LightGBM model from {load_path}")
    
    def _get_model_summary(self) -> Dict[str, Any]:
        """Get model architecture summary."""
        if self.model is None:
            return {}
        
        return {
            'num_trees': self.model.num_trees(),
            'best_iteration': getattr(self.model, 'best_iteration', self.model.num_trees()),
            'num_features': self.model.num_feature(),
            'objective': self.params.get('objective', 'unknown'),
            'boosting_type': self.params.get('boosting_type', 'unknown'),
            'learning_rate': self.params.get('learning_rate', 'unknown'),
            'num_leaves': self.params.get('num_leaves', 'unknown')
        }
    
    def get_feature_importance(self, importance_type: str = 'gain') -> Dict[str, float]:
        """Get feature importance scores.
        
        Args:
            importance_type: Type of importance ('split', 'gain')
            
        Returns:
            Dictionary with feature importance scores
        """
        if not self.is_trained:
            return {}
        
        if self.feature_importance and importance_type == 'gain':
            return self.feature_importance.copy()
        
        # Calculate importance
        importance_scores = self.model.feature_importance(importance_type=importance_type)
        
        if self.feature_names and len(importance_scores) == len(self.feature_names):
            return dict(zip(self.feature_names, importance_scores))
        
        return {f'feature_{i}': score for i, score in enumerate(importance_scores)}
    
    def get_top_features(self, n: int = 10) -> List[Tuple[str, float]]:
        """Get top N most important features.
        
        Args:
            n: Number of top features to return
            
        Returns:
            List of (feature_name, importance_score) tuples
        """
        importance_dict = self.get_feature_importance()
        
        if not importance_dict:
            return []
        
        # Sort by importance score in descending order
        sorted_features = sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)
        
        return sorted_features[:n]
    
    def evaluate_model(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, float]:
        """Evaluate model on test data.
        
        Args:
            X_test: Test features
            y_test: Test targets
            
        Returns:
            Dictionary of evaluation metrics
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before evaluation")
        
        # Make predictions
        predictions, _ = self.predict(X_test)
        
        # Calculate metrics
        metrics = self._calculate_metrics(y_test, predictions, 'test')
        
        # Log test metrics
        self._log_performance_metrics(metrics)
        
        return metrics


def create_lightgbm_model(symbol: str, model_name: str = None) -> LightGBMModel:
    """Create a LightGBM model instance.
    
    Args:
        symbol: Trading pair symbol
        model_name: Optional model name
        
    Returns:
        LightGBMModel instance
    """
    if model_name is None:
        model_name = f"lightgbm_{symbol}_{datetime.now().strftime('%Y%m%d')}"
    
    return LightGBMModel(symbol, model_name)