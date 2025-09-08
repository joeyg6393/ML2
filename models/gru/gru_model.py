"""
GRU model implementation for cryptocurrency price prediction.

This module implements a Gated Recurrent Unit (GRU) neural network
for time-series prediction with similar architecture to LSTM but
more computationally efficient.
"""

import logging
import numpy as np
import pandas as pd
from datetime import datetime, timezone
from typing import Dict, List, Tuple, Optional, Any
from pathlib import Path
import joblib

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GRU, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.regularizers import l1_l2
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from config.yaml_config import get_yaml_config
from database.database import db_session_scope
from database.models import ModelPerformance
from models.utils.model_base import BaseModel


logger = logging.getLogger(__name__)


class GRUModel(BaseModel):
    """GRU model for cryptocurrency price prediction."""
    
    def __init__(self, symbol: str, model_name: str = "gru_v1"):
        """Initialize GRU model.
        
        Args:
            symbol: Trading pair symbol (e.g., 'BTC-USD')
            model_name: Model identifier for tracking
        """
        super().__init__(symbol, model_name)
        
        # Load hyperparameters
        yaml_config = get_yaml_config()
        self.hyperparams = yaml_config.get_model_hyperparameters().gru
        
        # Model architecture parameters
        self.units = self.hyperparams.get('units', [50, 50])
        self.dropout = self.hyperparams.get('dropout', 0.2)
        self.sequence_length = self.hyperparams.get('sequence_length', 60)
        self.learning_rate = self.hyperparams.get('learning_rate', 0.001)
        self.batch_size = self.hyperparams.get('batch_size', 32)
        self.epochs = self.hyperparams.get('epochs', 100)
        
        # Model components
        self.model = None
        self.scaler = None
        self.feature_names = None
        
        # Training history
        self.training_history = None
        self.is_trained = False
        
        # Performance tracking
        self.performance_metrics = {}
        
        logger.info(f"Initialized GRU model for {symbol} with {self.units} units")
    
    def _build_model(self, n_features: int) -> Sequential:
        """Build GRU model architecture.
        
        Args:
            n_features: Number of input features
            
        Returns:
            Compiled Keras Sequential model
        """
        model = Sequential()
        
        # Input GRU layer
        model.add(GRU(
            units=self.units[0],
            return_sequences=len(self.units) > 1,
            input_shape=(self.sequence_length, n_features),
            kernel_regularizer=l1_l2(l1=0.01, l2=0.01),
            recurrent_regularizer=l1_l2(l1=0.01, l2=0.01)
        ))
        
        model.add(Dropout(self.dropout))
        model.add(BatchNormalization())
        
        # Additional GRU layers
        for i in range(1, len(self.units)):
            return_sequences = i < len(self.units) - 1
            
            model.add(GRU(
                units=self.units[i],
                return_sequences=return_sequences,
                kernel_regularizer=l1_l2(l1=0.01, l2=0.01),
                recurrent_regularizer=l1_l2(l1=0.01, l2=0.01)
            ))
            
            model.add(Dropout(self.dropout))
            model.add(BatchNormalization())
        
        # Output layers
        model.add(Dense(50, activation='relu', kernel_regularizer=l1_l2(l1=0.01, l2=0.01)))
        model.add(Dropout(self.dropout))
        model.add(Dense(1, activation='linear'))  # Single output for regression
        
        # Compile model
        optimizer = Adam(learning_rate=self.learning_rate)
        model.compile(
            optimizer=optimizer,
            loss='mse',
            metrics=['mae', 'mse']
        )
        
        logger.info(f"Built GRU model with {model.count_params()} parameters")
        return model
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray,
             X_val: np.ndarray = None, y_val: np.ndarray = None,
             feature_names: List[str] = None) -> Dict[str, Any]:
        """Train the GRU model.
        
        Args:
            X_train: Training features (samples, sequence_length, features)
            y_train: Training targets
            X_val: Validation features (optional)
            y_val: Validation targets (optional)
            feature_names: Names of input features
            
        Returns:
            Training history and metrics
        """
        logger.info(f"Training GRU model on {len(X_train)} samples")
        
        # Validate input shapes
        if len(X_train.shape) != 3:
            raise ValueError(f"X_train must be 3D (samples, sequence_length, features), got {X_train.shape}")
        
        if X_train.shape[1] != self.sequence_length:
            logger.warning(f"Expected sequence length {self.sequence_length}, got {X_train.shape[1]}")
            self.sequence_length = X_train.shape[1]
        
        n_features = X_train.shape[2]
        self.feature_names = feature_names or [f'feature_{i}' for i in range(n_features)]
        
        # Build model
        self.model = self._build_model(n_features)
        
        # Prepare callbacks
        callbacks = self._get_callbacks()
        
        # Prepare validation data
        validation_data = None
        if X_val is not None and y_val is not None:
            validation_data = (X_val, y_val)
            logger.info(f"Using validation data: {len(X_val)} samples")
        
        # Train model
        try:
            history = self.model.fit(
                X_train, y_train,
                batch_size=self.batch_size,
                epochs=self.epochs,
                validation_data=validation_data,
                callbacks=callbacks,
                verbose=1,
                shuffle=True
            )
            
            self.training_history = history.history
            self.is_trained = True
            
            # Calculate training metrics
            train_predictions = self.model.predict(X_train)
            train_metrics = self._calculate_metrics(y_train, train_predictions.flatten(), 'train')
            
            # Calculate validation metrics if available
            val_metrics = {}
            if validation_data is not None:
                val_predictions = self.model.predict(X_val)
                val_metrics = self._calculate_metrics(y_val, val_predictions.flatten(), 'validation')
            
            # Combine metrics
            all_metrics = {**train_metrics, **val_metrics}
            self.performance_metrics = all_metrics
            
            # Log metrics to database
            self._log_performance_metrics(all_metrics)
            
            logger.info("GRU training completed successfully")
            logger.info(f"Training MSE: {train_metrics.get('train_mse', 'N/A'):.6f}")
            if val_metrics:
                logger.info(f"Validation MSE: {val_metrics.get('validation_mse', 'N/A'):.6f}")
            
            return {
                'training_history': self.training_history,
                'metrics': all_metrics,
                'model_summary': self._get_model_summary()
            }
            
        except Exception as e:
            logger.error(f"GRU training failed: {e}")
            raise
    
    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, Dict[str, float]]:
        """Make predictions with the trained model.
        
        Args:
            X: Input features (samples, sequence_length, features)
            
        Returns:
            Tuple of (predictions, confidence_scores)
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        if len(X.shape) != 3:
            raise ValueError(f"X must be 3D (samples, sequence_length, features), got {X.shape}")
        
        # Make predictions
        predictions = self.model.predict(X, verbose=0)
        predictions = predictions.flatten()
        
        # Calculate confidence scores based on model uncertainty
        confidence_scores = self._calculate_confidence_scores(X, predictions)
        
        return predictions, confidence_scores
    
    def predict_single(self, X: np.ndarray) -> Tuple[float, float]:
        """Make a single prediction.
        
        Args:
            X: Single input sequence (1, sequence_length, features)
            
        Returns:
            Tuple of (prediction, confidence)
        """
        if X.shape[0] != 1:
            raise ValueError("predict_single expects batch size of 1")
        
        predictions, confidence_scores = self.predict(X)
        return float(predictions[0]), float(confidence_scores['mean_confidence'])
    
    def _get_callbacks(self) -> List:
        """Get training callbacks."""
        callbacks = []
        
        # Early stopping
        early_stopping = EarlyStopping(
            monitor='val_loss' if 'val' in str(self.epochs) else 'loss',
            patience=15,
            restore_best_weights=True,
            verbose=1
        )
        callbacks.append(early_stopping)
        
        # Reduce learning rate on plateau
        reduce_lr = ReduceLROnPlateau(
            monitor='val_loss' if 'val' in str(self.epochs) else 'loss',
            factor=0.5,
            patience=10,
            min_lr=1e-7,
            verbose=1
        )
        callbacks.append(reduce_lr)
        
        # Model checkpointing
        checkpoint_dir = Path(f"models/saved/gru/{self.symbol}")
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        checkpoint = ModelCheckpoint(
            filepath=str(checkpoint_dir / "best_model.h5"),
            monitor='val_loss' if 'val' in str(self.epochs) else 'loss',
            save_best_only=True,
            save_weights_only=False,
            verbose=1
        )
        callbacks.append(checkpoint)
        
        return callbacks
    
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
        """Calculate confidence scores for predictions using Monte Carlo dropout.
        
        Args:
            X: Input features
            predictions: Model predictions
            
        Returns:
            Dictionary with confidence metrics
        """
        # Monte Carlo dropout for uncertainty estimation
        n_samples = 10
        mc_predictions = []
        
        # Temporarily enable dropout during inference
        for layer in self.model.layers:
            if hasattr(layer, 'training'):
                layer.training = True
        
        for _ in range(n_samples):
            mc_pred = self.model.predict(X, verbose=0)
            mc_predictions.append(mc_pred.flatten())
        
        # Disable dropout
        for layer in self.model.layers:
            if hasattr(layer, 'training'):
                layer.training = False
        
        mc_predictions = np.array(mc_predictions)
        
        # Calculate uncertainty metrics
        mean_pred = np.mean(mc_predictions, axis=0)
        std_pred = np.std(mc_predictions, axis=0)
        
        # Confidence as inverse of uncertainty
        confidence = 1.0 / (1.0 + std_pred)
        
        return {
            'mean_confidence': float(np.mean(confidence)),
            'min_confidence': float(np.min(confidence)),
            'max_confidence': float(np.max(confidence)),
            'std_confidence': float(np.std(confidence))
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
        
        # Save Keras model
        model_path = save_path.with_suffix('.h5')
        self.model.save(str(model_path))
        
        # Save metadata
        metadata = {
            'symbol': self.symbol,
            'model_name': self.model_name,
            'hyperparams': self.hyperparams,
            'sequence_length': self.sequence_length,
            'feature_names': self.feature_names,
            'performance_metrics': self.performance_metrics,
            'training_history': self.training_history,
            'model_version': self.model_version,
            'trained_at': datetime.now(timezone.utc).isoformat()
        }
        
        metadata_path = save_path.with_suffix('.joblib')
        joblib.dump(metadata, str(metadata_path))
        
        logger.info(f"Saved GRU model to {save_path}")
    
    def load_model(self, load_path: str) -> None:
        """Load a trained model.
        
        Args:
            load_path: Path to load the model from
        """
        load_path = Path(load_path)
        
        # Load Keras model
        model_path = load_path.with_suffix('.h5')
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        self.model = tf.keras.models.load_model(str(model_path))
        
        # Load metadata
        metadata_path = load_path.with_suffix('.joblib')
        if metadata_path.exists():
            metadata = joblib.load(str(metadata_path))
            
            self.symbol = metadata.get('symbol', self.symbol)
            self.model_name = metadata.get('model_name', self.model_name)
            self.hyperparams = metadata.get('hyperparams', self.hyperparams)
            self.sequence_length = metadata.get('sequence_length', self.sequence_length)
            self.feature_names = metadata.get('feature_names', self.feature_names)
            self.performance_metrics = metadata.get('performance_metrics', {})
            self.training_history = metadata.get('training_history', None)
            self.model_version = metadata.get('model_version', self.model_version)
        
        self.is_trained = True
        logger.info(f"Loaded GRU model from {load_path}")
    
    def _get_model_summary(self) -> Dict[str, Any]:
        """Get model architecture summary."""
        if self.model is None:
            return {}
        
        return {
            'total_params': self.model.count_params(),
            'trainable_params': int(np.sum([tf.keras.backend.count_params(w) for w in self.model.trainable_weights])),
            'layers': len(self.model.layers),
            'optimizer': self.model.optimizer.__class__.__name__,
            'loss_function': self.model.loss,
            'architecture': [
                {
                    'name': layer.name,
                    'type': layer.__class__.__name__,
                    'output_shape': str(layer.output_shape) if hasattr(layer, 'output_shape') else 'N/A',
                    'params': layer.count_params()
                }
                for layer in self.model.layers
            ]
        }
    
    def get_feature_importance(self) -> Dict[str, float]:
        """Get feature importance using permutation-based method.
        
        Note: This is a simplified version for GRU models.
        
        Returns:
            Dictionary with feature importance scores
        """
        if not self.is_trained or not self.feature_names:
            return {}
        
        # For GRU, feature importance is less straightforward
        # This returns equal importance as a placeholder
        n_features = len(self.feature_names)
        importance = 1.0 / n_features
        
        return {name: importance for name in self.feature_names}
    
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
    
    def get_model_complexity(self) -> Dict[str, Any]:
        """Get model complexity metrics.
        
        Returns:
            Dictionary with complexity information
        """
        if not self.model:
            return {}
        
        # Calculate FLOPs (approximation for GRU)
        total_params = self.model.count_params()
        
        # Rough FLOP estimation for GRU
        # Each GRU cell: 3 * (input_dim * hidden_dim + hidden_dim * hidden_dim + hidden_dim)
        sequence_length = self.sequence_length
        n_features = len(self.feature_names) if self.feature_names else 0
        
        estimated_flops = 0
        for i, units in enumerate(self.units):
            input_dim = n_features if i == 0 else self.units[i-1]
            estimated_flops += sequence_length * 3 * (input_dim * units + units * units + units)
        
        return {
            'total_parameters': total_params,
            'estimated_flops': estimated_flops,
            'model_size_mb': total_params * 4 / (1024 * 1024),  # Assuming 4 bytes per parameter
            'sequence_length': sequence_length,
            'n_features': n_features,
            'n_layers': len(self.units)
        }


def create_gru_model(symbol: str, model_name: str = None) -> GRUModel:
    """Create a GRU model instance.
    
    Args:
        symbol: Trading pair symbol
        model_name: Optional model name
        
    Returns:
        GRUModel instance
    """
    if model_name is None:
        model_name = f"gru_{symbol}_{datetime.now().strftime('%Y%m%d')}"
    
    return GRUModel(symbol, model_name)