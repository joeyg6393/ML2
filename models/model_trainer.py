"""
Unified model training system for all ML models in the CryptoML system.

This module provides a centralized training pipeline that handles data preparation,
model training, validation, and performance tracking with proper walk-forward 
validation to prevent look-ahead bias.
"""

import logging
import numpy as np
import pandas as pd
from datetime import datetime, timezone, timedelta
from typing import Dict, List, Tuple, Optional, Any, Union
from pathlib import Path
import joblib

from config.yaml_config import get_yaml_config
from database.database import get_database_manager, db_session_scope
from database.models import SystemEvents, ModelPerformance
from data.preprocessing import DatasetBuilder, TimeAwarePreprocessor
from models.lstm.lstm_model import LSTMModel, create_lstm_model
from models.gru.gru_model import GRUModel, create_gru_model
from models.lightgbm.lightgbm_model import LightGBMModel, create_lightgbm_model
from models.utils.model_base import BaseModel, ModelEvaluator


logger = logging.getLogger(__name__)


class ModelTrainer:
    """Unified training system for all model types."""
    
    def __init__(self, symbol: str, feature_version: str = '1.0'):
        """Initialize model trainer.
        
        Args:
            symbol: Trading pair symbol (e.g., 'BTC-USD')
            feature_version: Version of features to use
        """
        self.symbol = symbol
        self.feature_version = feature_version
        self.db_manager = get_database_manager()
        
        # Load configuration
        yaml_config = get_yaml_config()
        self.backtest_config = yaml_config.get_backtesting_config()
        
        # Dataset builder
        self.dataset_builder = DatasetBuilder([symbol], feature_version)
        
        # Trained models storage
        self.trained_models = {}
        
        # Training results
        self.training_results = {}
        
        logger.info(f"Initialized model trainer for {symbol}")
    
    def train_all_models(self, start_date: str, end_date: str, 
                        target_column: str = 'returns_1',
                        validation_split: float = 0.2) -> Dict[str, Any]:
        """Train all model types (LSTM, GRU, LightGBM) with walk-forward validation.
        
        Args:
            start_date: Training start date (YYYY-MM-DD)
            end_date: Training end date (YYYY-MM-DD)
            target_column: Target feature name for prediction
            validation_split: Fraction of data to use for validation
            
        Returns:
            Dictionary with training results for all models
        """
        logger.info(f"Training all models for {self.symbol} from {start_date} to {end_date}")
        
        start_time = datetime.fromisoformat(start_date).replace(tzinfo=timezone.utc)
        end_time = datetime.fromisoformat(end_date).replace(tzinfo=timezone.utc)
        
        # Calculate validation split point
        total_duration = end_time - start_time
        val_split_time = end_time - timedelta(seconds=total_duration.total_seconds() * validation_split)
        
        results = {}
        
        # Train each model type
        for model_type in ['lightgbm', 'lstm', 'gru']:
            try:
                logger.info(f"Training {model_type} model...")
                
                result = self.train_single_model(
                    model_type=model_type,
                    train_start=start_time,
                    train_end=val_split_time,
                    val_start=val_split_time,
                    val_end=end_time,
                    target_column=target_column
                )
                
                results[model_type] = result
                
                if result.get('success'):
                    logger.info(f"{model_type} training completed successfully")
                else:
                    logger.error(f"{model_type} training failed: {result.get('error', 'Unknown error')}")
                
            except Exception as e:
                logger.error(f"Failed to train {model_type} model: {e}")
                results[model_type] = {'success': False, 'error': str(e)}
        
        # Store overall results
        self.training_results = results
        
        # Log training event
        self._log_training_event(results)
        
        return results
    
    def train_single_model(self, model_type: str, train_start: datetime, train_end: datetime,
                          val_start: datetime = None, val_end: datetime = None,
                          target_column: str = 'returns_1',
                          hyperparams: Dict[str, Any] = None) -> Dict[str, Any]:
        """Train a single model with specified parameters.
        
        Args:
            model_type: Type of model ('lstm', 'gru', 'lightgbm')
            train_start: Training start timestamp
            train_end: Training end timestamp
            val_start: Validation start timestamp (optional)
            val_end: Validation end timestamp (optional)
            target_column: Target feature name
            hyperparams: Optional hyperparameter overrides
            
        Returns:
            Training result dictionary
        """
        try:
            # Create model instance
            model = self._create_model(model_type)
            
            if not model:
                return {'success': False, 'error': f'Unknown model type: {model_type}'}
            
            # Build training dataset
            train_dataset = self.dataset_builder.build_training_dataset(
                symbol=self.symbol,
                start_time=train_start,
                end_time=train_end,
                target_column=target_column,
                model_type=model_type
            )
            
            if 'error' in train_dataset:
                return {'success': False, 'error': train_dataset['error']}
            
            # Build validation dataset if specified
            val_dataset = None
            if val_start and val_end:
                val_dataset = self.dataset_builder.build_training_dataset(
                    symbol=self.symbol,
                    start_time=val_start,
                    end_time=val_end,
                    target_column=target_column,
                    model_type=model_type
                )
                
                if 'error' in val_dataset:
                    logger.warning(f"Validation dataset creation failed: {val_dataset['error']}")
                    val_dataset = None
            
            # Prepare training data
            X_train = train_dataset['X']
            y_train = train_dataset['y']
            feature_names = train_dataset.get('feature_names', [])
            
            X_val = val_dataset['X'] if val_dataset else None
            y_val = val_dataset['y'] if val_dataset else None
            
            # Apply hyperparameter overrides
            if hyperparams and hasattr(model, 'hyperparams'):
                model.hyperparams.update(hyperparams)
            
            # Train model
            training_result = model.train(
                X_train=X_train,
                y_train=y_train,
                X_val=X_val,
                y_val=y_val,
                feature_names=feature_names
            )
            
            # Save trained model
            save_path = self._get_model_save_path(model_type)
            model.save_model(str(save_path))
            
            # Store model instance
            self.trained_models[model_type] = model
            
            # Prepare result
            result = {
                'success': True,
                'model_type': model_type,
                'symbol': self.symbol,
                'train_samples': len(X_train),
                'val_samples': len(X_val) if X_val is not None else 0,
                'feature_count': len(feature_names),
                'training_metrics': training_result.get('metrics', {}),
                'model_path': str(save_path),
                'trained_at': datetime.now(timezone.utc).isoformat()
            }
            
            # Add model-specific information
            if hasattr(model, '_get_model_summary'):
                result['model_summary'] = model._get_model_summary()
            
            if hasattr(model, 'get_feature_importance'):
                result['feature_importance'] = model.get_feature_importance()
            
            return result
            
        except Exception as e:
            logger.error(f"Model training failed for {model_type}: {e}")
            return {'success': False, 'error': str(e), 'model_type': model_type}
    
    def walk_forward_validation(self, start_date: str, end_date: str,
                              model_types: List[str] = None,
                              target_column: str = 'returns_1') -> Dict[str, Any]:
        """Perform walk-forward validation to test model performance over time.
        
        Args:
            start_date: Overall start date for validation
            end_date: Overall end date for validation
            model_types: List of model types to test (None for all)
            target_column: Target feature name
            
        Returns:
            Walk-forward validation results
        """
        if model_types is None:
            model_types = ['lightgbm', 'lstm', 'gru']
        
        start_time = datetime.fromisoformat(start_date).replace(tzinfo=timezone.utc)
        end_time = datetime.fromisoformat(end_date).replace(tzinfo=timezone.utc)
        
        # Create walk-forward splits
        splits = self.dataset_builder.create_walk_forward_splits(
            start_date=start_time,
            end_date=end_time,
            train_days=self.backtest_config.walk_forward['train_periods'],
            test_days=self.backtest_config.walk_forward['test_periods'],
            step_days=self.backtest_config.walk_forward['step_size']
        )
        
        logger.info(f"Performing walk-forward validation with {len(splits)} splits")
        
        results = {model_type: {'fold_results': [], 'overall_metrics': {}} for model_type in model_types}
        
        for i, split in enumerate(splits):
            logger.info(f"Processing fold {i+1}/{len(splits)}")
            
            for model_type in model_types:
                try:
                    # Train model on this fold
                    fold_result = self.train_single_model(
                        model_type=model_type,
                        train_start=split['train_start'],
                        train_end=split['train_end'],
                        val_start=split['test_start'],
                        val_end=split['test_end'],
                        target_column=target_column
                    )
                    
                    fold_result['fold_index'] = i
                    fold_result['train_period'] = f"{split['train_start'].date()} to {split['train_end'].date()}"
                    fold_result['test_period'] = f"{split['test_start'].date()} to {split['test_end'].date()}"
                    
                    results[model_type]['fold_results'].append(fold_result)
                    
                except Exception as e:
                    logger.error(f"Fold {i} failed for {model_type}: {e}")
                    results[model_type]['fold_results'].append({
                        'fold_index': i,
                        'success': False,
                        'error': str(e)
                    })
        
        # Calculate overall metrics for each model
        for model_type in model_types:
            successful_folds = [r for r in results[model_type]['fold_results'] if r.get('success')]
            
            if successful_folds:
                # Extract validation metrics from successful folds
                val_metrics = {}
                for fold in successful_folds:
                    training_metrics = fold.get('training_metrics', {})
                    for metric_name, metric_value in training_metrics.items():
                        if 'validation' in metric_name or 'val' in metric_name:
                            if metric_name not in val_metrics:
                                val_metrics[metric_name] = []
                            val_metrics[metric_name].append(metric_value)
                
                # Calculate mean and std for each metric
                overall_metrics = {}
                for metric_name, values in val_metrics.items():
                    overall_metrics[f'{metric_name}_mean'] = float(np.mean(values))
                    overall_metrics[f'{metric_name}_std'] = float(np.std(values))
                
                overall_metrics['successful_folds'] = len(successful_folds)
                overall_metrics['total_folds'] = len(results[model_type]['fold_results'])
                overall_metrics['success_rate'] = len(successful_folds) / len(results[model_type]['fold_results'])
                
                results[model_type]['overall_metrics'] = overall_metrics
        
        return results
    
    def _create_model(self, model_type: str) -> Optional[BaseModel]:
        """Create a model instance of the specified type.
        
        Args:
            model_type: Type of model to create
            
        Returns:
            Model instance or None if invalid type
        """
        model_name = f"{model_type}_{self.symbol}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        if model_type == 'lstm':
            return create_lstm_model(self.symbol, model_name)
        elif model_type == 'gru':
            return create_gru_model(self.symbol, model_name)
        elif model_type == 'lightgbm':
            return create_lightgbm_model(self.symbol, model_name)
        else:
            logger.error(f"Unknown model type: {model_type}")
            return None
    
    def _get_model_save_path(self, model_type: str) -> Path:
        """Get save path for a model.
        
        Args:
            model_type: Type of model
            
        Returns:
            Path object for saving model
        """
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"{model_type}_{self.symbol}_{timestamp}"
        
        save_dir = Path(f"models/saved/{model_type}/{self.symbol}")
        save_dir.mkdir(parents=True, exist_ok=True)
        
        return save_dir / filename
    
    def _log_training_event(self, training_results: Dict[str, Any]) -> None:
        """Log training event to system events."""
        try:
            successful_models = [model_type for model_type, result in training_results.items() 
                               if result.get('success', False)]
            failed_models = [model_type for model_type, result in training_results.items() 
                           if not result.get('success', False)]
            
            message = f"Model training completed for {self.symbol}: "
            message += f"{len(successful_models)} successful, {len(failed_models)} failed"
            
            severity = 'info' if len(failed_models) == 0 else 'warning'
            
            with db_session_scope() as session:
                event = SystemEvents(
                    timestamp=datetime.now(timezone.utc),
                    event_type='model_training',
                    event_source='model_trainer',
                    event_message=message,
                    severity=severity,
                    symbol=self.symbol,
                    event_data=str({
                        'successful_models': successful_models,
                        'failed_models': failed_models,
                        'training_results': {k: v for k, v in training_results.items() 
                                           if k in successful_models}
                    })
                )
                session.add(event)
                
        except Exception as e:
            logger.error(f"Failed to log training event: {e}")
    
    def get_model_comparison(self) -> Dict[str, Any]:
        """Compare performance of all trained models.
        
        Returns:
            Model comparison results
        """
        if not self.trained_models:
            return {'error': 'No trained models available for comparison'}
        
        # Get latest metrics for each model
        comparison = {}
        
        for model_type, model in self.trained_models.items():
            metrics = model.get_latest_metrics('validation')
            
            comparison[model_type] = {
                'model_name': model.model_name,
                'trained_at': model.last_trained_at.isoformat() if model.last_trained_at else None,
                'metrics': metrics,
                'is_trained': model.is_trained
            }
            
            # Add model-specific information
            if hasattr(model, 'get_feature_importance'):
                top_features = getattr(model, 'get_top_features', lambda: [])()
                comparison[model_type]['top_features'] = top_features[:5]  # Top 5 features
        
        # Determine best model based on validation MSE
        best_model = None
        best_mse = float('inf')
        
        for model_type, info in comparison.items():
            val_mse = info['metrics'].get('mse', float('inf'))
            if val_mse < best_mse:
                best_mse = val_mse
                best_model = model_type
        
        return {
            'model_comparison': comparison,
            'best_model': best_model,
            'best_validation_mse': best_mse,
            'comparison_timestamp': datetime.now(timezone.utc).isoformat()
        }
    
    def get_training_summary(self) -> Dict[str, Any]:
        """Get summary of training activity for this symbol.
        
        Returns:
            Training activity summary
        """
        summary = {
            'symbol': self.symbol,
            'feature_version': self.feature_version,
            'trained_models': list(self.trained_models.keys()),
            'training_results_available': len(self.training_results) > 0
        }
        
        # Get dataset statistics
        dataset_stats = self.dataset_builder.get_dataset_statistics(self.symbol)
        summary['dataset_statistics'] = dataset_stats
        
        # Get recent training activity from database
        try:
            with db_session_scope() as session:
                recent_events = session.query(SystemEvents).filter(
                    SystemEvents.event_type == 'model_training',
                    SystemEvents.symbol == self.symbol
                ).order_by(SystemEvents.timestamp.desc()).limit(5).all()
                
                summary['recent_training_events'] = [
                    {
                        'timestamp': event.timestamp.isoformat(),
                        'message': event.event_message,
                        'severity': event.severity
                    }
                    for event in recent_events
                ]
                
        except Exception as e:
            logger.error(f"Failed to get training summary: {e}")
            summary['recent_training_events'] = []
        
        return summary


def train_models_for_symbol(symbol: str, start_date: str, end_date: str,
                           model_types: List[str] = None) -> Dict[str, Any]:
    """Convenience function to train models for a single symbol.
    
    Args:
        symbol: Trading pair symbol
        start_date: Training start date (YYYY-MM-DD)
        end_date: Training end date (YYYY-MM-DD)
        model_types: List of model types to train (None for all)
        
    Returns:
        Training results
    """
    trainer = ModelTrainer(symbol)
    
    if model_types is None:
        return trainer.train_all_models(start_date, end_date)
    else:
        results = {}
        for model_type in model_types:
            start_time = datetime.fromisoformat(start_date).replace(tzinfo=timezone.utc)
            end_time = datetime.fromisoformat(end_date).replace(tzinfo=timezone.utc)
            val_split_time = end_time - timedelta(seconds=(end_time - start_time).total_seconds() * 0.2)
            
            results[model_type] = trainer.train_single_model(
                model_type=model_type,
                train_start=start_time,
                train_end=val_split_time,
                val_start=val_split_time,
                val_end=end_time
            )
        
        return results


def train_models_for_all_symbols(start_date: str, end_date: str) -> Dict[str, Dict[str, Any]]:
    """Train models for all configured symbols.
    
    Args:
        start_date: Training start date (YYYY-MM-DD)
        end_date: Training end date (YYYY-MM-DD)
        
    Returns:
        Training results for all symbols
    """
    yaml_config = get_yaml_config()
    symbols = yaml_config.get_trading_pairs()
    
    results = {}
    
    for symbol in symbols:
        logger.info(f"Training models for {symbol}")
        try:
            results[symbol] = train_models_for_symbol(symbol, start_date, end_date)
        except Exception as e:
            logger.error(f"Failed to train models for {symbol}: {e}")
            results[symbol] = {'error': str(e)}
    
    return results