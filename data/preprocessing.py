"""
Data preprocessing and feature scaling utilities for CryptoML system.

This module provides time-aware preprocessing that maintains temporal order
and prevents look-ahead bias in feature scaling and transformation operations.
"""

import logging
from datetime import datetime, timezone, timedelta
from typing import Dict, List, Optional, Tuple, Any, Union
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.impute import SimpleImputer
import joblib
from pathlib import Path

from database.database import get_database_manager, db_session_scope
from database.models import Features, OHLCVData
from config.yaml_config import get_yaml_config


logger = logging.getLogger(__name__)


class TimeAwarePreprocessor:
    """Time-aware data preprocessing to prevent look-ahead bias.
    
    This class ensures that all preprocessing steps (scaling, imputation, etc.)
    only use information available up to the current timestamp during training
    and prediction.
    """
    
    def __init__(self, symbol: str, feature_version: str = '1.0'):
        """Initialize preprocessor for a symbol.
        
        Args:
            symbol: Trading pair symbol
            feature_version: Version of features to use
        """
        self.symbol = symbol
        self.feature_version = feature_version
        self.db_manager = get_database_manager()
        
        # Load configuration
        yaml_config = get_yaml_config()
        self.feature_config = yaml_config.get_feature_config()
        
        # Preprocessing components
        self.scaler = None
        self.imputer = None
        self.feature_names = None
        self.scaling_stats = None
        
        # Fitted status
        self.is_fitted = False
        self.fit_timestamp = None
    
    def get_features_dataframe(self, start_time: datetime, end_time: datetime,
                             feature_names: Optional[List[str]] = None) -> pd.DataFrame:
        """Get features as a DataFrame for a time range.
        
        Args:
            start_time: Start timestamp (inclusive)
            end_time: End timestamp (exclusive) - CRITICAL for preventing look-ahead bias
            feature_names: Specific features to retrieve (None for all)
            
        Returns:
            DataFrame with features indexed by timestamp
        """
        with db_session_scope() as session:
            query = session.query(Features).filter(
                Features.symbol == self.symbol,
                Features.feature_version == self.feature_version,
                Features.timestamp >= start_time,
                Features.timestamp < end_time  # CRITICAL: exclude end_time
            ).order_by(Features.timestamp.asc())
            
            if feature_names:
                query = query.filter(Features.feature_name.in_(feature_names))
            
            feature_records = query.all()
        
        if not feature_records:
            return pd.DataFrame()
        
        # Pivot the data to get features as columns
        data = []
        for record in feature_records:
            data.append({
                'timestamp': record.timestamp,
                'feature_name': record.feature_name,
                'feature_value': record.feature_value
            })
        
        df = pd.DataFrame(data)
        
        if df.empty:
            return pd.DataFrame()
        
        # Pivot to get features as columns
        pivoted = df.pivot(index='timestamp', columns='feature_name', values='feature_value')
        
        # Forward fill missing values within reasonable limits
        pivoted = pivoted.fillna(method='ffill', limit=3)
        
        return pivoted
    
    def prepare_training_data(self, start_time: datetime, end_time: datetime,
                            target_column: str = 'returns_1') -> Tuple[pd.DataFrame, pd.Series]:
        """Prepare training data with features and targets.
        
        Args:
            start_time: Training start time
            end_time: Training end time (exclusive)
            target_column: Target feature name for prediction
            
        Returns:
            Tuple of (features_df, targets_series)
        """
        # Get features
        features_df = self.get_features_dataframe(start_time, end_time)
        
        if features_df.empty:
            return pd.DataFrame(), pd.Series()
        
        # Prepare targets (shifted by 1 period to predict next period)
        if target_column in features_df.columns:
            targets = features_df[target_column].shift(-1)  # Predict next period
            features_df = features_df.iloc[:-1]  # Remove last row (no target)
            targets = targets.iloc[:-1]  # Remove last row (NaN)
        else:
            logger.error(f"Target column '{target_column}' not found in features")
            return pd.DataFrame(), pd.Series()
        
        # Remove target column from features
        if target_column in features_df.columns:
            features_df = features_df.drop(columns=[target_column])
        
        # Remove rows with missing targets
        valid_mask = ~targets.isna()
        features_df = features_df.loc[valid_mask]
        targets = targets.loc[valid_mask]
        
        logger.info(f"Prepared training data: {len(features_df)} samples, {len(features_df.columns)} features")
        
        return features_df, targets
    
    def fit_preprocessing(self, features_df: pd.DataFrame) -> None:
        """Fit preprocessing components on training data.
        
        Args:
            features_df: Features DataFrame to fit on
        """
        if features_df.empty:
            raise ValueError("Cannot fit preprocessing on empty DataFrame")
        
        # Store feature names
        self.feature_names = list(features_df.columns)
        
        # Initialize and fit imputer
        self.imputer = SimpleImputer(strategy='median')
        imputed_features = self.imputer.fit_transform(features_df.values)
        
        # Initialize and fit scaler
        scaling_method = self.feature_config.get('scaling', {}).get('method', 'standard')
        
        if scaling_method == 'standard':
            self.scaler = StandardScaler()
        elif scaling_method == 'minmax':
            feature_range = self.feature_config.get('scaling', {}).get('feature_range', [0, 1])
            self.scaler = MinMaxScaler(feature_range=feature_range)
        elif scaling_method == 'robust':
            self.scaler = RobustScaler()
        else:
            raise ValueError(f"Unknown scaling method: {scaling_method}")
        
        # Fit scaler on imputed data
        self.scaler.fit(imputed_features)
        
        # Store scaling statistics for monitoring
        if hasattr(self.scaler, 'mean_'):
            self.scaling_stats = {
                'means': self.scaler.mean_.tolist(),
                'stds': self.scaler.scale_.tolist(),
                'feature_names': self.feature_names
            }
        elif hasattr(self.scaler, 'data_min_'):
            self.scaling_stats = {
                'mins': self.scaler.data_min_.tolist(),
                'maxs': self.scaler.data_max_.tolist(),
                'feature_names': self.feature_names
            }
        
        self.is_fitted = True
        self.fit_timestamp = datetime.now(timezone.utc)
        
        logger.info(f"Fitted preprocessing for {len(self.feature_names)} features using {scaling_method} scaling")
    
    def transform_features(self, features_df: pd.DataFrame) -> np.ndarray:
        """Transform features using fitted preprocessing.
        
        Args:
            features_df: Features DataFrame to transform
            
        Returns:
            Transformed features array
        """
        if not self.is_fitted:
            raise ValueError("Preprocessor must be fitted before transforming")
        
        if features_df.empty:
            return np.array([])
        
        # Ensure feature order matches training
        if list(features_df.columns) != self.feature_names:
            # Reorder columns to match training
            missing_features = set(self.feature_names) - set(features_df.columns)
            if missing_features:
                logger.warning(f"Missing features in transform: {missing_features}")
                # Add missing features with NaN
                for feature in missing_features:
                    features_df[feature] = np.nan
            
            # Select and reorder features
            features_df = features_df[self.feature_names]
        
        # Apply imputation
        imputed_features = self.imputer.transform(features_df.values)
        
        # Apply scaling
        scaled_features = self.scaler.transform(imputed_features)
        
        return scaled_features
    
    def prepare_sequence_data(self, features_df: pd.DataFrame, targets: pd.Series,
                            sequence_length: int = 60) -> Tuple[np.ndarray, np.ndarray]:
        """Prepare sequence data for LSTM/GRU models.
        
        Args:
            features_df: Features DataFrame
            targets: Target values
            sequence_length: Length of input sequences
            
        Returns:
            Tuple of (X_sequences, y_sequences)
        """
        if len(features_df) < sequence_length:
            return np.array([]), np.array([])
        
        # Transform features
        scaled_features = self.transform_features(features_df)
        
        if scaled_features.size == 0:
            return np.array([]), np.array([])
        
        # Create sequences
        X_sequences = []
        y_sequences = []
        
        for i in range(sequence_length, len(scaled_features)):
            # Input sequence (look back sequence_length steps)
            X_sequences.append(scaled_features[i-sequence_length:i])
            # Target (predict next value)
            y_sequences.append(targets.iloc[i])
        
        X_sequences = np.array(X_sequences)
        y_sequences = np.array(y_sequences)
        
        logger.info(f"Created {len(X_sequences)} sequences of length {sequence_length}")
        
        return X_sequences, y_sequences
    
    def save_preprocessor(self, save_path: str) -> None:
        """Save fitted preprocessor to disk.
        
        Args:
            save_path: Path to save preprocessor
        """
        if not self.is_fitted:
            raise ValueError("Cannot save unfitted preprocessor")
        
        save_data = {
            'symbol': self.symbol,
            'feature_version': self.feature_version,
            'scaler': self.scaler,
            'imputer': self.imputer,
            'feature_names': self.feature_names,
            'scaling_stats': self.scaling_stats,
            'fit_timestamp': self.fit_timestamp,
            'is_fitted': self.is_fitted
        }
        
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(save_data, save_path)
        
        logger.info(f"Saved preprocessor to {save_path}")
    
    def load_preprocessor(self, load_path: str) -> None:
        """Load fitted preprocessor from disk.
        
        Args:
            load_path: Path to load preprocessor from
        """
        if not Path(load_path).exists():
            raise FileNotFoundError(f"Preprocessor file not found: {load_path}")
        
        save_data = joblib.load(load_path)
        
        self.symbol = save_data['symbol']
        self.feature_version = save_data['feature_version']
        self.scaler = save_data['scaler']
        self.imputer = save_data['imputer']
        self.feature_names = save_data['feature_names']
        self.scaling_stats = save_data['scaling_stats']
        self.fit_timestamp = save_data['fit_timestamp']
        self.is_fitted = save_data['is_fitted']
        
        logger.info(f"Loaded preprocessor from {load_path}")


class DatasetBuilder:
    """Build ML datasets with proper time-aware splitting."""
    
    def __init__(self, symbols: List[str], feature_version: str = '1.0'):
        """Initialize dataset builder.
        
        Args:
            symbols: List of trading pair symbols
            feature_version: Version of features to use
        """
        self.symbols = symbols
        self.feature_version = feature_version
        self.preprocessors = {}
        
        # Initialize preprocessors for each symbol
        for symbol in symbols:
            self.preprocessors[symbol] = TimeAwarePreprocessor(symbol, feature_version)
    
    def create_walk_forward_splits(self, start_date: datetime, end_date: datetime,
                                 train_days: int = 252, test_days: int = 63,
                                 step_days: int = 21) -> List[Dict[str, datetime]]:
        """Create walk-forward time splits for backtesting.
        
        Args:
            start_date: Overall start date
            end_date: Overall end date
            train_days: Days in training window
            test_days: Days in test window
            step_days: Days to step forward each iteration
            
        Returns:
            List of dictionaries with train/test split dates
        """
        splits = []
        current_start = start_date
        
        while current_start + timedelta(days=train_days + test_days) <= end_date:
            train_start = current_start
            train_end = current_start + timedelta(days=train_days)
            test_start = train_end  # No gap - start test right after train
            test_end = test_start + timedelta(days=test_days)
            
            splits.append({
                'train_start': train_start,
                'train_end': train_end,
                'test_start': test_start,
                'test_end': test_end
            })
            
            current_start += timedelta(days=step_days)
        
        logger.info(f"Created {len(splits)} walk-forward splits")
        return splits
    
    def build_training_dataset(self, symbol: str, start_time: datetime, end_time: datetime,
                             target_column: str = 'returns_1',
                             model_type: str = 'lightgbm') -> Dict[str, Any]:
        """Build training dataset for a specific symbol and time range.
        
        Args:
            symbol: Trading pair symbol
            start_time: Training start time
            end_time: Training end time (exclusive)
            target_column: Target feature name
            model_type: Type of model ('lightgbm', 'lstm', 'gru')
            
        Returns:
            Dictionary with training data and metadata
        """
        preprocessor = self.preprocessors[symbol]
        
        # Get training data
        features_df, targets = preprocessor.prepare_training_data(
            start_time, end_time, target_column
        )
        
        if features_df.empty:
            return {'error': 'No training data available'}
        
        # Fit preprocessing on training data
        preprocessor.fit_preprocessing(features_df)
        
        if model_type in ['lstm', 'gru']:
            # Prepare sequence data for RNN models
            yaml_config = get_yaml_config()
            sequence_length = yaml_config.get_model_hyperparameters().lstm['sequence_length']
            
            X, y = preprocessor.prepare_sequence_data(features_df, targets, sequence_length)
            
            if X.size == 0:
                return {'error': 'Insufficient data for sequence creation'}
            
            dataset = {
                'X': X,
                'y': y,
                'feature_names': preprocessor.feature_names,
                'model_type': model_type,
                'sequence_length': sequence_length,
                'samples': len(X)
            }
            
        else:
            # Prepare tabular data for tree-based models
            X = preprocessor.transform_features(features_df)
            y = targets.values
            
            dataset = {
                'X': X,
                'y': y,
                'feature_names': preprocessor.feature_names,
                'model_type': model_type,
                'samples': len(X)
            }
        
        # Add metadata
        dataset.update({
            'symbol': symbol,
            'target_column': target_column,
            'start_time': start_time,
            'end_time': end_time,
            'preprocessor': preprocessor
        })
        
        logger.info(f"Built {model_type} dataset for {symbol}: {dataset['samples']} samples")
        
        return dataset
    
    def build_prediction_features(self, symbol: str, timestamp: datetime,
                                lookback_periods: int = 200) -> Optional[np.ndarray]:
        """Build feature array for making predictions at a specific timestamp.
        
        Args:
            symbol: Trading pair symbol
            timestamp: Prediction timestamp
            lookback_periods: Number of periods to include for context
            
        Returns:
            Transformed features array or None if insufficient data
        """
        preprocessor = self.preprocessors[symbol]
        
        if not preprocessor.is_fitted:
            raise ValueError(f"Preprocessor for {symbol} must be fitted before making predictions")
        
        # Get features up to (but not including) the prediction timestamp
        start_time = timestamp - timedelta(hours=lookback_periods)
        features_df = preprocessor.get_features_dataframe(start_time, timestamp)
        
        if features_df.empty:
            return None
        
        # Get the most recent features (for single prediction)
        latest_features = features_df.iloc[-1:].copy()
        
        # Transform features
        transformed_features = preprocessor.transform_features(latest_features)
        
        return transformed_features
    
    def get_dataset_statistics(self, symbol: str) -> Dict[str, Any]:
        """Get statistics about available data for a symbol.
        
        Args:
            symbol: Trading pair symbol
            
        Returns:
            Dictionary with dataset statistics
        """
        stats = {'symbol': symbol}
        
        try:
            with db_session_scope() as session:
                # Feature counts
                total_features = session.query(Features).filter(
                    Features.symbol == symbol,
                    Features.feature_version == self.feature_version
                ).count()
                
                # Date range
                oldest_feature = session.query(Features).filter(
                    Features.symbol == symbol,
                    Features.feature_version == self.feature_version
                ).order_by(Features.timestamp.asc()).first()
                
                newest_feature = session.query(Features).filter(
                    Features.symbol == symbol,
                    Features.feature_version == self.feature_version
                ).order_by(Features.timestamp.desc()).first()
                
                # Unique timestamps (for completeness check)
                unique_timestamps = session.query(Features.timestamp).filter(
                    Features.symbol == symbol,
                    Features.feature_version == self.feature_version
                ).distinct().count()
                
                # Unique feature names
                feature_names = session.query(Features.feature_name).filter(
                    Features.symbol == symbol,
                    Features.feature_version == self.feature_version
                ).distinct().all()
                
                feature_names_list = [name[0] for name in feature_names]
                
                stats.update({
                    'total_feature_records': total_features,
                    'unique_timestamps': unique_timestamps,
                    'unique_features': len(feature_names_list),
                    'feature_names': feature_names_list,
                    'oldest_data': oldest_feature.timestamp.isoformat() if oldest_feature else None,
                    'newest_data': newest_feature.timestamp.isoformat() if newest_feature else None
                })
                
                # Estimate dataset completeness
                if oldest_feature and newest_feature and unique_timestamps > 0:
                    time_span = newest_feature.timestamp - oldest_feature.timestamp
                    expected_timestamps = time_span.total_seconds() / 3600  # Hourly data
                    completeness = unique_timestamps / max(1, expected_timestamps)
                    stats['data_completeness'] = min(1.0, completeness)
                
        except Exception as e:
            logger.error(f"Failed to get dataset statistics: {e}")
            stats['error'] = str(e)
        
        return stats


# Utility functions

def create_preprocessor(symbol: str, feature_version: str = '1.0') -> TimeAwarePreprocessor:
    """Create a preprocessor for a symbol."""
    return TimeAwarePreprocessor(symbol, feature_version)


def build_multi_symbol_dataset(symbols: List[str], start_time: datetime, end_time: datetime,
                              model_type: str = 'lightgbm') -> Dict[str, Any]:
    """Build combined dataset for multiple symbols."""
    builder = DatasetBuilder(symbols)
    
    all_datasets = {}
    combined_X = []
    combined_y = []
    symbol_indices = []
    
    for symbol in symbols:
        dataset = builder.build_training_dataset(symbol, start_time, end_time, model_type=model_type)
        
        if 'error' not in dataset:
            all_datasets[symbol] = dataset
            combined_X.append(dataset['X'])
            combined_y.append(dataset['y'])
            symbol_indices.extend([symbol] * dataset['samples'])
    
    if combined_X:
        combined_dataset = {
            'X': np.vstack(combined_X),
            'y': np.concatenate(combined_y),
            'symbol_indices': symbol_indices,
            'individual_datasets': all_datasets,
            'symbols': symbols,
            'model_type': model_type,
            'total_samples': len(symbol_indices)
        }
        
        logger.info(f"Built multi-symbol dataset: {combined_dataset['total_samples']} total samples")
        return combined_dataset
    
    return {'error': 'No valid datasets created'}