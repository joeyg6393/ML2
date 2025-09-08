"""
Feature engineering pipeline with strict look-ahead bias prevention.

This module implements comprehensive feature engineering for cryptocurrency
trading with time-aware calculations that prevent look-ahead bias in training
and backtesting scenarios.

CRITICAL: All calculations use only data available up to the calculation timestamp
to ensure realistic backtesting and live trading performance.
"""

import logging
from datetime import datetime, timezone, timedelta
from typing import Dict, List, Optional, Tuple, Any, Union
import numpy as np
import pandas as pd
from dataclasses import dataclass
import ta  # Technical Analysis library

from database.database import get_database_manager, db_session_scope
from database.models import OHLCVData, Features, SystemEvents
from config.yaml_config import get_yaml_config


logger = logging.getLogger(__name__)


@dataclass
class FeatureConfig:
    """Configuration for feature calculation."""
    name: str
    params: Dict[str, Any]
    lookback_period: int
    feature_type: str  # 'technical', 'price_action', 'volume', 'momentum'
    calculation_method: str


class TimeAwareCalculator:
    """Base class for time-aware feature calculations.
    
    This ensures all calculations only use data available up to the
    calculation timestamp, preventing look-ahead bias.
    """
    
    def __init__(self, symbol: str):
        """Initialize calculator for a specific symbol.
        
        Args:
            symbol: Trading pair symbol (e.g., 'BTC-USD')
        """
        self.symbol = symbol
        self.db_manager = get_database_manager()
    
    def get_historical_data(self, end_time: datetime, lookback_periods: int, 
                          timeframe: str = '1h') -> pd.DataFrame:
        """Get historical data up to a specific timestamp.
        
        CRITICAL: This method ensures no future data leakage by only
        returning data with timestamps <= end_time.
        
        Args:
            end_time: Maximum timestamp for data (exclusive)
            lookback_periods: Number of periods to look back
            timeframe: Data timeframe
            
        Returns:
            DataFrame with OHLCV data, sorted by timestamp ascending
        """
        # Calculate start time
        if timeframe == '1h':
            start_time = end_time - timedelta(hours=lookback_periods * 2)  # Buffer for missing data
        elif timeframe == '1d':
            start_time = end_time - timedelta(days=lookback_periods * 2)
        else:
            # Default to hourly
            start_time = end_time - timedelta(hours=lookback_periods * 2)
        
        with db_session_scope() as session:
            candles = session.query(OHLCVData).filter(
                OHLCVData.symbol == self.symbol,
                OHLCVData.timeframe == timeframe,
                OHLCVData.timestamp >= start_time,
                OHLCVData.timestamp < end_time  # CRITICAL: exclude end_time
            ).order_by(OHLCVData.timestamp.asc()).all()
        
        if not candles:
            return pd.DataFrame()
        
        # Convert to DataFrame
        data = []
        for candle in candles:
            data.append({
                'timestamp': candle.timestamp,
                'open': float(candle.open),
                'high': float(candle.high),
                'low': float(candle.low),
                'close': float(candle.close),
                'volume': float(candle.volume),
                'volume_usd': float(candle.volume_usd or (candle.volume * candle.close))
            })
        
        df = pd.DataFrame(data)
        if not df.empty:
            df.set_index('timestamp', inplace=True)
        
        return df
    
    def calculate_sma(self, data: pd.DataFrame, period: int, 
                     column: str = 'close') -> Optional[float]:
        """Calculate Simple Moving Average.
        
        Args:
            data: Historical data DataFrame
            period: SMA period
            column: Column to calculate SMA for
            
        Returns:
            SMA value or None if insufficient data
        """
        if len(data) < period:
            return None
        
        # Use only the last 'period' values
        values = data[column].tail(period).values
        return float(np.mean(values))
    
    def calculate_ema(self, data: pd.DataFrame, period: int, 
                     column: str = 'close') -> Optional[float]:
        """Calculate Exponential Moving Average.
        
        Args:
            data: Historical data DataFrame
            period: EMA period
            column: Column to calculate EMA for
            
        Returns:
            EMA value or None if insufficient data
        """
        if len(data) < period:
            return None
        
        values = data[column].values
        return float(ta.trend.ema_indicator(pd.Series(values), window=period).iloc[-1])
    
    def calculate_rsi(self, data: pd.DataFrame, period: int = 14) -> Optional[float]:
        """Calculate Relative Strength Index.
        
        Args:
            data: Historical data DataFrame
            period: RSI period
            
        Returns:
            RSI value or None if insufficient data
        """
        if len(data) < period + 1:
            return None
        
        closes = pd.Series(data['close'].values)
        rsi_series = ta.momentum.RSIIndicator(closes, window=period).rsi()
        return float(rsi_series.iloc[-1])
    
    def calculate_macd(self, data: pd.DataFrame, fast: int = 12, slow: int = 26, 
                      signal: int = 9) -> Dict[str, Optional[float]]:
        """Calculate MACD indicators.
        
        Args:
            data: Historical data DataFrame
            fast: Fast EMA period
            slow: Slow EMA period
            signal: Signal line period
            
        Returns:
            Dictionary with MACD line, signal line, and histogram
        """
        required_periods = slow + signal
        if len(data) < required_periods:
            return {'macd': None, 'macd_signal': None, 'macd_histogram': None}
        
        closes = pd.Series(data['close'].values)
        macd_indicator = ta.trend.MACD(closes, window_slow=slow, window_fast=fast, window_sign=signal)
        
        return {
            'macd': float(macd_indicator.macd().iloc[-1]),
            'macd_signal': float(macd_indicator.macd_signal().iloc[-1]),
            'macd_histogram': float(macd_indicator.macd_diff().iloc[-1])
        }
    
    def calculate_bollinger_bands(self, data: pd.DataFrame, period: int = 20, 
                                 std_dev: float = 2.0) -> Dict[str, Optional[float]]:
        """Calculate Bollinger Bands.
        
        Args:
            data: Historical data DataFrame
            period: Moving average period
            std_dev: Standard deviation multiplier
            
        Returns:
            Dictionary with upper, middle, and lower bands
        """
        if len(data) < period:
            return {'bb_upper': None, 'bb_middle': None, 'bb_lower': None}
        
        closes = pd.Series(data['close'].values)
        bb_indicator = ta.volatility.BollingerBands(closes, window=period, window_dev=std_dev)
        
        return {
            'bb_upper': float(bb_indicator.bollinger_hband().iloc[-1]),
            'bb_middle': float(bb_indicator.bollinger_mavg().iloc[-1]),
            'bb_lower': float(bb_indicator.bollinger_lband().iloc[-1])
        }
    
    def calculate_stochastic(self, data: pd.DataFrame, k_period: int = 14, 
                           d_period: int = 3) -> Dict[str, Optional[float]]:
        """Calculate Stochastic Oscillator.
        
        Args:
            data: Historical data DataFrame
            k_period: %K period
            d_period: %D period
            
        Returns:
            Dictionary with %K and %D values
        """
        if len(data) < k_period + d_period:
            return {'stoch_k': None, 'stoch_d': None}
        
        highs = pd.Series(data['high'].values)
        lows = pd.Series(data['low'].values) 
        closes = pd.Series(data['close'].values)
        
        stoch_indicator = ta.momentum.StochasticOscillator(
            high=highs, low=lows, close=closes, 
            window=k_period, smooth_window=d_period
        )
        
        return {
            'stoch_k': float(stoch_indicator.stoch().iloc[-1]),
            'stoch_d': float(stoch_indicator.stoch_signal().iloc[-1])
        }
    
    def calculate_atr(self, data: pd.DataFrame, period: int = 14) -> Optional[float]:
        """Calculate Average True Range.
        
        Args:
            data: Historical data DataFrame
            period: ATR period
            
        Returns:
            ATR value or None if insufficient data
        """
        if len(data) < period + 1:
            return None
        
        highs = pd.Series(data['high'].values)
        lows = pd.Series(data['low'].values)
        closes = pd.Series(data['close'].values)
        
        atr_indicator = ta.volatility.AverageTrueRange(
            high=highs, low=lows, close=closes, window=period
        )
        
        return float(atr_indicator.average_true_range().iloc[-1])


class PriceActionCalculator(TimeAwareCalculator):
    """Calculator for price action-based features."""
    
    def calculate_returns(self, data: pd.DataFrame, periods: List[int]) -> Dict[str, Optional[float]]:
        """Calculate price returns for different periods.
        
        Args:
            data: Historical data DataFrame
            periods: List of periods to calculate returns for
            
        Returns:
            Dictionary with return values for each period
        """
        if len(data) < max(periods) + 1:
            return {f'returns_{p}': None for p in periods}
        
        closes = data['close'].values
        current_price = closes[-1]
        
        returns = {}
        for period in periods:
            if len(closes) >= period + 1:
                past_price = closes[-(period + 1)]
                ret = (current_price - past_price) / past_price
                returns[f'returns_{period}'] = float(ret)
            else:
                returns[f'returns_{period}'] = None
        
        return returns
    
    def calculate_volatility(self, data: pd.DataFrame, periods: List[int]) -> Dict[str, Optional[float]]:
        """Calculate price volatility for different periods.
        
        Args:
            data: Historical data DataFrame
            periods: List of periods to calculate volatility for
            
        Returns:
            Dictionary with volatility values for each period
        """
        volatilities = {}
        
        for period in periods:
            if len(data) < period + 1:
                volatilities[f'volatility_{period}'] = None
                continue
            
            # Calculate returns
            closes = data['close'].tail(period + 1).values
            returns = np.diff(closes) / closes[:-1]
            
            # Calculate volatility as standard deviation of returns
            vol = float(np.std(returns)) if len(returns) > 1 else 0.0
            volatilities[f'volatility_{period}'] = vol
        
        return volatilities
    
    def calculate_price_momentum(self, data: pd.DataFrame) -> Dict[str, Optional[float]]:
        """Calculate price momentum indicators.
        
        Args:
            data: Historical data DataFrame
            
        Returns:
            Dictionary with momentum indicators
        """
        if len(data) < 10:
            return {'momentum_10': None, 'momentum_slope': None}
        
        closes = data['close'].tail(10).values
        
        # Simple momentum (current vs 10 periods ago)
        momentum_10 = (closes[-1] - closes[0]) / closes[0]
        
        # Price slope using linear regression
        x = np.arange(len(closes))
        slope, _ = np.polyfit(x, closes, 1)
        momentum_slope = slope / closes[-1]  # Normalize by current price
        
        return {
            'momentum_10': float(momentum_10),
            'momentum_slope': float(momentum_slope)
        }
    
    def calculate_support_resistance(self, data: pd.DataFrame, 
                                   lookback: int = 20) -> Dict[str, Optional[float]]:
        """Calculate support and resistance levels.
        
        Args:
            data: Historical data DataFrame
            lookback: Number of periods to look back
            
        Returns:
            Dictionary with support/resistance levels and distances
        """
        if len(data) < lookback:
            return {'support_level': None, 'resistance_level': None, 
                   'support_distance': None, 'resistance_distance': None}
        
        recent_data = data.tail(lookback)
        current_price = data['close'].iloc[-1]
        
        # Simple support/resistance based on recent highs and lows
        resistance_level = float(recent_data['high'].max())
        support_level = float(recent_data['low'].min())
        
        # Calculate distances as percentages
        resistance_distance = (resistance_level - current_price) / current_price
        support_distance = (current_price - support_level) / current_price
        
        return {
            'support_level': support_level,
            'resistance_level': resistance_level,
            'support_distance': float(support_distance),
            'resistance_distance': float(resistance_distance)
        }


class VolumeCalculator(TimeAwareCalculator):
    """Calculator for volume-based features."""
    
    def calculate_volume_indicators(self, data: pd.DataFrame) -> Dict[str, Optional[float]]:
        """Calculate volume-based indicators.
        
        Args:
            data: Historical data DataFrame
            
        Returns:
            Dictionary with volume indicators
        """
        if len(data) < 20:
            return {'volume_sma_20': None, 'volume_ratio': None, 'vwap': None}
        
        volumes = data['volume'].values
        
        # Volume SMA
        volume_sma_20 = float(np.mean(volumes[-20:]))
        
        # Volume ratio (current vs average)
        current_volume = volumes[-1]
        volume_ratio = current_volume / volume_sma_20 if volume_sma_20 > 0 else 0
        
        # Volume Weighted Average Price (VWAP)
        recent_data = data.tail(20)
        typical_prices = (recent_data['high'] + recent_data['low'] + recent_data['close']) / 3
        vwap = float(np.sum(typical_prices * recent_data['volume']) / np.sum(recent_data['volume']))
        
        return {
            'volume_sma_20': volume_sma_20,
            'volume_ratio': float(volume_ratio),
            'vwap': vwap
        }
    
    def calculate_obv(self, data: pd.DataFrame) -> Optional[float]:
        """Calculate On-Balance Volume.
        
        Args:
            data: Historical data DataFrame
            
        Returns:
            OBV value or None if insufficient data
        """
        if len(data) < 2:
            return None
        
        closes = pd.Series(data['close'].values)
        volumes = pd.Series(data['volume'].values)
        
        obv_indicator = ta.volume.OnBalanceVolumeIndicator(close=closes, volume=volumes)
        return float(obv_indicator.on_balance_volume().iloc[-1])


class FeatureEngineer:
    """Main feature engineering class with comprehensive calculations."""
    
    def __init__(self, symbol: str):
        """Initialize feature engineer for a symbol.
        
        Args:
            symbol: Trading pair symbol
        """
        self.symbol = symbol
        self.db_manager = get_database_manager()
        
        # Initialize calculators
        self.tech_calc = TimeAwareCalculator(symbol)
        self.price_calc = PriceActionCalculator(symbol)
        self.volume_calc = VolumeCalculator(symbol)
        
        # Load configuration
        yaml_config = get_yaml_config()
        self.tech_config = yaml_config.get_technical_indicators()
        self.feature_config = yaml_config.get_feature_config()
    
    def calculate_all_features(self, timestamp: datetime, 
                             timeframe: str = '1h') -> Dict[str, Any]:
        """Calculate all features for a specific timestamp.
        
        CRITICAL: This method ensures strict time-awareness by only using
        data available before the specified timestamp.
        
        Args:
            timestamp: Calculation timestamp (exclusive upper bound)
            timeframe: Data timeframe
            
        Returns:
            Dictionary with all calculated features
        """
        # Get historical data (up to but not including timestamp)
        max_lookback = 200  # Maximum periods needed for any calculation
        data = self.tech_calc.get_historical_data(timestamp, max_lookback, timeframe)
        
        if data.empty:
            logger.warning(f"No historical data available for {self.symbol} before {timestamp}")
            return {}
        
        logger.debug(f"Calculating features for {self.symbol} at {timestamp} using {len(data)} data points")
        
        features = {}
        
        # Technical indicators
        features.update(self._calculate_technical_indicators(data))
        
        # Price action features
        features.update(self._calculate_price_action_features(data))
        
        # Volume features
        features.update(self._calculate_volume_features(data))
        
        # Market microstructure features
        features.update(self._calculate_microstructure_features(data))
        
        # Filter out None values
        features = {k: v for k, v in features.items() if v is not None}
        
        logger.debug(f"Calculated {len(features)} features for {self.symbol}")
        
        return features
    
    def _calculate_technical_indicators(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Calculate technical indicators."""
        features = {}
        
        # Simple Moving Averages
        for period in self.tech_config.sma_periods:
            sma_value = self.tech_calc.calculate_sma(data, period)
            if sma_value is not None:
                features[f'sma_{period}'] = sma_value
        
        # Exponential Moving Averages
        for period in self.tech_config.ema_periods:
            ema_value = self.tech_calc.calculate_ema(data, period)
            if ema_value is not None:
                features[f'ema_{period}'] = ema_value
        
        # RSI
        rsi_value = self.tech_calc.calculate_rsi(data, self.tech_config.rsi_period)
        if rsi_value is not None:
            features['rsi'] = rsi_value
        
        # MACD
        macd_values = self.tech_calc.calculate_macd(
            data,
            fast=self.tech_config.macd_params['fast'],
            slow=self.tech_config.macd_params['slow'],
            signal=self.tech_config.macd_params['signal']
        )
        features.update(macd_values)
        
        # Bollinger Bands
        bb_values = self.tech_calc.calculate_bollinger_bands(
            data,
            period=self.tech_config.bollinger_bands['period'],
            std_dev=self.tech_config.bollinger_bands['std_dev']
        )
        features.update(bb_values)
        
        # Stochastic
        stoch_values = self.tech_calc.calculate_stochastic(
            data,
            k_period=self.tech_config.stochastic['k_period'],
            d_period=self.tech_config.stochastic['d_period']
        )
        features.update(stoch_values)
        
        # ATR
        atr_value = self.tech_calc.calculate_atr(data)
        if atr_value is not None:
            features['atr'] = atr_value
        
        return features
    
    def _calculate_price_action_features(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Calculate price action features."""
        features = {}
        
        # Returns for different periods
        return_periods = [1, 4, 24, 168]  # 1h, 4h, 1d, 1w (in hours)
        features.update(self.price_calc.calculate_returns(data, return_periods))
        
        # Volatility
        volatility_periods = [24, 168]  # 1d, 1w
        features.update(self.price_calc.calculate_volatility(data, volatility_periods))
        
        # Momentum indicators
        features.update(self.price_calc.calculate_price_momentum(data))
        
        # Support/Resistance
        features.update(self.price_calc.calculate_support_resistance(data))
        
        return features
    
    def _calculate_volume_features(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Calculate volume-based features."""
        features = {}
        
        # Volume indicators
        features.update(self.volume_calc.calculate_volume_indicators(data))
        
        # On-Balance Volume
        obv_value = self.volume_calc.calculate_obv(data)
        if obv_value is not None:
            features['obv'] = obv_value
        
        return features
    
    def _calculate_microstructure_features(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Calculate market microstructure features."""
        if data.empty:
            return {}
        
        features = {}
        
        # High-Low spread
        recent_data = data.tail(10)
        if not recent_data.empty:
            avg_hl_spread = ((recent_data['high'] - recent_data['low']) / recent_data['close']).mean()
            features['avg_hl_spread'] = float(avg_hl_spread)
        
        # Price efficiency (how much price deviates from trend)
        if len(data) >= 20:
            closes = data['close'].tail(20).values
            x = np.arange(len(closes))
            slope, intercept = np.polyfit(x, closes, 1)
            trend_line = slope * x + intercept
            
            # Calculate deviation from trend
            deviations = np.abs(closes - trend_line)
            avg_deviation = np.mean(deviations) / closes[-1]  # Normalize
            features['price_efficiency'] = float(avg_deviation)
        
        return features
    
    def store_features(self, timestamp: datetime, features: Dict[str, Any], 
                      timeframe: str = '1h', version: str = '1.0') -> int:
        """Store calculated features in database.
        
        Args:
            timestamp: Calculation timestamp
            features: Dictionary of feature values
            timeframe: Data timeframe used
            version: Feature calculation version
            
        Returns:
            Number of features stored
        """
        if not features:
            return 0
        
        stored_count = 0
        
        try:
            with db_session_scope() as session:
                for feature_name, feature_value in features.items():
                    # Determine feature type
                    feature_type = self._classify_feature_type(feature_name)
                    
                    # Check for existing feature
                    existing = session.query(Features).filter(
                        Features.timestamp == timestamp,
                        Features.symbol == self.symbol,
                        Features.feature_name == feature_name,
                        Features.feature_version == version
                    ).first()
                    
                    if existing:
                        # Update existing feature
                        existing.feature_value = float(feature_value)
                        existing.calculation_timestamp = datetime.now(timezone.utc)
                    else:
                        # Create new feature record
                        feature_record = Features(
                            timestamp=timestamp,
                            symbol=self.symbol,
                            feature_name=feature_name,
                            feature_value=float(feature_value),
                            calculation_timestamp=datetime.now(timezone.utc),
                            lookback_period=self._get_feature_lookback(feature_name),
                            feature_type=feature_type,
                            feature_version=version,
                            calculation_method=f'feature_engineer_v{version}'
                        )
                        session.add(feature_record)
                    
                    stored_count += 1
                
                session.commit()
                
        except Exception as e:
            logger.error(f"Failed to store features for {self.symbol}: {e}")
            return 0
        
        return stored_count
    
    def _classify_feature_type(self, feature_name: str) -> str:
        """Classify feature by type based on name."""
        if any(tech in feature_name for tech in ['sma', 'ema', 'rsi', 'macd', 'bb_', 'stoch', 'atr']):
            return 'technical'
        elif any(price in feature_name for price in ['returns', 'volatility', 'momentum']):
            return 'price_action'
        elif any(vol in feature_name for vol in ['volume', 'obv', 'vwap']):
            return 'volume'
        else:
            return 'other'
    
    def _get_feature_lookback(self, feature_name: str) -> int:
        """Get lookback period for a feature."""
        # Extract period from feature name if possible
        import re
        
        # Look for numbers in feature name
        numbers = re.findall(r'\d+', feature_name)
        if numbers:
            return int(numbers[-1])  # Use the last number found
        
        # Default lookback periods for different feature types
        defaults = {
            'rsi': 14,
            'macd': 26,
            'atr': 14,
            'momentum': 10,
            'volatility': 24,
            'volume': 20
        }
        
        for key, period in defaults.items():
            if key in feature_name:
                return period
        
        return 20  # Default lookback


class FeaturePipeline:
    """Feature engineering pipeline for processing multiple symbols and timeframes."""
    
    def __init__(self, symbols: Optional[List[str]] = None):
        """Initialize feature pipeline.
        
        Args:
            symbols: List of symbols to process (None for all configured)
        """
        self.db_manager = get_database_manager()
        
        # Get symbols from config if not provided
        if symbols is None:
            yaml_config = get_yaml_config()
            self.symbols = yaml_config.get_trading_pairs()
        else:
            self.symbols = symbols
        
        # Create engineers for each symbol
        self.engineers = {symbol: FeatureEngineer(symbol) for symbol in self.symbols}
    
    def process_recent_data(self, hours_back: int = 24) -> Dict[str, int]:
        """Process features for recent data across all symbols.
        
        Args:
            hours_back: How many hours back to process
            
        Returns:
            Dictionary with processing results per symbol
        """
        end_time = datetime.now(timezone.utc)
        start_time = end_time - timedelta(hours=hours_back)
        
        results = {}
        
        for symbol in self.symbols:
            try:
                count = self._process_symbol_timerange(symbol, start_time, end_time)
                results[symbol] = count
                logger.info(f"Processed {count} feature sets for {symbol}")
                
            except Exception as e:
                logger.error(f"Failed to process features for {symbol}: {e}")
                results[symbol] = 0
        
        return results
    
    def _process_symbol_timerange(self, symbol: str, start_time: datetime, 
                                 end_time: datetime) -> int:
        """Process features for a symbol within a time range.
        
        Args:
            symbol: Trading pair symbol
            start_time: Start of processing range
            end_time: End of processing range
            
        Returns:
            Number of feature sets processed
        """
        engineer = self.engineers[symbol]
        processed_count = 0
        
        # Get available data timestamps
        with db_session_scope() as session:
            candles = session.query(OHLCVData).filter(
                OHLCVData.symbol == symbol,
                OHLCVData.timestamp >= start_time,
                OHLCVData.timestamp <= end_time
            ).order_by(OHLCVData.timestamp.asc()).all()
        
        for candle in candles:
            # Check if features already exist for this timestamp
            with db_session_scope() as session:
                existing_features = session.query(Features).filter(
                    Features.symbol == symbol,
                    Features.timestamp == candle.timestamp
                ).count()
            
            if existing_features > 0:
                continue  # Skip if features already calculated
            
            # Calculate features for this timestamp
            features = engineer.calculate_all_features(candle.timestamp)
            
            if features:
                # Store features
                stored_count = engineer.store_features(candle.timestamp, features)
                if stored_count > 0:
                    processed_count += 1
        
        return processed_count
    
    def get_processing_stats(self) -> Dict[str, Any]:
        """Get feature processing statistics."""
        stats = {
            'symbols_configured': len(self.symbols),
            'total_features_in_db': 0,
            'features_by_symbol': {},
            'feature_types': {},
            'latest_features_by_symbol': {}
        }
        
        try:
            with db_session_scope() as session:
                # Total features
                total_features = session.query(Features).count()
                stats['total_features_in_db'] = total_features
                
                # Features by symbol
                for symbol in self.symbols:
                    count = session.query(Features).filter(
                        Features.symbol == symbol
                    ).count()
                    stats['features_by_symbol'][symbol] = count
                    
                    # Latest feature timestamp
                    latest = session.query(Features).filter(
                        Features.symbol == symbol
                    ).order_by(Features.timestamp.desc()).first()
                    
                    if latest:
                        stats['latest_features_by_symbol'][symbol] = latest.timestamp.isoformat()
                
                # Feature types
                feature_types = session.query(
                    Features.feature_type,
                    session.query(Features).filter(
                        Features.feature_type == Features.feature_type
                    ).count()
                ).group_by(Features.feature_type).all()
                
                for feature_type, count in feature_types:
                    stats['feature_types'][feature_type] = count
                
        except Exception as e:
            logger.error(f"Failed to get processing stats: {e}")
            stats['error'] = str(e)
        
        return stats


# Utility functions

def calculate_features_for_symbol(symbol: str, hours_back: int = 24) -> int:
    """Calculate features for a single symbol."""
    engineer = FeatureEngineer(symbol)
    pipeline = FeaturePipeline([symbol])
    
    results = pipeline.process_recent_data(hours_back)
    return results.get(symbol, 0)


def run_feature_pipeline(hours_back: int = 24) -> Dict[str, int]:
    """Run feature engineering pipeline for all configured symbols."""
    pipeline = FeaturePipeline()
    return pipeline.process_recent_data(hours_back)