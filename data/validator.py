"""
Data validation utilities for CryptoML system.

This module provides comprehensive data validation to ensure data quality
and detect anomalies that could affect model training and trading decisions.
"""

import logging
from datetime import datetime, timezone, timedelta
from typing import List, Dict, Tuple, Optional, Any
import numpy as np
import pandas as pd
from dataclasses import dataclass

from database.database import get_database_manager, db_session_scope
from database.models import OHLCVData, SystemEvents
from config.yaml_config import get_yaml_config


logger = logging.getLogger(__name__)


@dataclass
class ValidationResult:
    """Result of data validation."""
    is_valid: bool
    errors: List[str]
    warnings: List[str]
    metrics: Dict[str, Any]


class OHLCVValidator:
    """Validator for OHLCV price data."""
    
    def __init__(self):
        """Initialize OHLCV validator with configuration."""
        yaml_config = get_yaml_config()
        self.config = yaml_config.get_data_validation_config()
        
        # Validation thresholds
        self.max_price_change_pct = self.config['price_checks']['max_price_change_pct']
        self.min_volume_threshold = self.config['price_checks']['min_volume_threshold']
        self.outlier_threshold = self.config['outlier_detection']['threshold']
        self.max_missing_pct = self.config['missing_data']['max_missing_pct']
    
    def validate_single_candle(self, candle: OHLCVData) -> ValidationResult:
        """Validate a single OHLCV candle.
        
        Args:
            candle: OHLCV candle to validate
            
        Returns:
            ValidationResult with validation outcome
        """
        errors = []
        warnings = []
        metrics = {}
        
        # Basic OHLC validation
        if candle.high < candle.low:
            errors.append("High price is less than low price")
        
        if candle.high < max(candle.open, candle.close):
            errors.append("High price is less than open/close price")
        
        if candle.low > min(candle.open, candle.close):
            errors.append("Low price is greater than open/close price")
        
        # Price sanity checks
        prices = [candle.open, candle.high, candle.low, candle.close]
        if any(price <= 0 for price in prices):
            errors.append("One or more prices are zero or negative")
        
        # Volume validation
        if candle.volume < 0:
            errors.append("Volume is negative")
        elif candle.volume < self.min_volume_threshold:
            warnings.append(f"Volume ({candle.volume}) below threshold ({self.min_volume_threshold})")
        
        # Price change validation
        if candle.open > 0:
            price_change_pct = abs(candle.close - candle.open) / candle.open
            metrics['price_change_pct'] = price_change_pct
            
            if price_change_pct > self.max_price_change_pct:
                warnings.append(f"Large price change: {price_change_pct:.2%}")
        
        # High-low spread validation
        if candle.low > 0:
            hl_spread_pct = (candle.high - candle.low) / candle.low
            metrics['hl_spread_pct'] = hl_spread_pct
            
            if hl_spread_pct > 0.2:  # More than 20% spread
                warnings.append(f"Large high-low spread: {hl_spread_pct:.2%}")
        
        return ValidationResult(
            is_valid=len(errors) == 0,
            errors=errors,
            warnings=warnings,
            metrics=metrics
        )
    
    def validate_candle_sequence(self, candles: List[OHLCVData]) -> ValidationResult:
        """Validate a sequence of OHLCV candles.
        
        Args:
            candles: List of OHLCV candles in chronological order
            
        Returns:
            ValidationResult with validation outcome
        """
        if not candles:
            return ValidationResult(False, ["Empty candle list"], [], {})
        
        errors = []
        warnings = []
        metrics = {}
        
        # Sort by timestamp to ensure chronological order
        candles_sorted = sorted(candles, key=lambda c: c.timestamp)
        
        # Check for gaps in data
        gaps = []
        for i in range(1, len(candles_sorted)):
            current = candles_sorted[i]
            previous = candles_sorted[i-1]
            
            expected_next = previous.timestamp + timedelta(hours=1)  # Assuming hourly data
            if current.timestamp > expected_next + timedelta(minutes=5):  # Allow 5min tolerance
                gap_hours = (current.timestamp - expected_next).total_seconds() / 3600
                gaps.append(f"Gap of {gap_hours:.1f} hours after {previous.timestamp}")
        
        if gaps:
            missing_pct = len(gaps) / len(candles_sorted)
            metrics['missing_data_pct'] = missing_pct
            
            if missing_pct > self.max_missing_pct:
                errors.append(f"Too many data gaps: {missing_pct:.1%} > {self.max_missing_pct:.1%}")
            else:
                warnings.extend(gaps[:5])  # Show first 5 gaps
                if len(gaps) > 5:
                    warnings.append(f"... and {len(gaps)-5} more gaps")
        
        # Check for duplicate timestamps
        timestamps = [c.timestamp for c in candles]
        unique_timestamps = set(timestamps)
        if len(timestamps) != len(unique_timestamps):
            duplicates = len(timestamps) - len(unique_timestamps)
            errors.append(f"Found {duplicates} duplicate timestamps")
        
        # Statistical outlier detection
        closes = [float(c.close) for c in candles_sorted]
        volumes = [float(c.volume) for c in candles_sorted]
        
        if len(closes) > 10:  # Need minimum data for outlier detection
            price_outliers = self._detect_outliers(closes)
            volume_outliers = self._detect_outliers(volumes)
            
            metrics['price_outliers'] = len(price_outliers)
            metrics['volume_outliers'] = len(volume_outliers)
            
            if price_outliers:
                outlier_pct = len(price_outliers) / len(closes)
                if outlier_pct > 0.05:  # More than 5% outliers
                    warnings.append(f"High number of price outliers: {outlier_pct:.1%}")
            
            if volume_outliers:
                outlier_pct = len(volume_outliers) / len(volumes)
                if outlier_pct > 0.1:  # More than 10% outliers
                    warnings.append(f"High number of volume outliers: {outlier_pct:.1%}")
        
        # Price continuity check
        price_jumps = []
        for i in range(1, len(candles_sorted)):
            prev_close = float(candles_sorted[i-1].close)
            curr_open = float(candles_sorted[i].open)
            
            if prev_close > 0:
                jump_pct = abs(curr_open - prev_close) / prev_close
                if jump_pct > 0.1:  # More than 10% gap
                    price_jumps.append((candles_sorted[i].timestamp, jump_pct))
        
        if price_jumps:
            metrics['price_jumps'] = len(price_jumps)
            warnings.append(f"Found {len(price_jumps)} significant price gaps")
        
        return ValidationResult(
            is_valid=len(errors) == 0,
            errors=errors,
            warnings=warnings,
            metrics=metrics
        )
    
    def _detect_outliers(self, data: List[float]) -> List[int]:
        """Detect outliers using IQR method.
        
        Args:
            data: List of numeric values
            
        Returns:
            List of indices of outliers
        """
        if len(data) < 4:
            return []
        
        data_array = np.array(data)
        
        if self.config['outlier_detection']['method'] == 'iqr':
            Q1 = np.percentile(data_array, 25)
            Q3 = np.percentile(data_array, 75)
            IQR = Q3 - Q1
            
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            outliers = []
            for i, value in enumerate(data_array):
                if value < lower_bound or value > upper_bound:
                    outliers.append(i)
            
            return outliers
            
        elif self.config['outlier_detection']['method'] == 'zscore':
            z_scores = np.abs((data_array - np.mean(data_array)) / np.std(data_array))
            threshold = self.outlier_threshold
            
            return [i for i, z in enumerate(z_scores) if z > threshold]
        
        return []


class DataQualityMonitor:
    """Monitor and track data quality metrics over time."""
    
    def __init__(self):
        """Initialize data quality monitor."""
        self.db_manager = get_database_manager()
        self.validator = OHLCVValidator()
    
    def run_quality_check(self, symbol: str, days: int = 7) -> Dict[str, Any]:
        """Run comprehensive data quality check for a symbol.
        
        Args:
            symbol: Trading pair symbol
            days: Number of days to check
            
        Returns:
            Quality report dictionary
        """
        logger.info(f"Running data quality check for {symbol} ({days} days)")
        
        # Get recent data
        end_time = datetime.now(timezone.utc)
        start_time = end_time - timedelta(days=days)
        
        with db_session_scope() as session:
            candles = session.query(OHLCVData).filter(
                OHLCVData.symbol == symbol,
                OHLCVData.timestamp >= start_time,
                OHLCVData.timestamp <= end_time
            ).order_by(OHLCVData.timestamp.asc()).all()
        
        if not candles:
            return {
                'symbol': symbol,
                'status': 'no_data',
                'message': 'No data found for the specified period',
                'candles_count': 0
            }
        
        # Validate sequence
        validation_result = self.validator.validate_candle_sequence(candles)
        
        # Additional quality metrics
        quality_metrics = self._calculate_quality_metrics(candles)
        
        # Combine results
        report = {
            'symbol': symbol,
            'period': f"{start_time.date()} to {end_time.date()}",
            'candles_count': len(candles),
            'is_valid': validation_result.is_valid,
            'errors': validation_result.errors,
            'warnings': validation_result.warnings,
            'validation_metrics': validation_result.metrics,
            'quality_metrics': quality_metrics,
            'overall_score': self._calculate_quality_score(validation_result, quality_metrics),
            'timestamp': datetime.now(timezone.utc).isoformat()
        }
        
        # Log quality event
        self._log_quality_event(symbol, report)
        
        return report
    
    def _calculate_quality_metrics(self, candles: List[OHLCVData]) -> Dict[str, Any]:
        """Calculate additional quality metrics for candles.
        
        Args:
            candles: List of OHLCV candles
            
        Returns:
            Quality metrics dictionary
        """
        if not candles:
            return {}
        
        # Convert to arrays for calculations
        closes = np.array([float(c.close) for c in candles])
        volumes = np.array([float(c.volume) for c in candles])
        timestamps = [c.timestamp for c in candles]
        
        # Time series completeness
        expected_intervals = (timestamps[-1] - timestamps[0]).total_seconds() / 3600  # Hourly
        actual_intervals = len(candles)
        completeness = actual_intervals / max(1, expected_intervals)
        
        # Price stability metrics
        returns = np.diff(closes) / closes[:-1]
        price_volatility = np.std(returns) if len(returns) > 1 else 0
        
        # Volume consistency
        volume_cv = np.std(volumes) / np.mean(volumes) if np.mean(volumes) > 0 else 0
        
        # Data freshness
        latest_data_age = (datetime.now(timezone.utc) - timestamps[-1]).total_seconds() / 3600
        
        return {
            'completeness': min(1.0, completeness),
            'price_volatility': float(price_volatility),
            'volume_coefficient_variation': float(volume_cv),
            'latest_data_age_hours': latest_data_age,
            'avg_volume': float(np.mean(volumes)),
            'price_range': {
                'min': float(np.min(closes)),
                'max': float(np.max(closes)),
                'avg': float(np.mean(closes))
            }
        }
    
    def _calculate_quality_score(self, validation_result: ValidationResult, 
                                quality_metrics: Dict[str, Any]) -> float:
        """Calculate overall quality score (0-100).
        
        Args:
            validation_result: Validation results
            quality_metrics: Quality metrics
            
        Returns:
            Quality score between 0 and 100
        """
        score = 100.0
        
        # Deduct for errors (major issues)
        score -= len(validation_result.errors) * 20
        
        # Deduct for warnings (minor issues)
        score -= len(validation_result.warnings) * 5
        
        # Adjust for completeness
        completeness = quality_metrics.get('completeness', 1.0)
        score *= completeness
        
        # Adjust for data freshness (penalize old data)
        data_age = quality_metrics.get('latest_data_age_hours', 0)
        if data_age > 24:  # Data older than 24 hours
            freshness_penalty = min(50, data_age - 24)  # Max 50 point penalty
            score -= freshness_penalty
        
        # Ensure score is in valid range
        return max(0.0, min(100.0, score))
    
    def _log_quality_event(self, symbol: str, report: Dict[str, Any]) -> None:
        """Log data quality event to system events."""
        try:
            severity = 'error' if not report['is_valid'] else 'warning' if report['warnings'] else 'info'
            
            message = f"Data quality check for {symbol}: score={report['overall_score']:.1f}"
            if report['errors']:
                message += f", {len(report['errors'])} errors"
            if report['warnings']:
                message += f", {len(report['warnings'])} warnings"
            
            with db_session_scope() as session:
                event = SystemEvents(
                    timestamp=datetime.now(timezone.utc),
                    event_type='data_quality',
                    event_source='data_validator',
                    event_message=message,
                    severity=severity,
                    symbol=symbol,
                    event_data=str(report)  # Convert to string for storage
                )
                session.add(event)
                
        except Exception as e:
            logger.error(f"Failed to log quality event: {e}")
    
    def run_full_quality_audit(self) -> Dict[str, Any]:
        """Run quality check for all configured symbols.
        
        Returns:
            Comprehensive quality audit report
        """
        from config.yaml_config import get_yaml_config
        
        yaml_config = get_yaml_config()
        symbols = yaml_config.get_trading_pairs()
        
        logger.info(f"Running full quality audit for {len(symbols)} symbols")
        
        reports = {}
        overall_stats = {
            'total_symbols': len(symbols),
            'healthy_symbols': 0,
            'warning_symbols': 0,
            'error_symbols': 0,
            'avg_quality_score': 0.0
        }
        
        scores = []
        
        for symbol in symbols:
            try:
                report = self.run_quality_check(symbol)
                reports[symbol] = report
                
                score = report['overall_score']
                scores.append(score)
                
                if report['is_valid'] and not report['warnings']:
                    overall_stats['healthy_symbols'] += 1
                elif report['is_valid']:
                    overall_stats['warning_symbols'] += 1
                else:
                    overall_stats['error_symbols'] += 1
                    
            except Exception as e:
                logger.error(f"Quality check failed for {symbol}: {e}")
                reports[symbol] = {'error': str(e), 'overall_score': 0.0}
                overall_stats['error_symbols'] += 1
                scores.append(0.0)
        
        overall_stats['avg_quality_score'] = np.mean(scores) if scores else 0.0
        
        return {
            'audit_timestamp': datetime.now(timezone.utc).isoformat(),
            'overall_stats': overall_stats,
            'symbol_reports': reports
        }


# Utility functions

def validate_symbol_data(symbol: str, days: int = 7) -> Dict[str, Any]:
    """Validate data for a specific symbol."""
    monitor = DataQualityMonitor()
    return monitor.run_quality_check(symbol, days)


def run_data_audit() -> Dict[str, Any]:
    """Run comprehensive data quality audit."""
    monitor = DataQualityMonitor()
    return monitor.run_full_quality_audit()


def fix_data_gaps(symbol: str, max_gap_hours: int = 24) -> int:
    """Attempt to fix data gaps by re-collecting missing data.
    
    Args:
        symbol: Trading pair symbol
        max_gap_hours: Maximum gap size to attempt to fix
        
    Returns:
        Number of gaps fixed
    """
    # This would trigger re-collection for missing periods
    # Implementation would depend on the data collection system
    logger.info(f"Gap fixing for {symbol} not yet implemented")
    return 0