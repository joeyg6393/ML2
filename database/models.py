"""
SQLAlchemy database models for CryptoML trading system.

This module defines the database schema using SQLAlchemy ORM models.
All models include proper indexing, relationships, and timestamps to prevent
look-ahead bias and ensure data integrity.
"""

from datetime import datetime, timezone
from sqlalchemy import (
    Column, Integer, String, Float, DateTime, Boolean, Text, 
    ForeignKey, Index, CheckConstraint, UniqueConstraint
)
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import relationship, Session
from sqlalchemy.sql import func
from typing import Dict, Any, List, Optional
import json

Base = declarative_base()


class TimestampMixin:
    """Mixin class for adding timestamp fields to models."""
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc), nullable=False)
    updated_at = Column(DateTime, default=lambda: datetime.now(timezone.utc), 
                       onupdate=lambda: datetime.now(timezone.utc), nullable=False)


class OHLCVData(Base, TimestampMixin):
    """
    OHLCV price data model.
    
    Stores historical and live price data with proper indexing for time-series queries.
    Includes data quality validation and prevents duplicate entries.
    """
    __tablename__ = 'ohlcv_data'
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(DateTime, nullable=False, index=True)
    symbol = Column(String(20), nullable=False, index=True)
    timeframe = Column(String(10), nullable=False, default='1m')  # 1m, 5m, 1h, 1d, etc.
    open = Column(Float, nullable=False)
    high = Column(Float, nullable=False) 
    low = Column(Float, nullable=False)
    close = Column(Float, nullable=False)
    volume = Column(Float, nullable=False)
    volume_usd = Column(Float)  # Volume in USD
    trades_count = Column(Integer)  # Number of trades in this candle
    
    # Data quality fields
    data_source = Column(String(50), nullable=False, default='coinbase')
    is_validated = Column(Boolean, default=False)
    validation_errors = Column(Text)  # JSON string of validation errors
    
    # Constraints
    __table_args__ = (
        UniqueConstraint('timestamp', 'symbol', 'timeframe', name='unique_ohlcv_entry'),
        CheckConstraint('high >= low', name='check_high_low'),
        CheckConstraint('high >= open', name='check_high_open'),
        CheckConstraint('high >= close', name='check_high_close'),
        CheckConstraint('low <= open', name='check_low_open'),
        CheckConstraint('low <= close', name='check_low_close'),
        CheckConstraint('volume >= 0', name='check_volume_positive'),
        Index('idx_symbol_timestamp', 'symbol', 'timestamp'),
        Index('idx_timestamp_symbol', 'timestamp', 'symbol'),
    )
    
    def __repr__(self):
        return f"<OHLCVData(symbol={self.symbol}, timestamp={self.timestamp}, close={self.close})>"
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            'id': self.id,
            'timestamp': self.timestamp.isoformat() if self.timestamp else None,
            'symbol': self.symbol,
            'timeframe': self.timeframe,
            'open': self.open,
            'high': self.high,
            'low': self.low,
            'close': self.close,
            'volume': self.volume,
            'volume_usd': self.volume_usd,
            'trades_count': self.trades_count,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }


class Features(Base, TimestampMixin):
    """
    Engineered features model.
    
    Stores calculated technical indicators and derived features with proper 
    time-aware calculation to prevent look-ahead bias.
    """
    __tablename__ = 'features'
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(DateTime, nullable=False, index=True)
    symbol = Column(String(20), nullable=False, index=True)
    feature_name = Column(String(100), nullable=False, index=True)
    feature_value = Column(Float)
    feature_metadata = Column(Text)  # JSON metadata about calculation
    
    # Time-aware calculation fields (critical for preventing look-ahead bias)
    calculation_timestamp = Column(DateTime, nullable=False)  # When feature was calculated
    lookback_period = Column(Integer)  # How many periods back this feature uses
    feature_type = Column(String(50))  # technical, price_action, volume, sentiment, etc.
    
    # Data lineage and versioning
    feature_version = Column(String(20), default='1.0')
    calculation_method = Column(String(100))  # Method used to calculate
    
    __table_args__ = (
        UniqueConstraint('timestamp', 'symbol', 'feature_name', 'feature_version', 
                        name='unique_feature_entry'),
        Index('idx_feature_lookup', 'symbol', 'feature_name', 'timestamp'),
        Index('idx_feature_type', 'feature_type', 'timestamp'),
    )
    
    def __repr__(self):
        return f"<Features(symbol={self.symbol}, feature={self.feature_name}, value={self.feature_value})>"


class Trades(Base, TimestampMixin):
    """
    Trade execution records model.
    
    Stores all trade executions with P&L tracking and proper audit trail.
    Supports both live trading and backtesting scenarios.
    """
    __tablename__ = 'trades'
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    trade_id = Column(String(100), unique=True, nullable=False, index=True)
    
    # Trade details
    timestamp = Column(DateTime, nullable=False, index=True)
    symbol = Column(String(20), nullable=False, index=True)
    side = Column(String(10), nullable=False)  # 'buy' or 'sell'
    quantity = Column(Float, nullable=False)
    price = Column(Float, nullable=False)
    total_value = Column(Float, nullable=False)  # quantity * price
    
    # Fees and costs
    fees = Column(Float, default=0.0)
    slippage = Column(Float, default=0.0)
    
    # Trade metadata
    trade_type = Column(String(20), nullable=False)  # 'live', 'backtest', 'paper'
    strategy_name = Column(String(100))
    model_predictions = Column(Text)  # JSON of model predictions that led to trade
    confidence_score = Column(Float)  # Ensemble confidence score
    
    # Order details
    order_type = Column(String(20), default='market')  # market, limit, stop
    order_id = Column(String(100))  # External order ID from exchange
    fill_type = Column(String(20), default='full')  # full, partial
    
    # Portfolio impact
    portfolio_value_before = Column(Float)
    portfolio_value_after = Column(Float)
    position_size_before = Column(Float, default=0.0)
    position_size_after = Column(Float)
    
    __table_args__ = (
        CheckConstraint("side IN ('buy', 'sell')", name='check_trade_side'),
        CheckConstraint("trade_type IN ('live', 'backtest', 'paper')", name='check_trade_type'),
        CheckConstraint('quantity > 0', name='check_quantity_positive'),
        CheckConstraint('price > 0', name='check_price_positive'),
        Index('idx_trades_symbol_timestamp', 'symbol', 'timestamp'),
        Index('idx_trades_strategy', 'strategy_name', 'timestamp'),
    )
    
    def __repr__(self):
        return f"<Trades(symbol={self.symbol}, side={self.side}, quantity={self.quantity}, price={self.price})>"
    
    def calculate_pnl(self, current_price: float) -> float:
        """Calculate unrealized P&L for this trade."""
        if self.side == 'buy':
            return (current_price - self.price) * self.quantity - self.fees
        else:  # sell
            return (self.price - current_price) * self.quantity - self.fees


class Positions(Base, TimestampMixin):
    """
    Current portfolio positions model.
    
    Tracks open positions with real-time P&L calculation and risk metrics.
    """
    __tablename__ = 'positions'
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    symbol = Column(String(20), nullable=False, unique=True, index=True)
    
    # Position details
    quantity = Column(Float, nullable=False, default=0.0)
    average_price = Column(Float, nullable=False, default=0.0)
    current_price = Column(Float)
    
    # P&L tracking
    realized_pnl = Column(Float, default=0.0)
    unrealized_pnl = Column(Float, default=0.0)
    total_fees_paid = Column(Float, default=0.0)
    
    # Risk metrics
    max_profit = Column(Float, default=0.0)  # Highest unrealized profit
    max_loss = Column(Float, default=0.0)   # Largest unrealized loss
    entry_timestamp = Column(DateTime)
    last_update_timestamp = Column(DateTime)
    
    # Position metadata
    strategy_name = Column(String(100))
    stop_loss_price = Column(Float)
    take_profit_price = Column(Float)
    
    __table_args__ = (
        Index('idx_positions_symbol', 'symbol'),
    )
    
    def __repr__(self):
        return f"<Positions(symbol={self.symbol}, quantity={self.quantity}, avg_price={self.average_price})>"
    
    def update_pnl(self, current_price: float) -> None:
        """Update unrealized P&L based on current price."""
        if self.quantity != 0:
            self.current_price = current_price
            self.unrealized_pnl = (current_price - self.average_price) * self.quantity
            self.max_profit = max(self.max_profit, self.unrealized_pnl)
            self.max_loss = min(self.max_loss, self.unrealized_pnl)
            self.last_update_timestamp = datetime.now(timezone.utc)


class TradeTransaction(Base, TimestampMixin):
    """
    Trade transaction records for live trading engine.
    """
    __tablename__ = 'trade_transactions'
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    symbol = Column(String(20), nullable=False, index=True)
    timestamp = Column(DateTime, nullable=False, index=True)
    
    # Trade details
    side = Column(String(10), nullable=False)  # 'buy' or 'sell'
    size = Column(Float, nullable=False)
    price = Column(Float, nullable=False)
    value = Column(Float, nullable=False)  # size * price
    
    # Order information
    order_id = Column(String(100))
    order_type = Column(String(20), default='market')
    
    # Strategy information
    strategy = Column(String(50))
    confidence = Column(Float)
    prediction = Column(Float)
    
    # Fees and costs
    fee = Column(Float, default=0.0)
    slippage = Column(Float, default=0.0)
    
    # Trade classification
    is_paper_trade = Column(Boolean, default=False)
    trade_reason = Column(String(100))
    
    __table_args__ = (
        Index('idx_trade_symbol_timestamp', 'symbol', 'timestamp'),
        Index('idx_trade_side', 'side'),
        Index('idx_trade_strategy', 'strategy'),
    )


class RiskMetrics(Base, TimestampMixin):
    """
    Risk management metrics for live trading.
    """
    __tablename__ = 'risk_metrics'
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(DateTime, nullable=False, index=True)
    
    # Portfolio metrics
    portfolio_value = Column(Float, nullable=False)
    daily_pnl = Column(Float, nullable=False)
    total_pnl = Column(Float, nullable=False)
    
    # Risk metrics
    max_drawdown = Column(Float, nullable=False)
    current_drawdown = Column(Float, nullable=False)
    sharpe_ratio = Column(Float)
    volatility = Column(Float)
    
    # Position metrics
    positions_count = Column(Integer, default=0)
    total_exposure = Column(Float, default=0.0)
    largest_position = Column(Float, default=0.0)
    
    # Risk limits status
    daily_loss_limit_hit = Column(Boolean, default=False)
    max_drawdown_limit_hit = Column(Boolean, default=False)
    position_limit_hit = Column(Boolean, default=False)
    
    __table_args__ = (
        Index('idx_risk_timestamp', 'timestamp'),
    )


class ModelPerformance(Base, TimestampMixin):
    """
    Model performance tracking model.
    
    Stores performance metrics for individual models and ensemble combinations
    with proper time-series tracking for performance analysis.
    """
    __tablename__ = 'model_performance'
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    model_name = Column(String(100), nullable=False, index=True)
    timestamp = Column(DateTime, nullable=False, index=True)
    
    # Performance metrics
    metric_name = Column(String(50), nullable=False)  # accuracy, precision, recall, f1, sharpe, etc.
    metric_value = Column(Float, nullable=False)
    dataset_type = Column(String(20), nullable=False)  # train, validation, test, live
    
    # Model metadata
    model_version = Column(String(20))
    hyperparameters = Column(Text)  # JSON of hyperparameters used
    feature_count = Column(Integer)
    training_samples = Column(Integer)
    
    # Performance context
    symbol = Column(String(20))  # If metric is symbol-specific
    timeframe = Column(String(10))  # If metric is timeframe-specific
    evaluation_period_start = Column(DateTime)
    evaluation_period_end = Column(DateTime)
    
    __table_args__ = (
        CheckConstraint("dataset_type IN ('train', 'validation', 'test', 'live')", 
                       name='check_dataset_type'),
        Index('idx_model_perf_lookup', 'model_name', 'metric_name', 'timestamp'),
        Index('idx_model_perf_type', 'dataset_type', 'timestamp'),
    )
    
    def __repr__(self):
        return f"<ModelPerformance(model={self.model_name}, metric={self.metric_name}, value={self.metric_value})>"


class Predictions(Base, TimestampMixin):
    """
    Model predictions model.
    
    Stores individual model predictions and ensemble results with confidence scores.
    Critical for backtesting validation and live trading decisions.
    """
    __tablename__ = 'predictions'
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    prediction_id = Column(String(100), unique=True, nullable=False, index=True)
    
    # Prediction details
    timestamp = Column(DateTime, nullable=False, index=True)  # When prediction was made
    symbol = Column(String(20), nullable=False, index=True)
    target_timestamp = Column(DateTime, nullable=False)  # When prediction is for
    
    # Individual model predictions
    lstm_prediction = Column(Float)
    lstm_confidence = Column(Float)
    gru_prediction = Column(Float) 
    gru_confidence = Column(Float)
    lightgbm_prediction = Column(Float)
    lightgbm_confidence = Column(Float)
    
    # Ensemble results
    ensemble_prediction = Column(Float, nullable=False)
    ensemble_confidence = Column(Float, nullable=False)
    ensemble_strategy = Column(String(20))  # conservative, moderate, aggressive
    models_in_agreement = Column(Integer)  # How many models agreed
    
    # Prediction metadata
    feature_version = Column(String(20))
    model_versions = Column(Text)  # JSON of model versions used
    prediction_horizon_hours = Column(Integer, default=1)
    
    # Validation (filled after target_timestamp passes)
    actual_value = Column(Float)  # Actual price at target_timestamp
    prediction_error = Column(Float)  # prediction - actual
    absolute_error = Column(Float)  # abs(prediction_error)
    is_correct_direction = Column(Boolean)  # Did we predict direction correctly
    
    __table_args__ = (
        Index('idx_predictions_symbol_timestamp', 'symbol', 'timestamp'),
        Index('idx_predictions_target', 'symbol', 'target_timestamp'),
        Index('idx_predictions_validation', 'symbol', 'target_timestamp', 'actual_value'),
    )
    
    def __repr__(self):
        return f"<Predictions(symbol={self.symbol}, ensemble={self.ensemble_prediction}, confidence={self.ensemble_confidence})>"
    
    def validate_prediction(self, actual_price: float) -> None:
        """Validate prediction against actual price."""
        self.actual_value = actual_price
        self.prediction_error = self.ensemble_prediction - actual_price
        self.absolute_error = abs(self.prediction_error)
        
        # Check if we predicted direction correctly (simplified)
        if self.ensemble_prediction > 0:  # Predicted price increase
            self.is_correct_direction = actual_price > 0
        else:  # Predicted price decrease
            self.is_correct_direction = actual_price <= 0


class SystemEvents(Base, TimestampMixin):
    """
    System events and logs model.
    
    Tracks important system events, errors, and operational metrics
    for monitoring and debugging.
    """
    __tablename__ = 'system_events'
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(DateTime, nullable=False, index=True)
    
    # Event details
    event_type = Column(String(50), nullable=False, index=True)  # error, warning, info, trade, model
    event_source = Column(String(100), nullable=False)  # module/component that generated event
    event_message = Column(Text, nullable=False)
    
    # Event metadata
    severity = Column(String(20), default='info')  # critical, error, warning, info, debug
    symbol = Column(String(20))  # If event is symbol-specific
    user_id = Column(String(100))  # If event is user-specific
    session_id = Column(String(100))  # Session identifier
    
    # Additional context
    event_data = Column(Text)  # JSON of additional event data
    stack_trace = Column(Text)  # Stack trace for errors
    resolution_status = Column(String(20), default='open')  # open, acknowledged, resolved
    
    __table_args__ = (
        CheckConstraint("severity IN ('critical', 'error', 'warning', 'info', 'debug')", 
                       name='check_event_severity'),
        Index('idx_events_type_timestamp', 'event_type', 'timestamp'),
        Index('idx_events_severity', 'severity', 'timestamp'),
    )
    
    def __repr__(self):
        return f"<SystemEvents(type={self.event_type}, severity={self.severity}, message={self.event_message[:50]})>"


class BacktestResults(Base, TimestampMixin):
    """
    Backtest results model.
    
    Stores comprehensive backtest results for strategy evaluation and comparison.
    """
    __tablename__ = 'backtest_results'
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    backtest_id = Column(String(100), unique=True, nullable=False, index=True)
    
    # Backtest configuration
    strategy_name = Column(String(100), nullable=False)
    symbol = Column(String(20), nullable=False)
    start_date = Column(DateTime, nullable=False)
    end_date = Column(DateTime, nullable=False)
    initial_capital = Column(Float, nullable=False)
    
    # Performance metrics
    total_return = Column(Float)
    annual_return = Column(Float) 
    sharpe_ratio = Column(Float)
    max_drawdown = Column(Float)
    volatility = Column(Float)
    total_trades = Column(Integer)
    winning_trades = Column(Integer)
    losing_trades = Column(Integer)
    win_rate = Column(Float)
    avg_win = Column(Float)
    avg_loss = Column(Float)
    profit_factor = Column(Float)
    
    # Additional metrics
    calmar_ratio = Column(Float)
    sortino_ratio = Column(Float)
    beta = Column(Float)
    alpha = Column(Float)
    
    # Backtest metadata
    model_versions = Column(Text)  # JSON of model versions used
    hyperparameters = Column(Text)  # JSON of strategy hyperparameters
    execution_time_seconds = Column(Float)
    
    __table_args__ = (
        Index('idx_backtest_strategy', 'strategy_name', 'symbol'),
        Index('idx_backtest_performance', 'sharpe_ratio', 'total_return'),
    )
    
    def __repr__(self):
        return f"<BacktestResults(strategy={self.strategy_name}, return={self.total_return}, sharpe={self.sharpe_ratio})>"


# Create all tables function
def create_tables(engine):
    """Create all database tables."""
    Base.metadata.create_all(engine)


# Utility functions for database operations
def get_latest_price(session: Session, symbol: str) -> Optional[float]:
    """Get the latest price for a symbol."""
    latest_data = session.query(OHLCVData).filter(
        OHLCVData.symbol == symbol
    ).order_by(OHLCVData.timestamp.desc()).first()
    
    return latest_data.close if latest_data else None


def get_symbol_data(session: Session, symbol: str, 
                   start_date: datetime, end_date: datetime,
                   timeframe: str = '1h') -> List[OHLCVData]:
    """Get historical data for a symbol within date range."""
    return session.query(OHLCVData).filter(
        OHLCVData.symbol == symbol,
        OHLCVData.timeframe == timeframe,
        OHLCVData.timestamp >= start_date,
        OHLCVData.timestamp <= end_date
    ).order_by(OHLCVData.timestamp.asc()).all()


def get_active_positions(session: Session) -> List[Positions]:
    """Get all active (non-zero) positions."""
    return session.query(Positions).filter(
        Positions.quantity != 0
    ).all()