"""
Configuration management for CryptoML trading system.

This module provides a centralized configuration system that loads settings
from environment variables, with sensible defaults and validation.
"""

import os
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
from dotenv import load_dotenv
import yaml


@dataclass
class DatabaseConfig:
    """Database configuration settings."""
    url: str
    echo: bool = False
    
    
@dataclass 
class CoinbaseConfig:
    """Coinbase API configuration settings."""
    api_key: str
    api_secret: str
    sandbox: bool = True  # Use sandbox for testing
    

@dataclass
class TradingConfig:
    """Trading strategy and risk management settings."""
    paper_trading: bool = True
    default_trading_pair: str = "BTC-USD"
    max_position_size_pct: float = 0.05
    stop_loss_pct: float = 0.02
    daily_loss_limit_pct: float = 0.10
    min_ensemble_confidence: float = 0.70
    max_trades_per_day: int = 10
    max_open_positions: int = 3
    portfolio_value: float = 10000.0


@dataclass
class ModelConfig:
    """Machine learning model configuration."""
    retrain_hours: int = 24
    feature_lookback_days: int = 30
    prediction_horizon_hours: int = 1
    ensemble_voting_strategy: str = "moderate"  # conservative, moderate, aggressive
    save_path: str = "models/saved/"
    lstm_model_path: str = "models/saved/lstm_model.h5"
    gru_model_path: str = "models/saved/gru_model.h5"
    lightgbm_model_path: str = "models/saved/lightgbm_model.joblib"


@dataclass
class DataConfig:
    """Data collection and processing configuration."""
    collection_interval_minutes: int = 1
    historical_data_days: int = 365
    api_rate_limit_per_second: int = 10
    technical_indicators_enabled: bool = True
    sentiment_analysis_enabled: bool = False


@dataclass
class FlaskConfig:
    """Flask web application configuration."""
    env: str = "development"
    secret_key: str = "dev_secret_key_change_in_production"
    host: str = "127.0.0.1"
    port: int = 5000
    debug: bool = True


@dataclass
class LoggingConfig:
    """Logging configuration settings."""
    level: str = "INFO"
    file_path: str = "logs/cryptoml.log"
    max_size_mb: int = 100
    backup_count: int = 5


@dataclass
class AlertConfig:
    """Alert and notification configuration."""
    enable_email_alerts: bool = False
    smtp_server: str = "smtp.gmail.com"
    smtp_port: int = 587
    email_user: str = ""
    email_password: str = ""
    alert_email_to: str = ""


@dataclass
class MonitoringConfig:
    """Performance monitoring configuration."""
    prometheus_enabled: bool = False
    prometheus_port: int = 8000
    websocket_heartbeat_interval: int = 30
    websocket_timeout: int = 60


class Config:
    """Main configuration class that loads and validates all settings."""
    
    def __init__(self, env_file: Optional[str] = None):
        """Initialize configuration from environment variables.
        
        Args:
            env_file: Optional path to .env file. If None, searches for .env in project root.
        """
        self.project_root = Path(__file__).parent.parent
        
        # Load environment variables
        if env_file is None:
            env_file = self.project_root / ".env"
        
        if env_file and Path(env_file).exists():
            load_dotenv(env_file)
        
        # Initialize all configuration sections
        self.database = self._load_database_config()
        self.coinbase = self._load_coinbase_config()
        self.trading = self._load_trading_config()
        self.model = self._load_model_config()
        self.data = self._load_data_config()
        self.flask = self._load_flask_config()
        self.logging = self._load_logging_config()
        self.alerts = self._load_alert_config()
        self.monitoring = self._load_monitoring_config()
        
        # Validate configuration
        self._validate_config()
    
    def _load_database_config(self) -> DatabaseConfig:
        """Load database configuration from environment variables."""
        return DatabaseConfig(
            url=os.getenv("DATABASE_URL", f"sqlite:///{self.project_root}/database/cryptoml.db"),
            echo=os.getenv("DATABASE_ECHO", "False").lower() == "true"
        )
    
    def _load_coinbase_config(self) -> CoinbaseConfig:
        """Load Coinbase API configuration from environment variables."""
        api_key = os.getenv("COINBASE_API_KEY")
        api_secret = os.getenv("COINBASE_API_SECRET")
        
        if not api_key or not api_secret:
            print("Warning: Coinbase API credentials not found in environment variables")
        
        return CoinbaseConfig(
            api_key=api_key or "",
            api_secret=api_secret or "",
            sandbox=os.getenv("COINBASE_SANDBOX", "true").lower() == "true"
        )
    
    def _load_trading_config(self) -> TradingConfig:
        """Load trading configuration from environment variables."""
        return TradingConfig(
            paper_trading=os.getenv("PAPER_TRADING", "True").lower() == "true",
            default_trading_pair=os.getenv("DEFAULT_TRADING_PAIR", "BTC-USD"),
            max_position_size_pct=float(os.getenv("MAX_POSITION_SIZE_PCT", "0.05")),
            stop_loss_pct=float(os.getenv("STOP_LOSS_PCT", "0.02")),
            daily_loss_limit_pct=float(os.getenv("DAILY_LOSS_LIMIT_PCT", "0.10")),
            min_ensemble_confidence=float(os.getenv("MIN_ENSEMBLE_CONFIDENCE", "0.70")),
            max_trades_per_day=int(os.getenv("MAX_TRADES_PER_DAY", "10")),
            max_open_positions=int(os.getenv("MAX_OPEN_POSITIONS", "3")),
            portfolio_value=float(os.getenv("PORTFOLIO_VALUE", "10000.0"))
        )
    
    def _load_model_config(self) -> ModelConfig:
        """Load ML model configuration from environment variables."""
        return ModelConfig(
            retrain_hours=int(os.getenv("MODEL_RETRAIN_HOURS", "24")),
            feature_lookback_days=int(os.getenv("FEATURE_LOOKBACK_DAYS", "30")),
            prediction_horizon_hours=int(os.getenv("PREDICTION_HORIZON_HOURS", "1")),
            ensemble_voting_strategy=os.getenv("ENSEMBLE_VOTING_STRATEGY", "moderate"),
            save_path=os.getenv("MODEL_SAVE_PATH", "models/saved/"),
            lstm_model_path=os.getenv("LSTM_MODEL_PATH", "models/saved/lstm_model.h5"),
            gru_model_path=os.getenv("GRU_MODEL_PATH", "models/saved/gru_model.h5"),
            lightgbm_model_path=os.getenv("LIGHTGBM_MODEL_PATH", "models/saved/lightgbm_model.joblib")
        )
    
    def _load_data_config(self) -> DataConfig:
        """Load data configuration from environment variables."""
        return DataConfig(
            collection_interval_minutes=int(os.getenv("DATA_COLLECTION_INTERVAL_MINUTES", "1")),
            historical_data_days=int(os.getenv("HISTORICAL_DATA_DAYS", "365")),
            api_rate_limit_per_second=int(os.getenv("API_RATE_LIMIT_PER_SECOND", "10")),
            technical_indicators_enabled=os.getenv("TECHNICAL_INDICATORS_ENABLED", "True").lower() == "true",
            sentiment_analysis_enabled=os.getenv("SENTIMENT_ANALYSIS_ENABLED", "False").lower() == "true"
        )
    
    def _load_flask_config(self) -> FlaskConfig:
        """Load Flask configuration from environment variables."""
        return FlaskConfig(
            env=os.getenv("FLASK_ENV", "development"),
            secret_key=os.getenv("FLASK_SECRET_KEY", "dev_secret_key_change_in_production"),
            host=os.getenv("FLASK_HOST", "127.0.0.1"),
            port=int(os.getenv("FLASK_PORT", "5000")),
            debug=os.getenv("FLASK_DEBUG", "True").lower() == "true"
        )
    
    def _load_logging_config(self) -> LoggingConfig:
        """Load logging configuration from environment variables."""
        return LoggingConfig(
            level=os.getenv("LOG_LEVEL", "INFO"),
            file_path=os.getenv("LOG_FILE_PATH", "logs/cryptoml.log"),
            max_size_mb=int(os.getenv("LOG_MAX_SIZE_MB", "100")),
            backup_count=int(os.getenv("LOG_BACKUP_COUNT", "5"))
        )
    
    def _load_alert_config(self) -> AlertConfig:
        """Load alert configuration from environment variables."""
        return AlertConfig(
            enable_email_alerts=os.getenv("ENABLE_EMAIL_ALERTS", "False").lower() == "true",
            smtp_server=os.getenv("EMAIL_SMTP_SERVER", "smtp.gmail.com"),
            smtp_port=int(os.getenv("EMAIL_SMTP_PORT", "587")),
            email_user=os.getenv("EMAIL_USER", ""),
            email_password=os.getenv("EMAIL_PASSWORD", ""),
            alert_email_to=os.getenv("ALERT_EMAIL_TO", "")
        )
    
    def _load_monitoring_config(self) -> MonitoringConfig:
        """Load monitoring configuration from environment variables."""
        return MonitoringConfig(
            prometheus_enabled=os.getenv("PROMETHEUS_ENABLED", "False").lower() == "true",
            prometheus_port=int(os.getenv("PROMETHEUS_PORT", "8000")),
            websocket_heartbeat_interval=int(os.getenv("WEBSOCKET_HEARTBEAT_INTERVAL", "30")),
            websocket_timeout=int(os.getenv("WEBSOCKET_TIMEOUT", "60"))
        )
    
    def _validate_config(self) -> None:
        """Validate configuration settings and raise errors for critical issues."""
        errors = []
        
        # Validate trading configuration
        if self.trading.max_position_size_pct <= 0 or self.trading.max_position_size_pct > 1:
            errors.append("MAX_POSITION_SIZE_PCT must be between 0 and 1")
        
        if self.trading.stop_loss_pct <= 0 or self.trading.stop_loss_pct > 1:
            errors.append("STOP_LOSS_PCT must be between 0 and 1")
        
        if self.trading.min_ensemble_confidence < 0 or self.trading.min_ensemble_confidence > 1:
            errors.append("MIN_ENSEMBLE_CONFIDENCE must be between 0 and 1")
        
        # Validate model configuration
        valid_strategies = ["conservative", "moderate", "aggressive"]
        if self.model.ensemble_voting_strategy not in valid_strategies:
            errors.append(f"ENSEMBLE_VOTING_STRATEGY must be one of: {valid_strategies}")
        
        # Validate Flask configuration
        if self.flask.env not in ["development", "testing", "production"]:
            errors.append("FLASK_ENV must be 'development', 'testing', or 'production'")
        
        if errors:
            raise ValueError(f"Configuration validation errors: {'; '.join(errors)}")
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary for serialization."""
        return {
            "database": self.database.__dict__,
            "coinbase": {**self.coinbase.__dict__, "api_secret": "***"},  # Hide secret
            "trading": self.trading.__dict__,
            "model": self.model.__dict__,
            "data": self.data.__dict__,
            "flask": {**self.flask.__dict__, "secret_key": "***"},  # Hide secret
            "logging": self.logging.__dict__,
            "alerts": {**self.alerts.__dict__, "email_password": "***"},  # Hide password
            "monitoring": self.monitoring.__dict__,
        }


# Global configuration instance
config = Config()


def get_config() -> Config:
    """Get the global configuration instance."""
    return config


def reload_config(env_file: Optional[str] = None) -> Config:
    """Reload configuration from environment variables."""
    global config
    config = Config(env_file)
    return config