"""
YAML configuration loader for CryptoML system.

This module provides utilities to load and access YAML-based configuration
that complements the environment variable-based settings.
"""

import yaml
from pathlib import Path
from typing import Dict, Any, Optional, List
from dataclasses import dataclass


@dataclass
class TechnicalIndicatorConfig:
    """Technical indicator configuration."""
    sma_periods: List[int]
    ema_periods: List[int] 
    rsi_period: int
    macd_params: Dict[str, int]
    bollinger_bands: Dict[str, int]
    stochastic: Dict[str, int]


@dataclass
class ModelHyperparameters:
    """Model hyperparameter configuration."""
    lstm: Dict[str, Any]
    gru: Dict[str, Any]
    lightgbm: Dict[str, Any]


@dataclass
class EnsembleStrategy:
    """Ensemble strategy configuration."""
    min_agreement: int
    weight_lstm: float
    weight_gru: float
    weight_lightgbm: float


@dataclass
class RiskManagementConfig:
    """Risk management configuration."""
    position_sizing: Dict[str, Any]
    stop_loss: Dict[str, Any]
    take_profit: Dict[str, Any]


@dataclass
class BacktestingConfig:
    """Backtesting configuration."""
    start_date: str
    end_date: str
    initial_capital: float
    transaction_costs: Dict[str, float]
    slippage: float
    walk_forward: Dict[str, int]


class YamlConfig:
    """YAML configuration loader and accessor."""
    
    def __init__(self, config_file: Optional[str] = None):
        """Initialize YAML configuration loader.
        
        Args:
            config_file: Path to YAML config file. If None, uses default.
        """
        self.project_root = Path(__file__).parent.parent
        
        if config_file is None:
            config_file = self.project_root / "config" / "config.yaml"
        
        self.config_file = Path(config_file)
        self._config_data = self._load_config()
    
    def _load_config(self) -> Dict[str, Any]:
        """Load configuration from YAML file."""
        if not self.config_file.exists():
            raise FileNotFoundError(f"Configuration file not found: {self.config_file}")
        
        try:
            with open(self.config_file, 'r', encoding='utf-8') as f:
                return yaml.safe_load(f)
        except yaml.YAMLError as e:
            raise ValueError(f"Error parsing YAML configuration: {e}")
    
    def get_trading_pairs(self) -> List[str]:
        """Get list of configured trading pairs."""
        return self._config_data.get("trading_pairs", ["BTC-USD"])
    
    def get_technical_indicators(self) -> TechnicalIndicatorConfig:
        """Get technical indicator configuration."""
        ti_config = self._config_data.get("technical_indicators", {})
        
        return TechnicalIndicatorConfig(
            sma_periods=ti_config.get("sma_periods", [5, 10, 20, 50, 200]),
            ema_periods=ti_config.get("ema_periods", [12, 26]),
            rsi_period=ti_config.get("rsi_period", 14),
            macd_params=ti_config.get("macd_params", {"fast": 12, "slow": 26, "signal": 9}),
            bollinger_bands=ti_config.get("bollinger_bands", {"period": 20, "std_dev": 2}),
            stochastic=ti_config.get("stochastic", {"k_period": 14, "d_period": 3})
        )
    
    def get_model_hyperparameters(self) -> ModelHyperparameters:
        """Get model hyperparameter configuration."""
        model_config = self._config_data.get("model_hyperparameters", {})
        
        return ModelHyperparameters(
            lstm=model_config.get("lstm", {
                "units": [50, 50],
                "dropout": 0.2,
                "epochs": 100,
                "batch_size": 32,
                "learning_rate": 0.001,
                "sequence_length": 60
            }),
            gru=model_config.get("gru", {
                "units": [50, 50],
                "dropout": 0.2,
                "epochs": 100,
                "batch_size": 32,
                "learning_rate": 0.001,
                "sequence_length": 60
            }),
            lightgbm=model_config.get("lightgbm", {
                "num_leaves": 31,
                "learning_rate": 0.05,
                "feature_fraction": 0.9,
                "bagging_fraction": 0.8,
                "bagging_freq": 5,
                "verbose": 0,
                "n_estimators": 100
            })
        )
    
    def get_ensemble_strategy(self, strategy_name: str) -> EnsembleStrategy:
        """Get ensemble strategy configuration.
        
        Args:
            strategy_name: Name of strategy (conservative, moderate, aggressive)
            
        Returns:
            EnsembleStrategy configuration
        """
        strategies = self._config_data.get("ensemble_strategies", {})
        strategy_config = strategies.get(strategy_name, strategies.get("moderate", {}))
        
        return EnsembleStrategy(
            min_agreement=strategy_config.get("min_agreement", 2),
            weight_lstm=strategy_config.get("weight_lstm", 0.4),
            weight_gru=strategy_config.get("weight_gru", 0.3),
            weight_lightgbm=strategy_config.get("weight_lightgbm", 0.3)
        )
    
    def get_feature_config(self) -> Dict[str, Any]:
        """Get feature engineering configuration."""
        return self._config_data.get("feature_engineering", {
            "price_features": ["open", "high", "low", "close", "volume"],
            "derived_features": ["returns_1h", "volatility_1d"],
            "scaling": {"method": "standard", "feature_range": [0, 1]}
        })
    
    def get_risk_management(self) -> RiskManagementConfig:
        """Get risk management configuration."""
        risk_config = self._config_data.get("risk_management", {})
        
        return RiskManagementConfig(
            position_sizing=risk_config.get("position_sizing", {
                "method": "kelly", "max_leverage": 1.0
            }),
            stop_loss=risk_config.get("stop_loss", {
                "type": "trailing", "atr_multiplier": 2.0
            }),
            take_profit=risk_config.get("take_profit", {
                "risk_reward_ratio": 3.0,
                "partial_profit_levels": [1.5, 2.0, 3.0],
                "partial_profit_percentages": [0.3, 0.3, 0.4]
            })
        )
    
    def get_backtesting_config(self) -> BacktestingConfig:
        """Get backtesting configuration."""
        bt_config = self._config_data.get("backtesting", {})
        
        return BacktestingConfig(
            start_date=bt_config.get("start_date", "2020-01-01"),
            end_date=bt_config.get("end_date", "2024-12-31"),
            initial_capital=bt_config.get("initial_capital", 10000.0),
            transaction_costs=bt_config.get("transaction_costs", {
                "maker_fee": 0.005, "taker_fee": 0.005
            }),
            slippage=bt_config.get("slippage", 0.001),
            walk_forward=bt_config.get("walk_forward", {
                "train_periods": 252, "test_periods": 63, "step_size": 21
            })
        )
    
    def get_data_validation_config(self) -> Dict[str, Any]:
        """Get data validation configuration."""
        return self._config_data.get("data_validation", {
            "price_checks": {"max_price_change_pct": 0.5, "min_volume_threshold": 1000},
            "outlier_detection": {"method": "iqr", "threshold": 3.0},
            "missing_data": {"max_missing_pct": 0.05, "fill_method": "forward"}
        })
    
    def get_web_interface_config(self) -> Dict[str, Any]:
        """Get web interface configuration."""
        return self._config_data.get("web_interface", {
            "theme": "dark",
            "refresh_interval_seconds": 5,
            "chart_settings": {
                "default_timeframe": "1h",
                "available_timeframes": ["1m", "5m", "15m", "1h", "4h", "1d"],
                "indicators_enabled": True
            }
        })
    
    def get_api_settings(self) -> Dict[str, Any]:
        """Get API rate limits and settings."""
        return self._config_data.get("api_settings", {
            "coinbase": {
                "max_requests_per_second": 10,
                "retry_attempts": 3,
                "retry_delay_seconds": 1,
                "timeout_seconds": 30
            }
        })
    
    def get(self, key: str, default: Any = None) -> Any:
        """Get any configuration value by key path.
        
        Args:
            key: Dot-separated key path (e.g., 'model_hyperparameters.lstm.units')
            default: Default value if key not found
            
        Returns:
            Configuration value
        """
        keys = key.split('.')
        value = self._config_data
        
        try:
            for k in keys:
                value = value[k]
            return value
        except (KeyError, TypeError):
            return default
    
    def reload(self) -> None:
        """Reload configuration from file."""
        self._config_data = self._load_config()


# Global YAML configuration instance
yaml_config = YamlConfig()


def get_yaml_config() -> YamlConfig:
    """Get the global YAML configuration instance."""
    return yaml_config


def reload_yaml_config() -> YamlConfig:
    """Reload YAML configuration from file."""
    global yaml_config
    yaml_config = YamlConfig()
    return yaml_config