# CryptoML - Cryptocurrency Trading Machine Learning System

## 🎯 Project Overview
A comprehensive cryptocurrency trading system using machine learning ensemble methods with strict look-ahead bias prevention, Coinbase API integration, and a Flask-based web interface for monitoring and control.

## 📋 Master Task Tracking
**IMPORTANT:** The `tasklist.md` file serves as the master task list for this project. It should be updated with every significant development milestone and serves as the single source of truth for project progress. All completed tasks, in-progress work, and future enhancements are tracked there.

- **Current Status:** 16/18 core tasks completed (89%)
- **Active Focus:** Unit testing framework implementation
- **Next Priority:** Performance monitoring and alerting system

Please refer to `tasklist.md` for the complete, up-to-date task status and progress tracking.

## 🏗️ Architecture & System Design

### Core Components
```
├── data/              # Data pipeline and storage
│   ├── raw/          # Raw market data from Coinbase API
│   ├── processed/    # Cleaned and preprocessed data
│   └── features/     # Engineered features for ML models
├── models/           # Machine learning models and ensemble
│   ├── ensemble/     # Voting-based ensemble system
│   ├── lstm/         # LSTM model implementation
│   ├── gru/          # GRU model implementation
│   ├── lightgbm/     # LightGBM model implementation
│   └── utils/        # Model utilities and helpers
├── trading/          # Trading engine and strategies
│   ├── backtesting/  # Event-driven backtesting framework
│   ├── live/         # Live trading engine
│   └── risk_management/ # Risk management and position sizing
├── web/              # Flask web application
│   ├── templates/    # HTML templates
│   ├── static/       # CSS, JS, and assets
│   └── routes/       # API routes and endpoints
├── config/           # Configuration management
├── database/         # SQLite database files
├── logs/             # Application logs
├── tests/            # Unit and integration tests
└── utils/            # Shared utilities
```

## 🔬 Machine Learning Best Practices

### Ensemble Method Strategy
Based on 2024-2025 research, our ensemble approach uses:

**Primary Models:**
- **LSTM**: Long Short-Term Memory for sequential pattern recognition
- **GRU**: Gated Recurrent Unit for efficient sequence modeling
- **LightGBM**: Gradient boosting for feature-based predictions

**Ensemble Voting Strategy:**
- **Conservative**: Require 3/3 model agreement (highest precision)
- **Moderate**: Require 2/3 model agreement (balanced precision/recall)
- **Aggressive**: Use weighted average of predictions

**Performance Targets** (based on research):
- Target Sharpe Ratio: >3.0 (research shows LSTM/GRU ensembles achieving 3.23)
- Target Annual Return: >10% after transaction costs
- Maximum Drawdown: <15%

### Look-Ahead Bias Prevention (CRITICAL)

**Training Framework:**
1. **Strict Time-Series Split**: Never use future data for past predictions
2. **Moving Window Validation**: Continuously update with only historical data
3. **Event-Driven Architecture**: Process data in chronological order
4. **Feature Engineering**: Calculate indicators using only past data points

**Implementation Rules:**
- Use `pd.Timedelta` offsets to ensure proper time boundaries
- Implement rolling window calculations with `min_periods` parameter
- Store data with both event_time and processing_time (bitemporal)
- Use walk-forward analysis for model validation

**Code Example:**
```python
# CORRECT - No look-ahead bias
def calculate_sma(prices, window, current_idx):
    if current_idx < window:
        return np.nan
    return prices[current_idx-window:current_idx].mean()

# INCORRECT - Look-ahead bias
def calculate_sma_wrong(prices, window):
    return prices.rolling(window).mean()  # Uses future data
```

### Feature Engineering Guidelines

**Technical Indicators:**
- Simple Moving Averages (SMA): 5, 10, 20, 50, 200 periods
- Exponential Moving Averages (EMA): 12, 26 periods
- RSI: 14-period Relative Strength Index
- MACD: 12, 26, 9 parameters
- Bollinger Bands: 20-period with 2 standard deviations
- Volume-based indicators: OBV, VWAP

**Price Action Features:**
- Returns: 1h, 4h, 1d, 7d percentage changes
- Volatility: Rolling standard deviation of returns
- High-Low spread ratios
- Volume ratios and anomalies

**Market Microstructure:**
- Bid-ask spreads (when available)
- Order book depth indicators
- Trade size distributions

## 🗃️ Database Design (SQLite)

### Schema Design
```sql
-- OHLCV price data with proper indexing
CREATE TABLE ohlcv_data (
    timestamp INTEGER PRIMARY KEY,
    symbol TEXT NOT NULL,
    open REAL NOT NULL,
    high REAL NOT NULL,
    low REAL NOT NULL,
    close REAL NOT NULL,
    volume REAL NOT NULL,
    created_at INTEGER DEFAULT (strftime('%s','now'))
);

-- Engineered features with time-aware calculation
CREATE TABLE features (
    timestamp INTEGER,
    symbol TEXT,
    feature_name TEXT,
    feature_value REAL,
    calculation_time INTEGER,
    PRIMARY KEY (timestamp, symbol, feature_name)
);

-- Trading records with P&L tracking
CREATE TABLE trades (
    trade_id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp INTEGER NOT NULL,
    symbol TEXT NOT NULL,
    side TEXT CHECK(side IN ('buy', 'sell')),
    quantity REAL NOT NULL,
    price REAL NOT NULL,
    fees REAL DEFAULT 0,
    trade_type TEXT CHECK(trade_type IN ('live', 'backtest')),
    strategy_name TEXT,
    created_at INTEGER DEFAULT (strftime('%s','now'))
);

-- Model performance tracking
CREATE TABLE model_performance (
    model_name TEXT,
    timestamp INTEGER,
    metric_name TEXT,
    metric_value REAL,
    dataset_type TEXT CHECK(dataset_type IN ('train', 'validation', 'test')),
    PRIMARY KEY (model_name, timestamp, metric_name, dataset_type)
);
```

## 🌐 Web Interface Best Practices

### Flask Application Structure
```python
# app.py - Main Flask application
from flask import Flask
from flask_socketio import SocketIO
from web.routes import main_bp, api_bp

app = Flask(__name__)
socketio = SocketIO(app, cors_allowed_origins="*")

app.register_blueprint(main_bp)
app.register_blueprint(api_bp, url_prefix='/api')
```

**Real-Time Features:**
- WebSocket connections for live price feeds
- Server-Sent Events (SSE) for model training progress
- AJAX endpoints for trading controls
- Responsive design for mobile monitoring

**Security Measures:**
- API rate limiting with Flask-Limiter
- CSRF protection for forms
- Input validation and sanitization
- Secure session management

## 🔐 Security & Risk Management

### API Security
```python
# Environment variable management
import os
from dotenv import load_dotenv

load_dotenv()

COINBASE_API_KEY = os.getenv('COINBASE_API_KEY')
COINBASE_API_SECRET = os.getenv('COINBASE_API_SECRET')
COINBASE_PASSPHRASE = os.getenv('COINBASE_PASSPHRASE')
```

### Risk Management Rules
- **Position Sizing**: Maximum 5% of portfolio per trade
- **Stop Loss**: 2-3% maximum loss per position
- **Daily Loss Limit**: 10% maximum daily drawdown
- **Model Confidence Threshold**: Minimum 70% ensemble agreement
- **Market Conditions**: Pause trading during high volatility events

## 📈 Performance Monitoring

### Key Metrics to Track
- **Returns**: Daily, weekly, monthly performance
- **Risk Metrics**: Sharpe ratio, maximum drawdown, volatility
- **Model Metrics**: Accuracy, precision, recall, F1-score
- **Operational Metrics**: API latency, database performance, memory usage

### Alerting System
- Email/SMS notifications for:
  - Large losses (>5% single trade)
  - Model performance degradation
  - API connection failures
  - System errors and exceptions

## 🧪 Testing Strategy

### Test Coverage Requirements
- **Unit Tests**: >90% coverage for core logic
- **Integration Tests**: API connectivity, database operations
- **Backtesting Validation**: Historical performance verification
- **Stress Testing**: High-frequency data processing
- **Paper Trading**: Live system testing without real money

### Test Data Management
- Use separate test database
- Mock Coinbase API responses
- Synthetic market data generation
- Edge case scenario testing

## 📋 Comprehensive Development Todo List

### Phase 1: Foundation (Weeks 1-2)
- [x] Create project structure and directories
- [x] Create claude.md with best practices and comprehensive todo list
- [ ] Set up requirements.txt with all dependencies
- [ ] Create .env template and configuration system
- [ ] Design and implement SQLite database schema
- [ ] Create basic logging configuration
- [ ] Set up testing framework and initial tests

### Phase 2: Data Pipeline (Weeks 3-4)
- [ ] Implement Coinbase API data collector with rate limiting
- [ ] Create data validation and cleaning modules
- [ ] Implement feature engineering pipeline with look-ahead bias prevention
- [ ] Create data storage and retrieval systems
- [ ] Add data quality monitoring and alerts
- [ ] Implement historical data backfilling

### Phase 3: Machine Learning Engine (Weeks 5-7)
- [ ] Implement LSTM model with proper preprocessing
- [ ] Implement GRU model with hyperparameter tuning
- [ ] Implement LightGBM model with feature importance
- [ ] Create voting-based ensemble prediction system
- [ ] Implement model training pipeline with cross-validation
- [ ] Add model performance tracking and comparison
- [ ] Create model serialization and versioning

### Phase 4: Trading Engine (Weeks 8-9)
- [ ] Implement event-driven backtesting framework
- [ ] Create portfolio management and position tracking
- [ ] Implement risk management rules and position sizing
- [ ] Create live trading engine with paper trading mode
- [ ] Add order execution and trade logging
- [ ] Implement performance analytics and reporting

### Phase 5: Web Interface (Weeks 10-11)
- [ ] Build Flask web application structure
- [ ] Create responsive HTML templates with Bootstrap
- [ ] Implement WebSocket real-time data streaming
- [ ] Create trading dashboard with performance metrics
- [ ] Implement model training interface and controls
- [ ] Add system monitoring and health checks
- [ ] Create user authentication and session management

### Phase 6: Testing & Optimization (Weeks 12-13)
- [ ] Create comprehensive unit tests for core functionality
- [ ] Add integration tests for API and database
- [ ] Implement stress testing for high-frequency data
- [ ] Optimize database queries and indexing
- [ ] Add performance monitoring and alerting system
- [ ] Create deployment documentation and scripts
- [ ] Conduct full system testing and validation

### Phase 7: Production Deployment (Week 14)
- [ ] Set up production environment configuration
- [ ] Implement monitoring and logging in production
- [ ] Create backup and recovery procedures
- [ ] Add system health monitoring and alerts
- [ ] Conduct final security audit
- [ ] Deploy to production with paper trading
- [ ] Validate live system performance

## 🚀 Getting Started

1. **Environment Setup:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. **Configuration:**
   ```bash
   cp .env.template .env
   # Edit .env with your Coinbase API credentials
   ```

3. **Database Initialization:**
   ```bash
   python scripts/init_database.py
   ```

4. **Run Development Server:**
   ```bash
   python app.py
   ```

## 📚 Additional Resources

### Research Papers Referenced
- "Ensemble Methods for Cryptocurrency Trading" (2024)
- "Look-Ahead Bias in Financial Machine Learning" (2024)
- "Deep Learning for Bitcoin Price Direction Prediction" (2024)

### Documentation Links
- [Coinbase Pro API Documentation](https://docs.pro.coinbase.com/)
- [Flask-SocketIO Documentation](https://flask-socketio.readthedocs.io/)
- [SQLite Performance Optimization](https://www.sqlite.org/optoverview.html)

---

**Last Updated:** 2025-01-03
**Version:** 1.0.0
**Author:** Claude Code Assistant