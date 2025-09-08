#!/usr/bin/env python3
"""
Flask web application for CryptoML trading system.

This application provides a web-based interface for:
- Monitoring trading performance
- Managing model training
- Real-time data visualization
- Risk management controls
"""

import os
import asyncio
import logging
from datetime import datetime, timedelta
from functools import wraps
from typing import Dict, Any, List

from flask import Flask, render_template, jsonify, request, redirect, url_for, flash
from flask_socketio import SocketIO, emit
import pandas as pd
import json

# Mock imports for packages that might not be installed
try:
    import plotly
    import plotly.graph_objs as go
    import plotly.utils
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False
    print("Warning: Plotly not available - charts will be disabled")

# Mock database and models for basic testing
try:
    from database.database import initialize_database, get_session
    from database.models import OHLCVData, Predictions, Trades, Positions, BacktestResults
    DATABASE_AVAILABLE = True
except ImportError:
    DATABASE_AVAILABLE = False
    print("Warning: Database models not available - using mock data")

# Mock model trainer
try:
    from models.model_trainer import ModelTrainer, train_models_for_symbol
    MODEL_TRAINER_AVAILABLE = True
except ImportError:
    MODEL_TRAINER_AVAILABLE = False
    print("Warning: Model trainer not available - training features disabled")
# Mock trading engine and related imports
try:
    from trading.live.trading_engine import LiveTradingEngine, TradingMode
    TRADING_ENGINE_AVAILABLE = True
except ImportError:
    TRADING_ENGINE_AVAILABLE = False
    print("Warning: Trading engine not available - trading features disabled")
    
try:
    from trading.backtesting.backtest_engine import BacktestEngine, BacktestStrategy
    BACKTESTING_AVAILABLE = True
except ImportError:
    BACKTESTING_AVAILABLE = False
    print("Warning: Backtesting engine not available - backtest features disabled")

try:
    from data.coinbase_collector import CoinbaseDataCollector
    DATA_COLLECTOR_AVAILABLE = True
except ImportError:
    DATA_COLLECTOR_AVAILABLE = False
    print("Warning: Data collector not available - using mock data")

try:
    from config.yaml_config import get_yaml_config
    config = get_yaml_config()
    trading_pairs = config.get_trading_pairs() if hasattr(config, 'get_trading_pairs') else ['BTC-USD', 'ETH-USD']
    CONFIG_AVAILABLE = True
except ImportError:
    CONFIG_AVAILABLE = False
    trading_pairs = ['BTC-USD', 'ETH-USD']  # Default trading pairs
    print("Warning: Config system not available - using defaults")

try:
    from utils.performance_monitor import PerformanceMonitor, TradingMetrics, ModelMetrics
    PERFORMANCE_MONITOR_AVAILABLE = True
except ImportError:
    PERFORMANCE_MONITOR_AVAILABLE = False
    print("Warning: Performance monitor not available")


def create_mock_chart(symbol):
    """Create mock chart data for testing."""
    if not PLOTLY_AVAILABLE:
        return '{}'
    
    import numpy as np
    from datetime import datetime, timedelta
    
    # Generate mock OHLCV data
    timestamps = []
    prices = []
    base_price = 50000 if 'BTC' in symbol else 3000
    
    for i in range(24):  # 24 hours
        timestamps.append((datetime.now() - timedelta(hours=23-i)).isoformat())
        price = base_price * (1 + np.random.normal(0, 0.02))
        prices.append(price)
    
    candlestick = go.Candlestick(
        x=timestamps,
        open=prices,
        high=[p * 1.01 for p in prices],
        low=[p * 0.99 for p in prices],
        close=[p * (1 + np.random.normal(0, 0.01)) for p in prices],
        name=symbol
    )
    
    layout = go.Layout(
        title=f'{symbol} Mock Price Chart',
        xaxis_title='Time',
        yaxis_title='Price (USD)',
        height=400
    )
    
    fig = go.Figure(data=[candlestick], layout=layout)
    return plotly.utils.PlotlyJSONEncoder().encode(fig)


def create_mock_backtest_results():
    """Create mock backtest results for testing."""
    return [
        {
            'backtest_id': 'mock-bt-001',
            'symbol': 'BTC-USD',
            'strategy_name': 'EnsembleML',
            'start_date': (datetime.now() - timedelta(days=30)).isoformat(),
            'end_date': datetime.now().isoformat(),
            'total_return': 0.15,
            'annual_return': 1.8,
            'sharpe_ratio': 2.1,
            'max_drawdown': 0.08,
            'total_trades': 25,
            'win_rate': 0.72,
            'created_at': datetime.now().isoformat()
        },
        {
            'backtest_id': 'mock-bt-002',
            'symbol': 'ETH-USD',
            'strategy_name': 'EnsembleML',
            'start_date': (datetime.now() - timedelta(days=30)).isoformat(),
            'end_date': datetime.now().isoformat(),
            'total_return': 0.12,
            'annual_return': 1.5,
            'sharpe_ratio': 1.8,
            'max_drawdown': 0.06,
            'total_trades': 18,
            'win_rate': 0.67,
            'created_at': datetime.now().isoformat()
        }
    ]


def create_app(config_name='default'):
    """Create Flask application factory."""
    app = Flask(__name__)
    
    # Configuration
    app.config['SECRET_KEY'] = os.environ.get('SECRET_KEY', 'crypto-ml-secret-key-dev')
    app.config['DATABASE_URL'] = os.environ.get('DATABASE_URL', 'sqlite:///crypto_trading.db')
    
    # Initialize extensions
    socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading')
    
    # Initialize database if available
    if DATABASE_AVAILABLE:
        try:
            initialize_database(app.config['DATABASE_URL'])
        except Exception as e:
            print(f"Database initialization failed: {e}")
    
    # Load configuration if available
    if not CONFIG_AVAILABLE:
        print("Using default configuration")
    
    # Global state (in production, use Redis or database)
    app.trading_engine = None
    if DATA_COLLECTOR_AVAILABLE:
        try:
            app.data_collector = CoinbaseDataCollector()
        except Exception as e:
            print(f"Data collector initialization failed: {e}")
            app.data_collector = None
    else:
        app.data_collector = None
    
    # Initialize performance monitor
    if PERFORMANCE_MONITOR_AVAILABLE:
        try:
            app.performance_monitor = PerformanceMonitor(collection_interval=60)
            app.performance_monitor.start_monitoring()
            print("Performance monitoring started")
        except Exception as e:
            print(f"Performance monitor initialization failed: {e}")
            app.performance_monitor = None
    else:
        app.performance_monitor = None
    
    @app.route('/')
    def index():
        """Main dashboard page."""
        return render_template('dashboard.html', trading_pairs=trading_pairs)
    
    @app.route('/api/portfolio/status')
    def portfolio_status():
        """Get current portfolio status."""
        try:
            if app.trading_engine and app.trading_engine.is_running:
                status = app.trading_engine.get_portfolio_status()
                return jsonify(status)
            else:
                # Return default status when engine is not running
                return jsonify({
                    'portfolio_value': 10000.0,
                    'daily_pnl': 0.0,
                    'total_unrealized_pnl': 0.0,
                    'positions_count': 0,
                    'positions': {},
                    'is_running': False,
                    'max_drawdown': 0.0,
                    'initial_capital': 10000.0
                })
        except Exception as e:
            app.logger.error(f"Error getting portfolio status: {e}")
            return jsonify({'error': str(e)}), 500
    
    @app.route('/api/trading/start', methods=['POST'])
    def start_trading():
        """Start the trading engine."""
        try:
            if not TRADING_ENGINE_AVAILABLE:
                return jsonify({'error': 'Trading engine not available - required packages not installed'}), 503
            
            data = request.get_json()
            mode = TradingMode.PAPER if data.get('mode', 'paper') == 'paper' else TradingMode.LIVE
            capital = float(data.get('capital', 10000))
            
            if app.trading_engine and app.trading_engine.is_running:
                return jsonify({'error': 'Trading engine already running'}), 400
            
            # Create new trading engine
            app.trading_engine = LiveTradingEngine(mode=mode, initial_capital=capital)
            
            # Start engine in background
            asyncio.create_task(app.trading_engine.start_trading())
            
            return jsonify({'message': f'Trading started in {mode.value} mode with ${capital:.2f} capital'})
            
        except Exception as e:
            app.logger.error(f"Error starting trading: {e}")
            return jsonify({'error': str(e)}), 500
    
    @app.route('/api/trading/stop', methods=['POST'])
    def stop_trading():
        """Stop the trading engine."""
        try:
            if not TRADING_ENGINE_AVAILABLE:
                return jsonify({'error': 'Trading engine not available - required packages not installed'}), 503
                
            if not app.trading_engine or not app.trading_engine.is_running:
                return jsonify({'error': 'Trading engine not running'}), 400
            
            asyncio.create_task(app.trading_engine.stop_trading())
            return jsonify({'message': 'Trading stopped'})
            
        except Exception as e:
            app.logger.error(f"Error stopping trading: {e}")
            return jsonify({'error': str(e)}), 500
    
    @app.route('/api/market/data/<symbol>')
    def market_data(symbol):
        """Get market data for a symbol."""
        try:
            if not DATABASE_AVAILABLE:
                # Return mock market data
                import numpy as np
                from datetime import datetime, timedelta
                
                timestamps = []
                data = []
                base_price = 50000 if 'BTC' in symbol else 3000
                
                for i in range(24):  # 24 hours of data
                    timestamp = datetime.now() - timedelta(hours=23-i)
                    price = base_price * (1 + np.random.normal(0, 0.02))
                    data.append({
                        'timestamp': timestamp.isoformat(),
                        'symbol': symbol,
                        'open': price,
                        'high': price * 1.01,
                        'low': price * 0.99,
                        'close': price * (1 + np.random.normal(0, 0.01)),
                        'volume': np.random.uniform(1000, 10000)
                    })
                
                return jsonify({
                    'symbol': symbol,
                    'data': data,
                    'count': len(data)
                })
            
            session = get_session()
            
            # Get recent OHLCV data
            end_time = datetime.now()
            start_time = end_time - timedelta(hours=24)
            
            data = session.query(OHLCVData).filter(
                OHLCVData.symbol == symbol,
                OHLCVData.timestamp >= start_time,
                OHLCVData.timestamp <= end_time
            ).order_by(OHLCVData.timestamp.asc()).all()
            
            session.close()
            
            if not data:
                return jsonify({'error': 'No data available'}), 404
            
            # Convert to JSON format
            ohlcv_data = [d.to_dict() for d in data]
            
            return jsonify({
                'symbol': symbol,
                'data': ohlcv_data,
                'count': len(ohlcv_data)
            })
            
        except Exception as e:
            app.logger.error(f"Error getting market data for {symbol}: {e}")
            return jsonify({'error': str(e)}), 500
    
    @app.route('/api/market/chart/<symbol>')
    def market_chart(symbol):
        """Get chart data for a symbol."""
        try:
            if not DATABASE_AVAILABLE or not PLOTLY_AVAILABLE:
                # Return mock chart data
                return jsonify({'chart': create_mock_chart(symbol)})
            
            session = get_session()
            
            # Get chart data
            hours = int(request.args.get('hours', 24))
            end_time = datetime.now()
            start_time = end_time - timedelta(hours=hours)
            
            data = session.query(OHLCVData).filter(
                OHLCVData.symbol == symbol,
                OHLCVData.timestamp >= start_time,
                OHLCVData.timestamp <= end_time
            ).order_by(OHLCVData.timestamp.asc()).all()
            
            session.close()
            
            if not data:
                # Fall back to mock data if no database data available
                return jsonify({'chart': create_mock_chart(symbol)})
            
            # Create Plotly candlestick chart
            timestamps = [d.timestamp for d in data]
            
            candlestick = go.Candlestick(
                x=timestamps,
                open=[d.open for d in data],
                high=[d.high for d in data],
                low=[d.low for d in data],
                close=[d.close for d in data],
                name=symbol
            )
            
            volume = go.Bar(
                x=timestamps,
                y=[d.volume for d in data],
                name='Volume',
                yaxis='y2',
                opacity=0.3
            )
            
            layout = go.Layout(
                title=f'{symbol} Price Chart',
                xaxis_title='Time',
                yaxis_title='Price (USD)',
                yaxis2=dict(
                    title='Volume',
                    overlaying='y',
                    side='right'
                ),
                height=500
            )
            
            fig = go.Figure(data=[candlestick, volume], layout=layout)
            graphJSON = plotly.utils.PlotlyJSONEncoder().encode(fig)
            
            return jsonify({'chart': graphJSON})
            
        except Exception as e:
            app.logger.error(f"Error creating chart for {symbol}: {e}")
            return jsonify({'chart': create_mock_chart(symbol)})
    
    @app.route('/api/models/train', methods=['POST'])
    def train_models():
        """Train models for a symbol."""
        try:
            if not MODEL_TRAINER_AVAILABLE:
                return jsonify({'error': 'Model training not available - required packages not installed'}), 503
            
            data = request.get_json()
            symbol = data.get('symbol')
            start_date = data.get('start_date')
            end_date = data.get('end_date')
            model_types = data.get('model_types', ['lightgbm', 'lstm', 'gru'])
            
            if not symbol or not start_date or not end_date:
                return jsonify({'error': 'Missing required parameters'}), 400
            
            # Start training in background
            def train_background():
                try:
                    results = train_models_for_symbol(
                        symbol=symbol,
                        start_date=start_date,
                        end_date=end_date,
                        model_types=model_types
                    )
                    # Emit results to WebSocket clients
                    socketio.emit('training_complete', {
                        'symbol': symbol,
                        'results': results
                    })
                except Exception as e:
                    socketio.emit('training_error', {
                        'symbol': symbol,
                        'error': str(e)
                    })
            
            import threading
            thread = threading.Thread(target=train_background)
            thread.daemon = True
            thread.start()
            
            return jsonify({'message': f'Model training started for {symbol}'})
            
        except Exception as e:
            app.logger.error(f"Error starting model training: {e}")
            return jsonify({'error': str(e)}), 500
    
    @app.route('/api/models/status/<symbol>')
    def model_status(symbol):
        """Get model training status for a symbol."""
        try:
            if not MODEL_TRAINER_AVAILABLE:
                # Return mock model status
                return jsonify({
                    'symbol': symbol,
                    'summary': {
                        'models_trained': 3,
                        'best_model': 'LSTM',
                        'last_training': (datetime.now() - timedelta(days=1)).isoformat(),
                        'status': 'mock_data'
                    },
                    'comparison': {
                        'LSTM': {'accuracy': 0.72, 'precision': 0.68, 'recall': 0.75, 'f1': 0.71},
                        'GRU': {'accuracy': 0.70, 'precision': 0.66, 'recall': 0.73, 'f1': 0.69},
                        'LightGBM': {'accuracy': 0.68, 'precision': 0.65, 'recall': 0.71, 'f1': 0.67}
                    }
                })
            
            trainer = ModelTrainer(symbol)
            summary = trainer.get_training_summary()
            comparison = trainer.get_model_comparison()
            
            return jsonify({
                'symbol': symbol,
                'summary': summary,
                'comparison': comparison
            })
            
        except Exception as e:
            app.logger.error(f"Error getting model status for {symbol}: {e}")
            return jsonify({'error': str(e)}), 500
    
    @app.route('/api/backtest/run', methods=['POST'])
    def run_backtest():
        """Run backtest for a strategy."""
        try:
            if not BACKTESTING_AVAILABLE:
                return jsonify({'error': 'Backtesting engine not available - required packages not installed'}), 503
            
            data = request.get_json()
            symbol = data.get('symbol')
            strategy_name = data.get('strategy', 'EnsembleMLStrategy')
            start_date = data.get('start_date')
            end_date = data.get('end_date')
            initial_capital = float(data.get('initial_capital', 10000))
            
            if not all([symbol, start_date, end_date]):
                return jsonify({'error': 'Missing required parameters'}), 400
            
            # Run backtest in background
            def backtest_background():
                try:
                    engine = BacktestEngine(initial_capital=initial_capital)
                    strategy = BacktestStrategy(symbol=symbol)
                    
                    results = engine.run_backtest(
                        strategy=strategy,
                        start_date=datetime.fromisoformat(start_date),
                        end_date=datetime.fromisoformat(end_date),
                        symbol=symbol
                    )
                    
                    # Emit results to WebSocket clients
                    socketio.emit('backtest_complete', {
                        'symbol': symbol,
                        'strategy': strategy_name,
                        'results': results
                    })
                    
                except Exception as e:
                    socketio.emit('backtest_error', {
                        'symbol': symbol,
                        'error': str(e)
                    })
            
            import threading
            thread = threading.Thread(target=backtest_background)
            thread.daemon = True
            thread.start()
            
            return jsonify({'message': f'Backtest started for {symbol}'})
            
        except Exception as e:
            app.logger.error(f"Error starting backtest: {e}")
            return jsonify({'error': str(e)}), 500
    
    @app.route('/api/backtest/results')
    def backtest_results():
        """Get recent backtest results."""
        try:
            if not DATABASE_AVAILABLE:
                # Return mock backtest data
                return jsonify({'results': create_mock_backtest_results()})
            
            session = get_session()
            
            results = session.query(BacktestResults).order_by(
                BacktestResults.created_at.desc()
            ).limit(10).all()
            
            session.close()
            
            results_data = []
            for result in results:
                results_data.append({
                    'backtest_id': result.backtest_id,
                    'symbol': result.symbol,
                    'strategy_name': result.strategy_name,
                    'start_date': result.start_date.isoformat(),
                    'end_date': result.end_date.isoformat(),
                    'total_return': result.total_return,
                    'annual_return': result.annual_return,
                    'sharpe_ratio': result.sharpe_ratio,
                    'max_drawdown': result.max_drawdown,
                    'total_trades': result.total_trades,
                    'win_rate': result.win_rate,
                    'created_at': result.created_at.isoformat()
                })
            
            return jsonify({'results': results_data})
            
        except Exception as e:
            app.logger.error(f"Error getting backtest results: {e}")
            return jsonify({'error': str(e)}), 500
    
    @app.route('/api/monitor/metrics')
    def get_monitoring_metrics():
        """Get current performance monitoring metrics."""
        try:
            if not app.performance_monitor:
                return jsonify({
                    'system': {'status': 'monitoring_unavailable'},
                    'trading': {'status': 'monitoring_unavailable'},
                    'models': {'status': 'monitoring_unavailable'}
                })
            
            metrics = app.performance_monitor.get_current_metrics()
            return jsonify(metrics)
            
        except Exception as e:
            app.logger.error(f"Error getting monitoring metrics: {e}")
            return jsonify({'error': str(e)}), 500
    
    @app.route('/api/monitor/alerts')
    def get_monitoring_alerts():
        """Get recent performance alerts."""
        try:
            if not app.performance_monitor:
                return jsonify({'alerts': [], 'message': 'Performance monitoring unavailable'})
            
            hours = int(request.args.get('hours', 24))
            alerts = app.performance_monitor.get_recent_alerts(hours)
            
            alerts_data = []
            for alert in alerts:
                alerts_data.append({
                    'timestamp': alert.timestamp.isoformat(),
                    'level': alert.level.value,
                    'category': alert.category,
                    'message': alert.message,
                    'metrics': alert.metrics,
                    'resolved': alert.resolved
                })
            
            return jsonify({
                'alerts': alerts_data,
                'count': len(alerts_data)
            })
            
        except Exception as e:
            app.logger.error(f"Error getting monitoring alerts: {e}")
            return jsonify({'error': str(e)}), 500
    
    @app.route('/api/monitor/history/<metric_type>')
    def get_monitoring_history(metric_type):
        """Get performance metrics history."""
        try:
            if not app.performance_monitor:
                return jsonify({'data': [], 'message': 'Performance monitoring unavailable'})
            
            hours = int(request.args.get('hours', 24))
            history = app.performance_monitor.get_metrics_history(metric_type, hours)
            
            return jsonify({
                'metric_type': metric_type,
                'data': history,
                'count': len(history)
            })
            
        except Exception as e:
            app.logger.error(f"Error getting monitoring history: {e}")
            return jsonify({'error': str(e)}), 500
    
    @app.route('/api/monitor/export', methods=['POST'])
    def export_monitoring_data():
        """Export performance monitoring data."""
        try:
            if not app.performance_monitor:
                return jsonify({'error': 'Performance monitoring unavailable'}), 503
            
            data = request.get_json()
            filepath = data.get('filepath', f'data/metrics_export_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json')
            metric_type = data.get('metric_type')  # Optional: specific metric type
            hours = int(data.get('hours', 24))
            
            app.performance_monitor.export_metrics(filepath, metric_type, hours)
            
            return jsonify({
                'message': f'Metrics exported to {filepath}',
                'filepath': filepath
            })
            
        except Exception as e:
            app.logger.error(f"Error exporting monitoring data: {e}")
            return jsonify({'error': str(e)}), 500
    
    # WebSocket events
    @socketio.on('connect')
    def handle_connect():
        """Handle client connection."""
        emit('status', {'message': 'Connected to CryptoML WebSocket'})
        app.logger.info('Client connected to WebSocket')
    
    @socketio.on('disconnect')
    def handle_disconnect():
        """Handle client disconnection."""
        app.logger.info('Client disconnected from WebSocket')
    
    @socketio.on('subscribe_symbol')
    def handle_subscribe_symbol(data):
        """Handle symbol subscription for real-time updates."""
        symbol = data.get('symbol')
        if symbol:
            # Join room for this symbol
            from flask_socketio import join_room
            join_room(f"symbol_{symbol}")
            emit('subscribed', {'symbol': symbol})
            app.logger.info(f'Client subscribed to {symbol}')
    
    @socketio.on('subscribe_monitoring')
    def handle_subscribe_monitoring():
        """Handle monitoring subscription for real-time alerts and metrics."""
        from flask_socketio import join_room
        join_room("monitoring")
        emit('monitoring_subscribed', {'message': 'Subscribed to monitoring updates'})
        
        # Send current metrics immediately
        if app.performance_monitor:
            try:
                metrics = app.performance_monitor.get_current_metrics()
                emit('monitoring_update', {'type': 'metrics', 'data': metrics})
                
                # Send recent alerts
                alerts = app.performance_monitor.get_recent_alerts(1)  # Last hour
                alerts_data = []
                for alert in alerts:
                    alerts_data.append({
                        'timestamp': alert.timestamp.isoformat(),
                        'level': alert.level.value,
                        'category': alert.category,
                        'message': alert.message,
                        'metrics': alert.metrics,
                        'resolved': alert.resolved
                    })
                emit('monitoring_update', {'type': 'alerts', 'data': alerts_data})
                
            except Exception as e:
                emit('monitoring_error', {'error': str(e)})
    
    # Error handlers
    @app.errorhandler(404)
    def not_found_error(error):
        return render_template('404.html'), 404
    
    @app.errorhandler(500)
    def internal_error(error):
        return render_template('500.html'), 500
    
    # Background task for real-time data updates
    def background_thread():
        """Background thread for real-time data updates."""
        while True:
            try:
                # Get current portfolio status
                if app.trading_engine and app.trading_engine.is_running:
                    status = app.trading_engine.get_portfolio_status()
                    socketio.emit('portfolio_update', status, namespace='/')
                    
                    # Report trading metrics to performance monitor
                    if app.performance_monitor and PERFORMANCE_MONITOR_AVAILABLE:
                        try:
                            trading_metrics = TradingMetrics(
                                timestamp=datetime.now(),
                                portfolio_value=status.get('portfolio_value', 0.0),
                                daily_pnl=status.get('daily_pnl', 0.0),
                                total_pnl=status.get('total_unrealized_pnl', 0.0),
                                drawdown=status.get('max_drawdown', 0.0),
                                sharpe_ratio=status.get('sharpe_ratio', 0.0),
                                win_rate=status.get('win_rate', 0.0),
                                total_trades=status.get('total_trades', 0),
                                active_positions=status.get('positions_count', 0),
                                api_latency=0.0  # Would be measured from actual API calls
                            )
                            app.performance_monitor.add_trading_metrics(trading_metrics)
                        except Exception as e:
                            app.logger.error(f"Error adding trading metrics to monitor: {e}")
                
                # Get latest market data for subscribed symbols
                if app.data_collector:
                    for symbol in trading_pairs[:3]:  # Limit to first 3 pairs
                        try:
                            # Get latest ticker data
                            ticker = app.data_collector.get_current_ticker(symbol)
                            if ticker:
                                socketio.emit('market_update', {
                                    'symbol': symbol,
                                    'price': ticker.get('price'),
                                    'volume': ticker.get('volume_24h'),
                                    'timestamp': datetime.now().isoformat()
                                }, room=f"symbol_{symbol}")
                        except Exception as e:
                            app.logger.error(f"Error getting ticker for {symbol}: {e}")
                else:
                    # Emit mock market data when data collector is not available
                    import numpy as np
                    for symbol in trading_pairs[:3]:
                        base_price = 50000 if 'BTC' in symbol else 3000
                        mock_price = base_price * (1 + np.random.normal(0, 0.01))
                        socketio.emit('market_update', {
                            'symbol': symbol,
                            'price': mock_price,
                            'volume': np.random.uniform(10000, 100000),
                            'timestamp': datetime.now().isoformat()
                        }, room=f"symbol_{symbol}")
                
                # Emit monitoring updates if available
                if app.performance_monitor:
                    try:
                        current_metrics = app.performance_monitor.get_current_metrics()
                        if current_metrics:
                            socketio.emit('monitoring_update', {
                                'type': 'metrics',
                                'data': current_metrics
                            }, room='monitoring')
                            
                        # Check for new alerts (last 5 minutes)
                        recent_alerts = app.performance_monitor.get_recent_alerts(hours=0.083)  # 5 minutes
                        if recent_alerts:
                            alerts_data = []
                            for alert in recent_alerts:
                                alerts_data.append({
                                    'timestamp': alert.timestamp.isoformat(),
                                    'level': alert.level.value,
                                    'category': alert.category,
                                    'message': alert.message,
                                    'metrics': alert.metrics,
                                    'resolved': alert.resolved
                                })
                            socketio.emit('monitoring_update', {
                                'type': 'new_alerts',
                                'data': alerts_data
                            }, room='monitoring')
                    except Exception as e:
                        app.logger.error(f"Error emitting monitoring updates: {e}")
                
                socketio.sleep(5)  # Update every 5 seconds
                
            except Exception as e:
                app.logger.error(f"Background thread error: {e}")
                socketio.sleep(10)
    
    # Start background thread
    import threading
    thread = threading.Thread(target=background_thread)
    thread.daemon = True
    thread.start()
    
    return app, socketio


def main():
    """Run the Flask application."""
    import argparse
    
    parser = argparse.ArgumentParser(description='CryptoML Web Application')
    parser.add_argument('--host', default='127.0.0.1', help='Host to run on')
    parser.add_argument('--port', type=int, default=5000, help='Port to run on')
    parser.add_argument('--debug', action='store_true', help='Enable debug mode')
    
    args = parser.parse_args()
    
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Create app
    app, socketio = create_app()
    
    print(f"Starting CryptoML Web Application at http://{args.host}:{args.port}")
    
    # Run with SocketIO
    socketio.run(
        app,
        host=args.host,
        port=args.port,
        debug=args.debug
    )


if __name__ == '__main__':
    main()