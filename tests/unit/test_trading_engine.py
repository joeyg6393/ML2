"""
Unit tests for live trading engine.

Tests cover:
- Trading signal generation
- Position management
- Risk management
- Order execution
- Portfolio tracking
"""

import pytest
import asyncio
from datetime import datetime, timedelta
from unittest.mock import Mock, patch, AsyncMock
from decimal import Decimal

from trading.live.trading_engine import (
    LiveTradingEngine,
    TradingMode,
    OrderType,
    OrderSide,
    TradingSignal,
    RiskLimits,
    RiskManager
)
from utils.error_handling import TradingError
from tests.conftest import assert_within_range


class TestTradingSignal:
    """Test trading signal data structure."""
    
    def test_trading_signal_creation(self):
        """Test creating trading signal."""
        signal = TradingSignal(
            symbol='BTC-USD',
            prediction=0.015,
            confidence=0.8,
            models_agreeing=3,
            timestamp=datetime.now(),
            strategy='conservative'
        )
        
        assert signal.symbol == 'BTC-USD'
        assert signal.prediction == 0.015
        assert signal.confidence == 0.8
        assert signal.models_agreeing == 3
        assert signal.strategy == 'conservative'
        assert isinstance(signal.timestamp, datetime)
    
    def test_trading_signal_validation(self):
        """Test trading signal validation."""
        # Valid signal
        valid_signal = TradingSignal(
            symbol='BTC-USD',
            prediction=0.02,
            confidence=0.75,
            models_agreeing=2,
            timestamp=datetime.now(),
            strategy='moderate'
        )
        
        assert valid_signal.confidence <= 1.0
        assert valid_signal.confidence >= 0.0
        assert valid_signal.models_agreeing >= 0


class TestRiskManager:
    """Test risk management functionality."""
    
    def test_risk_manager_initialization(self):
        """Test risk manager initialization."""
        limits = RiskLimits()
        manager = RiskManager(limits, initial_capital=10000.0)
        
        assert manager.limits.max_position_size == 0.10
        assert manager.limits.max_portfolio_risk == 0.05
        assert manager.initial_capital == 10000.0
        assert manager.current_capital == 10000.0
    
    def test_position_size_calculation(self):
        """Test position size calculation."""
        limits = RiskLimits(max_position_size=0.10)
        manager = RiskManager(limits, initial_capital=10000.0)
        
        signal = TradingSignal(
            symbol='BTC-USD',
            prediction=0.02,
            confidence=0.8,
            models_agreeing=3,
            timestamp=datetime.now(),
            strategy='conservative'
        )
        
        current_price = 50000.0
        portfolio_value = 10000.0
        
        position_size = manager.calculate_position_size(signal, current_price, portfolio_value)
        
        # Should be reasonable position size
        assert position_size > 0
        assert position_size * current_price <= limits.max_position_size * portfolio_value
    
    def test_position_size_with_low_confidence(self):
        """Test position size calculation with low confidence."""
        limits = RiskLimits(min_confidence=0.7)
        manager = RiskManager(limits, initial_capital=10000.0)
        
        low_confidence_signal = TradingSignal(
            symbol='BTC-USD',
            prediction=0.02,
            confidence=0.5,  # Below threshold
            models_agreeing=2,
            timestamp=datetime.now(),
            strategy='aggressive'
        )
        
        position_size = manager.calculate_position_size(
            low_confidence_signal, 50000.0, 10000.0
        )
        
        # Should return 0 for low confidence
        assert position_size == 0.0
    
    def test_risk_limits_checking_success(self):
        """Test risk limits checking with valid signal."""
        limits = RiskLimits()
        manager = RiskManager(limits, initial_capital=10000.0)
        
        signal = TradingSignal(
            symbol='BTC-USD',
            prediction=0.02,
            confidence=0.8,
            models_agreeing=3,
            timestamp=datetime.now(),
            strategy='conservative'
        )
        
        positions = {}  # No existing positions
        portfolio_value = 10000.0
        
        passed, reason = manager.check_risk_limits(signal, positions, portfolio_value)
        
        assert passed is True
        assert "risk checks passed" in reason.lower()
    
    def test_risk_limits_checking_daily_loss(self):
        """Test risk limits checking with daily loss limit hit."""
        limits = RiskLimits(daily_loss_limit=0.05)
        manager = RiskManager(limits, initial_capital=10000.0)
        manager.daily_pnl = -600.0  # 6% loss (exceeds 5% limit)
        
        signal = TradingSignal(
            symbol='BTC-USD',
            prediction=0.02,
            confidence=0.8,
            models_agreeing=3,
            timestamp=datetime.now(),
            strategy='conservative'
        )
        
        passed, reason = manager.check_risk_limits(signal, {}, 9400.0)
        
        assert passed is False
        assert "daily loss limit" in reason.lower()
    
    def test_risk_limits_checking_max_drawdown(self):
        """Test risk limits checking with max drawdown exceeded."""
        limits = RiskLimits(max_drawdown=0.20)
        manager = RiskManager(limits, initial_capital=10000.0)
        
        signal = TradingSignal(
            symbol='BTC-USD',
            prediction=0.02,
            confidence=0.8,
            models_agreeing=3,
            timestamp=datetime.now(),
            strategy='conservative'
        )
        
        # Portfolio value below drawdown limit
        portfolio_value = 7500.0  # 25% drawdown (exceeds 20% limit)
        
        passed, reason = manager.check_risk_limits(signal, {}, portfolio_value)
        
        assert passed is False
        assert "max drawdown" in reason.lower()
    
    def test_pnl_update(self):
        """Test P&L update functionality."""
        limits = RiskLimits()
        manager = RiskManager(limits, initial_capital=10000.0)
        
        # Simulate realized profit
        realized_pnl = 150.0
        unrealized_pnl = 75.0
        
        manager.update_pnl(realized_pnl, unrealized_pnl)
        
        assert manager.daily_pnl == 150.0
        # Max drawdown should remain 0 (no losses)
        assert manager.max_drawdown == 0.0


class TestLiveTradingEngine:
    """Test live trading engine functionality."""
    
    def test_trading_engine_initialization(self):
        """Test trading engine initialization."""
        engine = LiveTradingEngine(mode=TradingMode.PAPER, initial_capital=10000.0)
        
        assert engine.mode == TradingMode.PAPER
        assert engine.initial_capital == 10000.0
        assert engine.portfolio_value == 10000.0
        assert engine.is_running is False
        assert len(engine.positions) == 0
    
    @pytest.mark.asyncio
    async def test_generate_trading_signal(self):
        """Test trading signal generation."""
        engine = LiveTradingEngine(mode=TradingMode.PAPER)
        
        # Mock ensemble predictor
        mock_prediction = {
            'prediction': 0.015,
            'confidence': 0.8,
            'models_agreeing': 3,
            'strategy': 'conservative'
        }
        
        with patch.object(engine.ensemble_predictor, 'predict', return_value=mock_prediction):
            market_data = {
                'price': 50000.0,
                'volume': 100.0,
                'timestamp': datetime.now()
            }
            
            signal = await engine._generate_trading_signal('BTC-USD', market_data)
            
            assert signal is not None
            assert signal.symbol == 'BTC-USD'
            assert signal.prediction == 0.015
            assert signal.confidence == 0.8
            assert signal.models_agreeing == 3
    
    @pytest.mark.asyncio
    async def test_generate_trading_signal_insufficient_prediction(self):
        """Test signal generation with insufficient prediction."""
        engine = LiveTradingEngine(mode=TradingMode.PAPER)
        
        # Mock weak prediction (should not generate signal)
        mock_prediction = {
            'prediction': 0.005,  # Too small
            'confidence': 0.4,    # Too low
            'models_agreeing': 1,
            'strategy': 'aggressive'
        }
        
        with patch.object(engine.ensemble_predictor, 'predict', return_value=mock_prediction):
            market_data = {
                'price': 50000.0,
                'volume': 100.0,
                'timestamp': datetime.now()
            }
            
            signal = await engine._generate_trading_signal('BTC-USD', market_data)
            
            assert signal is None  # Should not generate signal
    
    @pytest.mark.asyncio
    async def test_consider_new_position_success(self):
        """Test considering new position with valid signal."""
        engine = LiveTradingEngine(mode=TradingMode.PAPER, initial_capital=10000.0)
        
        signal = TradingSignal(
            symbol='BTC-USD',
            prediction=0.02,
            confidence=0.8,
            models_agreeing=3,
            timestamp=datetime.now(),
            strategy='conservative'
        )
        
        current_price = 50000.0
        
        # Mock risk manager to allow trade
        with patch.object(engine.risk_manager, 'check_risk_limits', return_value=(True, "OK")):
            with patch.object(engine.risk_manager, 'calculate_position_size', return_value=0.02):
                with patch.object(engine, '_execute_trade') as mock_execute:
                    mock_execute.return_value = None
                    
                    await engine._consider_new_position(signal, current_price)
                    
                    # Should have attempted to execute trade
                    mock_execute.assert_called_once()
                    args = mock_execute.call_args[0]
                    assert args[0] == 'BTC-USD'  # symbol
                    assert args[1] == OrderSide.BUY  # side (positive prediction)
                    assert args[2] == 0.02  # size
                    assert args[3] == current_price  # price
    
    @pytest.mark.asyncio
    async def test_consider_new_position_risk_rejected(self):
        """Test considering new position when risk limits reject it."""
        engine = LiveTradingEngine(mode=TradingMode.PAPER)
        
        signal = TradingSignal(
            symbol='BTC-USD',
            prediction=0.02,
            confidence=0.6,  # Below threshold
            models_agreeing=2,
            timestamp=datetime.now(),
            strategy='aggressive'
        )
        
        # Mock risk manager to reject trade
        with patch.object(engine.risk_manager, 'check_risk_limits', 
                         return_value=(False, "Risk limits exceeded")):
            with patch.object(engine, '_execute_trade') as mock_execute:
                await engine._consider_new_position(signal, 50000.0)
                
                # Should not have executed trade
                mock_execute.assert_not_called()
    
    @pytest.mark.asyncio
    async def test_execute_paper_trade(self):
        """Test executing paper trade."""
        engine = LiveTradingEngine(mode=TradingMode.PAPER, initial_capital=10000.0)
        
        signal = TradingSignal(
            symbol='BTC-USD',
            prediction=0.02,
            confidence=0.8,
            models_agreeing=3,
            timestamp=datetime.now(),
            strategy='conservative'
        )
        
        await engine._execute_trade('BTC-USD', OrderSide.BUY, 0.02, 50000.0, signal)
        
        # Should have created position
        assert 'BTC-USD' in engine.positions
        position = engine.positions['BTC-USD']
        
        assert position.side == OrderSide.BUY
        assert position.size == 0.02
        assert position.entry_price == 50000.0 * 1.001  # With slippage
        
        # Portfolio value should have decreased by trade amount
        trade_value = 0.02 * 50000.0
        expected_portfolio = 10000.0 - trade_value
        assert_within_range(engine.portfolio_value, expected_portfolio, 0.01)
    
    @pytest.mark.asyncio
    async def test_position_exit_conditions(self):
        """Test position exit condition checking."""
        engine = LiveTradingEngine(mode=TradingMode.PAPER)
        
        # Create mock position
        from trading.live.trading_engine import Position
        position = Position(
            symbol='BTC-USD',
            side=OrderSide.BUY,
            size=0.02,
            entry_price=50000.0,
            entry_time=datetime.now() - timedelta(hours=1)
        )
        position.unrealized_pnl = -250.0  # 5% loss
        
        signal = TradingSignal(
            symbol='BTC-USD',
            prediction=-0.02,  # Signal reversal
            confidence=0.8,
            models_agreeing=3,
            timestamp=datetime.now(),
            strategy='conservative'
        )
        
        should_close, reason = engine._should_close_position(position, signal, 52000.0)
        
        # Should close due to stop loss or signal reversal
        assert should_close is True
        assert any(keyword in reason.lower() for keyword in ['stop loss', 'signal reversal'])
    
    @pytest.mark.asyncio
    async def test_position_time_based_exit(self):
        """Test position exit based on time limit."""
        engine = LiveTradingEngine(mode=TradingMode.PAPER)
        
        # Create old position (over 24 hours)
        from trading.live.trading_engine import Position
        position = Position(
            symbol='BTC-USD',
            side=OrderSide.BUY,
            size=0.02,
            entry_price=50000.0,
            entry_time=datetime.now() - timedelta(hours=25)  # Over limit
        )
        
        signal = TradingSignal(
            symbol='BTC-USD',
            prediction=0.01,
            confidence=0.7,
            models_agreeing=2,
            timestamp=datetime.now(),
            strategy='moderate'
        )
        
        should_close, reason = engine._should_close_position(position, signal, 51000.0)
        
        assert should_close is True
        assert "time limit" in reason.lower()
    
    @pytest.mark.asyncio
    async def test_portfolio_status_retrieval(self):
        """Test portfolio status retrieval."""
        engine = LiveTradingEngine(mode=TradingMode.PAPER, initial_capital=10000.0)
        
        # Add mock position
        engine.positions['BTC-USD'] = Mock()
        engine.positions['BTC-USD'].unrealized_pnl = 150.0
        engine.positions['BTC-USD'].side = OrderSide.BUY
        engine.positions['BTC-USD'].size = 0.02
        engine.positions['BTC-USD'].entry_price = 50000.0
        engine.positions['BTC-USD'].entry_time = datetime.now()
        
        engine.risk_manager.daily_pnl = 75.0
        engine.risk_manager.max_drawdown = 0.05
        
        status = engine.get_portfolio_status()
        
        assert 'portfolio_value' in status
        assert 'daily_pnl' in status
        assert 'total_unrealized_pnl' in status
        assert 'positions_count' in status
        assert 'positions' in status
        assert 'max_drawdown' in status
        assert 'is_running' in status
        
        assert status['positions_count'] == 1
        assert status['daily_pnl'] == 75.0
        assert status['max_drawdown'] == 0.05
        assert 'BTC-USD' in status['positions']
    
    @pytest.mark.asyncio
    async def test_market_data_retrieval(self):
        """Test market data retrieval."""
        engine = LiveTradingEngine(mode=TradingMode.PAPER)
        
        # Mock successful ticker response
        mock_ticker = {
            'price': '50000.00',
            'volume_24h': '1234.56'
        }
        
        with patch.object(engine.data_collector, 'get_current_ticker', 
                         return_value=mock_ticker):
            market_data = await engine._get_current_market_data('BTC-USD')
            
            assert market_data is not None
            assert market_data['price'] == 50000.0
            assert market_data['volume'] == 1234.56
            assert 'timestamp' in market_data
    
    @pytest.mark.asyncio
    async def test_market_data_retrieval_failure(self):
        """Test market data retrieval failure."""
        engine = LiveTradingEngine(mode=TradingMode.PAPER)
        
        # Mock failed ticker response
        with patch.object(engine.data_collector, 'get_current_ticker', 
                         return_value=None):
            market_data = await engine._get_current_market_data('BTC-USD')
            
            assert market_data is None
    
    def test_trading_mode_validation(self):
        """Test trading mode validation."""
        # Paper mode should always work
        paper_engine = LiveTradingEngine(mode=TradingMode.PAPER)
        assert paper_engine.mode == TradingMode.PAPER
        
        # Live mode requires additional validation (would be tested in integration)
        live_engine = LiveTradingEngine(mode=TradingMode.LIVE)
        assert live_engine.mode == TradingMode.LIVE
    
    @pytest.mark.performance
    @pytest.mark.asyncio
    async def test_trading_decision_performance(self, performance_threshold):
        """Test trading decision performance."""
        engine = LiveTradingEngine(mode=TradingMode.PAPER)
        
        # Mock fast responses
        mock_prediction = {
            'prediction': 0.015,
            'confidence': 0.8,
            'models_agreeing': 3,
            'strategy': 'conservative'
        }
        
        with patch.object(engine.ensemble_predictor, 'predict', return_value=mock_prediction):
            with patch.object(engine, '_get_current_market_data') as mock_market:
                mock_market.return_value = {
                    'price': 50000.0,
                    'volume': 100.0,
                    'timestamp': datetime.now()
                }
                
                import time
                start_time = time.time()
                
                await engine._process_symbol('BTC-USD')
                
                end_time = time.time()
                processing_time = end_time - start_time
                
                # Should complete quickly
                assert processing_time < performance_threshold['prediction_time']


if __name__ == '__main__':
    pytest.main([__file__, '-v'])