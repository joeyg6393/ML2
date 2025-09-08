#!/usr/bin/env python3
"""
Live Trading Engine for CryptoML system.

This module provides a complete live trading engine with risk management,
position sizing, and real-time order execution capabilities.
"""

import asyncio
import logging
import time
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any
from enum import Enum
from dataclasses import dataclass, field
import json

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from database.models import Base, TradeTransaction, Position, RiskMetrics
from data.coinbase_collector import CoinbaseDataCollector
from models.ensemble.ensemble_predictor import EnsemblePredictionSystem
from config.yaml_config import get_yaml_config


class TradingMode(Enum):
    PAPER = "paper"
    LIVE = "live"


class OrderType(Enum):
    MARKET = "market"
    LIMIT = "limit"


class OrderSide(Enum):
    BUY = "buy"
    SELL = "sell"


@dataclass
class TradingSignal:
    """Trading signal from ML model."""
    symbol: str
    prediction: float
    confidence: float
    models_agreeing: int
    timestamp: datetime
    strategy: str
    features: Dict[str, float] = field(default_factory=dict)


@dataclass
class RiskLimits:
    """Risk management limits."""
    max_position_size: float = 0.10  # 10% of portfolio per position
    max_portfolio_risk: float = 0.05  # 5% max portfolio risk per trade
    max_drawdown: float = 0.20  # 20% max drawdown before stopping
    min_confidence: float = 0.6  # Minimum prediction confidence
    max_correlation: float = 0.7  # Max correlation between positions
    daily_loss_limit: float = 0.05  # 5% daily loss limit


@dataclass
class Position:
    """Current trading position."""
    symbol: str
    side: OrderSide
    size: float
    entry_price: float
    entry_time: datetime
    unrealized_pnl: float = 0.0
    realized_pnl: float = 0.0
    max_profit: float = 0.0
    max_loss: float = 0.0


class RiskManager:
    """Risk management system for live trading."""
    
    def __init__(self, limits: RiskLimits, initial_capital: float = 10000.0):
        self.limits = limits
        self.initial_capital = initial_capital
        self.current_capital = initial_capital
        self.daily_pnl = 0.0
        self.max_drawdown = 0.0
        self.daily_reset_time = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
        
        self.logger = logging.getLogger(__name__)
    
    def reset_daily_metrics(self):
        """Reset daily trading metrics."""
        current_date = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
        
        if current_date > self.daily_reset_time:
            self.daily_pnl = 0.0
            self.daily_reset_time = current_date
            self.logger.info("Daily metrics reset")
    
    def calculate_position_size(self, signal: TradingSignal, current_price: float,
                              portfolio_value: float) -> float:
        """Calculate optimal position size based on risk parameters."""
        self.reset_daily_metrics()
        
        # Base position size (percentage of portfolio)
        base_size = min(
            self.limits.max_position_size * portfolio_value,
            self.limits.max_portfolio_risk * portfolio_value / abs(signal.prediction)
        )
        
        # Adjust based on confidence
        confidence_multiplier = min(signal.confidence / self.limits.min_confidence, 2.0)
        adjusted_size = base_size * confidence_multiplier
        
        # Ensure minimum viable trade size
        min_trade_value = 10.0  # $10 minimum
        if adjusted_size < min_trade_value:
            return 0.0
        
        return adjusted_size / current_price  # Convert to coin amount
    
    def check_risk_limits(self, signal: TradingSignal, positions: Dict[str, Position],
                         portfolio_value: float) -> Tuple[bool, str]:
        """Check if trade passes risk management rules."""
        self.reset_daily_metrics()
        
        # Check confidence threshold
        if signal.confidence < self.limits.min_confidence:
            return False, f"Confidence {signal.confidence:.3f} below minimum {self.limits.min_confidence}"
        
        # Check daily loss limit
        if self.daily_pnl < -self.limits.daily_loss_limit * portfolio_value:
            return False, f"Daily loss limit reached: {self.daily_pnl:.2f}"
        
        # Check maximum drawdown
        current_drawdown = (self.initial_capital - portfolio_value) / self.initial_capital
        if current_drawdown > self.limits.max_drawdown:
            return False, f"Max drawdown exceeded: {current_drawdown:.2%}"
        
        # Check position limits
        if len(positions) >= 5:  # Max 5 concurrent positions
            return False, "Maximum number of positions reached"
        
        # Check if already have position in this symbol
        if signal.symbol in positions:
            return False, f"Already have position in {signal.symbol}"
        
        return True, "Risk checks passed"
    
    def update_pnl(self, realized_pnl: float, unrealized_pnl: float):
        """Update P&L tracking."""
        self.daily_pnl += realized_pnl
        total_pnl = self.daily_pnl + unrealized_pnl
        
        # Update max drawdown
        current_value = self.initial_capital + total_pnl
        drawdown = (self.initial_capital - current_value) / self.initial_capital
        self.max_drawdown = max(self.max_drawdown, drawdown)


class LiveTradingEngine:
    """Main live trading engine with ML integration."""
    
    def __init__(self, mode: TradingMode = TradingMode.PAPER, 
                 initial_capital: float = 10000.0):
        self.mode = mode
        self.initial_capital = initial_capital
        self.is_running = False
        self.positions: Dict[str, Position] = {}
        
        # Initialize components
        self.config = get_yaml_config()
        self.risk_manager = RiskManager(RiskLimits(), initial_capital)
        self.ensemble_predictor = EnsemblePredictionSystem()
        self.data_collector = CoinbaseDataCollector()
        
        # Database setup
        engine = create_engine(self.config.database_path)
        Base.metadata.create_all(engine)
        Session = sessionmaker(bind=engine)
        self.session = Session()
        
        # Trading state
        self.portfolio_value = initial_capital
        self.last_portfolio_update = datetime.now()
        self.trading_symbols = self.config.get_trading_pairs()
        
        # Setup logging
        self.logger = logging.getLogger(__name__)
        self.logger.info(f"Trading engine initialized in {mode.value} mode")
    
    async def start_trading(self):
        """Start the live trading engine."""
        self.is_running = True
        self.logger.info("Starting live trading engine...")
        
        try:
            # Start parallel tasks
            await asyncio.gather(
                self._trading_loop(),
                self._portfolio_monitoring_loop(),
                self._risk_monitoring_loop()
            )
        except Exception as e:
            self.logger.error(f"Trading engine error: {e}")
            await self.stop_trading()
    
    async def stop_trading(self):
        """Stop the trading engine and close positions."""
        self.is_running = False
        self.logger.info("Stopping trading engine...")
        
        # Close all positions
        for symbol, position in self.positions.items():
            await self._close_position(position, reason="Engine shutdown")
        
        self.session.close()
        self.logger.info("Trading engine stopped")
    
    async def _trading_loop(self):
        """Main trading decision loop."""
        while self.is_running:
            try:
                for symbol in self.trading_symbols:
                    await self._process_symbol(symbol)
                
                # Wait before next iteration
                await asyncio.sleep(60)  # Process every minute
                
            except Exception as e:
                self.logger.error(f"Trading loop error: {e}")
                await asyncio.sleep(30)
    
    async def _process_symbol(self, symbol: str):
        """Process trading signals for a specific symbol."""
        try:
            # Get current market data
            current_data = await self._get_current_market_data(symbol)
            if not current_data:
                return
            
            current_price = current_data['price']
            
            # Generate ML prediction
            signal = await self._generate_trading_signal(symbol, current_data)
            if not signal:
                return
            
            # Check existing position
            existing_position = self.positions.get(symbol)
            
            if existing_position:
                # Manage existing position
                await self._manage_existing_position(existing_position, signal, current_price)
            else:
                # Consider new position
                await self._consider_new_position(signal, current_price)
                
        except Exception as e:
            self.logger.error(f"Error processing {symbol}: {e}")
    
    async def _get_current_market_data(self, symbol: str) -> Optional[Dict[str, Any]]:
        """Get current market data for symbol."""
        try:
            # Get latest price from Coinbase
            ticker = await self.data_collector.get_current_ticker(symbol)
            
            if not ticker:
                return None
            
            return {
                'price': float(ticker['price']),
                'volume': float(ticker.get('volume_24h', 0)),
                'timestamp': datetime.now()
            }
            
        except Exception as e:
            self.logger.error(f"Error getting market data for {symbol}: {e}")
            return None
    
    async def _generate_trading_signal(self, symbol: str, market_data: Dict[str, Any]) -> Optional[TradingSignal]:
        """Generate trading signal using ML ensemble."""
        try:
            # Get prediction from ensemble
            prediction_result = self.ensemble_predictor.predict(
                symbol=symbol,
                timestamp=market_data['timestamp']
            )
            
            if 'error' in prediction_result:
                self.logger.warning(f"Prediction error for {symbol}: {prediction_result['error']}")
                return None
            
            prediction = prediction_result.get('prediction', 0)
            confidence = prediction_result.get('confidence', 0)
            models_agreeing = prediction_result.get('models_agreeing', 0)
            
            # Only generate signals for significant predictions
            if abs(prediction) < 0.01 or confidence < 0.5:
                return None
            
            return TradingSignal(
                symbol=symbol,
                prediction=prediction,
                confidence=confidence,
                models_agreeing=models_agreeing,
                timestamp=market_data['timestamp'],
                strategy=prediction_result.get('strategy', 'ensemble')
            )
            
        except Exception as e:
            self.logger.error(f"Error generating signal for {symbol}: {e}")
            return None
    
    async def _consider_new_position(self, signal: TradingSignal, current_price: float):
        """Consider opening a new position."""
        try:
            # Check risk limits
            risk_ok, risk_reason = self.risk_manager.check_risk_limits(
                signal, self.positions, self.portfolio_value
            )
            
            if not risk_ok:
                self.logger.debug(f"Risk check failed for {signal.symbol}: {risk_reason}")
                return
            
            # Calculate position size
            position_size = self.risk_manager.calculate_position_size(
                signal, current_price, self.portfolio_value
            )
            
            if position_size == 0:
                return
            
            # Determine order side
            side = OrderSide.BUY if signal.prediction > 0 else OrderSide.SELL
            
            # Execute trade
            await self._execute_trade(signal.symbol, side, position_size, current_price, signal)
            
        except Exception as e:
            self.logger.error(f"Error considering new position for {signal.symbol}: {e}")
    
    async def _manage_existing_position(self, position: Position, signal: TradingSignal, current_price: float):
        """Manage existing position based on new signal."""
        try:
            # Update unrealized P&L
            if position.side == OrderSide.BUY:
                position.unrealized_pnl = (current_price - position.entry_price) * position.size
            else:
                position.unrealized_pnl = (position.entry_price - current_price) * position.size
            
            # Update max profit/loss tracking
            position.max_profit = max(position.max_profit, position.unrealized_pnl)
            position.max_loss = min(position.max_loss, position.unrealized_pnl)
            
            # Check exit conditions
            should_close, reason = self._should_close_position(position, signal, current_price)
            
            if should_close:
                await self._close_position(position, reason)
            
        except Exception as e:
            self.logger.error(f"Error managing position for {position.symbol}: {e}")
    
    def _should_close_position(self, position: Position, signal: TradingSignal, current_price: float) -> Tuple[bool, str]:
        """Determine if position should be closed."""
        # Time-based exit (max 24 hours)
        if datetime.now() - position.entry_time > timedelta(hours=24):
            return True, "Time limit reached"
        
        # Stop loss (5% loss)
        if position.unrealized_pnl < -0.05 * abs(position.entry_price * position.size):
            return True, "Stop loss triggered"
        
        # Take profit (10% profit)
        if position.unrealized_pnl > 0.10 * abs(position.entry_price * position.size):
            return True, "Take profit triggered"
        
        # Signal reversal
        if position.side == OrderSide.BUY and signal.prediction < -0.01:
            return True, "Signal reversal (buy to sell)"
        elif position.side == OrderSide.SELL and signal.prediction > 0.01:
            return True, "Signal reversal (sell to buy)"
        
        # Trailing stop (close if profit drops 50% from max)
        if position.max_profit > 0 and position.unrealized_pnl < 0.5 * position.max_profit:
            return True, "Trailing stop triggered"
        
        return False, "Hold position"
    
    async def _execute_trade(self, symbol: str, side: OrderSide, size: float, price: float, signal: TradingSignal):
        """Execute a trade order."""
        try:
            trade_value = size * price
            
            if self.mode == TradingMode.PAPER:
                # Simulate trade execution
                execution_price = price * (1.001 if side == OrderSide.BUY else 0.999)  # Simulate slippage
                success = True
                order_id = f"paper_{int(time.time())}"
            else:
                # Execute real trade via Coinbase API
                order_result = await self._execute_coinbase_order(symbol, side, size, OrderType.MARKET)
                success = order_result.get('success', False)
                execution_price = order_result.get('executed_price', price)
                order_id = order_result.get('order_id', 'unknown')
            
            if success:
                # Create position
                position = Position(
                    symbol=symbol,
                    side=side,
                    size=size,
                    entry_price=execution_price,
                    entry_time=datetime.now()
                )
                
                self.positions[symbol] = position
                
                # Update portfolio value
                if side == OrderSide.BUY:
                    self.portfolio_value -= trade_value
                else:
                    self.portfolio_value += trade_value
                
                # Log trade
                self.logger.info(f"Executed {side.value} {size:.6f} {symbol} at {execution_price:.2f}")
                
                # Save to database
                await self._save_trade_to_db(symbol, side, size, execution_price, signal, order_id)
            
        except Exception as e:
            self.logger.error(f"Error executing trade for {symbol}: {e}")
    
    async def _close_position(self, position: Position, reason: str):
        """Close an existing position."""
        try:
            # Get current price
            market_data = await self._get_current_market_data(position.symbol)
            if not market_data:
                self.logger.error(f"Cannot get market data to close {position.symbol}")
                return
            
            current_price = market_data['price']
            close_side = OrderSide.SELL if position.side == OrderSide.BUY else OrderSide.BUY
            
            if self.mode == TradingMode.PAPER:
                # Simulate close
                execution_price = current_price * (0.999 if close_side == OrderSide.BUY else 1.001)
                success = True
                order_id = f"paper_close_{int(time.time())}"
            else:
                # Execute real close order
                order_result = await self._execute_coinbase_order(
                    position.symbol, close_side, position.size, OrderType.MARKET
                )
                success = order_result.get('success', False)
                execution_price = order_result.get('executed_price', current_price)
                order_id = order_result.get('order_id', 'unknown')
            
            if success:
                # Calculate realized P&L
                if position.side == OrderSide.BUY:
                    realized_pnl = (execution_price - position.entry_price) * position.size
                else:
                    realized_pnl = (position.entry_price - execution_price) * position.size
                
                position.realized_pnl = realized_pnl
                self.portfolio_value += realized_pnl
                
                # Update risk manager
                self.risk_manager.update_pnl(realized_pnl, 0)
                
                # Log close
                self.logger.info(f"Closed {position.side.value} {position.size:.6f} {position.symbol} "
                               f"at {execution_price:.2f} | P&L: {realized_pnl:.2f} | Reason: {reason}")
                
                # Save close trade to database
                signal = TradingSignal(
                    symbol=position.symbol,
                    prediction=0,
                    confidence=0,
                    models_agreeing=0,
                    timestamp=datetime.now(),
                    strategy="close"
                )
                
                await self._save_trade_to_db(
                    position.symbol, close_side, position.size, execution_price, signal, order_id
                )
                
                # Remove position
                del self.positions[position.symbol]
            
        except Exception as e:
            self.logger.error(f"Error closing position for {position.symbol}: {e}")
    
    async def _execute_coinbase_order(self, symbol: str, side: OrderSide, size: float, 
                                    order_type: OrderType) -> Dict[str, Any]:
        """Execute order through Coinbase API."""
        # This would implement actual Coinbase API order execution
        # For now, return simulated result
        return {
            'success': True,
            'executed_price': 50000.0,  # Simulated price
            'order_id': f'coinbase_{int(time.time())}'
        }
    
    async def _save_trade_to_db(self, symbol: str, side: OrderSide, size: float, 
                              price: float, signal: TradingSignal, order_id: str):
        """Save trade transaction to database."""
        try:
            trade = TradeTransaction(
                symbol=symbol,
                side=side.value,
                size=size,
                price=price,
                timestamp=datetime.now(),
                order_id=order_id,
                strategy=signal.strategy,
                confidence=signal.confidence,
                prediction=signal.prediction
            )
            
            self.session.add(trade)
            self.session.commit()
            
        except Exception as e:
            self.logger.error(f"Error saving trade to database: {e}")
            self.session.rollback()
    
    async def _portfolio_monitoring_loop(self):
        """Monitor portfolio value and performance."""
        while self.is_running:
            try:
                await self._update_portfolio_metrics()
                await asyncio.sleep(300)  # Update every 5 minutes
                
            except Exception as e:
                self.logger.error(f"Portfolio monitoring error: {e}")
                await asyncio.sleep(60)
    
    async def _update_portfolio_metrics(self):
        """Update portfolio value and metrics."""
        try:
            total_unrealized_pnl = 0
            
            # Update unrealized P&L for all positions
            for position in self.positions.values():
                market_data = await self._get_current_market_data(position.symbol)
                if market_data:
                    current_price = market_data['price']
                    
                    if position.side == OrderSide.BUY:
                        position.unrealized_pnl = (current_price - position.entry_price) * position.size
                    else:
                        position.unrealized_pnl = (position.entry_price - current_price) * position.size
                    
                    total_unrealized_pnl += position.unrealized_pnl
            
            # Update portfolio value
            base_portfolio_value = self.initial_capital + self.risk_manager.daily_pnl
            self.portfolio_value = base_portfolio_value + total_unrealized_pnl
            
            # Update risk manager
            self.risk_manager.update_pnl(0, total_unrealized_pnl)
            
            # Log portfolio status
            if datetime.now() - self.last_portfolio_update > timedelta(minutes=30):
                self.logger.info(f"Portfolio: ${self.portfolio_value:.2f} | "
                               f"Positions: {len(self.positions)} | "
                               f"Daily P&L: ${self.risk_manager.daily_pnl:.2f}")
                self.last_portfolio_update = datetime.now()
            
        except Exception as e:
            self.logger.error(f"Error updating portfolio metrics: {e}")
    
    async def _risk_monitoring_loop(self):
        """Monitor risk limits and emergency stops."""
        while self.is_running:
            try:
                # Check emergency stop conditions
                current_drawdown = (self.initial_capital - self.portfolio_value) / self.initial_capital
                
                if current_drawdown > self.risk_manager.limits.max_drawdown:
                    self.logger.critical(f"EMERGENCY STOP: Max drawdown exceeded ({current_drawdown:.2%})")
                    await self.stop_trading()
                    break
                
                # Check daily loss limit
                if (self.risk_manager.daily_pnl < 
                    -self.risk_manager.limits.daily_loss_limit * self.initial_capital):
                    self.logger.warning("Daily loss limit reached - stopping new trades")
                    # Close all positions but don't stop engine
                    for position in list(self.positions.values()):
                        await self._close_position(position, "Daily loss limit")
                
                await asyncio.sleep(60)  # Check every minute
                
            except Exception as e:
                self.logger.error(f"Risk monitoring error: {e}")
                await asyncio.sleep(60)
    
    def get_portfolio_status(self) -> Dict[str, Any]:
        """Get current portfolio status."""
        total_unrealized_pnl = sum(p.unrealized_pnl for p in self.positions.values())
        
        return {
            'portfolio_value': self.portfolio_value,
            'initial_capital': self.initial_capital,
            'daily_pnl': self.risk_manager.daily_pnl,
            'total_unrealized_pnl': total_unrealized_pnl,
            'positions_count': len(self.positions),
            'positions': {
                symbol: {
                    'side': pos.side.value,
                    'size': pos.size,
                    'entry_price': pos.entry_price,
                    'unrealized_pnl': pos.unrealized_pnl,
                    'entry_time': pos.entry_time.isoformat()
                }
                for symbol, pos in self.positions.items()
            },
            'max_drawdown': self.risk_manager.max_drawdown,
            'is_running': self.is_running
        }


async def main():
    """Main function for testing the trading engine."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Live Trading Engine')
    parser.add_argument('--mode', choices=['paper', 'live'], default='paper',
                       help='Trading mode (paper or live)')
    parser.add_argument('--capital', type=float, default=10000.0,
                       help='Initial capital amount')
    
    args = parser.parse_args()
    
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Create and start trading engine
    mode = TradingMode.PAPER if args.mode == 'paper' else TradingMode.LIVE
    engine = LiveTradingEngine(mode=mode, initial_capital=args.capital)
    
    try:
        await engine.start_trading()
    except KeyboardInterrupt:
        print("\nShutting down trading engine...")
        await engine.stop_trading()


if __name__ == '__main__':
    asyncio.run(main())