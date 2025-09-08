"""
Event-driven backtesting engine for CryptoML trading system.

This module implements a comprehensive backtesting framework that simulates
realistic trading conditions with proper order execution, slippage, and
look-ahead bias prevention. Based on current research in algorithmic trading
backtesting best practices.
"""

import logging
import numpy as np
import pandas as pd
from datetime import datetime, timezone, timedelta
from typing import Dict, List, Tuple, Optional, Any, Union
from dataclasses import dataclass, field
from enum import Enum
from collections import deque
import uuid

from config.yaml_config import get_yaml_config
from database.database import get_database_manager, db_session_scope
from database.models import OHLCVData, Trades, BacktestResults, SystemEvents
from models.ensemble.ensemble_predictor import EnsemblePredictor, create_ensemble_predictor


logger = logging.getLogger(__name__)


class OrderType(Enum):
    """Order types for trading."""
    MARKET = "market"
    LIMIT = "limit"
    STOP = "stop"
    STOP_LIMIT = "stop_limit"


class OrderSide(Enum):
    """Order sides."""
    BUY = "buy"
    SELL = "sell"


class OrderStatus(Enum):
    """Order execution status."""
    PENDING = "pending"
    FILLED = "filled"
    PARTIAL = "partial"
    CANCELLED = "cancelled"
    REJECTED = "rejected"


@dataclass
class Order:
    """Represents a trading order."""
    order_id: str
    symbol: str
    side: OrderSide
    order_type: OrderType
    quantity: float
    price: Optional[float] = None  # None for market orders
    stop_price: Optional[float] = None  # For stop orders
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    status: OrderStatus = OrderStatus.PENDING
    filled_quantity: float = 0.0
    filled_price: Optional[float] = None
    strategy_name: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Position:
    """Represents a trading position."""
    symbol: str
    quantity: float = 0.0
    average_price: float = 0.0
    current_price: float = 0.0
    unrealized_pnl: float = 0.0
    realized_pnl: float = 0.0
    total_fees: float = 0.0
    entry_timestamp: Optional[datetime] = None
    
    def update_price(self, new_price: float) -> None:
        """Update current price and unrealized P&L."""
        self.current_price = new_price
        if self.quantity != 0:
            self.unrealized_pnl = (new_price - self.average_price) * self.quantity
    
    def add_trade(self, quantity: float, price: float, fees: float = 0.0) -> None:
        """Add a trade to this position."""
        if self.quantity == 0:
            # Opening position
            self.quantity = quantity
            self.average_price = price
            self.entry_timestamp = datetime.now(timezone.utc)
        else:
            # Adding to or reducing position
            if np.sign(quantity) == np.sign(self.quantity):
                # Adding to position
                total_cost = (self.quantity * self.average_price) + (quantity * price)
                self.quantity += quantity
                self.average_price = total_cost / self.quantity if self.quantity != 0 else 0
            else:
                # Reducing or reversing position
                if abs(quantity) >= abs(self.quantity):
                    # Closing or reversing position
                    closing_pnl = (price - self.average_price) * self.quantity
                    self.realized_pnl += closing_pnl
                    
                    remaining_quantity = quantity + self.quantity  # Will be 0 or opposite sign
                    if remaining_quantity == 0:
                        # Position closed
                        self.quantity = 0
                        self.average_price = 0
                        self.unrealized_pnl = 0
                    else:
                        # Position reversed
                        self.quantity = remaining_quantity
                        self.average_price = price
                else:
                    # Partial close
                    closing_quantity = -quantity  # Amount being closed
                    closing_pnl = (price - self.average_price) * closing_quantity
                    self.realized_pnl += closing_pnl
                    self.quantity += quantity
        
        self.total_fees += fees
        self.update_price(price)


@dataclass
class Portfolio:
    """Represents a trading portfolio."""
    initial_capital: float
    cash: float
    positions: Dict[str, Position] = field(default_factory=dict)
    total_fees: float = 0.0
    total_trades: int = 0
    
    @property
    def total_value(self) -> float:
        """Calculate total portfolio value."""
        positions_value = sum(pos.quantity * pos.current_price for pos in self.positions.values())
        return self.cash + positions_value
    
    @property
    def total_pnl(self) -> float:
        """Calculate total P&L."""
        return self.total_value - self.initial_capital
    
    @property
    def unrealized_pnl(self) -> float:
        """Calculate total unrealized P&L."""
        return sum(pos.unrealized_pnl for pos in self.positions.values())
    
    @property
    def realized_pnl(self) -> float:
        """Calculate total realized P&L."""
        return sum(pos.realized_pnl for pos in self.positions.values())
    
    def get_position(self, symbol: str) -> Position:
        """Get position for a symbol."""
        if symbol not in self.positions:
            self.positions[symbol] = Position(symbol)
        return self.positions[symbol]
    
    def update_prices(self, prices: Dict[str, float]) -> None:
        """Update current prices for all positions."""
        for symbol, price in prices.items():
            if symbol in self.positions:
                self.positions[symbol].update_price(price)


class BacktestEngine:
    """Event-driven backtesting engine with realistic trading simulation."""
    
    def __init__(self, initial_capital: float = 10000.0, 
                 strategy_name: str = "ensemble_strategy"):
        """Initialize backtesting engine.
        
        Args:
            initial_capital: Starting capital for backtest
            strategy_name: Name of trading strategy
        """
        self.initial_capital = initial_capital
        self.strategy_name = strategy_name
        self.db_manager = get_database_manager()
        
        # Load backtesting configuration
        yaml_config = get_yaml_config()
        self.backtest_config = yaml_config.get_backtesting_config()
        
        # Trading costs
        self.maker_fee = self.backtest_config.transaction_costs['maker_fee']
        self.taker_fee = self.backtest_config.transaction_costs['taker_fee']
        self.slippage = self.backtest_config.slippage
        
        # Portfolio and positions
        self.portfolio = Portfolio(initial_capital, initial_capital)
        
        # Order management
        self.pending_orders: List[Order] = []
        self.executed_trades: List[Dict[str, Any]] = []
        
        # Event tracking
        self.current_time = None
        self.current_prices = {}
        self.price_history = deque(maxlen=1000)
        
        # Performance tracking
        self.equity_curve = []
        self.performance_metrics = {}
        self.daily_returns = []
        
        # Risk management
        self.max_position_size = 0.2  # 20% of portfolio per position
        self.max_total_exposure = 1.0  # 100% total exposure
        self.stop_loss_pct = 0.03  # 3% stop loss
        
        logger.info(f"Initialized backtest engine: ${initial_capital:.2f} capital")
    
    def add_price_data(self, timestamp: datetime, symbol: str, 
                      ohlcv: Dict[str, float]) -> None:
        """Add new price data point (simulates live market feed).
        
        Args:
            timestamp: Data timestamp
            symbol: Trading pair symbol
            ohlcv: OHLCV price data
        """
        self.current_time = timestamp
        self.current_prices[symbol] = ohlcv['close']
        
        # Store price history
        self.price_history.append({
            'timestamp': timestamp,
            'symbol': symbol,
            'close': ohlcv['close'],
            'volume': ohlcv['volume']
        })
        
        # Update portfolio positions
        self.portfolio.update_prices({symbol: ohlcv['close']})
        
        # Process pending orders
        self._process_pending_orders(timestamp, symbol, ohlcv)
        
        # Record equity curve
        self.equity_curve.append({
            'timestamp': timestamp,
            'total_value': self.portfolio.total_value,
            'cash': self.portfolio.cash,
            'unrealized_pnl': self.portfolio.unrealized_pnl,
            'realized_pnl': self.portfolio.realized_pnl
        })
    
    def place_order(self, symbol: str, side: OrderSide, quantity: float,
                   order_type: OrderType = OrderType.MARKET,
                   price: Optional[float] = None,
                   stop_price: Optional[float] = None,
                   strategy_name: str = None) -> str:
        """Place a trading order.
        
        Args:
            symbol: Trading pair symbol
            side: Order side (BUY/SELL)
            quantity: Order quantity (positive value)
            order_type: Type of order
            price: Limit price (for limit orders)
            stop_price: Stop price (for stop orders)
            strategy_name: Strategy placing the order
            
        Returns:
            Order ID
        """
        if quantity <= 0:
            raise ValueError("Quantity must be positive")
        
        # Generate unique order ID
        order_id = str(uuid.uuid4())
        
        # Validate order
        if not self._validate_order(symbol, side, quantity, price):
            logger.warning(f"Order validation failed: {side.value} {quantity} {symbol}")
            return None
        
        # Create order
        order = Order(
            order_id=order_id,
            symbol=symbol,
            side=side,
            order_type=order_type,
            quantity=quantity,
            price=price,
            stop_price=stop_price,
            timestamp=self.current_time or datetime.now(timezone.utc),
            strategy_name=strategy_name or self.strategy_name
        )
        
        # Process immediately if market order, otherwise add to pending
        if order_type == OrderType.MARKET:
            self._execute_market_order(order)
        else:
            self.pending_orders.append(order)
            logger.debug(f"Added pending {order_type.value} order: {order_id}")
        
        return order_id
    
    def _validate_order(self, symbol: str, side: OrderSide, quantity: float,
                       price: Optional[float] = None) -> bool:
        """Validate order parameters and risk limits."""
        current_price = self.current_prices.get(symbol, 0)
        if current_price <= 0:
            logger.error(f"No price data available for {symbol}")
            return False
        
        # Calculate order value
        order_price = price if price else current_price
        order_value = quantity * order_price
        
        if side == OrderSide.BUY:
            # Check if enough cash
            if order_value > self.portfolio.cash:
                logger.warning(f"Insufficient cash: need ${order_value:.2f}, have ${self.portfolio.cash:.2f}")
                return False
            
            # Check position size limits
            position_pct = order_value / self.portfolio.total_value
            if position_pct > self.max_position_size:
                logger.warning(f"Position size too large: {position_pct:.1%} > {self.max_position_size:.1%}")
                return False
        
        else:  # SELL
            position = self.portfolio.get_position(symbol)
            if position.quantity < quantity:
                logger.warning(f"Insufficient position: need {quantity}, have {position.quantity}")
                return False
        
        return True
    
    def _execute_market_order(self, order: Order) -> bool:
        """Execute a market order immediately."""
        if order.symbol not in self.current_prices:
            logger.error(f"Cannot execute market order - no price for {order.symbol}")
            order.status = OrderStatus.REJECTED
            return False
        
        # Get execution price with slippage
        base_price = self.current_prices[order.symbol]
        execution_price = self._apply_slippage(base_price, order.side, order.quantity)
        
        # Calculate fees
        fees = self._calculate_fees(order.quantity * execution_price, order.order_type)
        
        # Execute trade
        return self._execute_trade(order, execution_price, order.quantity, fees)
    
    def _process_pending_orders(self, timestamp: datetime, symbol: str, 
                              ohlcv: Dict[str, float]) -> None:
        """Process pending limit and stop orders."""
        executed_orders = []
        
        for order in self.pending_orders:
            if order.symbol != symbol:
                continue
            
            executed = False
            
            if order.order_type == OrderType.LIMIT:
                executed = self._check_limit_order(order, ohlcv)
            elif order.order_type == OrderType.STOP:
                executed = self._check_stop_order(order, ohlcv)
            
            if executed:
                executed_orders.append(order)
        
        # Remove executed orders from pending list
        for order in executed_orders:
            self.pending_orders.remove(order)
    
    def _check_limit_order(self, order: Order, ohlcv: Dict[str, float]) -> bool:
        """Check if limit order should be executed."""
        if order.side == OrderSide.BUY:
            # Buy limit: execute if market price <= limit price
            if ohlcv['low'] <= order.price:
                execution_price = min(order.price, ohlcv['open'])  # Get better price if possible
                execution_price = self._apply_slippage(execution_price, order.side, order.quantity)
                fees = self._calculate_fees(order.quantity * execution_price, order.order_type)
                return self._execute_trade(order, execution_price, order.quantity, fees)
        
        else:  # SELL
            # Sell limit: execute if market price >= limit price
            if ohlcv['high'] >= order.price:
                execution_price = max(order.price, ohlcv['open'])  # Get better price if possible
                execution_price = self._apply_slippage(execution_price, order.side, order.quantity)
                fees = self._calculate_fees(order.quantity * execution_price, order.order_type)
                return self._execute_trade(order, execution_price, order.quantity, fees)
        
        return False
    
    def _check_stop_order(self, order: Order, ohlcv: Dict[str, float]) -> bool:
        """Check if stop order should be triggered."""
        if order.side == OrderSide.SELL and order.stop_price:
            # Stop loss: trigger if price falls to or below stop price
            if ohlcv['low'] <= order.stop_price:
                # Execute at market price (could be worse than stop price)
                execution_price = min(order.stop_price, ohlcv['open'])
                execution_price = self._apply_slippage(execution_price, order.side, order.quantity)
                fees = self._calculate_fees(order.quantity * execution_price, OrderType.MARKET)
                return self._execute_trade(order, execution_price, order.quantity, fees)
        
        return False
    
    def _apply_slippage(self, base_price: float, side: OrderSide, quantity: float) -> float:
        """Apply slippage based on order size and direction."""
        # Simple slippage model - could be enhanced with volume-based slippage
        slippage_factor = self.slippage
        
        # Larger orders get more slippage
        size_multiplier = min(2.0, 1.0 + (quantity / 1000.0))  # Increase slippage for large orders
        
        if side == OrderSide.BUY:
            # Buying pays higher price
            return base_price * (1 + slippage_factor * size_multiplier)
        else:
            # Selling receives lower price
            return base_price * (1 - slippage_factor * size_multiplier)
    
    def _calculate_fees(self, trade_value: float, order_type: OrderType) -> float:
        """Calculate trading fees based on order type."""
        if order_type == OrderType.LIMIT:
            return trade_value * self.maker_fee
        else:
            return trade_value * self.taker_fee
    
    def _execute_trade(self, order: Order, price: float, quantity: float, fees: float) -> bool:
        """Execute a trade and update portfolio."""
        try:
            # Update portfolio position
            position = self.portfolio.get_position(order.symbol)
            trade_quantity = quantity if order.side == OrderSide.BUY else -quantity
            
            position.add_trade(trade_quantity, price, fees)
            
            # Update portfolio cash
            trade_value = quantity * price
            if order.side == OrderSide.BUY:
                self.portfolio.cash -= (trade_value + fees)
            else:
                self.portfolio.cash += (trade_value - fees)
            
            # Update portfolio totals
            self.portfolio.total_fees += fees
            self.portfolio.total_trades += 1
            
            # Update order status
            order.status = OrderStatus.FILLED
            order.filled_quantity = quantity
            order.filled_price = price
            
            # Record trade
            trade_record = {
                'order_id': order.order_id,
                'timestamp': self.current_time,
                'symbol': order.symbol,
                'side': order.side.value,
                'quantity': quantity,
                'price': price,
                'total_value': trade_value,
                'fees': fees,
                'trade_type': 'backtest',
                'strategy_name': order.strategy_name,
                'portfolio_value_before': self.portfolio.total_value + (trade_value if order.side == OrderSide.SELL else -(trade_value + fees)),
                'portfolio_value_after': self.portfolio.total_value
            }
            
            self.executed_trades.append(trade_record)
            
            logger.debug(f"Executed {order.side.value}: {quantity} {order.symbol} @ {price:.4f} "
                        f"(fees: ${fees:.2f})")
            
            return True
            
        except Exception as e:
            logger.error(f"Trade execution failed: {e}")
            order.status = OrderStatus.REJECTED
            return False
    
    def run_backtest(self, symbol: str, start_date: str, end_date: str,
                    ensemble_predictor: EnsemblePredictor = None) -> Dict[str, Any]:
        """Run complete backtest for a symbol and date range.
        
        Args:
            symbol: Trading pair symbol
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)
            ensemble_predictor: Optional ensemble predictor for signals
            
        Returns:
            Backtest results dictionary
        """
        logger.info(f"Running backtest for {symbol} from {start_date} to {end_date}")
        
        start_time = datetime.fromisoformat(start_date).replace(tzinfo=timezone.utc)
        end_time = datetime.fromisoformat(end_date).replace(tzinfo=timezone.utc)
        
        # Load historical data
        historical_data = self._load_historical_data(symbol, start_time, end_time)
        
        if historical_data.empty:
            return {'error': 'No historical data available'}
        
        # Initialize ensemble predictor if not provided
        if ensemble_predictor is None:
            ensemble_predictor = create_ensemble_predictor(symbol)
            if not ensemble_predictor.is_ready:
                logger.warning("Ensemble predictor not ready - using simple strategy")
                ensemble_predictor = None
        
        # Process each data point chronologically
        for _, row in historical_data.iterrows():
            timestamp = row['timestamp']
            ohlcv = {
                'open': row['open'],
                'high': row['high'],
                'low': row['low'],
                'close': row['close'],
                'volume': row['volume']
            }
            
            # Add price data
            self.add_price_data(timestamp, symbol, ohlcv)
            
            # Generate trading signals
            signal = self._generate_signal(timestamp, symbol, ensemble_predictor)
            
            # Execute trading logic
            if signal:
                self._execute_signal(symbol, signal)
        
        # Calculate final performance metrics
        results = self._calculate_performance_metrics(symbol, start_date, end_date)
        
        # Store backtest results
        self._store_backtest_results(results)
        
        logger.info(f"Backtest completed: {results['total_return']:.2%} return, "
                   f"{results['sharpe_ratio']:.2f} Sharpe ratio")
        
        return results
    
    def _load_historical_data(self, symbol: str, start_time: datetime, 
                            end_time: datetime) -> pd.DataFrame:
        """Load historical OHLCV data for backtesting."""
        try:
            with db_session_scope() as session:
                candles = session.query(OHLCVData).filter(
                    OHLCVData.symbol == symbol,
                    OHLCVData.timestamp >= start_time,
                    OHLCVData.timestamp <= end_time
                ).order_by(OHLCVData.timestamp.asc()).all()
                
                if not candles:
                    return pd.DataFrame()
                
                data = []
                for candle in candles:
                    data.append({
                        'timestamp': candle.timestamp,
                        'open': float(candle.open),
                        'high': float(candle.high),
                        'low': float(candle.low),
                        'close': float(candle.close),
                        'volume': float(candle.volume)
                    })
                
                return pd.DataFrame(data)
                
        except Exception as e:
            logger.error(f"Failed to load historical data: {e}")
            return pd.DataFrame()
    
    def _generate_signal(self, timestamp: datetime, symbol: str,
                        ensemble_predictor: EnsemblePredictor = None) -> Optional[Dict[str, Any]]:
        """Generate trading signal based on ensemble predictions or simple strategy."""
        if ensemble_predictor and ensemble_predictor.is_ready:
            try:
                # Get ensemble prediction
                prediction_result = ensemble_predictor.predict(timestamp)
                
                # Convert prediction to trading signal
                prediction = prediction_result.ensemble_prediction
                confidence = prediction_result.ensemble_confidence
                
                # Simple signal generation based on prediction and confidence
                if confidence > 0.6:  # Only trade with high confidence
                    if prediction > 0.002:  # Predicted return > 0.2%
                        return {
                            'action': 'buy',
                            'confidence': confidence,
                            'prediction': prediction,
                            'reason': 'ensemble_bullish'
                        }
                    elif prediction < -0.002:  # Predicted return < -0.2%
                        return {
                            'action': 'sell',
                            'confidence': confidence,
                            'prediction': prediction,
                            'reason': 'ensemble_bearish'
                        }
                
            except Exception as e:
                logger.debug(f"Ensemble prediction failed: {e}")
        
        # Fallback: simple momentum strategy
        if len(self.price_history) >= 20:
            recent_prices = [p['close'] for p in list(self.price_history)[-20:] if p['symbol'] == symbol]
            
            if len(recent_prices) >= 10:
                short_ma = np.mean(recent_prices[-5:])
                long_ma = np.mean(recent_prices[-20:])
                
                if short_ma > long_ma * 1.01:  # 1% threshold
                    return {
                        'action': 'buy',
                        'confidence': 0.5,
                        'reason': 'momentum_bullish'
                    }
                elif short_ma < long_ma * 0.99:  # 1% threshold
                    return {
                        'action': 'sell',
                        'confidence': 0.5,
                        'reason': 'momentum_bearish'
                    }
        
        return None
    
    def _execute_signal(self, symbol: str, signal: Dict[str, Any]) -> None:
        """Execute trading signal."""
        action = signal['action']
        confidence = signal['confidence']
        current_price = self.current_prices.get(symbol, 0)
        
        if current_price <= 0:
            return
        
        position = self.portfolio.get_position(symbol)
        portfolio_value = self.portfolio.total_value
        
        # Calculate position size based on confidence and risk management
        base_position_size = min(0.1, confidence * 0.2)  # Max 10% per trade, scaled by confidence
        max_trade_value = portfolio_value * base_position_size
        
        if action == 'buy' and position.quantity <= 0:
            # Enter or increase long position
            quantity = max_trade_value / current_price
            
            # Check if we have enough cash
            required_cash = quantity * current_price * 1.01  # Include fees buffer
            if required_cash <= self.portfolio.cash:
                order_id = self.place_order(
                    symbol=symbol,
                    side=OrderSide.BUY,
                    quantity=quantity,
                    strategy_name=f"{self.strategy_name}_{signal.get('reason', 'unknown')}"
                )
                
                if order_id:
                    logger.debug(f"Placed buy order: {quantity:.6f} {symbol} @ {current_price:.4f}")
        
        elif action == 'sell' and position.quantity > 0:
            # Close or reduce long position
            quantity = min(position.quantity, max_trade_value / current_price)
            
            if quantity > 0:
                order_id = self.place_order(
                    symbol=symbol,
                    side=OrderSide.SELL,
                    quantity=quantity,
                    strategy_name=f"{self.strategy_name}_{signal.get('reason', 'unknown')}"
                )
                
                if order_id:
                    logger.debug(f"Placed sell order: {quantity:.6f} {symbol} @ {current_price:.4f}")
    
    def _calculate_performance_metrics(self, symbol: str, start_date: str, 
                                     end_date: str) -> Dict[str, Any]:
        """Calculate comprehensive performance metrics."""
        if not self.equity_curve:
            return {'error': 'No equity curve data'}
        
        # Convert equity curve to DataFrame
        equity_df = pd.DataFrame(self.equity_curve)
        equity_df.set_index('timestamp', inplace=True)
        
        # Calculate daily returns
        daily_equity = equity_df['total_value'].resample('D').last().dropna()
        daily_returns = daily_equity.pct_change().dropna()
        
        # Basic performance metrics
        total_return = (self.portfolio.total_value - self.initial_capital) / self.initial_capital
        annual_return = (1 + total_return) ** (365.25 / len(daily_returns)) - 1 if len(daily_returns) > 0 else 0
        
        # Risk metrics
        volatility = daily_returns.std() * np.sqrt(365.25) if len(daily_returns) > 1 else 0
        sharpe_ratio = annual_return / volatility if volatility > 0 else 0
        
        # Drawdown analysis
        running_max = daily_equity.expanding().max()
        drawdown = (daily_equity - running_max) / running_max
        max_drawdown = drawdown.min()
        
        # Trade analysis
        winning_trades = len([t for t in self.executed_trades if self._trade_pnl(t) > 0])
        losing_trades = len([t for t in self.executed_trades if self._trade_pnl(t) <= 0])
        total_trades = len(self.executed_trades)
        win_rate = winning_trades / total_trades if total_trades > 0 else 0
        
        # Calculate average win/loss
        trade_pnls = [self._trade_pnl(t) for t in self.executed_trades]
        winning_pnls = [pnl for pnl in trade_pnls if pnl > 0]
        losing_pnls = [pnl for pnl in trade_pnls if pnl <= 0]
        
        avg_win = np.mean(winning_pnls) if winning_pnls else 0
        avg_loss = np.mean(losing_pnls) if losing_pnls else 0
        profit_factor = abs(avg_win / avg_loss) if avg_loss != 0 else float('inf')
        
        # Additional metrics
        calmar_ratio = annual_return / abs(max_drawdown) if max_drawdown != 0 else 0
        sortino_ratio = annual_return / (daily_returns[daily_returns < 0].std() * np.sqrt(365.25)) if len(daily_returns[daily_returns < 0]) > 0 else 0
        
        return {
            'backtest_id': f"{symbol}_{start_date}_{end_date}_{self.strategy_name}",
            'symbol': symbol,
            'strategy_name': self.strategy_name,
            'start_date': start_date,
            'end_date': end_date,
            'initial_capital': self.initial_capital,
            'final_value': self.portfolio.total_value,
            'total_return': total_return,
            'annual_return': annual_return,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'volatility': volatility,
            'calmar_ratio': calmar_ratio,
            'sortino_ratio': sortino_ratio,
            'total_trades': total_trades,
            'winning_trades': winning_trades,
            'losing_trades': losing_trades,
            'win_rate': win_rate,
            'avg_win': avg_win,
            'avg_loss': avg_loss,
            'profit_factor': profit_factor,
            'total_fees': self.portfolio.total_fees,
            'realized_pnl': self.portfolio.realized_pnl,
            'unrealized_pnl': self.portfolio.unrealized_pnl,
            'execution_time_seconds': 0,  # Would be calculated in practice
            'trades': self.executed_trades,
            'equity_curve': self.equity_curve
        }
    
    def _trade_pnl(self, trade: Dict[str, Any]) -> float:
        """Calculate P&L for a single trade (simplified)."""
        # This is a simplified P&L calculation
        # In practice, would need to match buy/sell pairs
        side = trade['side']
        value = trade['total_value']
        fees = trade['fees']
        
        # Rough estimation - would need proper position tracking
        return value * 0.01 if side == 'sell' else -fees  # Placeholder
    
    def _store_backtest_results(self, results: Dict[str, Any]) -> None:
        """Store backtest results in database."""
        try:
            with db_session_scope() as session:
                backtest_record = BacktestResults(
                    backtest_id=results['backtest_id'],
                    strategy_name=results['strategy_name'],
                    symbol=results['symbol'],
                    start_date=datetime.fromisoformat(results['start_date']).replace(tzinfo=timezone.utc),
                    end_date=datetime.fromisoformat(results['end_date']).replace(tzinfo=timezone.utc),
                    initial_capital=results['initial_capital'],
                    total_return=results['total_return'],
                    annual_return=results['annual_return'],
                    sharpe_ratio=results['sharpe_ratio'],
                    max_drawdown=results['max_drawdown'],
                    volatility=results['volatility'],
                    total_trades=results['total_trades'],
                    winning_trades=results['winning_trades'],
                    losing_trades=results['losing_trades'],
                    win_rate=results['win_rate'],
                    avg_win=results['avg_win'],
                    avg_loss=results['avg_loss'],
                    profit_factor=results['profit_factor'],
                    calmar_ratio=results['calmar_ratio'],
                    sortino_ratio=results['sortino_ratio']
                )
                
                session.add(backtest_record)
                
                # Store individual trades
                for trade in results['trades']:
                    trade_record = Trades(
                        trade_id=trade['order_id'],
                        timestamp=trade['timestamp'],
                        symbol=trade['symbol'],
                        side=trade['side'],
                        quantity=trade['quantity'],
                        price=trade['price'],
                        total_value=trade['total_value'],
                        fees=trade['fees'],
                        trade_type='backtest',
                        strategy_name=trade['strategy_name'],
                        portfolio_value_before=trade.get('portfolio_value_before'),
                        portfolio_value_after=trade.get('portfolio_value_after')
                    )
                    session.add(trade_record)
                
                session.commit()
                logger.info(f"Stored backtest results: {results['backtest_id']}")
                
        except Exception as e:
            logger.error(f"Failed to store backtest results: {e}")


def run_backtest(symbol: str, start_date: str, end_date: str,
                initial_capital: float = 10000.0,
                strategy_name: str = "ensemble_strategy") -> Dict[str, Any]:
    """Convenience function to run a backtest.
    
    Args:
        symbol: Trading pair symbol
        start_date: Start date (YYYY-MM-DD)
        end_date: End date (YYYY-MM-DD)
        initial_capital: Starting capital
        strategy_name: Strategy name
        
    Returns:
        Backtest results
    """
    engine = BacktestEngine(initial_capital, strategy_name)
    return engine.run_backtest(symbol, start_date, end_date)