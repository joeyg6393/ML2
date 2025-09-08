#!/usr/bin/env python3
"""
Live trading script for CryptoML system.

This script provides command-line interface for running the live trading engine
with paper trading and live trading modes.
"""

import asyncio
import argparse
import logging
import signal
import sys
from pathlib import Path
from datetime import datetime

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from trading.live.trading_engine import LiveTradingEngine, TradingMode, RiskLimits
from database.database import initialize_database
from config.yaml_config import get_yaml_config


class LiveTradingApp:
    """Live trading application with graceful shutdown."""
    
    def __init__(self, mode: TradingMode, initial_capital: float):
        self.engine = LiveTradingEngine(mode=mode, initial_capital=initial_capital)
        self.is_running = True
        
        # Setup signal handlers for graceful shutdown
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
        
        self.logger = logging.getLogger(__name__)
    
    def _signal_handler(self, signum, frame):
        """Handle shutdown signals."""
        self.logger.info(f"Received signal {signum}, initiating graceful shutdown...")
        self.is_running = False
    
    async def run(self):
        """Run the trading application."""
        try:
            self.logger.info("Starting live trading application...")
            
            # Create background task for engine
            engine_task = asyncio.create_task(self.engine.start_trading())
            
            # Create background task for status monitoring
            status_task = asyncio.create_task(self._status_monitor())
            
            # Wait for either task to complete or shutdown signal
            while self.is_running:
                if engine_task.done():
                    break
                await asyncio.sleep(1)
            
            # Shutdown
            self.logger.info("Shutting down trading engine...")
            await self.engine.stop_trading()
            
            # Cancel tasks
            engine_task.cancel()
            status_task.cancel()
            
            try:
                await engine_task
            except asyncio.CancelledError:
                pass
            
            try:
                await status_task
            except asyncio.CancelledError:
                pass
            
        except Exception as e:
            self.logger.error(f"Application error: {e}")
            await self.engine.stop_trading()
    
    async def _status_monitor(self):
        """Monitor and log trading status periodically."""
        while self.is_running:
            try:
                status = self.engine.get_portfolio_status()
                
                # Log status every 10 minutes
                self.logger.info(
                    f"Portfolio: ${status['portfolio_value']:.2f} | "
                    f"P&L: ${status['daily_pnl']:.2f} | "
                    f"Positions: {status['positions_count']} | "
                    f"Running: {status['is_running']}"
                )
                
                # Log individual positions if any
                if status['positions']:
                    for symbol, pos in status['positions'].items():
                        self.logger.info(
                            f"  {symbol}: {pos['side']} {pos['size']:.6f} @ ${pos['entry_price']:.2f} "
                            f"| P&L: ${pos['unrealized_pnl']:.2f}"
                        )
                
                await asyncio.sleep(600)  # Log every 10 minutes
                
            except Exception as e:
                self.logger.error(f"Status monitoring error: {e}")
                await asyncio.sleep(60)


def setup_logging(verbose: bool = False):
    """Set up logging configuration."""
    log_level = logging.DEBUG if verbose else logging.INFO
    
    # Create logs directory if it doesn't exist
    logs_dir = Path("logs")
    logs_dir.mkdir(exist_ok=True)
    
    # Setup logging with both file and console handlers
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
        handlers=[
            logging.FileHandler(logs_dir / f"live_trading_{datetime.now().strftime('%Y%m%d')}.log"),
            logging.StreamHandler(sys.stdout)
        ]
    )


def validate_config():
    """Validate configuration before starting trading."""
    try:
        config = get_yaml_config()
        
        # Check required configuration
        if not config.get_trading_pairs():
            raise ValueError("No trading pairs configured")
        
        if not config.coinbase_api_key or not config.coinbase_secret:
            logging.warning("Coinbase API credentials not configured - paper trading only")
        
        return True
        
    except Exception as e:
        logging.error(f"Configuration validation failed: {e}")
        return False


async def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='CryptoML Live Trading Engine',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python scripts/live_trading.py --mode paper --capital 10000 --verbose
    python scripts/live_trading.py --mode live --capital 5000
    python scripts/live_trading.py --status  # Show current status
        """
    )
    
    parser.add_argument('--mode', choices=['paper', 'live'], default='paper',
                       help='Trading mode (default: paper)')
    parser.add_argument('--capital', type=float, default=10000.0,
                       help='Initial capital amount (default: 10000)')
    parser.add_argument('--verbose', action='store_true',
                       help='Enable verbose logging')
    parser.add_argument('--status', action='store_true',
                       help='Show current trading status and exit')
    
    args = parser.parse_args()
    
    # Set up logging
    setup_logging(args.verbose)
    logger = logging.getLogger(__name__)
    
    # Initialize database
    try:
        initialize_database()
        logger.info("Database initialized successfully")
    except Exception as e:
        logger.error(f"Database initialization failed: {e}")
        return 1
    
    # Validate configuration
    if not validate_config():
        return 1
    
    # Handle status command
    if args.status:
        try:
            mode = TradingMode.PAPER if args.mode == 'paper' else TradingMode.LIVE
            engine = LiveTradingEngine(mode=mode, initial_capital=args.capital)
            status = engine.get_portfolio_status()
            
            print("\n=== Live Trading Status ===")
            print(f"Portfolio Value: ${status['portfolio_value']:.2f}")
            print(f"Initial Capital: ${status['initial_capital']:.2f}")
            print(f"Daily P&L: ${status['daily_pnl']:.2f}")
            print(f"Unrealized P&L: ${status['total_unrealized_pnl']:.2f}")
            print(f"Active Positions: {status['positions_count']}")
            print(f"Max Drawdown: {status['max_drawdown']:.2%}")
            print(f"Engine Running: {status['is_running']}")
            
            if status['positions']:
                print("\nActive Positions:")
                for symbol, pos in status['positions'].items():
                    print(f"  {symbol}: {pos['side']} {pos['size']:.6f} @ ${pos['entry_price']:.2f}")
                    print(f"    Unrealized P&L: ${pos['unrealized_pnl']:.2f}")
                    print(f"    Entry Time: {pos['entry_time']}")
            
            return 0
            
        except Exception as e:
            logger.error(f"Failed to get status: {e}")
            return 1
    
    # Validate trading mode
    mode = TradingMode.PAPER if args.mode == 'paper' else TradingMode.LIVE
    
    if mode == TradingMode.LIVE:
        # Additional validation for live trading
        config = get_yaml_config()
        if not config.coinbase_api_key or not config.coinbase_secret:
            logger.error("Live trading requires Coinbase API credentials")
            return 1
        
        # Confirm live trading
        print("\n" + "="*50)
        print("WARNING: You are about to start LIVE TRADING")
        print(f"Initial Capital: ${args.capital:.2f}")
        print("This will execute real trades with real money!")
        print("="*50)
        
        confirm = input("Type 'YES' to confirm live trading: ")
        if confirm != 'YES':
            print("Live trading cancelled.")
            return 0
    
    # Start trading application
    logger.info(f"Starting {mode.value} trading with ${args.capital:.2f} capital")
    
    app = LiveTradingApp(mode=mode, initial_capital=args.capital)
    
    try:
        await app.run()
        logger.info("Trading application stopped successfully")
        return 0
        
    except KeyboardInterrupt:
        logger.info("Trading interrupted by user")
        return 130
    except Exception as e:
        logger.error(f"Trading application failed: {e}")
        return 1


if __name__ == '__main__':
    try:
        exit_code = asyncio.run(main())
        sys.exit(exit_code)
    except KeyboardInterrupt:
        print("\nTrading interrupted by user")
        sys.exit(130)
    except Exception as e:
        print(f"Fatal error: {e}")
        sys.exit(1)