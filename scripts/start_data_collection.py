#!/usr/bin/env python3
"""
Start live data collection service for CryptoML trading system.

This script starts the background data collection service that continuously
collects live market data from Coinbase and stores it in the database.
"""

import sys
import os
import time
import signal
import threading
from pathlib import Path
from datetime import datetime, timezone, timedelta
import logging

# Add project root to Python path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

# Import Windows-compatible logging
try:
    from utils.windows_logging import setup_windows_logging, get_logger, SYMBOLS
    WINDOWS_LOGGING_AVAILABLE = True
except ImportError:
    WINDOWS_LOGGING_AVAILABLE = False
    SYMBOLS = {
        'start': '[START]',
        'ok': '[OK]', 
        'error': '[ERROR]',
        'warning': '[WARNING]',
        'running': '[RUNNING]',
        'data': '[DATA]',
        'success': '[SUCCESS]',
        'wait': '[WAIT]',
        'stop': '[STOP]'
    }

class DataCollectionService:
    """Live data collection service."""
    
    def __init__(self):
        self.is_running = False
        self.collector = None
        self.database = None
        self.storage = None
        self.logger = logging.getLogger(__name__)
        
        # Default configuration
        self.symbols = ['BTC-USD', 'ETH-USD', 'ADA-USD', 'SOL-USD']
        self.collection_interval = 60  # seconds
        self.max_retries = 3
        
    def initialize(self):
        """Initialize the data collection service."""
        try:
            # Load environment variables (optional)
            try:
                from dotenv import load_dotenv
                load_dotenv()
            except ImportError:
                pass  # dotenv not available
            
            # Using public API - no credentials required
            self.logger.info(f"{SYMBOLS['ok']} Using Coinbase Public API (no credentials required)")
            
            # Initialize data collector
            try:
                from data.coinbase_collector import CoinbaseDataCollector
                self.collector = CoinbaseDataCollector()
                self.logger.info(f"{SYMBOLS['ok']} Data collector initialized")
            except ImportError:
                self.logger.warning(f"{SYMBOLS['warning']} Data collector not available - running in simulation mode")
                self.collector = None
            
            # Initialize database
            try:
                from database.database import initialize_database, get_session
                initialize_database()
                self.database = get_session
                self.logger.info(f"{SYMBOLS['ok']} Database connection established")
            except ImportError:
                self.logger.warning(f"{SYMBOLS['warning']} Database not available - using file storage instead")
            
            # Initialize SQLite storage as primary option, simple storage as fallback
            try:
                from utils.sqlite_storage import SQLiteDataStorage
                self.storage = SQLiteDataStorage()
                self.logger.info(f"{SYMBOLS['ok']} SQLite storage initialized")
            except ImportError:
                try:
                    from utils.simple_storage import SimpleDataStorage
                    self.storage = SimpleDataStorage()
                    self.logger.info(f"{SYMBOLS['ok']} File storage initialized (SQLite not available)")
                except ImportError:
                    self.logger.error(f"{SYMBOLS['error']} No storage system available - data will not be persisted")
                    self.storage = None
            
            return True
            
        except Exception as e:
            self.logger.error(f"{SYMBOLS['error']} Service initialization failed: {e}")
            return False
    
    def collect_data_for_symbol(self, symbol):
        """Collect current data for a single symbol."""
        if not self.collector:
            # Simulate data collection
            import random
            base_price = 50000 if 'BTC' in symbol else 3000
            mock_data = {
                'symbol': symbol,
                'timestamp': datetime.now(timezone.utc),
                'price': base_price * (1 + random.uniform(-0.02, 0.02)),
                'volume_24h': random.uniform(1000, 10000),
                'source': 'simulation'
            }
            self.logger.info(f"📊 {symbol}: ${mock_data['price']:.2f} (simulated)")
            return mock_data
        
        try:
            # Get current ticker data
            ticker = self.collector.get_current_ticker(symbol)
            
            if ticker:
                data = {
                    'symbol': symbol,
                    'timestamp': datetime.now(timezone.utc),
                    'price': float(ticker.get('price', 0)),
                    'volume_24h': float(ticker.get('volume_24h', 0)),
                    'source': 'coinbase_api'
                }
                
                self.logger.info(f"{SYMBOLS['data']} {symbol}: ${data['price']:.2f} (vol: {data['volume_24h']:.0f})")
                
                # Store in database if available
                if self.database:
                    self.store_ticker_data(data)
                elif self.storage:
                    self.store_ticker_data_simple(data)
                
                return data
            else:
                self.logger.warning(f"{SYMBOLS['warning']} No data received for {symbol}")
                return None
                
        except Exception as e:
            self.logger.error(f"{SYMBOLS['error']} Error collecting data for {symbol}: {e}")
            return None
    
    def store_ticker_data(self, data):
        """Store ticker data in database."""
        try:
            from database.models import OHLCVData
            
            session = self.database()
            
            # Create OHLCV record (using price as OHLC for ticker data)
            ohlcv_record = OHLCVData(
                timestamp=data['timestamp'],
                symbol=data['symbol'],
                timeframe='1m',
                open=data['price'],
                high=data['price'],
                low=data['price'],
                close=data['price'],
                volume=data['volume_24h'] / (24 * 60),  # Approximate minute volume
                volume_usd=data['price'] * (data['volume_24h'] / (24 * 60)),
                trades_count=0,  # Not available from ticker
                data_source=data['source'],
                is_validated=True
            )
            
            session.add(ohlcv_record)
            session.commit()
            session.close()
            
        except Exception as e:
            self.logger.error(f"{SYMBOLS['error']} Error storing data: {e}")
    
    def store_ticker_data_simple(self, data):
        """Store ticker data in storage system (SQLite or file-based)."""
        try:
            success = self.storage.store_live_ticker(data)
            if success:
                self.logger.debug(f"Stored ticker data for {data['symbol']}")
            else:
                self.logger.warning(f"{SYMBOLS['warning']} Failed to store ticker data for {data['symbol']}")
        except Exception as e:
            self.logger.error(f"{SYMBOLS['error']} Error storing data in storage: {e}")
    
    def collection_loop(self):
        """Main data collection loop."""
        self.logger.info(f"{SYMBOLS['running']} Starting data collection loop (interval: {self.collection_interval}s)")
        
        while self.is_running:
            try:
                collection_start = time.time()
                
                # Collect data for all symbols
                collected_data = []
                for symbol in self.symbols:
                    data = self.collect_data_for_symbol(symbol)
                    if data:
                        collected_data.append(data)
                
                collection_duration = time.time() - collection_start
                
                # Log collection statistics
                if collected_data:
                    self.logger.info(f"{SYMBOLS['success']} Collected data for {len(collected_data)}/{len(self.symbols)} symbols in {collection_duration:.2f}s")
                else:
                    self.logger.warning(f"{SYMBOLS['warning']} No data collected in this cycle")
                
                # Wait for next collection cycle
                sleep_time = max(0, self.collection_interval - collection_duration)
                if sleep_time > 0:
                    time.sleep(sleep_time)
                
            except KeyboardInterrupt:
                self.logger.info(f"{SYMBOLS['stop']} Collection interrupted by user")
                break
            except Exception as e:
                self.logger.error(f"{SYMBOLS['error']} Error in collection loop: {e}")
                time.sleep(self.collection_interval)  # Wait before retrying
    
    def start(self):
        """Start the data collection service."""
        if self.is_running:
            self.logger.warning("Service already running")
            return False
        
        if not self.initialize():
            self.logger.error(f"{SYMBOLS['error']} Service initialization failed")
            return False
        
        self.is_running = True
        
        # Start collection in a separate thread
        self.collection_thread = threading.Thread(target=self.collection_loop, daemon=True)
        self.collection_thread.start()
        
        self.logger.info(f"{SYMBOLS['start']} Data collection service started")
        return True
    
    def stop(self):
        """Stop the data collection service."""
        if not self.is_running:
            self.logger.warning("Service not running")
            return
        
        self.is_running = False
        
        if hasattr(self, 'collection_thread'):
            self.collection_thread.join(timeout=5)
        
        self.logger.info(f"{SYMBOLS['stop']} Data collection service stopped")

def signal_handler(signum, frame):
    """Handle shutdown signals."""
    logger = logging.getLogger(__name__)
    logger.info(f"Received signal {signum}, shutting down...")
    global service
    if service:
        service.stop()
    sys.exit(0)

def main():
    """Main function to start the data collection service."""
    
    # Setup Windows-compatible logging
    if WINDOWS_LOGGING_AVAILABLE:
        setup_windows_logging(logging.INFO)
        logger = get_logger(__name__)
    else:
        # Fallback logging setup
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.StreamHandler(),
                logging.FileHandler('logs/data_collection.log') if Path('logs').exists() else logging.NullHandler()
            ]
        )
        logger = logging.getLogger(__name__)
    logger.info(f"{SYMBOLS['start']} Starting CryptoML Data Collection Service")
    
    # Setup signal handlers
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    global service
    service = DataCollectionService()
    
    try:
        if service.start():
            logger.info(f"{SYMBOLS['success']} Service started successfully")
            logger.info("Press Ctrl+C to stop the service")
            
            # Keep the main thread alive
            try:
                while service.is_running:
                    time.sleep(1)
            except KeyboardInterrupt:
                logger.info(f"{SYMBOLS['stop']} Shutting down...")
        else:
            logger.error(f"{SYMBOLS['error']} Failed to start service")
            return 1
    
    except Exception as e:
        logger.error(f"{SYMBOLS['error']} Service error: {e}")
        return 1
    
    finally:
        if service:
            service.stop()
    
    return 0

if __name__ == '__main__':
    exit_code = main()
    sys.exit(exit_code)