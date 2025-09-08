#!/usr/bin/env python3
"""
Backfill historical market data for CryptoML trading system.

This script downloads historical market data from Coinbase and stores it
in the database for ML model training and backtesting.
"""

import sys
import os
import argparse
from pathlib import Path
from datetime import datetime, timezone, timedelta
import logging
import time

# Add project root to Python path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

def setup_logging(verbose=False):
    """Setup logging configuration."""
    level = logging.DEBUG if verbose else logging.INFO
    
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler('logs/backfill.log') if Path('logs').exists() else logging.NullHandler()
        ]
    )

def backfill_symbol_data(symbol, start_date, end_date, granularity='3600', collector=None, database=None, storage=None):
    """Backfill historical data for a single symbol."""
    logger = logging.getLogger(__name__)
    
    if not collector:
        logger.info(f"[DATA] Simulating backfill for {symbol} from {start_date} to {end_date}")
        return simulate_historical_data(symbol, start_date, end_date, granularity)
    
    try:
        logger.info(f"[DATA] Backfilling {symbol} from {start_date} to {end_date}")
        
        # Download historical data
        data = collector.get_historical_data(symbol, start_date, end_date, granularity)
        
        if not data:
            logger.warning(f"[WARNING] No data received for {symbol}")
            return 0
        
        # Store in database or simple storage if available
        stored_count = 0
        if database:
            stored_count = store_historical_data(data, symbol, database)
        elif storage:
            stored_count = storage.store_historical_data(symbol, data)
        
        logger.info(f"[OK] {symbol}: Downloaded {len(data)} records, stored {stored_count}")
        return len(data)
        
    except Exception as e:
        logger.error(f"[ERROR] Error backfilling {symbol}: {e}")
        return 0

def simulate_historical_data(symbol, start_date, end_date, granularity):
    """Simulate historical data when API is not available."""
    logger = logging.getLogger(__name__)
    
    # Calculate number of intervals
    interval_seconds = int(granularity)
    total_seconds = (end_date - start_date).total_seconds()
    num_intervals = int(total_seconds / interval_seconds)
    
    # Base prices for different symbols
    base_prices = {
        'BTC-USD': 45000,
        'ETH-USD': 3000,
        'ADA-USD': 0.50,
        'SOL-USD': 100,
        'MATIC-USD': 0.80
    }
    
    base_price = base_prices.get(symbol, 1000)
    
    # Generate simulated data
    import random
    random.seed(42)  # For consistent simulation
    
    simulated_data = []
    current_time = start_date
    current_price = base_price
    
    for i in range(min(num_intervals, 1000)):  # Limit to 1000 records for simulation
        # Generate realistic price movement
        price_change = random.uniform(-0.03, 0.03)  # ±3% max change per interval
        new_price = current_price * (1 + price_change)
        
        # Generate OHLCV data
        open_price = current_price
        close_price = new_price
        high_price = max(open_price, close_price) * (1 + random.uniform(0, 0.01))
        low_price = min(open_price, close_price) * (1 - random.uniform(0, 0.01))
        volume = random.uniform(100, 10000)
        
        data_point = {
            'timestamp': current_time,
            'symbol': symbol,
            'open': round(open_price, 2),
            'high': round(high_price, 2),
            'low': round(low_price, 2),
            'close': round(close_price, 2),
            'volume': round(volume, 2)
        }
        
        simulated_data.append(data_point)
        
        current_time += timedelta(seconds=interval_seconds)
        current_price = close_price
    
    logger.info(f"[OK] {symbol}: Generated {len(simulated_data)} simulated records")
    return len(simulated_data)

def store_historical_data(data, symbol, database):
    """Store historical data in database."""
    logger = logging.getLogger(__name__)
    
    try:
        from database.models import OHLCVData
        
        session = database()
        stored_count = 0
        
        for record in data:
            # Check if record already exists
            existing = session.query(OHLCVData).filter(
                OHLCVData.symbol == symbol,
                OHLCVData.timestamp == record['timestamp']
            ).first()
            
            if existing:
                continue  # Skip existing records
            
            # Create new OHLCV record
            ohlcv_record = OHLCVData(
                timestamp=record['timestamp'],
                symbol=symbol,
                timeframe='1h' if record.get('granularity', 3600) == 3600 else '1m',
                open=record['open'],
                high=record['high'],
                low=record['low'],
                close=record['close'],
                volume=record['volume'],
                volume_usd=record['close'] * record['volume'],
                trades_count=record.get('trades_count', 0),
                data_source='coinbase_historical',
                is_validated=True
            )
            
            session.add(ohlcv_record)
            stored_count += 1
            
            # Commit in batches to avoid memory issues
            if stored_count % 100 == 0:
                session.commit()
        
        session.commit()
        session.close()
        
        return stored_count
        
    except Exception as e:
        logger.error(f"[ERROR] Error storing historical data: {e}")
        return 0

def main():
    """Main backfill function."""
    parser = argparse.ArgumentParser(description='Backfill historical market data')
    parser.add_argument('--symbols', nargs='+', default=['BTC-USD', 'ETH-USD'], 
                       help='Symbols to backfill (default: BTC-USD ETH-USD)')
    parser.add_argument('--days', type=int, default=30,
                       help='Number of days to backfill (default: 30)')
    parser.add_argument('--granularity', type=str, default='3600',
                       help='Data granularity in seconds (default: 3600 = 1 hour)')
    parser.add_argument('--verbose', action='store_true',
                       help='Enable verbose logging')
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging(args.verbose)
    logger = logging.getLogger(__name__)
    
    logger.info("[START] Starting historical data backfill")
    logger.info(f"Symbols: {args.symbols}")
    logger.info(f"Days: {args.days}")
    logger.info(f"Granularity: {args.granularity} seconds")
    
    try:
        # Load environment variables (optional)
        try:
            from dotenv import load_dotenv
            load_dotenv()
        except ImportError:
            pass  # dotenv not available
        
        # Initialize data collector
        collector = None
        try:
            from data.coinbase_collector import CoinbaseDataCollector
            collector = CoinbaseDataCollector()
            logger.info("[OK] Data collector initialized")
        except ImportError:
            logger.warning("[WARNING] Data collector not available - using simulation mode")
        
        # Initialize database
        database = None
        try:
            from database.database import initialize_database, get_session
            initialize_database()
            database = get_session
            logger.info("[OK] Database connection established")
        except ImportError:
            logger.warning("[WARNING] Database not available - using file storage instead")
        
        # Initialize SQLite storage as primary option, simple storage as fallback
        storage = None
        try:
            from utils.sqlite_storage import SQLiteDataStorage
            storage = SQLiteDataStorage()
            logger.info("[OK] SQLite storage initialized")
        except ImportError:
            try:
                from utils.simple_storage import SimpleDataStorage
                storage = SimpleDataStorage()
                logger.info("[OK] File storage initialized (SQLite not available)")
            except ImportError:
                if not database:
                    logger.warning("[WARNING] No storage system available - data will not be stored")
        
        # Calculate date range
        end_date = datetime.now(timezone.utc)
        start_date = end_date - timedelta(days=args.days)
        
        logger.info(f"[DATE] Date range: {start_date} to {end_date}")
        
        # Backfill data for each symbol
        total_records = 0
        for i, symbol in enumerate(args.symbols):
            logger.info(f"Processing symbol {i+1}/{len(args.symbols)}: {symbol}")
            
            records = backfill_symbol_data(
                symbol, start_date, end_date, args.granularity, 
                collector, database, storage
            )
            
            total_records += records
            
            # Rate limiting - wait between symbols
            if i < len(args.symbols) - 1:
                logger.info("[WAIT] Waiting to avoid rate limits...")
                time.sleep(2)
        
        logger.info(f"[SUCCESS] Backfill completed! Total records processed: {total_records}")
        
        # Display summary
        if database:
            try:
                from database.models import OHLCVData
                session = database()
                
                for symbol in args.symbols:
                    count = session.query(OHLCVData).filter(
                        OHLCVData.symbol == symbol
                    ).count()
                    logger.info(f"   {symbol}: {count} records in database")
                
                session.close()
            except Exception as e:
                logger.warning(f"Could not get database summary: {e}")
        
        return 0
        
    except Exception as e:
        logger.error(f"[ERROR] Backfill failed: {e}")
        return 1

if __name__ == '__main__':
    exit_code = main()
    sys.exit(exit_code)