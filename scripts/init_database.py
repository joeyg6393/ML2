#!/usr/bin/env python3
"""
Database initialization script for CryptoML system.

This script initializes the SQLite database, creates all tables,
indexes, and performs initial setup tasks.

Usage:
    python scripts/init_database.py [options]

Options:
    --reset         Drop existing tables and recreate
    --backup        Create backup before reset
    --test-data     Insert sample test data
    --verbose       Enable verbose logging
"""

import os
import sys
import argparse
import logging
from datetime import datetime, timezone, timedelta
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from database.database import DatabaseManager, get_database_manager, initialize_database
from database.models import Base
from config.settings import get_config


def setup_logging(verbose: bool = False):
    """Set up logging configuration."""
    log_level = logging.DEBUG if verbose else logging.INFO
    
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )


def reset_database(db_manager: DatabaseManager, create_backup: bool = False) -> bool:
    """Reset database by dropping and recreating all tables."""
    logger = logging.getLogger(__name__)
    
    try:
        # Create backup if requested
        if create_backup:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            backup_path = f"database/backups/cryptoml_backup_{timestamp}.db"
            
            if db_manager.backup_database(backup_path):
                logger.info(f"Database backed up to {backup_path}")
            else:
                logger.warning("Backup failed, continuing with reset")
        
        # Drop all tables
        logger.info("Dropping existing tables...")
        Base.metadata.drop_all(db_manager.engine)
        
        # Recreate all tables
        logger.info("Creating tables...")
        Base.metadata.create_all(db_manager.engine)
        
        # Create performance indexes
        db_manager._create_performance_indexes()
        
        logger.info("Database reset completed successfully")
        return True
        
    except Exception as e:
        logger.error(f"Database reset failed: {e}")
        return False


def insert_test_data(db_manager: DatabaseManager) -> bool:
    """Insert sample test data for development and testing."""
    logger = logging.getLogger(__name__)
    
    try:
        from database.models import OHLCVData, Features, SystemEvents
        import random
        
        with db_manager.session_scope() as session:
            # Insert sample OHLCV data
            logger.info("Inserting sample OHLCV data...")
            
            symbols = ['BTC-USD', 'ETH-USD', 'ADA-USD']
            base_timestamp = datetime.now(timezone.utc) - timedelta(days=30)
            
            ohlcv_records = []
            for symbol in symbols:
                # Base price for each symbol
                base_prices = {'BTC-USD': 45000, 'ETH-USD': 3000, 'ADA-USD': 0.5}
                base_price = base_prices[symbol]
                
                for i in range(720):  # 30 days of hourly data
                    timestamp = base_timestamp + timedelta(hours=i)
                    
                    # Generate realistic OHLCV data with some randomness
                    price_change = random.uniform(-0.05, 0.05)  # ±5% max change
                    open_price = base_price * (1 + price_change)
                    
                    high_offset = random.uniform(0, 0.02)
                    low_offset = random.uniform(0, 0.02)
                    close_change = random.uniform(-0.03, 0.03)
                    
                    high = open_price * (1 + high_offset)
                    low = open_price * (1 - low_offset)
                    close = open_price * (1 + close_change)
                    volume = random.uniform(100, 10000)
                    
                    ohlcv_record = OHLCVData(
                        timestamp=timestamp,
                        symbol=symbol,
                        timeframe='1h',
                        open=round(open_price, 2),
                        high=round(max(high, open_price, close), 2),
                        low=round(min(low, open_price, close), 2),
                        close=round(close, 2),
                        volume=round(volume, 2),
                        volume_usd=round(volume * close, 2),
                        trades_count=random.randint(50, 500),
                        data_source='test_data',
                        is_validated=True
                    )
                    
                    ohlcv_records.append(ohlcv_record)
                    base_price = close  # Use close as next base price
            
            session.add_all(ohlcv_records)
            logger.info(f"Inserted {len(ohlcv_records)} OHLCV records")
            
            # Insert sample features
            logger.info("Inserting sample features...")
            
            feature_records = []
            for symbol in symbols:
                for i in range(100):  # Sample features
                    timestamp = base_timestamp + timedelta(hours=i)
                    
                    # Sample technical indicators
                    features_data = [
                        ('sma_20', random.uniform(40000, 50000)),
                        ('rsi_14', random.uniform(30, 70)),
                        ('macd_signal', random.uniform(-100, 100)),
                        ('bb_upper', random.uniform(45000, 55000)),
                        ('volume_sma_20', random.uniform(1000, 5000))
                    ]
                    
                    for feature_name, feature_value in features_data:
                        feature_record = Features(
                            timestamp=timestamp,
                            symbol=symbol,
                            feature_name=feature_name,
                            feature_value=round(feature_value, 4),
                            calculation_timestamp=timestamp,
                            lookback_period=20,
                            feature_type='technical',
                            feature_version='1.0',
                            calculation_method='test_data'
                        )
                        feature_records.append(feature_record)
            
            session.add_all(feature_records)
            logger.info(f"Inserted {len(feature_records)} feature records")
            
            # Insert sample system event
            system_event = SystemEvents(
                timestamp=datetime.now(timezone.utc),
                event_type='system',
                event_source='init_script',
                event_message='Database initialized with test data',
                severity='info'
            )
            session.add(system_event)
            
            session.commit()
            logger.info("Test data insertion completed successfully")
            return True
            
    except Exception as e:
        logger.error(f"Test data insertion failed: {e}")
        return False


def verify_database(db_manager: DatabaseManager) -> bool:
    """Verify database integrity and structure."""
    logger = logging.getLogger(__name__)
    
    try:
        # Check table creation
        from database.models import (
            OHLCVData, Features, Trades, Positions, ModelPerformance, 
            Predictions, SystemEvents, BacktestResults
        )
        
        with db_manager.session_scope() as session:
            # Test basic queries on each table
            tables_to_test = [
                (OHLCVData, 'OHLCV Data'),
                (Features, 'Features'),
                (Trades, 'Trades'),
                (Positions, 'Positions'),
                (ModelPerformance, 'Model Performance'),
                (Predictions, 'Predictions'),
                (SystemEvents, 'System Events'),
                (BacktestResults, 'Backtest Results')
            ]
            
            for model_class, table_name in tables_to_test:
                count = session.query(model_class).count()
                logger.info(f"{table_name}: {count} records")
            
            # Test database stats
            stats = db_manager.get_database_stats()
            logger.info(f"Database statistics: {stats}")
            
            return True
            
    except Exception as e:
        logger.error(f"Database verification failed: {e}")
        return False


def main():
    """Main initialization function."""
    parser = argparse.ArgumentParser(
        description='Initialize CryptoML database',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python scripts/init_database.py                    # Initialize database
    python scripts/init_database.py --reset           # Reset existing database
    python scripts/init_database.py --reset --backup  # Reset with backup
    python scripts/init_database.py --test-data       # Add test data
    python scripts/init_database.py --verbose         # Verbose output
        """
    )
    
    parser.add_argument('--reset', action='store_true',
                       help='Drop existing tables and recreate')
    parser.add_argument('--backup', action='store_true',
                       help='Create backup before reset')
    parser.add_argument('--test-data', action='store_true',
                       help='Insert sample test data')
    parser.add_argument('--verbose', action='store_true',
                       help='Enable verbose logging')
    
    args = parser.parse_args()
    
    # Set up logging
    setup_logging(args.verbose)
    logger = logging.getLogger(__name__)
    
    logger.info("Starting database initialization...")
    
    try:
        # Get configuration
        config = get_config()
        logger.info(f"Using database: {config.database.url}")
        
        # Initialize database manager
        if args.reset:
            # Create database manager without auto-initialization
            from sqlalchemy import create_engine
            from sqlalchemy.orm import sessionmaker
            
            engine = create_engine(config.database.url)
            db_manager = DatabaseManager(config.database.url)
            
            if not reset_database(db_manager, args.backup):
                logger.error("Database reset failed")
                return 1
        else:
            # Normal initialization
            db_manager = initialize_database()
        
        # Insert test data if requested
        if args.test_data:
            if not insert_test_data(db_manager):
                logger.error("Test data insertion failed")
                return 1
        
        # Verify database
        if not verify_database(db_manager):
            logger.error("Database verification failed")
            return 1
        
        logger.info("Database initialization completed successfully!")
        
        # Show final stats
        stats = db_manager.get_database_stats()
        logger.info("Final database statistics:")
        for table, count in stats.get('table_counts', {}).items():
            logger.info(f"  {table}: {count} records")
        
        return 0
        
    except Exception as e:
        logger.error(f"Database initialization failed: {e}")
        return 1
    
    finally:
        # Clean up
        try:
            from database.database import close_database
            close_database()
        except:
            pass


if __name__ == '__main__':
    sys.exit(main())