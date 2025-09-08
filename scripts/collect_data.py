#!/usr/bin/env python3
"""
Data collection script for CryptoML system.

This script provides command-line interface for collecting historical
and live cryptocurrency data from Coinbase API.

Usage:
    python scripts/collect_data.py [command] [options]

Commands:
    historical  - Collect historical data
    live        - Start live data collection
    status      - Show collection status
    test        - Test API connectivity

Options:
    --symbol SYMBOL     Specific symbol to collect (e.g., BTC-USD)
    --days DAYS         Number of days for historical collection
    --continuous        Run live collection continuously
    --verbose           Enable verbose logging
"""

import sys
import argparse
import time
import signal
import logging
from pathlib import Path
from datetime import datetime

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from data.coinbase_collector import CoinbaseDataCollector, collect_historical_for_symbol, collect_all_historical
from config.settings import get_config
from database.database import initialize_database


# Global collector instance for signal handling
collector_instance = None


def setup_logging(verbose: bool = False):
    """Set up logging configuration."""
    log_level = logging.DEBUG if verbose else logging.INFO
    
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )


def signal_handler(signum, frame):
    """Handle interrupt signals for graceful shutdown."""
    global collector_instance
    
    print("\nShutdown signal received. Stopping data collection...")
    
    if collector_instance:
        collector_instance.stop_continuous_collection()
    
    sys.exit(0)


def test_api_connection() -> bool:
    """Test API connectivity and authentication."""
    logger = logging.getLogger(__name__)
    
    try:
        collector = CoinbaseDataCollector()
        
        # Test by fetching products list
        products = collector.api_client.get_products()
        
        if products:
            logger.info(f"API connection successful. Found {len(products)} trading products.")
            
            # Show some example products
            btc_products = [p for p in products if 'BTC' in p.get('id', '')][:5]
            if btc_products:
                logger.info("Sample BTC products:")
                for product in btc_products:
                    logger.info(f"  {product.get('id')} - Status: {product.get('status')}")
            
            return True
        else:
            logger.error("API connection failed - no products returned")
            return False
            
    except Exception as e:
        logger.error(f"API connection test failed: {e}")
        return False


def collect_historical_command(args) -> int:
    """Handle historical data collection command."""
    logger = logging.getLogger(__name__)
    
    try:
        # Initialize database
        initialize_database()
        
        if args.symbol:
            # Collect for specific symbol
            logger.info(f"Collecting {args.days} days of historical data for {args.symbol}")
            count = collect_historical_for_symbol(args.symbol, args.days)
            logger.info(f"Collected {count} candles for {args.symbol}")
            
        else:
            # Collect for all configured symbols
            logger.info(f"Collecting {args.days} days of historical data for all symbols")
            results = collect_all_historical(args.days)
            
            total_count = sum(results.values())
            logger.info(f"Collection completed. Total candles: {total_count}")
            
            for symbol, count in results.items():
                logger.info(f"  {symbol}: {count} candles")
        
        return 0
        
    except KeyboardInterrupt:
        logger.info("Collection interrupted by user")
        return 1
    except Exception as e:
        logger.error(f"Historical collection failed: {e}")
        return 1


def live_collection_command(args) -> int:
    """Handle live data collection command."""
    global collector_instance
    logger = logging.getLogger(__name__)
    
    try:
        # Initialize database
        initialize_database()
        
        # Create collector
        collector_instance = CoinbaseDataCollector()
        
        if args.continuous:
            # Start continuous collection
            logger.info("Starting continuous live data collection...")
            logger.info("Press Ctrl+C to stop")
            
            # Set up signal handlers
            signal.signal(signal.SIGINT, signal_handler)
            signal.signal(signal.SIGTERM, signal_handler)
            
            collector_instance.start_continuous_collection()
            
            # Keep main thread alive
            try:
                while collector_instance.is_running:
                    time.sleep(1)
                    
                    # Print stats periodically
                    if int(time.time()) % 300 == 0:  # Every 5 minutes
                        stats = collector_instance.get_collection_stats()
                        logger.info(f"Collection stats: {stats['candles_collected']} candles collected")
                        
            except KeyboardInterrupt:
                pass
            
            logger.info("Stopping continuous collection...")
            collector_instance.stop_continuous_collection()
            
        else:
            # One-time collection
            logger.info("Performing one-time live data collection...")
            results = collector_instance.collect_latest_data()
            
            total_count = sum(results.values())
            logger.info(f"Collection completed. Total candles: {total_count}")
            
            for symbol, count in results.items():
                logger.info(f"  {symbol}: {count} candles")
        
        return 0
        
    except KeyboardInterrupt:
        logger.info("Collection interrupted by user")
        return 1
    except Exception as e:
        logger.error(f"Live collection failed: {e}")
        return 1


def status_command(args) -> int:
    """Handle status command."""
    logger = logging.getLogger(__name__)
    
    try:
        # Test API connection
        logger.info("Testing API connection...")
        api_ok = test_api_connection()
        
        if not api_ok:
            logger.error("API connection failed")
            return 1
        
        # Get collection stats
        collector = CoinbaseDataCollector()
        stats = collector.get_collection_stats()
        
        # Display stats
        logger.info("=== Data Collection Status ===")
        logger.info(f"Total requests: {stats['total_requests']}")
        logger.info(f"Successful requests: {stats['successful_requests']}")
        logger.info(f"Failed requests: {stats['failed_requests']}")
        logger.info(f"Success rate: {stats['successful_requests']/max(1, stats['total_requests']):.1%}")
        logger.info(f"Candles collected: {stats['candles_collected']}")
        logger.info(f"Configured pairs: {stats['configured_pairs']}")
        logger.info(f"Collection interval: {stats['collection_interval_minutes']} minutes")
        logger.info(f"Is running: {stats['is_running']}")
        
        if stats.get('last_collection_time'):
            logger.info(f"Last collection: {stats['last_collection_time']}")
        
        # Show latest data by symbol
        if stats.get('latest_data_by_symbol'):
            logger.info("\n=== Latest Data by Symbol ===")
            for symbol, timestamp in stats['latest_data_by_symbol'].items():
                logger.info(f"  {symbol}: {timestamp}")
        
        # Database stats
        if stats.get('total_candles_in_db'):
            logger.info(f"\nTotal candles in database: {stats['total_candles_in_db']}")
        
        return 0
        
    except Exception as e:
        logger.error(f"Status check failed: {e}")
        return 1


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='CryptoML Data Collection Tool',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python scripts/collect_data.py test                          # Test API connection
    python scripts/collect_data.py status                        # Show status
    python scripts/collect_data.py historical --days 30          # Collect 30 days for all symbols
    python scripts/collect_data.py historical --symbol BTC-USD --days 7  # Specific symbol
    python scripts/collect_data.py live                          # One-time live collection
    python scripts/collect_data.py live --continuous             # Continuous collection
        """
    )
    
    # Subcommands
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Test command
    test_parser = subparsers.add_parser('test', help='Test API connectivity')
    
    # Status command
    status_parser = subparsers.add_parser('status', help='Show collection status')
    
    # Historical command
    historical_parser = subparsers.add_parser('historical', help='Collect historical data')
    historical_parser.add_argument('--symbol', type=str, help='Specific symbol to collect')
    historical_parser.add_argument('--days', type=int, default=30, help='Number of days to collect')
    
    # Live command
    live_parser = subparsers.add_parser('live', help='Collect live data')
    live_parser.add_argument('--continuous', action='store_true', help='Run continuously')
    
    # Global options
    parser.add_argument('--verbose', action='store_true', help='Enable verbose logging')
    
    args = parser.parse_args()
    
    # Set up logging
    setup_logging(args.verbose)
    logger = logging.getLogger(__name__)
    
    # Check if command was provided
    if not args.command:
        parser.print_help()
        return 1
    
    # Validate configuration
    try:
        config = get_config()
        
        if not config.coinbase.api_key or not config.coinbase.api_secret:
            logger.error("Coinbase API credentials not configured. Please check your .env file.")
            return 1
            
    except Exception as e:
        logger.error(f"Configuration error: {e}")
        return 1
    
    # Execute command
    try:
        if args.command == 'test':
            success = test_api_connection()
            return 0 if success else 1
            
        elif args.command == 'status':
            return status_command(args)
            
        elif args.command == 'historical':
            return collect_historical_command(args)
            
        elif args.command == 'live':
            return live_collection_command(args)
            
        else:
            logger.error(f"Unknown command: {args.command}")
            return 1
            
    except KeyboardInterrupt:
        logger.info("Operation interrupted by user")
        return 130  # Standard exit code for SIGINT
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        return 1


if __name__ == '__main__':
    sys.exit(main())