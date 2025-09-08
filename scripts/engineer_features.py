#!/usr/bin/env python3
"""
Feature engineering script for CryptoML system.

This script provides command-line interface for calculating and managing
features with strict look-ahead bias prevention.

Usage:
    python scripts/engineer_features.py [command] [options]

Commands:
    calculate   - Calculate features for recent data
    backfill    - Backfill historical features
    status      - Show feature engineering status
    validate    - Validate feature calculations

Options:
    --symbol SYMBOL     Specific symbol to process (e.g., BTC-USD)
    --hours HOURS       Number of hours back to process (default: 24)
    --days DAYS         Number of days for backfill (default: 30)
    --force             Force recalculation of existing features
    --verbose           Enable verbose logging
"""

import sys
import argparse
import logging
from pathlib import Path
from datetime import datetime, timezone, timedelta

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from data.feature_engineering import FeatureEngineer, FeaturePipeline, calculate_features_for_symbol
from database.database import initialize_database, db_session_scope
from database.models import Features, OHLCVData
from config.yaml_config import get_yaml_config


def setup_logging(verbose: bool = False):
    """Set up logging configuration."""
    log_level = logging.DEBUG if verbose else logging.INFO
    
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )


def calculate_command(args) -> int:
    """Handle feature calculation command."""
    logger = logging.getLogger(__name__)
    
    try:
        # Initialize database
        initialize_database()
        
        if args.symbol:
            # Calculate for specific symbol
            logger.info(f"Calculating features for {args.symbol} ({args.hours} hours back)")
            count = calculate_features_for_symbol(args.symbol, args.hours)
            logger.info(f"Processed {count} feature sets for {args.symbol}")
            
        else:
            # Calculate for all configured symbols
            logger.info(f"Calculating features for all symbols ({args.hours} hours back)")
            pipeline = FeaturePipeline()
            results = pipeline.process_recent_data(args.hours)
            
            total_count = sum(results.values())
            logger.info(f"Processing completed. Total feature sets: {total_count}")
            
            for symbol, count in results.items():
                logger.info(f"  {symbol}: {count} feature sets")
        
        return 0
        
    except Exception as e:
        logger.error(f"Feature calculation failed: {e}")
        return 1


def backfill_command(args) -> int:
    """Handle feature backfill command."""
    logger = logging.getLogger(__name__)
    
    try:
        # Initialize database
        initialize_database()
        
        # Get symbols to process
        if args.symbol:
            symbols = [args.symbol]
        else:
            yaml_config = get_yaml_config()
            symbols = yaml_config.get_trading_pairs()
        
        logger.info(f"Backfilling features for {len(symbols)} symbols ({args.days} days)")
        
        total_processed = 0
        
        for symbol in symbols:
            logger.info(f"Processing {symbol}...")
            
            # Get available data timestamps for this symbol
            end_time = datetime.now(timezone.utc)
            start_time = end_time - timedelta(days=args.days)
            
            with db_session_scope() as session:
                candles = session.query(OHLCVData).filter(
                    OHLCVData.symbol == symbol,
                    OHLCVData.timestamp >= start_time,
                    OHLCVData.timestamp <= end_time
                ).order_by(OHLCVData.timestamp.asc()).all()
            
            if not candles:
                logger.warning(f"No data found for {symbol}")
                continue
            
            engineer = FeatureEngineer(symbol)
            symbol_processed = 0
            
            for candle in candles:
                # Check if features already exist (unless forcing)
                if not args.force:
                    with db_session_scope() as session:
                        existing = session.query(Features).filter(
                            Features.symbol == symbol,
                            Features.timestamp == candle.timestamp
                        ).first()
                    
                    if existing:
                        continue
                
                # Calculate features
                features = engineer.calculate_all_features(candle.timestamp)
                
                if features:
                    stored_count = engineer.store_features(candle.timestamp, features)
                    if stored_count > 0:
                        symbol_processed += 1
                        total_processed += 1
                
                # Progress indicator
                if symbol_processed % 100 == 0 and symbol_processed > 0:
                    logger.info(f"  Processed {symbol_processed} feature sets for {symbol}")
            
            logger.info(f"Completed {symbol}: {symbol_processed} feature sets")
        
        logger.info(f"Backfill completed. Total processed: {total_processed}")
        return 0
        
    except Exception as e:
        logger.error(f"Feature backfill failed: {e}")
        return 1


def status_command(args) -> int:
    """Handle status command."""
    logger = logging.getLogger(__name__)
    
    try:
        # Get feature processing statistics
        pipeline = FeaturePipeline()
        stats = pipeline.get_processing_stats()
        
        # Display statistics
        logger.info("=== Feature Engineering Status ===")
        logger.info(f"Configured symbols: {stats['symbols_configured']}")
        logger.info(f"Total features in database: {stats['total_features_in_db']}")
        
        if stats.get('features_by_symbol'):
            logger.info("\n=== Features by Symbol ===")
            for symbol, count in stats['features_by_symbol'].items():
                logger.info(f"  {symbol}: {count} features")
        
        if stats.get('latest_features_by_symbol'):
            logger.info("\n=== Latest Features by Symbol ===")
            for symbol, timestamp in stats['latest_features_by_symbol'].items():
                logger.info(f"  {symbol}: {timestamp}")
        
        if stats.get('feature_types'):
            logger.info("\n=== Features by Type ===")
            for feature_type, count in stats['feature_types'].items():
                logger.info(f"  {feature_type}: {count} features")
        
        # Check data completeness
        logger.info("\n=== Data Completeness Check ===")
        
        with db_session_scope() as session:
            # Check for missing features in recent data
            recent_time = datetime.now(timezone.utc) - timedelta(hours=24)
            
            yaml_config = get_yaml_config()
            symbols = yaml_config.get_trading_pairs()
            
            for symbol in symbols:
                # Count candles vs features in last 24 hours
                candle_count = session.query(OHLCVData).filter(
                    OHLCVData.symbol == symbol,
                    OHLCVData.timestamp >= recent_time
                ).count()
                
                feature_timestamps = session.query(Features.timestamp).filter(
                    Features.symbol == symbol,
                    Features.timestamp >= recent_time
                ).distinct().count()
                
                completion_rate = (feature_timestamps / max(1, candle_count)) * 100
                logger.info(f"  {symbol}: {completion_rate:.1f}% complete ({feature_timestamps}/{candle_count})")
        
        return 0
        
    except Exception as e:
        logger.error(f"Status check failed: {e}")
        return 1


def validate_command(args) -> int:
    """Handle feature validation command."""
    logger = logging.getLogger(__name__)
    
    try:
        # Get symbols to validate
        if args.symbol:
            symbols = [args.symbol]
        else:
            yaml_config = get_yaml_config()
            symbols = yaml_config.get_trading_pairs()[:3]  # Validate first 3 symbols
        
        logger.info(f"Validating feature calculations for {len(symbols)} symbols")
        
        validation_results = {}
        
        for symbol in symbols:
            logger.info(f"Validating {symbol}...")
            
            # Get a recent timestamp with both candle and feature data
            with db_session_scope() as session:
                recent_feature = session.query(Features).filter(
                    Features.symbol == symbol
                ).order_by(Features.timestamp.desc()).first()
                
                if not recent_feature:
                    logger.warning(f"No features found for {symbol}")
                    validation_results[symbol] = {'status': 'no_features'}
                    continue
                
                test_timestamp = recent_feature.timestamp
            
            # Recalculate features for this timestamp
            engineer = FeatureEngineer(symbol)
            recalculated_features = engineer.calculate_all_features(test_timestamp)
            
            # Compare with stored features
            with db_session_scope() as session:
                stored_features = session.query(Features).filter(
                    Features.symbol == symbol,
                    Features.timestamp == test_timestamp
                ).all()
            
            stored_dict = {f.feature_name: f.feature_value for f in stored_features}
            
            # Find differences
            differences = []
            for feature_name, recalc_value in recalculated_features.items():
                stored_value = stored_dict.get(feature_name)
                
                if stored_value is None:
                    differences.append(f"{feature_name}: missing in database")
                else:
                    # Compare values (allow small floating point differences)
                    if abs(float(recalc_value) - float(stored_value)) > 1e-6:
                        differences.append(
                            f"{feature_name}: stored={stored_value:.6f}, "
                            f"recalculated={recalc_value:.6f}"
                        )
            
            # Check for extra stored features
            for feature_name, stored_value in stored_dict.items():
                if feature_name not in recalculated_features:
                    differences.append(f"{feature_name}: extra in database")
            
            # Report results
            if differences:
                logger.warning(f"{symbol}: Found {len(differences)} differences")
                for diff in differences[:5]:  # Show first 5 differences
                    logger.warning(f"  {diff}")
                if len(differences) > 5:
                    logger.warning(f"  ... and {len(differences)-5} more")
                
                validation_results[symbol] = {
                    'status': 'differences_found',
                    'difference_count': len(differences),
                    'test_timestamp': test_timestamp.isoformat()
                }
            else:
                logger.info(f"{symbol}: Validation passed")
                validation_results[symbol] = {
                    'status': 'passed',
                    'features_validated': len(recalculated_features),
                    'test_timestamp': test_timestamp.isoformat()
                }
        
        # Summary
        passed = sum(1 for r in validation_results.values() if r.get('status') == 'passed')
        failed = len(validation_results) - passed
        
        logger.info(f"\nValidation Summary: {passed} passed, {failed} failed")
        
        return 0 if failed == 0 else 1
        
    except Exception as e:
        logger.error(f"Feature validation failed: {e}")
        return 1


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='CryptoML Feature Engineering Tool',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python scripts/engineer_features.py status                          # Show status
    python scripts/engineer_features.py calculate                       # Calculate recent features
    python scripts/engineer_features.py calculate --symbol BTC-USD      # Specific symbol
    python scripts/engineer_features.py calculate --hours 48            # 48 hours back
    python scripts/engineer_features.py backfill --days 7               # Backfill 7 days
    python scripts/engineer_features.py backfill --symbol BTC-USD --force  # Force recalculation
    python scripts/engineer_features.py validate --symbol ETH-USD       # Validate calculations
        """
    )
    
    # Subcommands
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Status command
    status_parser = subparsers.add_parser('status', help='Show feature engineering status')
    
    # Calculate command
    calculate_parser = subparsers.add_parser('calculate', help='Calculate features for recent data')
    calculate_parser.add_argument('--symbol', type=str, help='Specific symbol to process')
    calculate_parser.add_argument('--hours', type=int, default=24, help='Hours back to process')
    
    # Backfill command
    backfill_parser = subparsers.add_parser('backfill', help='Backfill historical features')
    backfill_parser.add_argument('--symbol', type=str, help='Specific symbol to process')
    backfill_parser.add_argument('--days', type=int, default=30, help='Days to backfill')
    backfill_parser.add_argument('--force', action='store_true', help='Force recalculation')
    
    # Validate command
    validate_parser = subparsers.add_parser('validate', help='Validate feature calculations')
    validate_parser.add_argument('--symbol', type=str, help='Specific symbol to validate')
    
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
    
    # Execute command
    try:
        if args.command == 'status':
            return status_command(args)
        elif args.command == 'calculate':
            return calculate_command(args)
        elif args.command == 'backfill':
            return backfill_command(args)
        elif args.command == 'validate':
            return validate_command(args)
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