#!/usr/bin/env python3
"""
Model training script for CryptoML system.

This script provides command-line interface for training individual models
or ensembles with various validation strategies and hyperparameter tuning.

Usage:
    python scripts/train_models.py [command] [options]

Commands:
    train       - Train models for a symbol
    validate    - Perform walk-forward validation
    compare     - Compare model performance
    status      - Show training status

Options:
    --symbol SYMBOL         Specific symbol to train (e.g., BTC-USD)
    --models MODEL_LIST     Comma-separated list of models to train
    --start-date DATE       Training start date (YYYY-MM-DD)
    --end-date DATE         Training end date (YYYY-MM-DD)
    --target TARGET         Target column name (default: returns_1)
    --optimize              Enable hyperparameter optimization
    --verbose               Enable verbose logging
"""

import sys
import argparse
import logging
from pathlib import Path
from datetime import datetime, timedelta

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from models.model_trainer import ModelTrainer, train_models_for_symbol, train_models_for_all_symbols
from models.ensemble.ensemble_predictor import create_ensemble_predictor
from database.database import initialize_database
from config.yaml_config import get_yaml_config


def setup_logging(verbose: bool = False):
    """Set up logging configuration."""
    log_level = logging.DEBUG if verbose else logging.INFO
    
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )


def train_command(args) -> int:
    """Handle model training command."""
    logger = logging.getLogger(__name__)
    
    try:
        # Initialize database
        initialize_database()
        
        # Parse model types
        if args.models:
            model_types = [m.strip() for m in args.models.split(',')]
            valid_types = ['lstm', 'gru', 'lightgbm']
            invalid_types = [m for m in model_types if m not in valid_types]
            if invalid_types:
                logger.error(f"Invalid model types: {invalid_types}. Valid types: {valid_types}")
                return 1
        else:
            model_types = None  # Train all models
        
        if args.symbol:
            # Train for specific symbol
            logger.info(f"Training models for {args.symbol}")
            results = train_models_for_symbol(
                symbol=args.symbol,
                start_date=args.start_date,
                end_date=args.end_date,
                model_types=model_types
            )
            
            # Display results
            for model_type, result in results.items():
                if result.get('success'):
                    metrics = result.get('training_metrics', {})
                    train_mse = metrics.get('train_mse', 'N/A')
                    val_mse = metrics.get('validation_mse', 'N/A')
                    logger.info(f"{model_type}: Train MSE={train_mse}, Val MSE={val_mse}")
                else:
                    logger.error(f"{model_type}: Failed - {result.get('error', 'Unknown error')}")
        
        else:
            # Train for all symbols
            logger.info("Training models for all configured symbols")
            results = train_models_for_all_symbols(args.start_date, args.end_date)
            
            # Display summary
            total_symbols = len(results)
            successful_symbols = sum(1 for r in results.values() if not r.get('error'))
            
            logger.info(f"Training completed: {successful_symbols}/{total_symbols} symbols successful")
            
            for symbol, symbol_results in results.items():
                if symbol_results.get('error'):
                    logger.error(f"{symbol}: Failed - {symbol_results['error']}")
                else:
                    successful_models = sum(1 for r in symbol_results.values() if r.get('success'))
                    total_models = len(symbol_results)
                    logger.info(f"{symbol}: {successful_models}/{total_models} models trained")
        
        return 0
        
    except Exception as e:
        logger.error(f"Training failed: {e}")
        return 1


def validate_command(args) -> int:
    """Handle walk-forward validation command."""
    logger = logging.getLogger(__name__)
    
    try:
        # Initialize database
        initialize_database()
        
        # Get symbols to validate
        if args.symbol:
            symbols = [args.symbol]
        else:
            yaml_config = get_yaml_config()
            symbols = yaml_config.get_trading_pairs()[:3]  # Limit to first 3 for demo
        
        # Parse model types
        if args.models:
            model_types = [m.strip() for m in args.models.split(',')]
        else:
            model_types = ['lightgbm', 'lstm', 'gru']
        
        logger.info(f"Performing walk-forward validation for {len(symbols)} symbols")
        
        all_results = {}
        
        for symbol in symbols:
            logger.info(f"Validating {symbol}...")
            
            trainer = ModelTrainer(symbol)
            
            validation_results = trainer.walk_forward_validation(
                start_date=args.start_date,
                end_date=args.end_date,
                model_types=model_types,
                target_column=args.target
            )
            
            all_results[symbol] = validation_results
            
            # Display results for this symbol
            logger.info(f"Results for {symbol}:")
            for model_type, result in validation_results.items():
                overall_metrics = result.get('overall_metrics', {})
                success_rate = overall_metrics.get('success_rate', 0) * 100
                val_mse_mean = overall_metrics.get('validation_mse_mean', 'N/A')
                
                logger.info(f"  {model_type}: {success_rate:.1f}% success, "
                           f"Val MSE = {val_mse_mean}")
        
        # Overall summary
        logger.info("\n=== Walk-Forward Validation Summary ===")
        
        for model_type in model_types:
            # Calculate average success rate across symbols
            success_rates = []
            val_mses = []
            
            for symbol_results in all_results.values():
                if model_type in symbol_results:
                    metrics = symbol_results[model_type].get('overall_metrics', {})
                    if 'success_rate' in metrics:
                        success_rates.append(metrics['success_rate'] * 100)
                    if 'validation_mse_mean' in metrics:
                        val_mses.append(metrics['validation_mse_mean'])
            
            if success_rates:
                avg_success_rate = sum(success_rates) / len(success_rates)
                avg_val_mse = sum(val_mses) / len(val_mses) if val_mses else 0
                
                logger.info(f"{model_type}: {avg_success_rate:.1f}% avg success, "
                           f"Avg Val MSE = {avg_val_mse:.6f}")
        
        return 0
        
    except Exception as e:
        logger.error(f"Validation failed: {e}")
        return 1


def compare_command(args) -> int:
    """Handle model comparison command."""
    logger = logging.getLogger(__name__)
    
    try:
        # Get symbols to compare
        if args.symbol:
            symbols = [args.symbol]
        else:
            yaml_config = get_yaml_config()
            symbols = yaml_config.get_trading_pairs()
        
        logger.info(f"Comparing models for {len(symbols)} symbols")
        
        for symbol in symbols:
            logger.info(f"\n=== Model Comparison: {symbol} ===")
            
            trainer = ModelTrainer(symbol)
            
            # Get model comparison
            comparison = trainer.get_model_comparison()
            
            if 'error' in comparison:
                logger.warning(f"No models available for {symbol}: {comparison['error']}")
                continue
            
            model_comparison = comparison.get('model_comparison', {})
            best_model = comparison.get('best_model')
            best_mse = comparison.get('best_validation_mse')
            
            # Display comparison
            logger.info(f"Best model: {best_model} (MSE: {best_mse:.6f})")
            
            for model_type, info in model_comparison.items():
                metrics = info.get('metrics', {})
                mse = metrics.get('mse', 'N/A')
                mae = metrics.get('mae', 'N/A')
                r2 = metrics.get('r2', 'N/A')
                direction_acc = metrics.get('direction_accuracy', 'N/A')
                
                status = "✓" if model_type == best_model else " "
                
                logger.info(f"{status} {model_type:10s}: MSE={mse:8s} MAE={mae:8s} R²={r2:8s} Dir={direction_acc}")
                
                # Show top features for tree-based models
                top_features = info.get('top_features', [])
                if top_features:
                    feature_names = [f[0] for f in top_features[:3]]
                    logger.info(f"   Top features: {', '.join(feature_names)}")
        
        return 0
        
    except Exception as e:
        logger.error(f"Model comparison failed: {e}")
        return 1


def status_command(args) -> int:
    """Handle training status command."""
    logger = logging.getLogger(__name__)
    
    try:
        # Get symbols to check
        if args.symbol:
            symbols = [args.symbol]
        else:
            yaml_config = get_yaml_config()
            symbols = yaml_config.get_trading_pairs()
        
        logger.info("=== Training Status ===")
        
        for symbol in symbols:
            trainer = ModelTrainer(symbol)
            summary = trainer.get_training_summary()
            
            logger.info(f"\n{symbol}:")
            logger.info(f"  Trained models: {summary.get('trained_models', [])}")
            
            dataset_stats = summary.get('dataset_statistics', {})
            if 'error' not in dataset_stats:
                logger.info(f"  Dataset: {dataset_stats.get('total_feature_records', 0)} features, "
                           f"{dataset_stats.get('unique_timestamps', 0)} timestamps")
                logger.info(f"  Data range: {dataset_stats.get('oldest_data', 'N/A')} to "
                           f"{dataset_stats.get('newest_data', 'N/A')}")
                logger.info(f"  Completeness: {dataset_stats.get('data_completeness', 0):.1%}")
            
            # Recent training events
            recent_events = summary.get('recent_training_events', [])
            if recent_events:
                logger.info("  Recent training:")
                for event in recent_events[:3]:
                    timestamp = event['timestamp'][:16]  # Show date and time only
                    logger.info(f"    {timestamp}: {event['message']}")
        
        return 0
        
    except Exception as e:
        logger.error(f"Status check failed: {e}")
        return 1


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='CryptoML Model Training Tool',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python scripts/train_models.py status                                   # Show status
    python scripts/train_models.py train --symbol BTC-USD --start-date 2024-01-01 --end-date 2024-06-01
    python scripts/train_models.py train --models lightgbm,lstm --start-date 2024-01-01 --end-date 2024-06-01
    python scripts/train_models.py validate --symbol BTC-USD --start-date 2024-01-01 --end-date 2024-12-01
    python scripts/train_models.py compare --symbol BTC-USD
        """
    )
    
    # Subcommands
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Status command
    status_parser = subparsers.add_parser('status', help='Show training status')
    status_parser.add_argument('--symbol', type=str, help='Specific symbol to check')
    
    # Train command
    train_parser = subparsers.add_parser('train', help='Train models')
    train_parser.add_argument('--symbol', type=str, help='Specific symbol to train')
    train_parser.add_argument('--models', type=str, help='Comma-separated list of models')
    train_parser.add_argument('--start-date', type=str, required=True, help='Start date (YYYY-MM-DD)')
    train_parser.add_argument('--end-date', type=str, required=True, help='End date (YYYY-MM-DD)')
    train_parser.add_argument('--target', type=str, default='returns_1', help='Target column')
    train_parser.add_argument('--optimize', action='store_true', help='Enable hyperparameter optimization')
    
    # Validate command
    validate_parser = subparsers.add_parser('validate', help='Perform walk-forward validation')
    validate_parser.add_argument('--symbol', type=str, help='Specific symbol to validate')
    validate_parser.add_argument('--models', type=str, help='Comma-separated list of models')
    validate_parser.add_argument('--start-date', type=str, required=True, help='Start date (YYYY-MM-DD)')
    validate_parser.add_argument('--end-date', type=str, required=True, help='End date (YYYY-MM-DD)')
    validate_parser.add_argument('--target', type=str, default='returns_1', help='Target column')
    
    # Compare command
    compare_parser = subparsers.add_parser('compare', help='Compare model performance')
    compare_parser.add_argument('--symbol', type=str, help='Specific symbol to compare')
    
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
    
    # Validate date arguments for commands that need them
    if args.command in ['train', 'validate']:
        try:
            start_date = datetime.fromisoformat(args.start_date)
            end_date = datetime.fromisoformat(args.end_date)
            
            if start_date >= end_date:
                logger.error("Start date must be before end date")
                return 1
            
            if (end_date - start_date).days < 30:
                logger.warning("Training period is less than 30 days - results may be unreliable")
            
        except ValueError as e:
            logger.error(f"Invalid date format: {e}")
            return 1
    
    # Execute command
    try:
        if args.command == 'status':
            return status_command(args)
        elif args.command == 'train':
            return train_command(args)
        elif args.command == 'validate':
            return validate_command(args)
        elif args.command == 'compare':
            return compare_command(args)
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