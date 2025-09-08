"""
Strategy evaluation and comparison framework for backtesting results.

This module provides comprehensive analysis tools for comparing trading
strategies, analyzing performance across different market conditions,
and identifying optimal parameter configurations.
"""

import logging
import numpy as np
import pandas as pd
from datetime import datetime, timezone, timedelta
from typing import Dict, List, Tuple, Optional, Any, Union
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from database.database import get_database_manager, db_session_scope
from database.models import BacktestResults, Trades
from config.yaml_config import get_yaml_config


logger = logging.getLogger(__name__)


class PerformanceAnalyzer:
    """Comprehensive performance analysis for trading strategies."""
    
    def __init__(self):
        """Initialize performance analyzer."""
        self.db_manager = get_database_manager()
    
    def analyze_backtest_results(self, backtest_id: str) -> Dict[str, Any]:
        """Analyze detailed performance of a single backtest.
        
        Args:
            backtest_id: ID of backtest to analyze
            
        Returns:
            Comprehensive performance analysis
        """
        try:
            with db_session_scope() as session:
                # Get backtest results
                backtest = session.query(BacktestResults).filter(
                    BacktestResults.backtest_id == backtest_id
                ).first()
                
                if not backtest:
                    return {'error': f'Backtest {backtest_id} not found'}
                
                # Get associated trades
                trades = session.query(Trades).filter(
                    Trades.strategy_name == backtest.strategy_name,
                    Trades.symbol == backtest.symbol,
                    Trades.timestamp >= backtest.start_date,
                    Trades.timestamp <= backtest.end_date,
                    Trades.trade_type == 'backtest'
                ).order_by(Trades.timestamp.asc()).all()
                
                # Basic metrics
                analysis = {
                    'backtest_info': {
                        'backtest_id': backtest.backtest_id,
                        'strategy_name': backtest.strategy_name,
                        'symbol': backtest.symbol,
                        'period': f"{backtest.start_date.date()} to {backtest.end_date.date()}",
                        'duration_days': (backtest.end_date - backtest.start_date).days,
                        'initial_capital': backtest.initial_capital
                    },
                    
                    'performance_metrics': {
                        'total_return': backtest.total_return,
                        'annual_return': backtest.annual_return,
                        'sharpe_ratio': backtest.sharpe_ratio,
                        'max_drawdown': backtest.max_drawdown,
                        'volatility': backtest.volatility,
                        'calmar_ratio': backtest.calmar_ratio,
                        'sortino_ratio': backtest.sortino_ratio
                    },
                    
                    'trade_statistics': {
                        'total_trades': backtest.total_trades,
                        'winning_trades': backtest.winning_trades,
                        'losing_trades': backtest.losing_trades,
                        'win_rate': backtest.win_rate,
                        'avg_win': backtest.avg_win,
                        'avg_loss': backtest.avg_loss,
                        'profit_factor': backtest.profit_factor
                    }
                }
                
                # Detailed trade analysis
                if trades:
                    trade_analysis = self._analyze_trades(trades)
                    analysis['detailed_trade_analysis'] = trade_analysis
                
                # Risk analysis
                risk_analysis = self._calculate_risk_metrics(backtest, trades)
                analysis['risk_analysis'] = risk_analysis
                
                # Performance attribution
                attribution = self._calculate_performance_attribution(trades)
                analysis['performance_attribution'] = attribution
                
                return analysis
                
        except Exception as e:
            logger.error(f"Failed to analyze backtest results: {e}")
            return {'error': str(e)}
    
    def _analyze_trades(self, trades: List[Trades]) -> Dict[str, Any]:
        """Perform detailed analysis of individual trades."""
        if not trades:
            return {'error': 'No trades to analyze'}
        
        # Convert to DataFrame for easier analysis
        trade_data = []
        for trade in trades:
            trade_data.append({
                'timestamp': trade.timestamp,
                'symbol': trade.symbol,
                'side': trade.side,
                'quantity': float(trade.quantity),
                'price': float(trade.price),
                'total_value': float(trade.total_value),
                'fees': float(trade.fees),
                'portfolio_value_before': float(trade.portfolio_value_before or 0),
                'portfolio_value_after': float(trade.portfolio_value_after or 0)
            })
        
        df = pd.DataFrame(trade_data)
        
        # Trade timing analysis
        df['hour'] = df['timestamp'].dt.hour
        df['day_of_week'] = df['timestamp'].dt.day_name()
        df['month'] = df['timestamp'].dt.month
        
        # Trade size analysis
        trade_sizes = df['total_value']
        
        # Trade frequency analysis
        df['date'] = df['timestamp'].dt.date
        trades_per_day = df.groupby('date').size()
        
        # Buy/sell ratio
        buy_trades = len(df[df['side'] == 'buy'])
        sell_trades = len(df[df['side'] == 'sell'])
        
        return {
            'trade_count': len(trades),
            'buy_sell_ratio': buy_trades / max(1, sell_trades),
            'trade_size_stats': {
                'mean': float(trade_sizes.mean()),
                'median': float(trade_sizes.median()),
                'std': float(trade_sizes.std()),
                'min': float(trade_sizes.min()),
                'max': float(trade_sizes.max())
            },
            'timing_analysis': {
                'avg_trades_per_day': float(trades_per_day.mean()),
                'max_trades_per_day': int(trades_per_day.max()),
                'most_active_hour': int(df.groupby('hour').size().idxmax()),
                'most_active_day': df.groupby('day_of_week').size().idxmax()
            },
            'fees_analysis': {
                'total_fees': float(df['fees'].sum()),
                'avg_fee_per_trade': float(df['fees'].mean()),
                'fees_as_pct_of_volume': float(df['fees'].sum() / df['total_value'].sum()) if df['total_value'].sum() > 0 else 0
            }
        }
    
    def _calculate_risk_metrics(self, backtest: BacktestResults, 
                              trades: List[Trades]) -> Dict[str, Any]:
        """Calculate additional risk metrics."""
        risk_metrics = {
            'max_drawdown': backtest.max_drawdown,
            'volatility': backtest.volatility,
            'sharpe_ratio': backtest.sharpe_ratio,
            'sortino_ratio': backtest.sortino_ratio,
            'calmar_ratio': backtest.calmar_ratio
        }
        
        # Calculate additional metrics if we have trade data
        if trades:
            # Value at Risk (VaR) approximation
            trade_returns = []
            prev_value = backtest.initial_capital
            
            for trade in trades:
                if trade.portfolio_value_after:
                    curr_value = float(trade.portfolio_value_after)
                    ret = (curr_value - prev_value) / prev_value if prev_value > 0 else 0
                    trade_returns.append(ret)
                    prev_value = curr_value
            
            if trade_returns:
                returns_array = np.array(trade_returns)
                
                # 95% and 99% VaR
                risk_metrics['var_95'] = float(np.percentile(returns_array, 5))
                risk_metrics['var_99'] = float(np.percentile(returns_array, 1))
                
                # Expected Shortfall (Conditional VaR)
                var_95 = risk_metrics['var_95']
                tail_returns = returns_array[returns_array <= var_95]
                risk_metrics['expected_shortfall_95'] = float(np.mean(tail_returns)) if len(tail_returns) > 0 else 0
                
                # Maximum consecutive losses
                consecutive_losses = 0
                max_consecutive_losses = 0
                
                for ret in returns_array:
                    if ret < 0:
                        consecutive_losses += 1
                        max_consecutive_losses = max(max_consecutive_losses, consecutive_losses)
                    else:
                        consecutive_losses = 0
                
                risk_metrics['max_consecutive_losses'] = max_consecutive_losses
        
        return risk_metrics
    
    def _calculate_performance_attribution(self, trades: List[Trades]) -> Dict[str, Any]:
        """Calculate performance attribution by various factors."""
        if not trades:
            return {}
        
        # Group trades by time periods
        trade_data = []
        for trade in trades:
            pnl = 0  # Simplified - would need proper P&L calculation
            if trade.portfolio_value_after and trade.portfolio_value_before:
                pnl = float(trade.portfolio_value_after) - float(trade.portfolio_value_before)
            
            trade_data.append({
                'timestamp': trade.timestamp,
                'pnl': pnl,
                'hour': trade.timestamp.hour,
                'day_of_week': trade.timestamp.strftime('%A'),
                'month': trade.timestamp.month,
                'quarter': f"Q{((trade.timestamp.month - 1) // 3) + 1}"
            })
        
        df = pd.DataFrame(trade_data)
        
        attribution = {}
        
        # Performance by time of day
        hourly_pnl = df.groupby('hour')['pnl'].sum().to_dict()
        attribution['by_hour'] = {str(k): float(v) for k, v in hourly_pnl.items()}
        
        # Performance by day of week
        daily_pnl = df.groupby('day_of_week')['pnl'].sum().to_dict()
        attribution['by_day_of_week'] = {k: float(v) for k, v in daily_pnl.items()}
        
        # Performance by month
        monthly_pnl = df.groupby('month')['pnl'].sum().to_dict()
        attribution['by_month'] = {str(k): float(v) for k, v in monthly_pnl.items()}
        
        return attribution


class StrategyComparator:
    """Compare multiple trading strategies across various metrics."""
    
    def __init__(self):
        """Initialize strategy comparator."""
        self.db_manager = get_database_manager()
    
    def compare_strategies(self, strategy_names: List[str] = None,
                         symbols: List[str] = None,
                         date_range: Tuple[str, str] = None) -> Dict[str, Any]:
        """Compare multiple strategies across various metrics.
        
        Args:
            strategy_names: List of strategy names to compare
            symbols: List of symbols to include
            date_range: Date range tuple (start, end)
            
        Returns:
            Comprehensive strategy comparison
        """
        try:
            with db_session_scope() as session:
                # Build query
                query = session.query(BacktestResults)
                
                if strategy_names:
                    query = query.filter(BacktestResults.strategy_name.in_(strategy_names))
                
                if symbols:
                    query = query.filter(BacktestResults.symbol.in_(symbols))
                
                if date_range:
                    start_date = datetime.fromisoformat(date_range[0]).replace(tzinfo=timezone.utc)
                    end_date = datetime.fromisoformat(date_range[1]).replace(tzinfo=timezone.utc)
                    query = query.filter(
                        BacktestResults.start_date >= start_date,
                        BacktestResults.end_date <= end_date
                    )
                
                backtests = query.all()
                
                if not backtests:
                    return {'error': 'No backtests found matching criteria'}
                
                # Organize results by strategy and symbol
                comparison_data = {}
                
                for bt in backtests:
                    strategy = bt.strategy_name
                    symbol = bt.symbol
                    
                    if strategy not in comparison_data:
                        comparison_data[strategy] = {}
                    
                    comparison_data[strategy][symbol] = {
                        'total_return': bt.total_return,
                        'annual_return': bt.annual_return,
                        'sharpe_ratio': bt.sharpe_ratio,
                        'max_drawdown': bt.max_drawdown,
                        'volatility': bt.volatility,
                        'win_rate': bt.win_rate,
                        'profit_factor': bt.profit_factor,
                        'total_trades': bt.total_trades,
                        'calmar_ratio': bt.calmar_ratio,
                        'sortino_ratio': bt.sortino_ratio
                    }
                
                # Calculate aggregate metrics for each strategy
                strategy_aggregates = {}
                for strategy, symbol_data in comparison_data.items():
                    metrics = {}
                    
                    for metric in ['total_return', 'annual_return', 'sharpe_ratio', 
                                 'max_drawdown', 'volatility', 'win_rate', 'profit_factor']:
                        values = [data[metric] for data in symbol_data.values() if data[metric] is not None]
                        if values:
                            metrics[f'{metric}_mean'] = float(np.mean(values))
                            metrics[f'{metric}_median'] = float(np.median(values))
                            metrics[f'{metric}_std'] = float(np.std(values))
                            metrics[f'{metric}_min'] = float(np.min(values))
                            metrics[f'{metric}_max'] = float(np.max(values))
                    
                    metrics['symbol_count'] = len(symbol_data)
                    strategy_aggregates[strategy] = metrics
                
                # Ranking analysis
                rankings = self._calculate_strategy_rankings(strategy_aggregates)
                
                return {
                    'strategy_comparison': comparison_data,
                    'strategy_aggregates': strategy_aggregates,
                    'rankings': rankings,
                    'comparison_metadata': {
                        'strategies_compared': len(comparison_data),
                        'total_backtests': len(backtests),
                        'symbols_included': list(set(bt.symbol for bt in backtests)),
                        'date_range_analyzed': date_range
                    }
                }
                
        except Exception as e:
            logger.error(f"Strategy comparison failed: {e}")
            return {'error': str(e)}
    
    def _calculate_strategy_rankings(self, strategy_aggregates: Dict[str, Dict[str, float]]) -> Dict[str, Dict[str, int]]:
        """Calculate strategy rankings across different metrics."""
        rankings = {}
        
        # Metrics where higher is better
        higher_better = ['total_return_mean', 'annual_return_mean', 'sharpe_ratio_mean', 
                        'win_rate_mean', 'profit_factor_mean', 'calmar_ratio_mean', 'sortino_ratio_mean']
        
        # Metrics where lower is better
        lower_better = ['max_drawdown_mean', 'volatility_mean']
        
        strategies = list(strategy_aggregates.keys())
        
        for metric in higher_better + lower_better:
            if not any(metric in data for data in strategy_aggregates.values()):
                continue
            
            # Get values for this metric
            metric_values = []
            for strategy in strategies:
                if metric in strategy_aggregates[strategy]:
                    metric_values.append((strategy, strategy_aggregates[strategy][metric]))
            
            # Sort and rank
            if metric in higher_better:
                metric_values.sort(key=lambda x: x[1], reverse=True)  # Descending
            else:
                metric_values.sort(key=lambda x: x[1])  # Ascending
            
            # Assign rankings
            for rank, (strategy, value) in enumerate(metric_values, 1):
                if strategy not in rankings:
                    rankings[strategy] = {}
                rankings[strategy][metric] = rank
        
        # Calculate overall ranking (average of all rankings)
        for strategy in strategies:
            if strategy in rankings:
                strategy_rankings = list(rankings[strategy].values())
                rankings[strategy]['overall_rank'] = float(np.mean(strategy_rankings))
        
        return rankings
    
    def generate_comparison_report(self, comparison_results: Dict[str, Any],
                                 output_path: str = None) -> str:
        """Generate a detailed comparison report.
        
        Args:
            comparison_results: Results from compare_strategies()
            output_path: Optional path to save report
            
        Returns:
            Report as string
        """
        if 'error' in comparison_results:
            return f"Error generating report: {comparison_results['error']}"
        
        report_lines = []
        
        # Header
        report_lines.append("=" * 80)
        report_lines.append("TRADING STRATEGY COMPARISON REPORT")
        report_lines.append("=" * 80)
        report_lines.append("")
        
        # Metadata
        metadata = comparison_results.get('comparison_metadata', {})
        report_lines.append("ANALYSIS OVERVIEW:")
        report_lines.append(f"  Strategies Compared: {metadata.get('strategies_compared', 0)}")
        report_lines.append(f"  Total Backtests: {metadata.get('total_backtests', 0)}")
        report_lines.append(f"  Symbols: {', '.join(metadata.get('symbols_included', []))}")
        if metadata.get('date_range_analyzed'):
            report_lines.append(f"  Date Range: {metadata['date_range_analyzed'][0]} to {metadata['date_range_analyzed'][1]}")
        report_lines.append("")
        
        # Strategy Rankings
        rankings = comparison_results.get('rankings', {})
        if rankings:
            report_lines.append("STRATEGY RANKINGS:")
            report_lines.append("-" * 50)
            
            # Sort by overall rank
            sorted_strategies = sorted(rankings.items(), key=lambda x: x[1].get('overall_rank', float('inf')))
            
            for rank, (strategy, ranks) in enumerate(sorted_strategies, 1):
                overall_rank = ranks.get('overall_rank', 'N/A')
                report_lines.append(f"{rank}. {strategy} (Overall Score: {overall_rank:.2f})")
            
            report_lines.append("")
        
        # Detailed Performance Metrics
        aggregates = comparison_results.get('strategy_aggregates', {})
        if aggregates:
            report_lines.append("PERFORMANCE METRICS SUMMARY:")
            report_lines.append("-" * 50)
            
            for strategy, metrics in aggregates.items():
                report_lines.append(f"\n{strategy}:")
                report_lines.append(f"  Annual Return: {metrics.get('annual_return_mean', 0):.2%} ± {metrics.get('annual_return_std', 0):.2%}")
                report_lines.append(f"  Sharpe Ratio: {metrics.get('sharpe_ratio_mean', 0):.2f} ± {metrics.get('sharpe_ratio_std', 0):.2f}")
                report_lines.append(f"  Max Drawdown: {metrics.get('max_drawdown_mean', 0):.2%} ± {metrics.get('max_drawdown_std', 0):.2%}")
                report_lines.append(f"  Win Rate: {metrics.get('win_rate_mean', 0):.1%} ± {metrics.get('win_rate_std', 0):.1%}")
                report_lines.append(f"  Profit Factor: {metrics.get('profit_factor_mean', 0):.2f} ± {metrics.get('profit_factor_std', 0):.2f}")
                report_lines.append(f"  Volatility: {metrics.get('volatility_mean', 0):.2%} ± {metrics.get('volatility_std', 0):.2%}")
        
        report_lines.append("")
        report_lines.append("=" * 80)
        report_lines.append(f"Report generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        report_text = "\n".join(report_lines)
        
        # Save to file if path provided
        if output_path:
            try:
                Path(output_path).parent.mkdir(parents=True, exist_ok=True)
                with open(output_path, 'w') as f:
                    f.write(report_text)
                logger.info(f"Comparison report saved to {output_path}")
            except Exception as e:
                logger.error(f"Failed to save report: {e}")
        
        return report_text


def analyze_backtest(backtest_id: str) -> Dict[str, Any]:
    """Convenience function to analyze a single backtest."""
    analyzer = PerformanceAnalyzer()
    return analyzer.analyze_backtest_results(backtest_id)


def compare_strategies(strategy_names: List[str] = None) -> Dict[str, Any]:
    """Convenience function to compare strategies."""
    comparator = StrategyComparator()
    return comparator.compare_strategies(strategy_names)