#!/usr/bin/env python3
"""
SQLite-based data storage for CryptoML system.
Provides efficient database storage for live ticker and historical OHLCV data.
"""

import sqlite3
import json
import csv
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Any, Optional, Union
import logging

logger = logging.getLogger(__name__)

class SQLiteDataStorage:
    """SQLite-based storage for market data."""
    
    def __init__(self, db_path: str = "data/cryptoml.db"):
        """Initialize SQLite storage."""
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Initialize database
        self._init_database()
        logger.info(f"[OK] SQLite storage initialized at {self.db_path}")
    
    def _init_database(self):
        """Initialize database tables."""
        with sqlite3.connect(self.db_path) as conn:
            # Enable foreign keys and WAL mode for better performance
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute("PRAGMA journal_mode = WAL")
            
            # Live ticker data table
            conn.execute("""
                CREATE TABLE IF NOT EXISTS live_tickers (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    price REAL NOT NULL,
                    volume_24h REAL,
                    bid REAL,
                    ask REAL,
                    source TEXT,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(timestamp, symbol)
                )
            """)
            
            # Historical OHLCV data table
            conn.execute("""
                CREATE TABLE IF NOT EXISTS historical_ohlcv (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    timeframe TEXT NOT NULL DEFAULT '1h',
                    open REAL NOT NULL,
                    high REAL NOT NULL,
                    low REAL NOT NULL,
                    close REAL NOT NULL,
                    volume REAL NOT NULL,
                    source TEXT,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(timestamp, symbol, timeframe)
                )
            """)
            
            # Create indexes for better performance
            conn.execute("CREATE INDEX IF NOT EXISTS idx_live_symbol_timestamp ON live_tickers(symbol, timestamp)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_live_timestamp ON live_tickers(timestamp)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_historical_symbol_timestamp ON historical_ohlcv(symbol, timestamp)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_historical_timestamp ON historical_ohlcv(timestamp)")
            
            conn.commit()
    
    def store_live_ticker(self, ticker_data: Dict[str, Any]) -> bool:
        """Store live ticker data."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                # Add timestamp if not present
                if 'timestamp' not in ticker_data:
                    ticker_data['timestamp'] = datetime.now().isoformat()
                
                conn.execute("""
                    INSERT OR REPLACE INTO live_tickers 
                    (timestamp, symbol, price, volume_24h, bid, ask, source)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                """, (
                    ticker_data.get('timestamp'),
                    ticker_data.get('symbol'),
                    ticker_data.get('price', 0),
                    ticker_data.get('volume_24h', 0),
                    ticker_data.get('bid', 0),
                    ticker_data.get('ask', 0),
                    ticker_data.get('source', 'unknown')
                ))
                
                conn.commit()
                return True
                
        except sqlite3.Error as e:
            logger.error(f"[ERROR] Failed to store ticker data: {e}")
            return False
        except Exception as e:
            logger.error(f"[ERROR] Unexpected error storing ticker data: {e}")
            return False
    
    def store_historical_data(self, symbol: str, historical_data: List[Dict[str, Any]]) -> int:
        """Store historical OHLCV data."""
        try:
            if not historical_data:
                return 0
            
            stored_count = 0
            
            with sqlite3.connect(self.db_path) as conn:
                for record in historical_data:
                    # Handle different timestamp formats
                    timestamp = record.get('timestamp')
                    if isinstance(timestamp, datetime):
                        timestamp = timestamp.isoformat()
                    elif not isinstance(timestamp, str):
                        timestamp = datetime.now().isoformat()
                    
                    try:
                        conn.execute("""
                            INSERT OR REPLACE INTO historical_ohlcv 
                            (timestamp, symbol, timeframe, open, high, low, close, volume, source)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """, (
                            timestamp,
                            symbol,
                            record.get('timeframe', '1h'),
                            record.get('open', 0),
                            record.get('high', 0),
                            record.get('low', 0),
                            record.get('close', 0),
                            record.get('volume', 0),
                            record.get('source', 'unknown')
                        ))
                        stored_count += 1
                    except sqlite3.IntegrityError:
                        # Record already exists, skip
                        continue
                
                conn.commit()
            
            logger.info(f"[OK] Stored {stored_count} historical records for {symbol}")
            return stored_count
            
        except sqlite3.Error as e:
            logger.error(f"[ERROR] Failed to store historical data: {e}")
            return 0
        except Exception as e:
            logger.error(f"[ERROR] Unexpected error storing historical data: {e}")
            return 0
    
    def get_latest_price(self, symbol: str) -> Optional[Dict[str, Any]]:
        """Get the latest price for a symbol."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.row_factory = sqlite3.Row
                cursor = conn.execute("""
                    SELECT * FROM live_tickers 
                    WHERE symbol = ? 
                    ORDER BY timestamp DESC 
                    LIMIT 1
                """, (symbol,))
                
                row = cursor.fetchone()
                if row:
                    return dict(row)
                
        except sqlite3.Error as e:
            logger.error(f"[ERROR] Failed to get latest price: {e}")
        
        return None
    
    def get_historical_data(self, symbol: str, days: int = 1, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        """Get historical data for the last N days."""
        try:
            # Calculate date range
            end_date = datetime.now()
            start_date = end_date - timedelta(days=days)
            
            with sqlite3.connect(self.db_path) as conn:
                conn.row_factory = sqlite3.Row
                
                query = """
                    SELECT * FROM historical_ohlcv 
                    WHERE symbol = ? AND timestamp >= ? AND timestamp <= ?
                    ORDER BY timestamp ASC
                """
                params = [symbol, start_date.isoformat(), end_date.isoformat()]
                
                if limit:
                    query += " LIMIT ?"
                    params.append(limit)
                
                cursor = conn.execute(query, params)
                rows = cursor.fetchall()
                
                return [dict(row) for row in rows]
            
        except sqlite3.Error as e:
            logger.error(f"[ERROR] Failed to get historical data: {e}")
            return []
        except Exception as e:
            logger.error(f"[ERROR] Unexpected error getting historical data: {e}")
            return []
    
    def get_live_data(self, symbol: str, hours: int = 24, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        """Get live ticker data for the last N hours."""
        try:
            # Calculate date range
            end_date = datetime.now()
            start_date = end_date - timedelta(hours=hours)
            
            with sqlite3.connect(self.db_path) as conn:
                conn.row_factory = sqlite3.Row
                
                query = """
                    SELECT * FROM live_tickers 
                    WHERE symbol = ? AND timestamp >= ? AND timestamp <= ?
                    ORDER BY timestamp DESC
                """
                params = [symbol, start_date.isoformat(), end_date.isoformat()]
                
                if limit:
                    query += " LIMIT ?"
                    params.append(limit)
                
                cursor = conn.execute(query, params)
                rows = cursor.fetchall()
                
                return [dict(row) for row in rows]
            
        except sqlite3.Error as e:
            logger.error(f"[ERROR] Failed to get live data: {e}")
            return []
        except Exception as e:
            logger.error(f"[ERROR] Unexpected error getting live data: {e}")
            return []
    
    def export_to_csv(self, symbol: str, output_file: str, data_type: str = 'historical') -> bool:
        """Export data to CSV file."""
        try:
            if data_type == 'historical':
                data = self.get_historical_data(symbol, days=30)
            else:
                data = self.get_live_data(symbol, hours=24*7)  # Last 7 days
            
            if not data:
                logger.warning(f"[WARNING] No data found for {symbol}")
                return False
            
            # Write to CSV
            with open(output_file, 'w', newline='') as csvfile:
                if data:
                    # Remove the 'id' and 'created_at' columns for cleaner export
                    fieldnames = [k for k in data[0].keys() if k not in ['id', 'created_at']]
                    writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                    writer.writeheader()
                    
                    for row in data:
                        # Create a clean row without id and created_at
                        clean_row = {k: v for k, v in row.items() if k not in ['id', 'created_at']}
                        writer.writerow(clean_row)
            
            logger.info(f"[OK] Exported {len(data)} records to {output_file}")
            return True
            
        except Exception as e:
            logger.error(f"[ERROR] Failed to export to CSV: {e}")
            return False
    
    def get_storage_stats(self) -> Dict[str, Any]:
        """Get storage statistics."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                stats = {
                    'database_file': str(self.db_path),
                    'file_size_mb': round(self.db_path.stat().st_size / (1024 * 1024), 2) if self.db_path.exists() else 0,
                    'live_records': 0,
                    'historical_records': 0,
                    'symbols': [],
                    'date_range': {'earliest': None, 'latest': None}
                }
                
                # Count live records
                cursor = conn.execute("SELECT COUNT(*) FROM live_tickers")
                stats['live_records'] = cursor.fetchone()[0]
                
                # Count historical records
                cursor = conn.execute("SELECT COUNT(*) FROM historical_ohlcv")
                stats['historical_records'] = cursor.fetchone()[0]
                
                # Get unique symbols
                cursor = conn.execute("""
                    SELECT DISTINCT symbol FROM (
                        SELECT symbol FROM live_tickers
                        UNION
                        SELECT symbol FROM historical_ohlcv
                    ) ORDER BY symbol
                """)
                stats['symbols'] = [row[0] for row in cursor.fetchall()]
                
                # Get date range
                cursor = conn.execute("""
                    SELECT MIN(timestamp) as earliest, MAX(timestamp) as latest FROM (
                        SELECT timestamp FROM live_tickers
                        UNION ALL
                        SELECT timestamp FROM historical_ohlcv
                    )
                """)
                row = cursor.fetchone()
                if row and row[0]:
                    stats['date_range']['earliest'] = row[0]
                    stats['date_range']['latest'] = row[1]
                
                stats['total_records'] = stats['live_records'] + stats['historical_records']
                
                return stats
                
        except sqlite3.Error as e:
            logger.error(f"[ERROR] Failed to get storage stats: {e}")
            return {}
        except Exception as e:
            logger.error(f"[ERROR] Unexpected error getting storage stats: {e}")
            return {}
    
    def cleanup_old_data(self, days_to_keep: int = 30) -> Dict[str, int]:
        """Remove old data beyond the specified number of days."""
        try:
            cutoff_date = datetime.now() - timedelta(days=days_to_keep)
            cutoff_str = cutoff_date.isoformat()
            
            with sqlite3.connect(self.db_path) as conn:
                # Delete old live data
                cursor = conn.execute("DELETE FROM live_tickers WHERE timestamp < ?", (cutoff_str,))
                live_deleted = cursor.rowcount
                
                # Delete old historical data
                cursor = conn.execute("DELETE FROM historical_ohlcv WHERE timestamp < ?", (cutoff_str,))
                historical_deleted = cursor.rowcount
                
                conn.commit()
                
                # Vacuum to reclaim space
                conn.execute("VACUUM")
                
                result = {
                    'live_deleted': live_deleted,
                    'historical_deleted': historical_deleted,
                    'total_deleted': live_deleted + historical_deleted
                }
                
                logger.info(f"[OK] Cleanup completed: {result['total_deleted']} records deleted")
                return result
                
        except sqlite3.Error as e:
            logger.error(f"[ERROR] Failed to cleanup old data: {e}")
            return {'error': str(e)}
        except Exception as e:
            logger.error(f"[ERROR] Unexpected error during cleanup: {e}")
            return {'error': str(e)}


if __name__ == '__main__':
    # Test the SQLite storage
    import logging
    logging.basicConfig(level=logging.INFO)
    
    storage = SQLiteDataStorage()
    
    # Test storing ticker data
    test_ticker = {
        'symbol': 'BTC-USD',
        'price': 50000.0,
        'volume_24h': 1000.0,
        'timestamp': datetime.now().isoformat()
    }
    
    success = storage.store_live_ticker(test_ticker)
    print(f"Stored ticker: {success}")
    
    # Test getting latest price
    latest = storage.get_latest_price('BTC-USD')
    print(f"Latest price: {latest}")
    
    # Test storage stats
    stats = storage.get_storage_stats()
    print(f"Storage stats: {json.dumps(stats, indent=2)}")