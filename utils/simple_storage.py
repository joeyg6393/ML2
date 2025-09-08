#!/usr/bin/env python3
"""
Simple file-based data storage for CryptoML system.
Saves data to JSON files when database is not available.
"""

import json
import os
import csv
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Any, Optional
import logging

logger = logging.getLogger(__name__)

class SimpleDataStorage:
    """Simple file-based storage for market data."""
    
    def __init__(self, data_dir: str = "data/collected"):
        """Initialize simple storage."""
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        # Create subdirectories
        (self.data_dir / "live").mkdir(exist_ok=True)
        (self.data_dir / "historical").mkdir(exist_ok=True)
        
        logger.info(f"[OK] Simple storage initialized at {self.data_dir}")
    
    def store_live_ticker(self, ticker_data: Dict[str, Any]) -> bool:
        """Store live ticker data."""
        try:
            symbol = ticker_data.get('symbol', 'UNKNOWN')
            timestamp = datetime.now()
            
            # Daily file for each symbol
            date_str = timestamp.strftime('%Y-%m-%d')
            filename = f"{symbol}_{date_str}.json"
            filepath = self.data_dir / "live" / filename
            
            # Load existing data or create new
            if filepath.exists():
                with open(filepath, 'r') as f:
                    data = json.load(f)
            else:
                data = []
            
            # Add timestamp if not present
            if 'timestamp' not in ticker_data:
                ticker_data['timestamp'] = timestamp.isoformat()
            
            data.append(ticker_data)
            
            # Save back to file
            with open(filepath, 'w') as f:
                json.dump(data, f, indent=2, default=str)
            
            return True
            
        except Exception as e:
            logger.error(f"[ERROR] Failed to store ticker data: {e}")
            return False
    
    def store_historical_data(self, symbol: str, historical_data: List[Dict[str, Any]]) -> int:
        """Store historical OHLCV data."""
        try:
            if not historical_data:
                return 0
            
            # Group data by date for organization
            grouped_data = {}
            for record in historical_data:
                timestamp = record.get('timestamp')
                if isinstance(timestamp, str):
                    date_key = timestamp[:10]  # YYYY-MM-DD
                elif hasattr(timestamp, 'strftime'):
                    date_key = timestamp.strftime('%Y-%m-%d')
                else:
                    date_key = datetime.now().strftime('%Y-%m-%d')
                
                if date_key not in grouped_data:
                    grouped_data[date_key] = []
                grouped_data[date_key].append(record)
            
            stored_count = 0
            for date_key, records in grouped_data.items():
                filename = f"{symbol}_historical_{date_key}.json"
                filepath = self.data_dir / "historical" / filename
                
                # Load existing data
                existing_data = []
                if filepath.exists():
                    try:
                        with open(filepath, 'r') as f:
                            existing_data = json.load(f)
                    except:
                        existing_data = []
                
                # Merge new data (avoid duplicates by timestamp)
                existing_timestamps = {r.get('timestamp') for r in existing_data}
                new_records = [r for r in records if r.get('timestamp') not in existing_timestamps]
                
                if new_records:
                    all_data = existing_data + new_records
                    # Sort by timestamp
                    all_data.sort(key=lambda x: x.get('timestamp', ''))
                    
                    # Save to file
                    with open(filepath, 'w') as f:
                        json.dump(all_data, f, indent=2, default=str)
                    
                    stored_count += len(new_records)
            
            logger.info(f"[OK] Stored {stored_count} historical records for {symbol}")
            return stored_count
            
        except Exception as e:
            logger.error(f"[ERROR] Failed to store historical data: {e}")
            return 0
    
    def get_latest_price(self, symbol: str) -> Optional[Dict[str, Any]]:
        """Get the latest price for a symbol."""
        try:
            date_str = datetime.now().strftime('%Y-%m-%d')
            filename = f"{symbol}_{date_str}.json"
            filepath = self.data_dir / "live" / filename
            
            if not filepath.exists():
                return None
            
            with open(filepath, 'r') as f:
                data = json.load(f)
            
            if data:
                return data[-1]  # Latest record
                
        except Exception as e:
            logger.error(f"[ERROR] Failed to get latest price: {e}")
        
        return None
    
    def get_historical_data(self, symbol: str, days: int = 1) -> List[Dict[str, Any]]:
        """Get historical data for the last N days."""
        try:
            all_data = []
            
            # Check last N days
            for i in range(days):
                date = datetime.now() - timedelta(days=i)
                date_str = date.strftime('%Y-%m-%d')
                filename = f"{symbol}_historical_{date_str}.json"
                filepath = self.data_dir / "historical" / filename
                
                if filepath.exists():
                    with open(filepath, 'r') as f:
                        daily_data = json.load(f)
                        all_data.extend(daily_data)
            
            # Sort by timestamp
            all_data.sort(key=lambda x: x.get('timestamp', ''))
            return all_data
            
        except Exception as e:
            logger.error(f"[ERROR] Failed to get historical data: {e}")
            return []
    
    def export_to_csv(self, symbol: str, output_file: str, data_type: str = 'historical') -> bool:
        """Export data to CSV file."""
        try:
            if data_type == 'historical':
                data = self.get_historical_data(symbol, days=30)  # Last 30 days
            else:
                # Get live data from last few days
                data = []
                for i in range(7):  # Last 7 days
                    date = datetime.now() - timedelta(days=i) 
                    date_str = date.strftime('%Y-%m-%d')
                    filename = f"{symbol}_{date_str}.json"
                    filepath = self.data_dir / "live" / filename
                    
                    if filepath.exists():
                        with open(filepath, 'r') as f:
                            daily_data = json.load(f)
                            data.extend(daily_data)
            
            if not data:
                logger.warning(f"[WARNING] No data found for {symbol}")
                return False
            
            # Write to CSV
            with open(output_file, 'w', newline='') as csvfile:
                if data:
                    fieldnames = data[0].keys()
                    writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                    writer.writeheader()
                    writer.writerows(data)
            
            logger.info(f"[OK] Exported {len(data)} records to {output_file}")
            return True
            
        except Exception as e:
            logger.error(f"[ERROR] Failed to export to CSV: {e}")
            return False
    
    def get_storage_stats(self) -> Dict[str, Any]:
        """Get storage statistics."""
        try:
            stats = {
                'live_files': len(list((self.data_dir / "live").glob("*.json"))),
                'historical_files': len(list((self.data_dir / "historical").glob("*.json"))),
                'symbols': set(),
                'date_range': {'earliest': None, 'latest': None}
            }
            
            # Analyze files to get symbols and date range
            all_files = list(self.data_dir.glob("**/*.json"))
            for filepath in all_files:
                # Extract symbol from filename
                filename = filepath.name
                if '_' in filename:
                    symbol = filename.split('_')[0]
                    stats['symbols'].add(symbol)
                
                # Extract date from filename
                if 'historical' in filename or any(char.isdigit() for char in filename):
                    date_parts = [part for part in filename.split('_') if '-' in part and len(part) == 10]
                    if date_parts:
                        date_str = date_parts[0].replace('.json', '')
                        if stats['date_range']['earliest'] is None or date_str < stats['date_range']['earliest']:
                            stats['date_range']['earliest'] = date_str
                        if stats['date_range']['latest'] is None or date_str > stats['date_range']['latest']:
                            stats['date_range']['latest'] = date_str
            
            stats['symbols'] = list(stats['symbols'])
            stats['total_files'] = len(all_files)
            
            return stats
            
        except Exception as e:
            logger.error(f"[ERROR] Failed to get storage stats: {e}")
            return {}


if __name__ == '__main__':
    # Test the simple storage
    import logging
    logging.basicConfig(level=logging.INFO)
    
    storage = SimpleDataStorage()
    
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