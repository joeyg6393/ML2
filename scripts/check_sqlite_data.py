#!/usr/bin/env python3
"""
Check and display SQLite database contents for CryptoML system.
"""

import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from utils.sqlite_storage import SQLiteDataStorage
import json

def main():
    """Display SQLite database contents and statistics."""
    
    print("[INFO] CryptoML SQLite Database Summary")
    print("=" * 50)
    
    # Initialize storage
    try:
        storage = SQLiteDataStorage()
        print(f"[OK] SQLite storage initialized")
    except Exception as e:
        print(f"[ERROR] Failed to initialize storage: {e}")
        return 1
    
    # Get storage statistics
    stats = storage.get_storage_stats()
    
    if stats:
        print(f"\n[DATA] Database Statistics:")
        print(f"  - Database file: {stats.get('database_file')}")
        print(f"  - File size: {stats.get('file_size_mb', 0)} MB")
        print(f"  - Total records: {stats.get('total_records', 0)}")
        print(f"  - Live ticker records: {stats.get('live_records', 0)}")
        print(f"  - Historical OHLCV records: {stats.get('historical_records', 0)}")
        print(f"  - Symbols tracked: {len(stats.get('symbols', []))}")
        print(f"  - Symbols: {', '.join(stats.get('symbols', []))}")
        
        date_range = stats.get('date_range', {})
        if date_range.get('earliest') and date_range.get('latest'):
            print(f"  - Date range: {date_range['earliest']} to {date_range['latest']}")
    
    # Show recent live data for each symbol
    print(f"\n[DATA] Recent Live Prices:")
    for symbol in ['BTC-USD', 'ETH-USD', 'ADA-USD', 'SOL-USD']:
        latest = storage.get_latest_price(symbol)
        if latest:
            price = latest.get('price', 0)
            timestamp = latest.get('timestamp', '')
            volume = latest.get('volume_24h', 0)
            print(f"  - {symbol}: ${price:,.2f} (Vol: {volume:,.0f}) at {timestamp}")
        else:
            print(f"  - {symbol}: No data available")
    
    # Show recent live data history for BTC
    print(f"\n[DATA] Recent Live Data History (BTC-USD, last 5 records):")
    live_data = storage.get_live_data('BTC-USD', hours=24, limit=5)
    
    if live_data:
        for record in live_data:
            timestamp = record.get('timestamp', 'N/A')
            price = record.get('price', 0)
            volume = record.get('volume_24h', 0)
            print(f"  - {timestamp}: ${price:,.2f} (Vol: {volume:,.0f})")
    else:
        print("  - No live data available")
    
    # Show sample historical data if available
    print(f"\n[DATA] Historical Data (BTC-USD, last 3 records):")
    historical = storage.get_historical_data('BTC-USD', days=1, limit=3)
    
    if historical:
        for record in historical:
            timestamp = record.get('timestamp', 'N/A')
            open_price = record.get('open', 0)
            high = record.get('high', 0)
            low = record.get('low', 0)
            close = record.get('close', 0)
            volume = record.get('volume', 0)
            
            print(f"  - {timestamp}: O=${open_price:.2f} H=${high:.2f} L=${low:.2f} C=${close:.2f} V={volume:.1f}")
    else:
        print("  - No historical data available")
    
    # Export sample to CSV
    print(f"\n[EXPORT] Creating CSV export...")
    csv_file = "sqlite_live_data.csv"
    success = storage.export_to_csv('BTC-USD', csv_file, 'live')
    
    if success:
        print(f"[OK] Live data exported to {csv_file}")
    else:
        print(f"[WARNING] Failed to export data")
    
    print("\n[SUCCESS] SQLite database check completed!")
    return 0

if __name__ == '__main__':
    exit_code = main()
    sys.exit(exit_code)