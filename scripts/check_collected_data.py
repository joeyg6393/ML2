#!/usr/bin/env python3
"""
Check and display collected cryptocurrency data.

This script shows the data collected by the CryptoML system,
including live ticker data and historical OHLCV data.
"""

import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from utils.simple_storage import SimpleDataStorage
import json
from datetime import datetime

def main():
    """Display collected data statistics and recent samples."""
    
    print("[INFO] CryptoML Data Collection Summary")
    print("=" * 50)
    
    # Initialize storage
    try:
        storage = SimpleDataStorage()
        print(f"[OK] Storage initialized at: {storage.data_dir}")
    except Exception as e:
        print(f"[ERROR] Failed to initialize storage: {e}")
        return 1
    
    # Get storage statistics
    stats = storage.get_storage_stats()
    
    if stats:
        print(f"\n[DATA] Storage Statistics:")
        print(f"  - Total files: {stats.get('total_files', 0)}")
        print(f"  - Live data files: {stats.get('live_files', 0)}")
        print(f"  - Historical data files: {stats.get('historical_files', 0)}")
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
            print(f"  - {symbol}: ${price:,.2f} at {timestamp}")
        else:
            print(f"  - {symbol}: No data available")
    
    # Show sample historical data
    print(f"\n[DATA] Sample Historical Data (BTC-USD, last 5 records):")
    historical = storage.get_historical_data('BTC-USD', days=1)
    
    if historical:
        # Show the last 5 records
        for record in historical[-5:]:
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
    csv_file = "sample_btc_data.csv"
    success = storage.export_to_csv('BTC-USD', csv_file, 'historical')
    
    if success:
        print(f"[OK] Historical data exported to {csv_file}")
    else:
        print(f"[WARNING] Failed to export data")
    
    print("\n[SUCCESS] Data check completed!")
    return 0

if __name__ == '__main__':
    exit_code = main()
    sys.exit(exit_code)