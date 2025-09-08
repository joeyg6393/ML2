"""
Database connection and session management for CryptoML system.

This module provides database connectivity, session management, and 
initialization utilities with proper connection pooling and error handling.
"""

import os
import logging
from pathlib import Path
from contextlib import contextmanager
from typing import Optional, Generator
from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import sessionmaker, Session
from sqlalchemy.pool import StaticPool
from sqlalchemy.exc import SQLAlchemyError

from config.settings import get_config
from database.models import Base, create_tables

# Configure logging
logger = logging.getLogger(__name__)


class DatabaseManager:
    """Database connection and session manager."""
    
    def __init__(self, database_url: Optional[str] = None):
        """Initialize database manager.
        
        Args:
            database_url: Database connection URL. If None, uses config.
        """
        config = get_config()
        self.database_url = database_url or config.database.url
        self.echo = config.database.echo
        
        # Ensure database directory exists
        if self.database_url.startswith('sqlite:///'):
            db_path = Path(self.database_url.replace('sqlite:///', ''))
            db_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Create engine with appropriate settings
        self.engine = self._create_engine()
        
        # Create session factory
        self.Session = sessionmaker(bind=self.engine)
        
        # Initialize database
        self._initialize_database()
    
    def _create_engine(self) -> Engine:
        """Create SQLAlchemy engine with optimized settings."""
        if self.database_url.startswith('sqlite'):
            # SQLite-specific optimizations
            engine = create_engine(
                self.database_url,
                echo=self.echo,
                poolclass=StaticPool,
                connect_args={
                    'check_same_thread': False,  # Allow multi-threading
                    'timeout': 30,  # Connection timeout
                    'isolation_level': None,  # Enable autocommit mode
                },
                pool_pre_ping=True,  # Verify connections before use
                pool_recycle=3600,   # Recycle connections every hour
            )
            
            # Enable SQLite optimizations
            @event.listens_for(engine, "connect")
            def set_sqlite_pragma(dbapi_connection, connection_record):
                """Set SQLite pragmas for performance optimization."""
                cursor = dbapi_connection.cursor()
                # Enable Write-Ahead Logging for better concurrency
                cursor.execute("PRAGMA journal_mode=WAL")
                # Optimize synchronization for better performance
                cursor.execute("PRAGMA synchronous=NORMAL")
                # Increase cache size (negative value = KB, positive = pages)
                cursor.execute("PRAGMA cache_size=-64000")  # 64MB cache
                # Enable foreign key constraints
                cursor.execute("PRAGMA foreign_keys=ON")
                # Optimize temp store
                cursor.execute("PRAGMA temp_store=MEMORY")
                # Set busy timeout for handling locks
                cursor.execute("PRAGMA busy_timeout=30000")  # 30 seconds
                cursor.close()
        
        else:
            # PostgreSQL/MySQL settings (for future expansion)
            engine = create_engine(
                self.database_url,
                echo=self.echo,
                pool_pre_ping=True,
                pool_recycle=3600,
                pool_size=10,
                max_overflow=20,
            )
        
        return engine
    
    def _initialize_database(self) -> None:
        """Initialize database tables and indexes."""
        try:
            # Create all tables
            create_tables(self.engine)
            
            # Create additional indexes for performance
            self._create_performance_indexes()
            
            logger.info("Database initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize database: {e}")
            raise
    
    def _create_performance_indexes(self) -> None:
        """Create additional performance indexes."""
        try:
            with self.engine.connect() as conn:
                # Create covering indexes for common queries
                covering_indexes = [
                    """CREATE INDEX IF NOT EXISTS idx_ohlcv_symbol_time_close 
                       ON ohlcv_data(symbol, timestamp, close)""",
                    
                    """CREATE INDEX IF NOT EXISTS idx_features_symbol_name_time 
                       ON features(symbol, feature_name, timestamp)""",
                    
                    """CREATE INDEX IF NOT EXISTS idx_trades_symbol_time_pnl 
                       ON trades(symbol, timestamp, total_value)""",
                    
                    """CREATE INDEX IF NOT EXISTS idx_predictions_ensemble 
                       ON predictions(symbol, timestamp, ensemble_prediction, ensemble_confidence)""",
                ]
                
                for index_sql in covering_indexes:
                    conn.execute(index_sql)
                
                conn.commit()
                logger.debug("Performance indexes created successfully")
                
        except Exception as e:
            logger.warning(f"Could not create performance indexes: {e}")
    
    def get_session(self) -> Session:
        """Get a new database session."""
        return self.Session()
    
    @contextmanager
    def session_scope(self) -> Generator[Session, None, None]:
        """Provide a transactional scope around database operations."""
        session = self.get_session()
        try:
            yield session
            session.commit()
        except Exception as e:
            session.rollback()
            logger.error(f"Database session error: {e}")
            raise
        finally:
            session.close()
    
    def execute_query(self, query: str, params: Optional[dict] = None):
        """Execute a raw SQL query safely."""
        try:
            with self.engine.connect() as conn:
                result = conn.execute(query, params or {})
                conn.commit()
                return result
        except SQLAlchemyError as e:
            logger.error(f"Query execution failed: {e}")
            raise
    
    def backup_database(self, backup_path: str) -> bool:
        """Create a backup of the SQLite database."""
        if not self.database_url.startswith('sqlite'):
            logger.warning("Backup only supported for SQLite databases")
            return False
        
        try:
            db_path = self.database_url.replace('sqlite:///', '')
            backup_path_obj = Path(backup_path)
            backup_path_obj.parent.mkdir(parents=True, exist_ok=True)
            
            # Use SQLite backup API for consistent backup
            import sqlite3
            
            # Connect to source database
            source_conn = sqlite3.connect(db_path)
            
            # Create backup database
            backup_conn = sqlite3.connect(backup_path)
            
            # Perform backup
            source_conn.backup(backup_conn)
            
            # Close connections
            source_conn.close()
            backup_conn.close()
            
            logger.info(f"Database backed up to {backup_path}")
            return True
            
        except Exception as e:
            logger.error(f"Database backup failed: {e}")
            return False
    
    def vacuum_database(self) -> bool:
        """Optimize database by reclaiming space and updating statistics."""
        try:
            if self.database_url.startswith('sqlite'):
                with self.engine.connect() as conn:
                    conn.execute("VACUUM")
                    conn.execute("ANALYZE")
                    conn.commit()
            
            logger.info("Database vacuumed successfully")
            return True
            
        except Exception as e:
            logger.error(f"Database vacuum failed: {e}")
            return False
    
    def get_database_stats(self) -> dict:
        """Get database statistics and table counts."""
        stats = {}
        
        try:
            with self.session_scope() as session:
                from database.models import (
                    OHLCVData, Features, Trades, Positions, 
                    ModelPerformance, Predictions, SystemEvents, BacktestResults
                )
                
                # Table row counts
                stats['table_counts'] = {
                    'ohlcv_data': session.query(OHLCVData).count(),
                    'features': session.query(Features).count(),
                    'trades': session.query(Trades).count(),
                    'positions': session.query(Positions).count(),
                    'model_performance': session.query(ModelPerformance).count(),
                    'predictions': session.query(Predictions).count(),
                    'system_events': session.query(SystemEvents).count(),
                    'backtest_results': session.query(BacktestResults).count(),
                }
                
                # Latest data timestamps
                latest_ohlcv = session.query(OHLCVData).order_by(
                    OHLCVData.timestamp.desc()
                ).first()
                
                if latest_ohlcv:
                    stats['latest_data_timestamp'] = latest_ohlcv.timestamp.isoformat()
                
                # Active positions count
                active_positions = session.query(Positions).filter(
                    Positions.quantity != 0
                ).count()
                stats['active_positions'] = active_positions
                
        except Exception as e:
            logger.error(f"Failed to get database stats: {e}")
            stats['error'] = str(e)
        
        return stats
    
    def close(self) -> None:
        """Close database connection."""
        if self.engine:
            self.engine.dispose()
            logger.info("Database connection closed")


# Global database manager instance
_db_manager: Optional[DatabaseManager] = None


def get_database_manager() -> DatabaseManager:
    """Get the global database manager instance."""
    global _db_manager
    
    if _db_manager is None:
        _db_manager = DatabaseManager()
    
    return _db_manager


def get_db_session() -> Session:
    """Get a new database session."""
    return get_database_manager().get_session()


@contextmanager
def db_session_scope() -> Generator[Session, None, None]:
    """Provide a transactional scope around database operations."""
    db_manager = get_database_manager()
    with db_manager.session_scope() as session:
        yield session


def initialize_database(database_url: Optional[str] = None) -> DatabaseManager:
    """Initialize the database and return the manager."""
    global _db_manager
    _db_manager = DatabaseManager(database_url)
    return _db_manager


def close_database() -> None:
    """Close the database connection."""
    global _db_manager
    if _db_manager:
        _db_manager.close()
        _db_manager = None


# Database utility functions
def insert_ohlcv_data(session: Session, data: dict) -> bool:
    """Insert OHLCV data safely with duplicate prevention."""
    try:
        from database.models import OHLCVData
        
        # Check for existing data
        existing = session.query(OHLCVData).filter(
            OHLCVData.timestamp == data['timestamp'],
            OHLCVData.symbol == data['symbol'],
            OHLCVData.timeframe == data.get('timeframe', '1m')
        ).first()
        
        if existing:
            logger.debug(f"OHLCV data already exists for {data['symbol']} at {data['timestamp']}")
            return False
        
        # Create new record
        ohlcv_record = OHLCVData(**data)
        session.add(ohlcv_record)
        session.flush()  # Flush to get ID but don't commit yet
        
        return True
        
    except Exception as e:
        logger.error(f"Failed to insert OHLCV data: {e}")
        return False


def bulk_insert_ohlcv_data(session: Session, data_list: list) -> int:
    """Bulk insert OHLCV data with conflict resolution."""
    try:
        from database.models import OHLCVData
        
        # Filter out duplicates
        unique_data = []
        for data in data_list:
            existing = session.query(OHLCVData).filter(
                OHLCVData.timestamp == data['timestamp'],
                OHLCVData.symbol == data['symbol'],
                OHLCVData.timeframe == data.get('timeframe', '1m')
            ).first()
            
            if not existing:
                unique_data.append(OHLCVData(**data))
        
        if unique_data:
            session.add_all(unique_data)
            session.flush()
            logger.info(f"Bulk inserted {len(unique_data)} OHLCV records")
        
        return len(unique_data)
        
    except Exception as e:
        logger.error(f"Bulk insert failed: {e}")
        session.rollback()
        return 0


# Health check function
def check_database_health() -> dict:
    """Check database health and connectivity."""
    health_status = {
        'healthy': False,
        'error': None,
        'stats': {}
    }
    
    try:
        db_manager = get_database_manager()
        
        # Test connection
        with db_manager.session_scope() as session:
            session.execute("SELECT 1")
        
        # Get stats
        health_status['stats'] = db_manager.get_database_stats()
        health_status['healthy'] = True
        
    except Exception as e:
        health_status['error'] = str(e)
        logger.error(f"Database health check failed: {e}")
    
    return health_status