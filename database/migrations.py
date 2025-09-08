"""
Database migration utilities for CryptoML system.

This module provides utilities for managing database schema changes
and data migrations in a safe, version-controlled manner.
"""

import os
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Dict, Any, Optional
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from database.database import get_database_manager
from database.models import SystemEvents


logger = logging.getLogger(__name__)


class Migration:
    """Base class for database migrations."""
    
    def __init__(self, version: str, description: str):
        """Initialize migration.
        
        Args:
            version: Migration version (e.g., '001', '002')
            description: Human-readable description of migration
        """
        self.version = version
        self.description = description
        self.timestamp = datetime.now(timezone.utc)
    
    def up(self, db_manager) -> bool:
        """Apply the migration."""
        raise NotImplementedError("Subclasses must implement up() method")
    
    def down(self, db_manager) -> bool:
        """Rollback the migration."""
        raise NotImplementedError("Subclasses must implement down() method")
    
    def verify(self, db_manager) -> bool:
        """Verify that migration was applied correctly."""
        return True  # Override in subclasses if needed


class MigrationManager:
    """Manages database migrations and versioning."""
    
    def __init__(self):
        """Initialize migration manager."""
        self.db_manager = get_database_manager()
        self._ensure_migration_table()
    
    def _ensure_migration_table(self) -> None:
        """Ensure migration tracking table exists."""
        try:
            create_migration_table = """
            CREATE TABLE IF NOT EXISTS schema_migrations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                version TEXT UNIQUE NOT NULL,
                description TEXT NOT NULL,
                applied_at DATETIME NOT NULL,
                rollback_sql TEXT,
                checksum TEXT
            )
            """
            
            with self.db_manager.engine.connect() as conn:
                conn.execute(text(create_migration_table))
                conn.commit()
                
        except Exception as e:
            logger.error(f"Failed to create migration table: {e}")
            raise
    
    def get_applied_migrations(self) -> List[str]:
        """Get list of applied migration versions."""
        try:
            with self.db_manager.engine.connect() as conn:
                result = conn.execute(
                    text("SELECT version FROM schema_migrations ORDER BY version")
                )
                return [row[0] for row in result.fetchall()]
                
        except Exception as e:
            logger.error(f"Failed to get applied migrations: {e}")
            return []
    
    def is_migration_applied(self, version: str) -> bool:
        """Check if a specific migration has been applied."""
        applied_migrations = self.get_applied_migrations()
        return version in applied_migrations
    
    def apply_migration(self, migration: Migration) -> bool:
        """Apply a single migration."""
        if self.is_migration_applied(migration.version):
            logger.info(f"Migration {migration.version} already applied, skipping")
            return True
        
        logger.info(f"Applying migration {migration.version}: {migration.description}")
        
        try:
            # Apply the migration
            success = migration.up(self.db_manager)
            
            if not success:
                logger.error(f"Migration {migration.version} failed")
                return False
            
            # Verify migration
            if not migration.verify(self.db_manager):
                logger.error(f"Migration {migration.version} verification failed")
                return False
            
            # Record migration as applied
            with self.db_manager.engine.connect() as conn:
                conn.execute(
                    text("""
                        INSERT INTO schema_migrations (version, description, applied_at)
                        VALUES (:version, :description, :applied_at)
                    """),
                    {
                        'version': migration.version,
                        'description': migration.description,
                        'applied_at': migration.timestamp
                    }
                )
                conn.commit()
            
            # Log system event
            self._log_migration_event(migration, 'applied')
            
            logger.info(f"Migration {migration.version} applied successfully")
            return True
            
        except Exception as e:
            logger.error(f"Migration {migration.version} failed: {e}")
            return False
    
    def rollback_migration(self, migration: Migration) -> bool:
        """Rollback a single migration."""
        if not self.is_migration_applied(migration.version):
            logger.info(f"Migration {migration.version} not applied, nothing to rollback")
            return True
        
        logger.info(f"Rolling back migration {migration.version}: {migration.description}")
        
        try:
            # Rollback the migration
            success = migration.down(self.db_manager)
            
            if not success:
                logger.error(f"Migration {migration.version} rollback failed")
                return False
            
            # Remove migration record
            with self.db_manager.engine.connect() as conn:
                conn.execute(
                    text("DELETE FROM schema_migrations WHERE version = :version"),
                    {'version': migration.version}
                )
                conn.commit()
            
            # Log system event
            self._log_migration_event(migration, 'rolled_back')
            
            logger.info(f"Migration {migration.version} rolled back successfully")
            return True
            
        except Exception as e:
            logger.error(f"Migration {migration.version} rollback failed: {e}")
            return False
    
    def apply_all_migrations(self, migrations: List[Migration]) -> bool:
        """Apply all pending migrations in order."""
        pending_migrations = []
        
        for migration in migrations:
            if not self.is_migration_applied(migration.version):
                pending_migrations.append(migration)
        
        if not pending_migrations:
            logger.info("No pending migrations to apply")
            return True
        
        logger.info(f"Applying {len(pending_migrations)} pending migrations")
        
        for migration in pending_migrations:
            if not self.apply_migration(migration):
                logger.error(f"Failed to apply migration {migration.version}, stopping")
                return False
        
        logger.info("All migrations applied successfully")
        return True
    
    def _log_migration_event(self, migration: Migration, action: str) -> None:
        """Log migration event to system events table."""
        try:
            with self.db_manager.session_scope() as session:
                event = SystemEvents(
                    timestamp=datetime.now(timezone.utc),
                    event_type='migration',
                    event_source='migration_manager',
                    event_message=f"Migration {migration.version} {action}: {migration.description}",
                    severity='info',
                    event_data=f'{{"version": "{migration.version}", "action": "{action}"}}'
                )
                session.add(event)
                
        except Exception as e:
            logger.warning(f"Failed to log migration event: {e}")


# Example migrations

class Migration001AddVolumeUSD(Migration):
    """Add volume_usd column to ohlcv_data table."""
    
    def __init__(self):
        super().__init__('001', 'Add volume_usd column to ohlcv_data table')
    
    def up(self, db_manager) -> bool:
        """Add volume_usd column."""
        try:
            with db_manager.engine.connect() as conn:
                # Check if column already exists
                result = conn.execute(text("""
                    SELECT COUNT(*) as count FROM pragma_table_info('ohlcv_data') 
                    WHERE name = 'volume_usd'
                """))
                
                if result.fetchone()[0] == 0:
                    # Add the column
                    conn.execute(text("ALTER TABLE ohlcv_data ADD COLUMN volume_usd REAL"))
                    
                    # Update existing records (calculate volume_usd = volume * close)
                    conn.execute(text("""
                        UPDATE ohlcv_data 
                        SET volume_usd = volume * close 
                        WHERE volume_usd IS NULL
                    """))
                    
                    conn.commit()
                    logger.info("Added volume_usd column and populated existing records")
                else:
                    logger.info("volume_usd column already exists")
                
            return True
            
        except Exception as e:
            logger.error(f"Failed to add volume_usd column: {e}")
            return False
    
    def down(self, db_manager) -> bool:
        """Remove volume_usd column (SQLite doesn't support DROP COLUMN)."""
        logger.warning("SQLite doesn't support DROP COLUMN, volume_usd column will remain")
        return True


class Migration002AddTradesCount(Migration):
    """Add trades_count column to ohlcv_data table."""
    
    def __init__(self):
        super().__init__('002', 'Add trades_count column to ohlcv_data table')
    
    def up(self, db_manager) -> bool:
        """Add trades_count column."""
        try:
            with db_manager.engine.connect() as conn:
                # Check if column already exists
                result = conn.execute(text("""
                    SELECT COUNT(*) as count FROM pragma_table_info('ohlcv_data') 
                    WHERE name = 'trades_count'
                """))
                
                if result.fetchone()[0] == 0:
                    conn.execute(text("ALTER TABLE ohlcv_data ADD COLUMN trades_count INTEGER"))
                    conn.commit()
                    logger.info("Added trades_count column")
                else:
                    logger.info("trades_count column already exists")
                
            return True
            
        except Exception as e:
            logger.error(f"Failed to add trades_count column: {e}")
            return False
    
    def down(self, db_manager) -> bool:
        """Remove trades_count column."""
        logger.warning("SQLite doesn't support DROP COLUMN, trades_count column will remain")
        return True


class Migration003AddPerformanceIndexes(Migration):
    """Add performance indexes for common queries."""
    
    def __init__(self):
        super().__init__('003', 'Add performance indexes for common queries')
    
    def up(self, db_manager) -> bool:
        """Add performance indexes."""
        try:
            indexes = [
                "CREATE INDEX IF NOT EXISTS idx_ohlcv_close_volume ON ohlcv_data(close, volume)",
                "CREATE INDEX IF NOT EXISTS idx_features_calculation_time ON features(calculation_timestamp)",
                "CREATE INDEX IF NOT EXISTS idx_trades_portfolio_value ON trades(portfolio_value_after)",
                "CREATE INDEX IF NOT EXISTS idx_predictions_accuracy ON predictions(is_correct_direction, absolute_error)",
            ]
            
            with db_manager.engine.connect() as conn:
                for index_sql in indexes:
                    conn.execute(text(index_sql))
                conn.commit()
                
            logger.info(f"Added {len(indexes)} performance indexes")
            return True
            
        except Exception as e:
            logger.error(f"Failed to add performance indexes: {e}")
            return False
    
    def down(self, db_manager) -> bool:
        """Remove performance indexes."""
        try:
            indexes = [
                "DROP INDEX IF EXISTS idx_ohlcv_close_volume",
                "DROP INDEX IF EXISTS idx_features_calculation_time",
                "DROP INDEX IF EXISTS idx_trades_portfolio_value",
                "DROP INDEX IF EXISTS idx_predictions_accuracy",
            ]
            
            with db_manager.engine.connect() as conn:
                for index_sql in indexes:
                    conn.execute(text(index_sql))
                conn.commit()
                
            logger.info("Removed performance indexes")
            return True
            
        except Exception as e:
            logger.error(f"Failed to remove performance indexes: {e}")
            return False


# Registry of all migrations
ALL_MIGRATIONS = [
    Migration001AddVolumeUSD(),
    Migration002AddTradesCount(),
    Migration003AddPerformanceIndexes(),
]


def run_migrations() -> bool:
    """Run all pending migrations."""
    migration_manager = MigrationManager()
    return migration_manager.apply_all_migrations(ALL_MIGRATIONS)


def rollback_migration(version: str) -> bool:
    """Rollback a specific migration."""
    migration_manager = MigrationManager()
    
    # Find the migration
    migration = None
    for m in ALL_MIGRATIONS:
        if m.version == version:
            migration = m
            break
    
    if not migration:
        logger.error(f"Migration {version} not found")
        return False
    
    return migration_manager.rollback_migration(migration)


def get_migration_status() -> Dict[str, Any]:
    """Get current migration status."""
    migration_manager = MigrationManager()
    applied_migrations = migration_manager.get_applied_migrations()
    
    status = {
        'applied_count': len(applied_migrations),
        'total_count': len(ALL_MIGRATIONS),
        'applied_migrations': applied_migrations,
        'pending_migrations': []
    }
    
    for migration in ALL_MIGRATIONS:
        if migration.version not in applied_migrations:
            status['pending_migrations'].append({
                'version': migration.version,
                'description': migration.description
            })
    
    return status