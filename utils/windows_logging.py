#!/usr/bin/env python3
"""
Windows-compatible logging utilities that handle Unicode properly.
"""

import logging
import sys
import os
from io import StringIO

def setup_windows_logging(level=logging.INFO):
    """
    Set up logging that works properly on Windows with Unicode characters.
    
    Args:
        level: Logging level (default: INFO)
    """
    
    # Create a custom formatter that replaces problematic Unicode characters
    class WindowsFormatter(logging.Formatter):
        """Custom formatter that handles Unicode issues on Windows."""
        
        # Map of Unicode characters to ASCII alternatives
        UNICODE_MAP = {
            '🚀': '[START]',
            '✅': '[OK]', 
            '❌': '[ERROR]',
            '⚠️': '[WARNING]',
            '🔄': '[RUNNING]',
            '📊': '[DATA]',
            '📈': '[CHART]',
            '📋': '[LIST]',
            '🧪': '[TEST]',
            '🔧': '[CONFIG]',
            '💡': '[INFO]',
            '🎉': '[SUCCESS]',
            '⏳': '[WAIT]',
            '🛑': '[STOP]',
            '📝': '[NOTE]',
            '🌐': '[WEB]',
            '📅': '[DATE]'
        }
        
        def format(self, record):
            # Get the original formatted message
            msg = super().format(record)
            
            # Replace Unicode characters with ASCII alternatives
            for unicode_char, ascii_replacement in self.UNICODE_MAP.items():
                msg = msg.replace(unicode_char, ascii_replacement)
            
            return msg
    
    # Create formatter
    formatter = WindowsFormatter(
        fmt='%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # Set up console handler with UTF-8 encoding
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    console_handler.setLevel(level)
    
    # Set up file handler if logs directory exists
    file_handler = None
    if os.path.exists('logs'):
        try:
            file_handler = logging.FileHandler('logs/cryptoml.log', encoding='utf-8')
            file_handler.setFormatter(formatter)
            file_handler.setLevel(level)
        except Exception:
            file_handler = None
    
    # Configure root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(level)
    
    # Remove existing handlers
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)
    
    # Add our handlers
    root_logger.addHandler(console_handler)
    if file_handler:
        root_logger.addHandler(file_handler)
    
    return root_logger

def get_logger(name):
    """Get a logger with Windows-compatible formatting."""
    return logging.getLogger(name)

# ASCII alternatives for common Unicode symbols
SYMBOLS = {
    'start': '[START]',
    'ok': '[OK]',
    'error': '[ERROR]', 
    'warning': '[WARNING]',
    'running': '[RUNNING]',
    'data': '[DATA]',
    'chart': '[CHART]',
    'list': '[LIST]',
    'test': '[TEST]',
    'config': '[CONFIG]',
    'info': '[INFO]',
    'success': '[SUCCESS]',
    'wait': '[WAIT]',
    'stop': '[STOP]',
    'note': '[NOTE]',
    'web': '[WEB]',
    'date': '[DATE]'
}

if __name__ == '__main__':
    # Test the logging setup
    setup_windows_logging()
    logger = get_logger(__name__)
    
    logger.info(f"{SYMBOLS['start']} Testing Windows logging")
    logger.info(f"{SYMBOLS['ok']} This should work on Windows")
    logger.warning(f"{SYMBOLS['warning']} This is a warning")
    logger.error(f"{SYMBOLS['error']} This is an error")
    logger.info(f"{SYMBOLS['success']} All logging tests passed!")