import structlog
import logging
import sys
from pythonjsonlogger import jsonlogger
from datetime import datetime

def configure_logging(service_name: str, environment: str = "development", console_level: int = logging.INFO):
    """Configure structured logging for entire system.
    
    Args:
        service_name: Name of service (datamate, syntera-mcp, etc)
        environment: deployment environment (development, staging, production)
        console_level: logging level for the console output
    """
    
    # JSON formatter for machine parsing
    json_formatter = jsonlogger.JsonFormatter(
        fmt='%(timestamp)s %(level)s %(name)s %(message)s %(exc_info)s'
    )
    
    # Console handler (development friendly)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(console_level)
    if environment == "development":
        console_handler.setFormatter(logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        ))
    else:
        console_handler.setFormatter(json_formatter)
    
    # File handler (production logging anchored to DataMate root, with temp fallback if logs/ is read-only)
    import os
    from pathlib import Path
    file_handler = None
    try:
        log_dir = Path(__file__).resolve().parents[3] / 'logs'
        os.makedirs(log_dir, exist_ok=True)
        file_handler = logging.FileHandler(log_dir / f'{service_name}.log')
        file_handler.setFormatter(json_formatter)
    except OSError:
        try:
            import tempfile
            tmp_log = os.path.join(tempfile.gettempdir(), f'{service_name}.log')
            file_handler = logging.FileHandler(tmp_log)
            file_handler.setFormatter(json_formatter)
        except OSError:
            file_handler = None
    
    # Configure root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.DEBUG)
    
    # Remove existing handlers to avoid duplicates
    for handler in list(root_logger.handlers):
        root_logger.removeHandler(handler)
        
    root_logger.addHandler(console_handler)
    if file_handler is not None:
        root_logger.addHandler(file_handler)
    
    # Configure structlog
    structlog.configure(
        processors=[
            structlog.stdlib.filter_by_level,
            structlog.stdlib.add_logger_name,
            structlog.stdlib.add_log_level,
            structlog.stdlib.PositionalArgumentsFormatter(),
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            structlog.processors.UnicodeDecoder(),
            structlog.processors.JSONRenderer()
        ],
        context_class=dict,
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )

def get_logger(name: str):
    """Get structured logger by name"""
    return structlog.get_logger(name)
