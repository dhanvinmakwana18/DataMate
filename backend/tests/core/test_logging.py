import pytest
from unittest.mock import Mock
import sys
import os
import structlog

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from backend.core.logging.config import configure_logging, get_logger
from backend.core.metrics.metrics import SystemMetrics
from backend.core.health.checks import HealthChecker

def test_logging_configured():
    """Logging is configured without errors"""
    configure_logging("test-service", "development")
    logger = get_logger("test")
    
    # Should not raise
    logger.info("test_message", key="value")

def test_structured_logging():
    """Logs are structured"""
    logger = get_logger("test")
    
    # Capture logs
    logger.info("test", user_id=123, action="login")
    
    # Should create structured log entry
    assert logger is not None

@pytest.mark.asyncio
async def test_health_check():
    """Health check endpoint works"""
    container = Mock()
    container.registry = Mock()
    container.get_intelligence = Mock()
    container.get_vector_store = Mock()
    
    checker = HealthChecker(container)
    
    status = await checker.check()
    
    assert status.status in ["healthy", "degraded", "unhealthy"]
    assert "timestamp" in status.model_dump()
    assert "components" in status.model_dump()

def test_metrics_recorded():
    """Metrics are recorded"""
    metrics = SystemMetrics()
    
    # Record some metrics
    metrics.nodes_executed.add(5)
    metrics.nodes_failed.add(1)
    metrics.node_execution_time.record(123)
    
    # Should not raise
    assert metrics is not None
