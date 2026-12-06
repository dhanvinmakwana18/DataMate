from opentelemetry import metrics
from typing import Callable, Optional
import time
from functools import wraps

class SystemMetrics:
    """Track system-wide metrics"""
    
    def __init__(self):
        self.meter = metrics.get_meter(__name__)
        
        # Counters
        self.nodes_executed = self.meter.create_counter(
            name="nodes_executed_total",
            description="Total nodes executed",
            unit="1"
        )
        
        self.nodes_failed = self.meter.create_counter(
            name="nodes_failed_total",
            description="Total nodes failed",
            unit="1"
        )
        
        self.api_requests = self.meter.create_counter(
            name="api_requests_total",
            description="Total API requests",
            unit="1"
        )
        
        # Histograms (latency)
        self.node_execution_time = self.meter.create_histogram(
            name="node_execution_time_ms",
            description="Time to execute node",
            unit="ms"
        )
        
        self.api_latency = self.meter.create_histogram(
            name="api_latency_ms",
            description="API request latency",
            unit="ms"
        )
        
        self.nemotron_latency = self.meter.create_histogram(
            name="nemotron_latency_ms",
            description="Nemotron API latency",
            unit="ms"
        )
        
        # Gauges (current state)
        self.active_workflows = self.meter.create_up_down_counter(
            name="active_workflows",
            description="Currently active workflows",
            unit="1"
        )
        
        self.queue_depth = self.meter.create_up_down_counter(
            name="queue_depth",
            description="Pending jobs in queue",
            unit="1"
        )

def measure_duration(metric_name: str, unit: str = "ms"):
    """Decorator to measure function execution time"""
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs):
            start = time.time()
            try:
                result = func(*args, **kwargs)
                return result
            finally:
                duration_ms = (time.time() - start) * 1000
                metrics.get_meter(__name__).create_histogram(
                    name=metric_name,
                    unit=unit
                ).record(duration_ms)
        return wrapper
    return decorator

def count_events(counter_name: str):
    """Decorator to count function calls"""
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs):
            metrics.get_meter(__name__).create_counter(
                name=counter_name,
                unit="1"
            ).add(1)
            return func(*args, **kwargs)
        return wrapper
    return decorator
