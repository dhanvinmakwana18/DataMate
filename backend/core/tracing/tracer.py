from opentelemetry import trace, metrics
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.exporter.prometheus import PrometheusMetricReader
from opentelemetry.instrumentation.flask import FlaskInstrumentor
from opentelemetry.instrumentation.requests import RequestsInstrumentor
from opentelemetry.instrumentation.sqlalchemy import SQLAlchemyInstrumentor
from contextlib import contextmanager
from typing import Optional, Dict, Any

try:
    from opentelemetry.exporter.jaeger.thrift import JaegerExporter
    HAS_JAEGER = True
except ImportError:
    HAS_JAEGER = False

class TracingSetup:
    """Initialize distributed tracing with Jaeger"""
    
    def __init__(
        self,
        service_name: str,
        jaeger_host: str = "localhost",
        jaeger_port: int = 6831
    ):
        self.service_name = service_name
        
        # Trace provider
        trace_provider = TracerProvider()
        
        # Jaeger exporter
        if HAS_JAEGER:
            jaeger_exporter = JaegerExporter(
                agent_host_name=jaeger_host,
                agent_port=jaeger_port,
            )
            trace_provider.add_span_processor(BatchSpanProcessor(jaeger_exporter))
        else:
            trace_provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))
            
        trace.set_tracer_provider(trace_provider)
        
        # Meter provider (metrics)
        prometheus_reader = PrometheusMetricReader()
        meter_provider = MeterProvider(metric_readers=[prometheus_reader])
        metrics.set_meter_provider(meter_provider)
        
        # Auto-instrumentation (wrapped in try blocks to avoid crashes if missing from environment)
        try:
            FlaskInstrumentor().instrument()
        except Exception:
            pass
            
        try:
            RequestsInstrumentor().instrument()
        except Exception:
            pass
            
        try:
            SQLAlchemyInstrumentor().instrument()
        except Exception:
            pass
        
        self.tracer = trace.get_tracer(__name__)
        self.meter = metrics.get_meter(__name__)
    
    @contextmanager
    def span(self, name: str, attributes: Optional[Dict[str, Any]] = None):
        """Create a span for tracing"""
        with self.tracer.start_as_current_span(name) as span:
            if attributes:
                for key, value in attributes.items():
                    span.set_attribute(key, str(value))
            yield span
