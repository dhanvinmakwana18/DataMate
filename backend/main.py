import uvicorn
from fastapi import FastAPI
from backend.core.logging.config import configure_logging, get_logger
from backend.core.tracing.tracer import TracingSetup
from backend.core.health.checks import HealthChecker, HealthStatus
from backend.core.container import build_container

# Initialize observability
configure_logging("syntera-backend", "development")
logger = get_logger(__name__)

tracing = TracingSetup(
    service_name="syntera-backend",
    jaeger_host="localhost",
    jaeger_port=6831
)

app = FastAPI(title="Syntera API")

container = build_container()
health_checker = HealthChecker(container)

@app.on_event("startup")
async def startup_event():
    logger.info("api_startup")

@app.get("/health", response_model=HealthStatus)
async def health_check():
    """Health check endpoint"""
    status = await health_checker.check()
    return status

if __name__ == "__main__":
    logger.info("starting_server", port=8000)
    uvicorn.run("backend.main:app", host="0.0.0.0", port=8000, reload=True)
