from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import CORS_ORIGINS
from app.routes.alerts import router as alerts_router
from app.routes.cameras import router as cameras_router
from app.routes.health import router as health_router
from app.routes.monitoring import router as monitoring_router   # match your routers folder


app = FastAPI(
    title="Violence Detection API",
    version="0.2.0",
    description="Backend API for cameras, confirmed violence-detection events and saved clips.",
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


app.include_router(health_router, prefix="/api")
app.include_router(alerts_router, prefix="/api")
app.include_router(cameras_router, prefix="/api")
app.include_router(monitoring_router, prefix="/api")