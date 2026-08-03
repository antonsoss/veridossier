"""FastAPI application and Day 1 system-status endpoints."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, Request
from pydantic import BaseModel

from veridossier.database import MongoDatabase
from veridossier.settings import get_settings


class SystemStatus(BaseModel):
    """Status contract shared with the Angular frontend."""

    status: Literal["healthy", "degraded"]
    mongodb: Literal["connected", "disconnected"]
    vector_index: Literal["not_initialized"] = "not_initialized"
    local_model: Literal["not_loaded"] = "not_loaded"
    zero_egress: bool


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Open and close the single MongoDB client used by the API."""
    database = MongoDatabase(get_settings())
    database.connect()
    app.state.database = database
    yield
    database.close()


app = FastAPI(title="VeriDossier API", version="0.1.0", lifespan=lifespan)


def build_status(request: Request) -> SystemStatus:
    """Build the current system status without duplicating endpoint logic."""
    mongodb_status = request.app.state.database.status()
    return SystemStatus(
        status="healthy" if mongodb_status == "connected" else "degraded",
        mongodb=mongodb_status,
        zero_egress=get_settings().zero_egress,
    )


@app.get("/api/health", response_model=SystemStatus)
def health(request: Request) -> SystemStatus:
    """Report whether the API and its required database are ready."""
    return build_status(request)


@app.get("/api/system/status", response_model=SystemStatus)
def system_status(request: Request) -> SystemStatus:
    """Report the MVP components displayed by the frontend."""
    return build_status(request)
