"""Tests for the Day 1 FastAPI status contract."""

from fastapi.testclient import TestClient

from veridossier.api.main import app
from veridossier.database import MongoDatabase


def test_health_reports_connected_components(monkeypatch) -> None:
    monkeypatch.setattr(MongoDatabase, "connect", lambda self: None)
    monkeypatch.setattr(MongoDatabase, "status", lambda self: "connected")

    with TestClient(app) as client:
        response = client.get("/api/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "healthy",
        "mongodb": "connected",
        "vector_index": "not_initialized",
        "local_model": "not_loaded",
        "zero_egress": True,
    }


def test_system_status_reports_a_disconnected_database(monkeypatch) -> None:
    monkeypatch.setattr(MongoDatabase, "connect", lambda self: None)
    monkeypatch.setattr(MongoDatabase, "status", lambda self: "disconnected")

    with TestClient(app) as client:
        response = client.get("/api/system/status")

    assert response.status_code == 200
    assert response.json()["status"] == "degraded"
    assert response.json()["mongodb"] == "disconnected"
