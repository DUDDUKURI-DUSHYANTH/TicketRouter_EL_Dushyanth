from unittest.mock import patch
import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture
def client(tmp_path, monkeypatch):
    # Use an isolated temporary SQLite database
    db_path = tmp_path / "test_ticketrouter.db"
    monkeypatch.setenv("TICKETROUTER_DB", str(db_path))

    from app.database import init_db
    init_db()

    # Mock the ML predictor so CI doesn't need models/config.json
    class MockPredictor:
        def __init__(self, *args, **kwargs):
            pass

        def predict(self, text):
            return {
                "predicted_queue": "Technical Support",
                "confidence": 0.92,
                "top_predictions": [
                    {"queue": "Technical Support", "confidence": 0.92},
                    {"queue": "IT Support", "confidence": 0.08},
                ],
                "model_version": "test-model-v1",
                "inference_latency_ms": 5.0,
            }

    with patch("app.predictor.TicketPredictor", MockPredictor):
        with TestClient(app) as test_client:
            app.state.predictor = MockPredictor()
            yield test_client


def test_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["model_loaded"] is True


def test_create_ticket(client):
    payload = {
        "subject": "Unable to access account",
        "description": "I cannot log in to my account.",
        "customer_name": "Demo Student",
        "customer_email": "student@example.com",
        "priority": "High",
    }
    response = client.post("/api/tickets", json=payload)
    assert response.status_code == 201
    data = response.json()
    assert "ticket_number" in data
    assert data["predicted_queue"] == "Technical Support"
    assert data["assigned_queue"] == "Technical Support"


def test_get_ticket(client):
    payload = {
        "subject": "Login issue",
        "description": "Password reset link expired.",
        "customer_name": "Test User",
        "customer_email": "test@example.com",
        "priority": "Medium",
    }
    created = client.post("/api/tickets", json=payload).json()
    ticket_id = created["id"]
    response = client.get(f"/api/tickets/{ticket_id}")
    assert response.status_code == 200
    assert response.json()["id"] == ticket_id


def test_list_tickets(client):
    payload = {
        "subject": "App crash",
        "description": "App closes on startup.",
        "customer_name": "Test User",
        "customer_email": "test@example.com",
        "priority": "High",
    }
    client.post("/api/tickets", json=payload)
    response = client.get("/api/tickets")
    assert response.status_code == 200
    assert len(response.json()) >= 1


def test_invalid_priority(client):
    payload = {
        "subject": "Bad priority",
        "description": "Testing validation.",
        "customer_name": "Test User",
        "customer_email": "test@example.com",
        "priority": "InvalidPriority",
    }
    response = client.post("/api/tickets", json=payload)
    assert response.status_code == 422


def test_missing_ticket(client):
    response = client.get("/api/tickets/999999")
    assert response.status_code == 404
