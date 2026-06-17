import pytest
import json
from unittest.mock import patch, MagicMock
from app import create_app


@pytest.fixture
def client():
    app = create_app(testing=True)
    with app.test_client() as c:
        yield c


def test_health_returns_ok(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert json.loads(resp.data)["status"] == "ok"


def test_index_returns_html(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert b"Interview" in resp.data


def test_start_returns_started(client):
    with patch("app.audio_capture") as mock_cap, patch("app.transcriber") as mock_tr:
        mock_cap.start = MagicMock()
        mock_tr.start = MagicMock()
        resp = client.post("/start")
    assert resp.status_code == 200
    assert json.loads(resp.data)["status"] == "started"


def test_stop_returns_summary(client):
    with patch("app.audio_capture") as mock_cap, \
         patch("app.transcriber") as mock_tr, \
         patch("app.summarize") as mock_sum, \
         patch("app.transcript_mod") as mock_tm:
        mock_cap.stop = MagicMock()
        mock_tr.stop = MagicMock()
        mock_tm.get_transcript.return_value = ["[10:00:00] Hello"]
        mock_tm.clear_transcript = MagicMock()
        mock_sum.return_value = {"professional_experience": "5 years Python"}
        resp = client.post("/stop")
    assert resp.status_code == 200
    data = json.loads(resp.data)
    assert "summary" in data
