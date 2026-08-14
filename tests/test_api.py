from fastapi.testclient import TestClient

from api.app import app


client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_chat_endpoint():
    response = client.post("/chat", json={"message": "Where is my order ORD123?"})
    assert response.status_code == 200
    assert "response" in response.json()


def test_upload_endpoint_rejects_invalid_file_type():
    response = client.post(
        "/upload",
        files={"file": ("bad.csv", b"not supported", "text/csv")},
    )
    assert response.status_code == 400
