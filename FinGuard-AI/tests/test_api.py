
from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)


def test_root():
    response = client.get("/")
    assert response.status_code == 200


def test_health():
    response = client.get("/health")
    assert response.status_code == 200

    data = response.json()
    print("Health response:", data)


def test_prediction():
    response = client.post(
        "/predict",
        json={"transaction_id": 0}
    )

    assert response.status_code == 200
    print("Prediction:", response.json())


def test_explanation():
    response = client.post(
        "/explain",
        json={"transaction_id": 0}
    )

    assert response.status_code == 200
    print("Explanation:", response.json())


def test_investigation():
    response = client.post(
        "/investigate",
        json={"transaction_id": 0}
    )

    assert response.status_code == 200
    print("Investigation:", response.json())


def test_get_cases():
    response = client.get("/cases")

    assert response.status_code == 200
    print("Cases:", response.json())
