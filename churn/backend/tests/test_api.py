from fastapi.testclient import TestClient

from backend.main import app

client = TestClient(app)

RISKY = dict(gender="Female", SeniorCitizen=0, Partner="No", Dependents="No", tenure=2,
             PhoneService="Yes", MultipleLines="No", InternetService="Fiber optic",
             OnlineSecurity="No", OnlineBackup="No", DeviceProtection="No",
             TechSupport="No", StreamingTV="Yes", StreamingMovies="Yes",
             Contract="Month-to-month", PaperlessBilling="Yes",
             PaymentMethod="Electronic check", MonthlyCharges=95.0)
LOYAL = {**RISKY, "tenure": 70, "Contract": "Two year", "OnlineSecurity": "Yes",
         "TechSupport": "Yes", "PaymentMethod": "Credit card (automatic)"}


def test_health():
    assert client.get("/health").json()["status"] == "ok"


def test_risky_scores_higher_than_loyal():
    a = client.post("/predict", json=RISKY).json()
    b = client.post("/predict", json=LOYAL).json()
    assert a["probability"] > b["probability"]
    assert a["will_churn"] and not b["will_churn"]
    assert len(a["explanation"]) == 8


def test_invalid_input_rejected():
    assert client.post("/predict", json={**RISKY, "Contract": "Weekly"}).status_code == 422


def test_batch():
    assert len(client.post("/predict/batch", json=[RISKY, LOYAL]).json()) == 2
    assert client.post("/predict/batch", json=[]).json() == []


def test_reports():
    assert client.get("/metrics").json()["comparison"]
    assert client.get("/eda").json()["customers"] == 7043
