import pytest
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_root():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}

def test_predict_duplicate():
    response = client.post("/predict", json={
        "question1": "What is the capital of France?",
        "question2": "What is France's capital city?"
    })
    assert response.status_code == 200
    data = response.json()
    assert data["is_duplicate"] == True
    assert data["probability"] > 0.5

def test_predict_not_duplicate():
    response = client.post("/predict", json={
        "question1": "How do I learn Python?",
        "question2": "What is the best food in Italy?"
    })
    assert response.status_code == 200
    data = response.json()
    assert data["is_duplicate"] == False
    assert data["probability"] < 0.5

def test_predict_empty_strings():
    response = client.post("/predict", json={
        "question1": "",
        "question2": ""
    })
    assert response.status_code == 200

def test_predict_missing_field():
    response = client.post("/predict", json={
        "question1": "What is Python?"
    })
    assert response.status_code == 422