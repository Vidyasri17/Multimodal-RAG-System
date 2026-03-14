import pytest
import os
from fastapi.testclient import TestClient
from src.api.main import app

client = TestClient(app)

def test_query_error_handling():
    # Attempting to query without generator should return specific error if not initialized
    response = client.post("/query", json={"query": "test"})
    assert response.status_code == 200 # App handles it by returning error string in answer
    assert "answer" in response.json()

@pytest.mark.skipif(not os.path.exists("sample_documents/report_2023.txt"), reason="Sample doc not found")
def test_full_pipeline_ingest_and_query():
    # 1. Ingest
    with open("sample_documents/report_2023.txt", "rb") as f:
        response = client.post("/ingest", files={"file": ("report_2023.txt", f, "text/plain")})
    
    assert response.status_code == 201
    assert "Successfully ingested" in response.json()["message"]
    
    # 2. Query
    response = client.post("/query", json={"query": "What is Nexus platform?"})
    assert response.status_code == 200
    data = response.json()
    assert "answer" in data
    assert len(data["sources"]) > 0
    # The answer might be an error if GPT_KEY is missing, but the pipeline flow is tested.
