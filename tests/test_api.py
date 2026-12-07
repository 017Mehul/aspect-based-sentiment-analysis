import api
from api import AnalyzeRequest, analyze


def test_api_uses_existing_aspect_heuristic(monkeypatch, tmp_path):
    monkeypatch.setenv("ABSA_REVIEW_MODEL_PATH", str(tmp_path / "missing-model.joblib"))
    analyze.__globals__["_load_review_model"].cache_clear()
    try:
        result = analyze(AnalyzeRequest(
            text="The coffee is excellent but the packaging is terrible.",
            aspects=["coffee", "packaging"],
        ))
        labels = {item["aspect"]: item["sentiment"] for item in result["aspects"]}
        assert labels == {"coffee": "positive", "packaging": "negative"}
        assert result["aspect_method_is_heuristic"] is True
        assert result["review_sentiment"] is None
        assert result["review_model_available"] is False
    finally:
        analyze.__globals__["_load_review_model"].cache_clear()


def test_api_does_not_claim_review_prediction_without_artifact(monkeypatch, tmp_path):
    monkeypatch.setenv("ABSA_REVIEW_MODEL_PATH", str(tmp_path / "no-model.joblib"))
    analyze.__globals__["_load_review_model"].cache_clear()
    try:
        result = analyze(AnalyzeRequest(text="The taste is not good.", aspects=["taste"]))
        assert result["review_sentiment"] is None
        assert result["review_model_available"] is False
        assert result["aspects"][0]["sentiment"] == "negative"
    finally:
        analyze.__globals__["_load_review_model"].cache_clear()


def test_evidence_spans_are_exact_and_aspect_specific(monkeypatch):
    monkeypatch.setattr(api, "_load_review_model", lambda: None)
    text = "📱 The camera is GREAT, but the battery is terrible."
    result = api.analyze(api.AnalyzeRequest(text=text, aspects=["camera", "battery", "screen"]))
    camera, battery, screen = result["aspects"]
    assert camera["sentiment"] == "positive"
    assert battery["sentiment"] == "negative"
    assert screen["evidence_spans"] == []
    assert result["aspect_method_is_heuristic"]
    assert [camera["evidence_spans"][0]["text"], battery["evidence_spans"][0]["text"]] == ["GREAT", "terrible"]
    for item in (camera, battery):
        for span in item["evidence_spans"]:
            assert text[span["start"]:span["end"]] == span["text"]


def test_validation_errors_do_not_echo_review_or_aspect_text():
    from fastapi.testclient import TestClient

    with TestClient(api.app) as client:
        response = client.post("/analyze", json={"text": "private review", "aspects": ["private aspect" * 12]})
    assert response.status_code == 422
    assert response.headers["Cache-Control"] == "no-store"
    assert "private" not in response.text


def test_successful_http_analysis_prevents_caching(monkeypatch):
    from fastapi.testclient import TestClient

    monkeypatch.setattr(api, "_load_review_model", lambda: None)
    with TestClient(api.app) as client:
        response = client.post("/analyze", json={"text": "The coffee is excellent.", "aspects": ["coffee"]})
    assert response.status_code == 200
    assert response.headers["Cache-Control"] == "no-store"
    assert response.json()["aspects"][0]["sentiment"] == "positive"
