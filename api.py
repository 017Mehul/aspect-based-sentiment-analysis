"""HTTP inference adapter for the existing ABSA Python pipeline.

The experiment module imports plotting and data-analysis dependencies. Import
those only when a request needs inference so the web process can bind its port
quickly on a small Render instance.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

app = FastAPI(
    title="ABSA Inference API",
    description="Inference adapter for the repository's Python sentiment pipeline.",
    version="1.0.1",
)


class AnalyzeRequest(BaseModel):
    text: str = Field(min_length=1, max_length=4000)
    aspects: list[Annotated[str, Field(max_length=120)]] | None = Field(default=None, max_length=20)


@app.exception_handler(RequestValidationError)
async def reject_invalid_input(_request: Request, _error: RequestValidationError) -> JSONResponse:
    # FastAPI's default validation payload includes validation inputs. Reviews
    # and manually entered aspects may contain sensitive information.
    return JSONResponse(
        {"detail": "Send a review of 1 to 4,000 characters and at most 20 aspect terms of up to 120 characters each."},
        status_code=422,
        headers={"Cache-Control": "no-store"},
    )


@lru_cache(maxsize=1)
def _load_nlp():
    from absa_project import load_spacy_model
    return load_spacy_model()


@lru_cache(maxsize=1)
def _load_review_model():
    import joblib
    configured = os.getenv("ABSA_REVIEW_MODEL_PATH", "outputs/best_review_sentiment_pipeline.joblib")
    path = Path(configured)
    if not path.is_file():
        return None
    return joblib.load(path)


def _configured_supervised():
    path = os.getenv("ABSA_SUPERVISED_ARTIFACT_PATH", "").strip()
    if not path:
        return None
    from supervised_inference import load_verified_supervised
    return load_verified_supervised(path, os.getenv("ABSA_SUPERVISED_ARTIFACT_SHA256", ""))


@app.get("/health")
def health() -> dict[str, Any]:
    configured = bool(os.getenv("ABSA_SUPERVISED_ARTIFACT_PATH", "").strip())
    review_candidate = Path(os.getenv("ABSA_REVIEW_MODEL_PATH", "outputs/best_review_sentiment_pipeline.joblib"))
    return {
        "status": "ok", "service": "absa-inference", "supervised_configured": configured,
        "review_model_available": review_candidate.is_file(),
        "aspect_method": "supervised SemEval restaurant-domain model" if configured else "lexicon-proximity baseline",
    }


@app.get("/ready")
def ready(response: Response) -> dict[str, Any]:
    try:
        bundle = _configured_supervised()
        if bundle is None:
            _load_nlp()
        else:
            from supervised_inference import predict_supervised
            predict_supervised("The food is good, but service is slow.", bundle)
    except Exception:
        response.status_code = 503
        return {"status": "unavailable"}
    return {"status": "ready", "supervised": bundle is not None}


@app.post("/analyze")
def analyze(payload: AnalyzeRequest, response: Response = None) -> dict[str, Any]:
    if response is not None:
        response.headers["Cache-Control"] = "no-store"
    from absa_project import clean_text, extract_aspects, predict_aspect_sentiment

    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=422, detail="Review text cannot be blank.")

    supplied_aspects = [aspect.strip() for aspect in (payload.aspects or []) if aspect.strip()]
    heuristic = bool(supplied_aspects) or not os.getenv("ABSA_SUPERVISED_ARTIFACT_PATH", "").strip()
    method = "lexicon-proximity baseline"
    if heuristic:
        try:
            aspects = supplied_aspects if supplied_aspects else extract_aspects(text, nlp=_load_nlp())
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail="Automatic aspect extraction is unavailable. Try entering aspect terms.") from exc
        aspect_predictions = predict_aspect_sentiment(text, aspects=aspects)
    else:
        from supervised_inference import METHOD, predict_supervised
        try:
            bundle = _configured_supervised()
            aspect_predictions = predict_supervised(text, bundle)
        except Exception as exc:
            raise HTTPException(status_code=503, detail="Configured supervised aspect inference is unavailable.") from exc
        method = METHOD

    review_prediction = None
    review_model_available = False
    try:
        model = _load_review_model()
        if model is not None:
            review_prediction = str(model.predict([clean_text(text)])[0])
            review_model_available = True
    except Exception:
        review_prediction = None

    return {
        "input_text": text,
        "aspects": aspect_predictions,
        "aspect_method": method,
        "aspect_method_is_heuristic": heuristic,
        "review_sentiment": review_prediction,
        "review_model_available": review_model_available,
        "review_model_kind": "trained review-level scikit-learn pipeline" if review_model_available else None,
        "message": (
            "No aspects were detected. Try entering aspect terms manually."
            if not aspect_predictions
            else "Aspect predictions use a lexicon/proximity heuristic."
            if heuristic
            else "Predictions come from the supervised restaurant-domain ABSA model; results may not generalize to other domains."
        ),
    }
