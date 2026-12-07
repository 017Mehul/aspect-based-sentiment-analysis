"""Load an operator-pinned supervised artifact and use the training feature contract."""
from __future__ import annotations

import hashlib
import io
import re
from functools import lru_cache
from pathlib import Path

from absa_supervised import VALID_POLARITIES, _int32_csr, bio_to_spans, polarity_input, token_features, tokenize_with_offsets

METHOD = "supervised SemEval restaurant-domain model"
MAX_ARTIFACT_BYTES = 50 * 1024 * 1024


@lru_cache(maxsize=1)
def load_verified_supervised(path: str, expected_sha256: str):
    import joblib

    if not re.fullmatch(r"[a-fA-F0-9]{64}", expected_sha256):
        raise ValueError("A trusted supervised artifact SHA-256 is required")
    with Path(path).open("rb") as handle:
        data = handle.read(MAX_ARTIFACT_BYTES + 1)
    if len(data) > MAX_ARTIFACT_BYTES or hashlib.sha256(data).hexdigest() != expected_sha256.lower():
        raise ValueError("Supervised artifact failed release verification")
    bundle = joblib.load(io.BytesIO(data))
    if not isinstance(bundle, dict) or any(
        not callable(getattr(bundle.get(key), method, None))
        for key, method in (("vectorizer", "transform"), ("aspect_extractor", "predict"), ("polarity_model", "predict"))
    ):
        raise ValueError("Supervised artifact has an incompatible inference interface")
    return bundle


def predict_supervised(text: str, bundle: dict) -> list[dict]:
    tokens = tokenize_with_offsets(text)
    if not tokens:
        return []
    features = [token_features(tokens, i, len(text)) for i in range(len(tokens))]
    vectors = _int32_csr(bundle["vectorizer"].transform(features))
    tags = list(bundle["aspect_extractor"].predict(vectors))
    if len(tags) != len(tokens) or any(tag not in {"O", "B", "I"} for tag in tags):
        raise ValueError("Invalid supervised aspect predictions")
    spans = bio_to_spans(tags, tokens)[:20]
    if not spans:
        return []
    aspects = [{"term": text[start:end], "start": start, "end": end} for start, end in spans]
    predictions = list(bundle["polarity_model"].predict([polarity_input(text, aspect) for aspect in aspects]))
    if len(predictions) != len(aspects) or any(value not in VALID_POLARITIES for value in predictions):
        raise ValueError("Invalid supervised polarity predictions")
    return [
        {
            "aspect": aspect["term"], "sentiment": str(polarity), "score": None, "evidence": [],
            "evidence_spans": [], "aspect_span": {"start": aspect["start"], "end": aspect["end"]},
            "method": METHOD,
        }
        for aspect, polarity in zip(aspects, predictions)
    ]
