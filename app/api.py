"""
RESTful JSON API endpoint for URL phishing classification and explanation.

Item 4 Requirements:
- POST /predict with JSON payload: {"url": "..."}
- API key authentication via environment variable API_KEY (default provided for dev).
- Enforces same security checks (SSRF, URL validation, rate limiting).
- Returns typed prediction result dictionary.
"""

import os
import sys
from pathlib import Path
from typing import Dict, Any

from fastapi import FastAPI, HTTPException, Header, Depends, Request
from pydantic import BaseModel, HttpUrl

# Ensure project root and app directory in sys.path
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))
app_dir = Path(__file__).resolve().parent
if str(app_dir) not in sys.path:
    sys.path.insert(0, str(app_dir))

try:
    from app.predictor import get_predictor, PredictionResult
    from app.security import GLOBAL_RATE_LIMITER, sanitize_url_for_logging
except (ModuleNotFoundError, ImportError):
    from predictor import get_predictor, PredictionResult
    from security import GLOBAL_RATE_LIMITER, sanitize_url_for_logging

API_KEY_ENV: str = os.getenv("PHISH_API_KEY", "mtech-research-api-key-2026")

app = FastAPI(
    title="Phishing Detection REST API",
    description="Explainable Zero-Day Phishing URL Classification API",
    version="1.0.0"
)


class PredictRequest(BaseModel):
    url: str
    fetch_live: bool = False
    model_type: str = "large_scale"


class ReasonItem(BaseModel):
    feature: str
    value: Any
    contribution: float
    direction: str
    plain_text: str


class PredictResponse(BaseModel):
    url: str
    label: str
    phishing_probability: float
    confidence: float
    threshold_used: float
    top_reasons: list
    features_used: list
    features_missing: list
    warnings: list
    model_version: str
    training_date_range: str
    total_latency_ms: float
    is_partial_features: bool
    reliability_tier: str


def verify_api_key(x_api_key: str = Header(default="")):
    """Verifies client API key against configured environment secret."""
    if API_KEY_ENV and x_api_key != API_KEY_ENV:
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key header.")
    return x_api_key


@app.post("/predict", response_model=PredictResponse)
def predict_endpoint(
    payload: PredictRequest,
    request: Request,
    api_key: str = Depends(verify_api_key)
) -> Dict[str, Any]:
    """
    Evaluates an input URL and returns classification probabilities with SHAP explanations.
    """
    client_ip = request.client.host if request.client else "127.0.0.1"

    # Enforce rate limit
    if not GLOBAL_RATE_LIMITER.check_rate_limit(client_ip):
        raise HTTPException(status_code=429, detail="Client rate limit exceeded (maximum 60 req/min).")

    predictor = get_predictor()
    res: PredictionResult = predictor.predict(
        payload.url, fetch_live_content=payload.fetch_live, model_type=payload.model_type
    )

    return {
        "url": res.url,
        "label": res.label,
        "phishing_probability": res.phishing_probability,
        "confidence": res.confidence,
        "threshold_used": res.threshold_used,
        "top_reasons": res.top_reasons,
        "features_used": res.features_used,
        "features_missing": res.features_missing,
        "warnings": res.warnings,
        "model_version": res.model_version,
        "training_date_range": res.training_date_range,
        "total_latency_ms": res.total_latency_ms,
        "is_partial_features": res.is_partial_features,
        "reliability_tier": res.reliability_tier
    }


@app.get("/health")
def health_endpoint():
    """Service health probe."""
    return {"status": "healthy", "service": "phishing-detector-api"}
