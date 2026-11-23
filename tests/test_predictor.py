"""
Unit tests for app/predictor.py inference pipeline, graceful degradation, and output schema.

Item 6 Requirements:
- Failure handling tests with mocked fetcher: timeout, DNS error, SSL error, WHOIS blocked.
- Output schema test and "top 5 reasons sorted by contribution" test.
- No live network calls in tests.
"""

import sys
from pathlib import Path
from unittest.mock import patch, MagicMock
import pytest

# Ensure project root in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.predictor import get_predictor, PredictionResult
from src.features.fetcher import FetchResult


@pytest.fixture(scope="module")
def predictor_instance():
    """Initializes and returns cached singleton predictor."""
    pred = get_predictor()
    pred.initialize()
    return pred


def test_predictor_output_schema_and_types(predictor_instance):
    """Verifies that predict() returns a correctly structured PredictionResult."""
    test_url = "https://service-portal0.org/about"
    res = predictor_instance.predict(test_url, fetch_live_content=False)

    assert isinstance(res, PredictionResult)
    assert res.label in ("Legitimate", "Phishing")
    assert 0.0 <= res.phishing_probability <= 1.0
    assert 0.0 <= res.confidence <= 1.0
    assert res.threshold_used == 0.09
    assert isinstance(res.top_reasons, list)
    assert len(res.top_reasons) <= 5
    assert isinstance(res.warnings, list)
    assert isinstance(res.total_latency_ms, float)
    assert res.total_latency_ms > 0


def test_top_reasons_sorted_by_absolute_contribution(predictor_instance):
    """Verifies that top_reasons are sorted in descending order by absolute SHAP contribution."""
    test_url = "https://bank-verify1.com/login"
    res = predictor_instance.predict(test_url, fetch_live_content=False)

    contribs = [abs(r["contribution"]) for r in res.top_reasons]
    assert contribs == sorted(contribs, reverse=True)


@patch("app.predictor.resolve_and_verify_host")
@patch("src.features.pipeline.safe_fetch")
def test_graceful_degradation_on_fetch_failure(mock_safe_fetch, mock_resolve, predictor_instance):
    """Verifies that network/timeout errors degrade gracefully to offline lexical predictions."""
    mock_resolve.return_value = "93.184.216.34"
    # Simulate failed network response
    mock_safe_fetch.return_value = FetchResult(
        fetch_failed=True,
        fail_reason="TIMEOUT",
        html=None,
        final_url="https://unreachable-bank-lure.xyz/login",
        status_code=None,
        redirect_count=0,
        elapsed_seconds=10.0
    )

    res = predictor_instance.predict("https://unreachable-bank-lure.xyz/login", fetch_live_content=True)

    assert isinstance(res, PredictionResult)
    assert res.is_partial_features is True
    assert any("degraded" in w.lower() or "offline" in w.lower() or "missing" in w.lower() for w in res.warnings)
    assert res.label in ("Legitimate", "Phishing")



def test_blocked_ssrf_url_returns_blocked_result(predictor_instance):
    """Verifies that attempting to predict a private IP returns a Blocked result safely."""
    res = predictor_instance.predict("http://127.0.0.1:80/admin", fetch_live_content=False)
    assert res.label == "Blocked"
    assert res.reliability_tier == "Untrusted"
    assert any("security" in w.lower() or "ssrf" in w.lower() for w in res.warnings)


def test_large_scale_model_prediction(predictor_instance):
    """Verifies that model_type='large_scale' executes correctly and achieves calibrated classification."""
    legit_res = predictor_instance.predict("https://www.google.com", model_type="large_scale")
    assert isinstance(legit_res, PredictionResult)
    assert legit_res.label == "Legitimate"
    assert legit_res.phishing_probability < 0.20
    assert "100.0%" in legit_res.model_version

    phish_res = predictor_instance.predict("http://paypal.com.verify-user-security.top/login.php", model_type="large_scale")
    assert isinstance(phish_res, PredictionResult)
    assert phish_res.label == "Phishing"
    assert phish_res.phishing_probability > 0.80
    assert len(phish_res.top_reasons) > 0
