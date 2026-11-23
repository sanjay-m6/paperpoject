"""
Unit test suite for Phase 5 feature extractors and pipeline.

Tests URL features, content features (against fixtures), SSL features,
domain features, and the SSRF security guard. Uses zero live network calls.
"""

import sys
from pathlib import Path
from unittest.mock import patch, MagicMock

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features.url_features import extract_url_features
from src.features.content_features import extract_content_features
from src.features.ssl_features import extract_ssl_features
from src.features.domain_features import extract_domain_features
from src.features.fetcher import safe_fetch, check_ssrf_host, is_private_or_reserved_ip, FetchResult
from src.features.pipeline import extract_all

FIXTURES_DIR = PROJECT_ROOT / "tests" / "fixtures"


def test_url_features() -> None:
    """Verifies static lexical feature extraction on phishing and legitimate URLs."""
    # Phishing candidate with punycode, tokens, IP address, and shortener
    phish_url = "http://192.168.1.1/login/secure/verify.php?account=1#ref"
    feats_phish = extract_url_features(phish_url)

    assert feats_phish["url_has_ip_host"] == 1
    assert feats_phish["url_token_login"] == 1
    assert feats_phish["url_token_secure"] == 1
    assert feats_phish["url_token_verify"] == 1
    assert feats_phish["url_token_account"] == 1
    assert feats_phish["url_suspicious_token_count"] >= 4
    assert feats_phish["url_count_dots"] >= 3

    # Punycode / IDN deception test
    puny_url = "https://xn--pple-43d.com/update"
    feats_puny = extract_url_features(puny_url)
    assert feats_puny["url_is_punycode_idn"] == 1
    assert feats_puny["url_token_update"] == 1

    # Legitimate URL test
    legit_url = "https://google.com/search?q=mtech"
    feats_legit = extract_url_features(legit_url)
    assert feats_legit["url_has_ip_host"] == 0
    assert feats_legit["url_is_shortener"] == 0
    assert feats_legit["url_token_login"] == 0
    assert feats_legit["url_is_punycode_idn"] == 0


def test_content_features_against_fixtures() -> None:
    """Verifies DOM parsing and heuristic indicators on saved HTML fixtures."""
    phish_html = (FIXTURES_DIR / "sample_phish.html").read_text(encoding="utf-8")
    legit_html = (FIXTURES_DIR / "sample_legit.html").read_text(encoding="utf-8")

    # Phishing fixture evaluation
    phish_cnt = extract_content_features(
        html=phish_html,
        url="http://unauthorized-domain.com/login",
        final_url="http://unauthorized-domain.com/login",
    )
    assert phish_cnt["cnt_form_count"] == 1
    assert phish_cnt["cnt_password_input_count"] == 1
    assert phish_cnt["cnt_external_form_action_ratio"] == 1.0  # Posts to malicious-collector.net
    assert phish_cnt["cnt_iframe_count"] == 1
    assert phish_cnt["cnt_right_click_disabled"] == 1
    assert phish_cnt["cnt_favicon_external"] == 1
    assert phish_cnt["cnt_js_obfuscation_flag"] == 1  # Contains eval(unescape(...))
    assert phish_cnt["cnt_title_host_mismatch"] == 1  # Title has PayPal, domain is unauthorized-domain.com

    # Legitimate fixture evaluation
    legit_cnt = extract_content_features(
        html=legit_html,
        url="https://acme.com/home",
        final_url="https://acme.com/home",
    )
    assert legit_cnt["cnt_form_count"] == 1
    assert legit_cnt["cnt_password_input_count"] == 0
    assert legit_cnt["cnt_external_form_action_ratio"] == 0.0  # Posts to /contact
    assert legit_cnt["cnt_iframe_count"] == 0
    assert legit_cnt["cnt_right_click_disabled"] == 0
    assert legit_cnt["cnt_js_obfuscation_flag"] == 0
    assert legit_cnt["cnt_title_host_mismatch"] == 0


def test_ssrf_guard() -> None:
    """Verifies that private, loopback, and internal addresses are blocked."""
    assert is_private_or_reserved_ip("127.0.0.1") is True
    assert is_private_or_reserved_ip("10.0.0.5") is True
    assert is_private_or_reserved_ip("192.168.1.100") is True
    assert is_private_or_reserved_ip("172.16.0.1") is True
    assert is_private_or_reserved_ip("8.8.8.8") is False  # Public Google DNS

    # Hostname check
    err_loopback = check_ssrf_host("localhost")
    assert err_loopback is not None and "SSRF_BLOCKED" in err_loopback

    err_private = check_ssrf_host("192.168.0.1")
    assert err_private is not None and "SSRF_BLOCKED" in err_private

    # Safe fetch on private IP must return fetch_failed=True with SSRF reason
    res = safe_fetch("http://127.0.0.1:8080/admin")
    assert res.fetch_failed is True
    assert "SSRF_BLOCKED" in str(res.fail_reason)


def test_mocked_pipeline_extraction() -> None:
    """Verifies that extract_all returns a complete fused feature vector."""
    mock_html = "<html><head><title>Test</title></head><body><p>Hello</p></body></html>"
    mock_result = FetchResult(
        fetch_failed=False,
        fail_reason=None,
        html=mock_html,
        final_url="https://example.com",
        status_code=200,
        redirect_count=0,
        elapsed_seconds=0.1,
    )

    with patch("src.features.pipeline.safe_fetch", return_value=mock_result):
        record = extract_all("https://example.com", fetch_content=True, use_cache=False)

        # Check that all group prefixes exist in the unified dictionary
        keys = list(record.keys())
        assert any(k.startswith("url_") for k in keys), "Missing url_ features"
        assert any(k.startswith("dom_") for k in keys), "Missing dom_ features"
        assert any(k.startswith("ssl_") for k in keys), "Missing ssl_ features"
        assert any(k.startswith("cnt_") for k in keys), "Missing cnt_ features"

        assert record["fetch_failed"] == 0
        assert "extraction_time_ms" in record
        assert record["cnt_page_text_length"] > 0


if __name__ == "__main__":
    print("[RUNNING] tests/test_features.py...")
    test_url_features()
    print("[PASS] URL features verified.")
    test_content_features_against_fixtures()
    print("[PASS] Content features verified against HTML fixtures.")
    test_ssrf_guard()
    print("[PASS] SSRF security guard verified.")
    test_mocked_pipeline_extraction()
    print("[PASS] Mocked pipeline integration verified.")
    print("[SUCCESS] All feature engineering unit tests passed.")
