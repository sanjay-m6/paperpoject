"""
Unit tests for URL normalization, deduplication, conflict resolution,
and shared-hosting isolation. No live network connections are utilized.
"""

import sys
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.clean_data import normalize_url, clean_dataset, get_dedup_key


def test_url_normalization() -> None:
    """Verifies lowercasing, fragment stripping, trailing slash consistency, and malformed handling."""
    # 1. Lowercase scheme and host
    url1 = "HTTP://EXAMPLE.COM/Page"
    norm1 = normalize_url(url1)
    assert norm1 is not None
    assert norm1.startswith("http://example.com")
    assert "/Page" in norm1  # Path casing should be preserved

    # 2. Fragment stripping
    url2 = "https://example.com/login#credentials"
    norm2 = normalize_url(url2)
    assert norm2 == "https://example.com/login"

    # 3. Trailing slash consistency
    url3 = "https://example.com/dir/"
    norm3 = normalize_url(url3)
    assert norm3 == "https://example.com/dir"

    # 4. Malformed URLs dropped
    assert normalize_url("not_a_valid_url") is None
    assert normalize_url("http://") is None
    assert normalize_url("ftp://unsupported.com") is None
    assert normalize_url("") is None


def test_exact_url_deduplication() -> None:
    """Verifies that identical canonical URLs are collapsed."""
    sample_records = [
        {"url": "https://example.com/login", "label": 1, "source": "test", "first_seen": "2026-03-01"},
        {"url": "https://example.com/login#ref", "label": 1, "source": "test", "first_seen": "2026-03-01"},
        {"url": "https://other.com/path", "label": 1, "source": "test", "first_seen": "2026-03-02"},
    ]
    balanced, full, stats = clean_dataset(sample_records, shared_hosting={"github.io"})
    # First two URLs normalize to the same string, so one duplicate must be dropped
    assert stats["duplicate_url_dropped"] == 1
    assert len(full) == 2


def test_registered_domain_deduplication() -> None:
    """Verifies that multiple URLs under the same standard apex domain are collapsed."""
    sample_records = [
        {"url": "https://evilcorp.com/page1", "label": 1, "source": "test", "first_seen": "2026-03-01"},
        {"url": "https://sub.evilcorp.com/page2", "label": 1, "source": "test", "first_seen": "2026-03-02"},
    ]
    balanced, full, stats = clean_dataset(sample_records, shared_hosting={"github.io"})
    # evilcorp.com is standard apex domain: second sample should be deduplicated by domain
    assert stats["duplicate_domain_dropped"] == 1
    assert len(full) == 1


def test_shared_hosting_rule() -> None:
    """Verifies that distinct subdomains on shared hosting (e.g., github.io) are NOT collapsed."""
    shared_hosts = {"github.io", "pages.dev", "vercel.app"}
    sample_records = [
        {"url": "https://victim-bank.github.io/login", "label": 1, "source": "test", "first_seen": "2026-03-01"},
        {"url": "https://crypto-claim.github.io/auth", "label": 1, "source": "test", "first_seen": "2026-03-02"},
    ]
    balanced, full, stats = clean_dataset(sample_records, shared_hosting=shared_hosts)
    # Both subdomains must be retained because github.io is a shared host
    assert stats["duplicate_domain_dropped"] == 0
    assert len(full) == 2


def test_label_conflict_resolution() -> None:
    """Verifies that if a domain is flagged in phishing, benign samples with that domain are dropped."""
    sample_records = [
        {"url": "https://compromised-site.com/fake_login", "label": 1, "source": "phishtank", "first_seen": "2026-03-01"},
        {"url": "https://compromised-site.com/about", "label": 0, "source": "tranco", "first_seen": "2026-03-01"},
        {"url": "https://legitimate-bank.com/home", "label": 0, "source": "tranco", "first_seen": "2026-03-01"},
    ]
    balanced, full, stats = clean_dataset(sample_records, shared_hosting={"github.io"})
    assert stats["label_conflicts_dropped"] == 1

    remaining_urls = [r["url"] for r in full]
    assert "https://compromised-site.com/fake_login" in remaining_urls
    assert "https://compromised-site.com/about" not in remaining_urls
    assert "https://legitimate-bank.com/home" in remaining_urls


if __name__ == "__main__":
    print("[RUNNING] tests/test_clean_data.py...")
    test_url_normalization()
    print("[PASS] URL normalization verified.")
    test_exact_url_deduplication()
    print("[PASS] Exact URL deduplication verified.")
    test_registered_domain_deduplication()
    print("[PASS] Registered domain deduplication verified.")
    test_shared_hosting_rule()
    print("[PASS] Shared hosting rule verified.")
    test_label_conflict_resolution()
    print("[PASS] Label conflict resolution verified.")
    print("[SUCCESS] All clean_data unit tests passed.")
