"""
Unified feature extraction pipeline with per-URL error isolation and disk caching.

Aggregates URL lexical, domain/WHOIS, SSL, and HTML content features into a
single flat record dictionary.
"""

import time
import json
import hashlib
from pathlib import Path
from typing import Dict, Any, Optional

from src.config import FEATURES_CACHE_DIR
from src.features.fetcher import safe_fetch, FetchResult
from src.features.url_features import extract_url_features
from src.features.domain_features import extract_domain_features
from src.features.ssl_features import extract_ssl_features
from src.features.content_features import extract_content_features
from src.logger import get_logger

logger = get_logger("Pipeline", log_file_name="pipeline.log")


def get_cache_path(url: str) -> Path:
    """Computes disk cache file path based on MD5 hash of URL."""
    url_hash = hashlib.md5(url.encode("utf-8")).hexdigest()
    return FEATURES_CACHE_DIR / f"{url_hash}.json"


def extract_all(
    url: str,
    fetch_content: bool = True,
    use_cache: bool = True,
) -> Dict[str, Any]:
    """
    Executes all feature extractors with per-module isolation and disk caching.

    Args:
        url: Target web address.
        fetch_content: Whether to execute network fetches for SSL, WHOIS, and HTML.
        use_cache: Whether to read from and write to the disk cache.

    Returns:
        Flat dictionary of all fused features plus extraction metadata.
    """
    start_time = time.perf_counter()

    # 1. Disk Cache Lookup
    FEATURES_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = get_cache_path(url)
    if use_cache and cache_file.exists():
        try:
            cached_data = json.loads(cache_file.read_text(encoding="utf-8"))
            return cached_data
        except Exception:
            pass

    record: Dict[str, Any] = {"url": url}

    # 2. URL Lexical Features (No network)
    try:
        url_feats = extract_url_features(url)
        record.update(url_feats)
    except Exception as e:
        logger.error(f"URL feature extractor error for {url}: {e}")

    # 3. Network Fetch for SSL, Domain, and Content
    fetch_res = FetchResult(
        fetch_failed=True,
        fail_reason="NETWORK_FETCH_SKIPPED",
        html=None,
        final_url=url,
        status_code=None,
        redirect_count=0,
        elapsed_seconds=0.0,
    )

    if fetch_content:
        # A. Fetch HTML content
        try:
            fetch_res = safe_fetch(url)
        except Exception as e:
            fetch_res = FetchResult(
                fetch_failed=True,
                fail_reason=f"FETCHER_EXCEPTION: {type(e).__name__}",
                html=None,
                final_url=url,
                status_code=None,
                redirect_count=0,
                elapsed_seconds=0.0,
            )

        # B. Domain / WHOIS / DNS Features
        try:
            dom_feats = extract_domain_features(url)
            record.update(dom_feats)
        except Exception as e:
            logger.debug(f"Domain feature error for {url}: {e}")

        # C. SSL Certificate Features
        try:
            ssl_feats = extract_ssl_features(url)
            record.update(ssl_feats)
        except Exception as e:
            logger.debug(f"SSL feature error for {url}: {e}")

        # D. HTML Content Features
        try:
            cnt_feats = extract_content_features(
                html=fetch_res.html,
                url=url,
                final_url=fetch_res.final_url,
                redirect_count=fetch_res.redirect_count,
            )
            record.update(cnt_feats)
        except Exception as e:
            logger.debug(f"Content feature error for {url}: {e}")
    else:
        # Fill default placeholders when network is disabled
        try:
            record.update(extract_domain_features(url))
        except Exception:
            pass
        try:
            record.update(extract_ssl_features(url))
        except Exception:
            pass
        try:
            record.update(extract_content_features(None, url))
        except Exception:
            pass

    # Record fetch metadata
    record["fetch_failed"] = 1 if fetch_res.fetch_failed else 0
    record["fail_reason"] = fetch_res.fail_reason or "SUCCESS"
    record["extraction_time_ms"] = round((time.perf_counter() - start_time) * 1000, 2)

    # 4. Save to Disk Cache
    if use_cache:
        try:
            cache_file.write_text(json.dumps(record), encoding="utf-8")
        except Exception as e:
            logger.warning(f"Failed to write cache for {url}: {e}")

    return record
