"""
Feature extraction sub-package for Phishing Detection Framework.

Modules:
- url_features: URL string lexical and syntactic metrics
- domain_features: WHOIS registration and DNS record features
- ssl_features: SSL/TLS certificate security indicators
- content_features: HTML DOM and JavaScript structural features
- fetcher: SSRF-guarded safe HTML fetcher
- pipeline: Unified multi-threaded extraction engine with disk caching
"""

from src.features.fetcher import safe_fetch, FetchResult
from src.features.url_features import extract_url_features
from src.features.domain_features import extract_domain_features
from src.features.ssl_features import extract_ssl_features
from src.features.content_features import extract_content_features
from src.features.pipeline import extract_all
