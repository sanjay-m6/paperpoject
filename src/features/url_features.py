"""
URL lexical and syntactic feature extraction module (no network required).

Extracts structural, length, character count, token pattern, and entropy
metrics directly from the URL string.
"""

import re
import math
from urllib.parse import urlparse
from typing import Dict, Any, Optional

try:
    import tldextract
except ImportError:
    tldextract = None

from src.config import SUSPICIOUS_TLDS, URL_SHORTENERS, SUSPICIOUS_TOKENS


def calculate_entropy(text: str) -> float:
    """Calculates the Shannon entropy of a string."""
    if not text:
        return 0.0
    freq: Dict[str, int] = {}
    for char in text:
        freq[char] = freq.get(char, 0) + 1
    entropy = 0.0
    length = len(text)
    for count in freq.values():
        p = count / length
        entropy -= p * math.log2(p)
    return float(round(entropy, 4))


def extract_url_features(url: str) -> Dict[str, Any]:
    """
    Extracts all lexical, syntactic, and structural URL features.

    Args:
        url: Raw target website URL string.

    Returns:
        Dictionary of computed features prefixed with 'url_'.
    """
    features: Dict[str, Any] = {}

    # Normalization for parsing
    url_str = url.strip()
    if not url_str.startswith(("http://", "https://")):
        parsed_url = "http://" + url_str
    else:
        parsed_url = url_str

    parsed = urlparse(parsed_url)
    hostname = (parsed.hostname or "").lower()
    path = parsed.path or ""
    query = parsed.query or ""

    # 1. Length metrics
    features["url_length"] = len(url_str)
    features["url_host_length"] = len(hostname)
    features["url_path_length"] = len(path)
    features["url_query_length"] = len(query)

    # 2. Character counts
    features["url_count_dots"] = url_str.count(".")
    features["url_count_hyphens"] = url_str.count("-")
    features["url_count_underscores"] = url_str.count("_")
    features["url_count_at"] = url_str.count("@")
    features["url_count_digits"] = sum(c.isdigit() for c in url_str)

    # Count of special characters outside alphanumeric, slash, and dot
    features["url_count_special_chars"] = sum(
        1 for c in url_str if not c.isalnum() and c not in ("/", ".", ":")
    )
    features["url_digit_ratio"] = round(features["url_count_digits"] / max(len(url_str), 1), 4)

    # 3. Host structure & IP check
    ipv4_pattern = r"^(\d{1,3}\.){3}\d{1,3}$"
    ipv6_pattern = r"^([0-9a-fA-F]{1,4}:){7}[0-9a-fA-F]{1,4}$"
    is_ip = 1 if (re.match(ipv4_pattern, hostname) or re.match(ipv6_pattern, hostname)) else 0
    features["url_has_ip_host"] = is_ip

    # 4. Domain & TLD extraction
    if tldextract:
        ext = tldextract.extract(url_str)
        tld_str = ext.suffix.lower()
        subdomains = [s for s in ext.subdomain.split(".") if s]
        features["url_subdomain_count"] = len(subdomains)
        reg_domain = ext.registered_domain.lower()
    else:
        parts = hostname.split(".")
        tld_str = parts[-1] if len(parts) > 1 else ""
        features["url_subdomain_count"] = max(len(parts) - 2, 0)
        reg_domain = ".".join(parts[-2:]) if len(parts) >= 2 else hostname

    features["url_tld"] = tld_str
    features["url_is_suspicious_tld"] = 1 if tld_str in SUSPICIOUS_TLDS else 0
    features["url_is_shortener"] = 1 if (reg_domain in URL_SHORTENERS or hostname in URL_SHORTENERS) else 0

    # 5. Shannon Entropy
    features["url_host_entropy"] = calculate_entropy(hostname)
    features["url_path_entropy"] = calculate_entropy(path)

    # 6. Specific credential & brand token presence
    url_lower = url_str.lower()
    features["url_token_login"] = 1 if "login" in url_lower else 0
    features["url_token_secure"] = 1 if "secure" in url_lower else 0
    features["url_token_verify"] = 1 if "verify" in url_lower else 0
    features["url_token_account"] = 1 if "account" in url_lower else 0
    features["url_token_update"] = 1 if "update" in url_lower else 0
    features["url_token_bank"] = 1 if "bank" in url_lower else 0

    features["url_suspicious_token_count"] = sum(
        1 for token in SUSPICIOUS_TOKENS if token in url_lower
    )

    # 7. Obfuscation & deception indicators
    features["url_is_punycode_idn"] = 1 if ("xn--" in hostname) else 0
    features["url_has_explicit_port"] = 1 if (parsed.port and parsed.port not in (80, 443)) else 0
    features["url_double_slash_in_path"] = 1 if ("//" in path) else 0
    features["url_https_in_host"] = 1 if ("https" in hostname) else 0

    return features
