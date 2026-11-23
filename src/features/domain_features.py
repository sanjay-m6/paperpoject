"""
Domain registration (WHOIS) and DNS feature extraction module (network required).

Queries WHOIS domain registration history and DNS records (A, MX, NS, TTL)
with per-lookup timeout guards and registered domain caching.
"""

from datetime import datetime, timezone
from typing import Dict, Any, Optional
import urllib.parse

try:
    import whois
except ImportError:
    whois = None

try:
    import dns.resolver
except ImportError:
    dns = None

try:
    import tldextract
except ImportError:
    tldextract = None

from src.config import HTTP_TIMEOUT_SECONDS
from src.logger import get_logger

logger = get_logger("DomainFeatures", log_file_name="domain_features.log")

# In-memory session cache by registered domain
_DOMAIN_CACHE: Dict[str, Dict[str, Any]] = {}


def get_registered_domain(url: str) -> str:
    """Extracts registered apex domain."""
    if tldextract:
        ext = tldextract.extract(url)
        return (ext.registered_domain or "").lower()
    parsed = urllib.parse.urlparse(url if url.startswith(("http://", "https://")) else "http://" + url)
    host_parts = (parsed.hostname or "").split(".")
    return ".".join(host_parts[-2:]).lower() if len(host_parts) >= 2 else (parsed.hostname or "").lower()


def extract_domain_features(url: str, timeout: float = HTTP_TIMEOUT_SECONDS) -> Dict[str, Any]:
    """
    Extracts WHOIS domain registration and DNS record characteristics.

    Args:
        url: Target website address.
        timeout: Socket timeout for DNS and WHOIS requests.

    Returns:
        Dictionary of computed features prefixed with 'dom_'.
    """
    reg_domain = get_registered_domain(url)
    if not reg_domain:
        return {
            "dom_domain_age_days": None,
            "dom_registration_length_days": None,
            "dom_days_to_expiry": None,
            "dom_registrar_present": 0,
            "dom_dns_a_count": 0,
            "dom_dns_mx_count": 0,
            "dom_dns_ns_count": 0,
            "dom_dns_ttl": None,
            "dom_whois_missing": 1,
        }

    # Return cached results if domain already evaluated
    if reg_domain in _DOMAIN_CACHE:
        return dict(_DOMAIN_CACHE[reg_domain])

    features: Dict[str, Any] = {
        "dom_domain_age_days": None,
        "dom_registration_length_days": None,
        "dom_days_to_expiry": None,
        "dom_registrar_present": 0,
        "dom_dns_a_count": 0,
        "dom_dns_mx_count": 0,
        "dom_dns_ns_count": 0,
        "dom_dns_ttl": None,
        "dom_whois_missing": 1,
    }

    # 1. DNS Resolution
    if dns:
        resolver = dns.resolver.Resolver()
        resolver.lifetime = timeout
        resolver.timeout = timeout

        try:
            a_ans = resolver.resolve(reg_domain, "A")
            features["dom_dns_a_count"] = len(a_ans)
            features["dom_dns_ttl"] = int(a_ans.rrset.ttl) if a_ans.rrset else None
        except Exception:
            features["dom_dns_a_count"] = 0

        try:
            mx_ans = resolver.resolve(reg_domain, "MX")
            features["dom_dns_mx_count"] = len(mx_ans)
        except Exception:
            features["dom_dns_mx_count"] = 0

        try:
            ns_ans = resolver.resolve(reg_domain, "NS")
            features["dom_dns_ns_count"] = len(ns_ans)
        except Exception:
            features["dom_dns_ns_count"] = 0

    # 2. WHOIS Registration Lookup
    if whois:
        try:
            w = whois.whois(reg_domain)
            now = datetime.now()

            creation_date = w.creation_date
            expiration_date = w.expiration_date

            if isinstance(creation_date, list) and creation_date:
                creation_date = creation_date[0]
            if isinstance(expiration_date, list) and expiration_date:
                expiration_date = expiration_date[0]

            if creation_date and isinstance(creation_date, datetime):
                clean_creation = creation_date.replace(tzinfo=None)
                age = (now - clean_creation).days
                features["dom_domain_age_days"] = max(age, 0)
                features["dom_whois_missing"] = 0

            if expiration_date and isinstance(expiration_date, datetime):
                clean_expiration = expiration_date.replace(tzinfo=None)
                expiry = (clean_expiration - now).days
                features["dom_days_to_expiry"] = max(expiry, 0)
                features["dom_whois_missing"] = 0

            if (
                creation_date
                and expiration_date
                and isinstance(creation_date, datetime)
                and isinstance(expiration_date, datetime)
            ):
                reg_len = (expiration_date.replace(tzinfo=None) - creation_date.replace(tzinfo=None)).days
                features["dom_registration_length_days"] = max(reg_len, 0)

            registrar = getattr(w, "registrar", None)
            if registrar and str(registrar).strip() and "privacy" not in str(registrar).lower():
                features["dom_registrar_present"] = 1
            else:
                features["dom_registrar_present"] = 0

        except Exception as e:
            logger.debug(f"WHOIS lookup failed for {reg_domain}: {e}")
            features["dom_whois_missing"] = 1

    # Cache domain results
    _DOMAIN_CACHE[reg_domain] = dict(features)
    return features
