"""
SSL/TLS certificate security feature extraction module (network required).

Connects to target HTTPS host on port 443 to retrieve peer certificate
attributes, validity period, authority, and self-signed flags.
"""

import ssl
import socket
import urllib.parse
from datetime import datetime, timezone
from typing import Dict, Any, Optional

from src.config import HTTP_TIMEOUT_SECONDS


def extract_ssl_features(url: str, timeout: float = HTTP_TIMEOUT_SECONDS) -> Dict[str, Any]:
    """
    Extracts certificate parameters for HTTPS websites.

    Args:
        url: Target web address.
        timeout: Socket connection timeout.

    Returns:
        Dictionary of computed features prefixed with 'ssl_'.
    """
    parsed = urllib.parse.urlparse(url if url.startswith(("http://", "https://")) else "https://" + url)
    hostname = parsed.hostname
    is_https = 1 if parsed.scheme == "https" else 0

    features: Dict[str, Any] = {
        "ssl_https_used": is_https,
        "ssl_cert_valid": None,
        "ssl_issuer_org": "none",
        "ssl_validity_period_days": None,
        "ssl_days_since_issued": None,
        "ssl_hostname_matches": 0,
        "ssl_is_self_signed": 0,
        "ssl_fetch_failed": 0,
    }

    if not is_https or not hostname:
        features["ssl_cert_valid"] = 0
        return features

    port = parsed.port if parsed.port else 443

    # Attempt verified context first
    ctx = ssl.create_default_context()
    ctx.check_hostname = True
    ctx.verify_mode = ssl.CERT_REQUIRED

    try:
        with socket.create_connection((hostname, port), timeout=timeout) as sock:
            with ctx.wrap_socket(sock, server_hostname=hostname) as ssock:
                cert = ssock.getpeercert()
                features["ssl_cert_valid"] = 1
                features["ssl_hostname_matches"] = 1

                # Parse issuer
                issuer_dict = dict(x[0] for x in cert.get("issuer", []))
                issuer_org = issuer_dict.get("organizationName") or issuer_dict.get("commonName") or "unknown"
                features["ssl_issuer_org"] = str(issuer_org)

                # Parse subject to check self-signed
                subject_dict = dict(x[0] for x in cert.get("subject", []))
                if issuer_dict == subject_dict:
                    features["ssl_is_self_signed"] = 1

                # Validity dates
                not_before_str = cert.get("notBefore")
                not_after_str = cert.get("notAfter")
                now = datetime.now(timezone.utc).replace(tzinfo=None)

                if not_before_str and not_after_str:
                    fmt = "%b %d %H:%M:%S %Y %Z"
                    not_before = datetime.strptime(not_before_str, fmt)
                    not_after = datetime.strptime(not_after_str, fmt)
                    validity_days = (not_after - not_before).days
                    days_since_issued = (now - not_before).days

                    features["ssl_validity_period_days"] = max(validity_days, 0)
                    features["ssl_days_since_issued"] = max(days_since_issued, 0)

    except ssl.SSLCertVerificationError:
        features["ssl_cert_valid"] = 0
        features["ssl_is_self_signed"] = 1
    except (socket.timeout, socket.gaierror, ConnectionRefusedError, OSError):
        features["ssl_fetch_failed"] = 1
    except Exception:
        features["ssl_fetch_failed"] = 1

    return features
