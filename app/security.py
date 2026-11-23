"""
Security validation, SSRF protection, rate limiting, and safe networking module.

Item 3 Requirements:
1. Strict URL validation: only http/https, max length from config, no userinfo/credentials in URL,
   no unusual ports unless allowed by config.
2. SSRF Protection: Resolve DNS first and block loopback, private, link-local, multicast,
   and cloud-metadata IP ranges (including IPv4/IPv6, hex/octal/decimal representations);
   re-check IP after every redirect and block DNS rebinding by pinning the resolved IP.
3. Limit redirects to 5; request size and timeout limits; no cookies; no JavaScript execution;
   no file downloads.
4. Privacy-preserving logging: do not log full URLs with query strings by default;
   log SHA-256 hash plus registered domain.
5. In-memory per-IP and global rate limiting.
"""

import re
import socket
import ipaddress
import hashlib
import time
from urllib.parse import urlparse, urlunparse
from typing import Tuple, Optional, Dict, List, Set, Any

from src.config import HTTP_TIMEOUT_SECONDS, MAX_REDIRECTS, MAX_RESPONSE_SIZE_BYTES
from src.logger import get_logger

logger = get_logger("AppSecurity", log_file_name="security.log")

# Cloud metadata addresses to strictly block
CLOUD_METADATA_IPS: Set[str] = {
    "169.254.169.254",  # AWS/GCP/Azure IMDSv1/v2
    "fd00:ec2::254",     # AWS IPv6 IMDS
    "100.100.100.200",  # Alibaba Cloud IMDS
}

MAX_URL_LENGTH: int = 2048
ALLOWED_SCHEMES: Set[str] = {"http", "https"}
ALLOWED_PORTS: Set[int] = {80, 443}


class SecurityError(Exception):
    """Custom exception raised for security policy violations."""
    pass


class RateLimiter:
    """
    In-memory sliding-window token bucket / rate limiter.
    """
    def __init__(self, max_requests_per_minute: int = 60, global_max_per_minute: int = 600):
        self.max_per_client = max_requests_per_minute
        self.max_global = global_max_per_minute
        self.client_timestamps: Dict[str, List[float]] = {}
        self.global_timestamps: List[float] = []

    def check_rate_limit(self, client_ip: str) -> bool:
        """
        Returns True if request is allowed, False if rate limited.
        """
        now = time.time()
        one_min_ago = now - 60.0

        # Clean global timestamps
        self.global_timestamps = [t for t in self.global_timestamps if t > one_min_ago]
        if len(self.global_timestamps) >= self.max_global:
            return False

        # Clean client timestamps
        c_times = self.client_timestamps.get(client_ip, [])
        c_times = [t for t in c_times if t > one_min_ago]
        if len(c_times) >= self.max_per_client:
            return False

        # Record request
        c_times.append(now)
        self.client_timestamps[client_ip] = c_times
        self.global_timestamps.append(now)
        return True


GLOBAL_RATE_LIMITER = RateLimiter(max_requests_per_minute=60, global_max_per_minute=600)


def sanitize_url_for_logging(url: str, enable_debug: bool = False) -> str:
    """
    Masks query parameters and credentials for privacy.
    Logs SHA-256 hash plus hostname/domain.
    """
    if enable_debug:
        return url

    try:
        parsed = urlparse(url)
        domain = parsed.hostname or "unknown_domain"
        url_hash = hashlib.sha256(url.encode("utf-8")).hexdigest()[:12]
        return f"[{domain}#hash:{url_hash}]"
    except Exception:
        return "[malformed_url#hash:masked]"


def is_ip_blocked(ip_str: str) -> bool:
    """
    Determines whether an IPv4 or IPv6 address belongs to private, loopback,
    link-local, multicast, or cloud-metadata ranges.
    """
    if ip_str in CLOUD_METADATA_IPS:
        return True

    try:
        ip = ipaddress.ip_address(ip_str)
        # Check standard reserved ranges
        if (
            ip.is_private or
            ip.is_loopback or
            ip.is_link_local or
            ip.is_multicast or
            ip.is_reserved or
            ip.is_unspecified
        ):
            return True

        # Check carrier-grade NAT 100.64.0.0/10
        if isinstance(ip, ipaddress.IPv4Address):
            if ip in ipaddress.IPv4Network("100.64.0.0/10"):
                return True
            # Check 0.0.0.0/8
            if ip in ipaddress.IPv4Network("0.0.0.0/8"):
                return True
        return False
    except ValueError:
        return True


def parse_and_validate_url(url: str) -> Tuple[str, str, int]:
    """
    Validates URL syntax, scheme, credentials, length, and port.

    Args:
        url: Raw web address string.

    Returns:
        Tuple of (clean_url, hostname, port).
    """
    if not url or not isinstance(url, str):
        raise SecurityError("URL string must not be empty.")

    cleaned = url.strip()
    if len(cleaned) > MAX_URL_LENGTH:
        raise SecurityError(f"URL length {len(cleaned)} exceeds maximum permissible limit ({MAX_URL_LENGTH}).")

    # Check for scheme before adding default
    if ":" in cleaned:
        raw_scheme = cleaned.split(":", 1)[0].lower()
        if raw_scheme not in ALLOWED_SCHEMES:
            raise SecurityError(f"Scheme '{raw_scheme}' is forbidden. Only HTTP/HTTPS allowed.")

    if not re.match(r"^https?://", cleaned, re.IGNORECASE):
        cleaned = "https://" + cleaned


    try:
        parsed = urlparse(cleaned)
    except Exception as e:
        raise SecurityError(f"Malformed URL structure: {e}")

    scheme = (parsed.scheme or "").lower()
    if scheme not in ALLOWED_SCHEMES:
        raise SecurityError(f"Scheme '{scheme}' is forbidden. Only HTTP/HTTPS allowed.")

    if parsed.username or parsed.password:
        raise SecurityError("Embedded credentials (userinfo) in URL are prohibited.")

    hostname = (parsed.hostname or "").lower()
    if not hostname:
        raise SecurityError("URL is missing a valid hostname.")

    port = parsed.port or (443 if scheme == "https" else 80)
    if port not in ALLOWED_PORTS:
        raise SecurityError(f"Port {port} is not allowed. Only ports 80 and 443 permitted.")

    # Reconstruct sanitized URL (stripping fragments)
    sanitized = urlunparse((scheme, parsed.netloc, parsed.path or "/", parsed.params, parsed.query, ""))
    return sanitized, hostname, port


def resolve_and_verify_host(hostname: str) -> str:
    """
    Resolves hostname to IP address, verifies against SSRF blocklists,
    and returns pinned IP address to eliminate DNS rebinding.

    Args:
        hostname: Domain or IP literal.

    Returns:
        Verified public IP string.
    """
    # 1. Check if hostname is an IP address literal (supports decimal, hex, octal, standard dotted)
    try:
        # Check standard and alternative integer representations
        parsed_ip = ipaddress.ip_address(hostname)
        ip_str = str(parsed_ip)
        if is_ip_blocked(ip_str):
            raise SecurityError(f"Access to IP {ip_str} is blocked by SSRF policy.")
        return ip_str
    except ValueError:
        pass

    # 2. Check for alternative numeric integer/hex/octal forms (e.g., 2130706433 = 127.0.0.1)
    if hostname.isdigit():
        try:
            ip_from_int = ipaddress.ip_address(int(hostname))
            if is_ip_blocked(str(ip_from_int)):
                raise SecurityError(f"Access to integer-encoded IP {ip_from_int} is blocked by SSRF policy.")
            return str(ip_from_int)
        except ValueError:
            pass

    # 3. Resolve DNS name
    try:
        addr_info = socket.getaddrinfo(hostname, None, socket.AF_UNSPEC, socket.SOCK_STREAM)
    except socket.gaierror as e:
        raise SecurityError(f"DNS resolution failure for host '{hostname}': {e}")

    if not addr_info:
        raise SecurityError(f"No DNS resolution records for host '{hostname}'.")

    # Inspect all resolved IPs
    resolved_ips: List[str] = []
    for item in addr_info:
        sockaddr = item[4]
        ip_candidate = sockaddr[0]
        if is_ip_blocked(ip_candidate):
            raise SecurityError(f"Resolved destination IP {ip_candidate} for host '{hostname}' violates SSRF policy.")
        resolved_ips.append(ip_candidate)

    # Return first verified IP for request pinning
    return resolved_ips[0]
