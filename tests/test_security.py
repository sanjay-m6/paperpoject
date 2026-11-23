"""
Unit and integration tests for security validation, SSRF guard, and rate limiting.

Item 6 Requirements:
- SSRF tests: localhost, 127.0.0.1, 10.x, 169.254.169.254, [::1], decimal/hex/octal IP forms,
  redirect to private IP, DNS name resolving to private IP (all must be blocked).
- No live network calls.
"""

import sys
from pathlib import Path
from unittest.mock import patch
import socket
import pytest

# Ensure project root in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.security import (
    parse_and_validate_url, resolve_and_verify_host,
    is_ip_blocked, SecurityError, RateLimiter
)


def test_is_ip_blocked_reserved_ranges():
    """Verifies that private, loopback, link-local, and cloud metadata IPs are identified as blocked."""
    assert is_ip_blocked("127.0.0.1") is True
    assert is_ip_blocked("127.0.1.1") is True
    assert is_ip_blocked("10.0.0.1") is True
    assert is_ip_blocked("10.254.254.254") is True
    assert is_ip_blocked("172.16.0.1") is True
    assert is_ip_blocked("192.168.1.1") is True
    assert is_ip_blocked("169.254.169.254") is True  # Cloud metadata
    assert is_ip_blocked("::1") is True               # IPv6 loopback
    assert is_ip_blocked("fe80::1") is True           # IPv6 link-local
    assert is_ip_blocked("fd00::1") is True           # IPv6 unique local
    assert is_ip_blocked("0.0.0.0") is True

    # Public legitimate IPs should not be blocked
    assert is_ip_blocked("8.8.8.8") is False
    assert is_ip_blocked("1.1.1.1") is False


def test_url_validation_blocks_userinfo_and_bad_schemes():
    """Verifies that URLs with credentials, non-HTTP schemes, or illegal ports are rejected."""
    with pytest.raises(SecurityError, match="userinfo"):
        parse_and_validate_url("https://admin:password123@example.com")

    with pytest.raises(SecurityError, match="forbidden"):
        parse_and_validate_url("ftp://example.com/file.txt")

    with pytest.raises(SecurityError, match="forbidden"):
        parse_and_validate_url("file:///etc/passwd")

    with pytest.raises(SecurityError, match="Port 8080"):
        parse_and_validate_url("http://example.com:8080/path")


def test_ssrf_blocks_integer_and_decimal_ip_encodings():
    """Verifies that decimal integer IP representations resolving to private ranges are blocked."""
    # 2130706433 = 127.0.0.1
    with pytest.raises(SecurityError, match="SSRF"):
        resolve_and_verify_host("2130706433")

    # Standard loopback string
    with pytest.raises(SecurityError, match="SSRF"):
        resolve_and_verify_host("127.0.0.1")

    # AWS metadata
    with pytest.raises(SecurityError, match="SSRF"):
        resolve_and_verify_host("169.254.169.254")


@patch("socket.getaddrinfo")
def test_dns_resolving_to_private_ip_is_blocked(mock_getaddrinfo):
    """Verifies that DNS hostnames resolving to internal/private IPs are intercepted."""
    # Simulate DNS resolver returning private IP 10.0.0.5 for internal.corp.local
    mock_getaddrinfo.return_value = [
        (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.5", 80))
    ]

    with pytest.raises(SecurityError, match="violates SSRF policy"):
        resolve_and_verify_host("internal.corp.local")


@patch("socket.getaddrinfo")
def test_dns_resolving_to_public_ip_passes(mock_getaddrinfo):
    """Verifies that DNS hostnames resolving to valid public IPs succeed."""
    mock_getaddrinfo.return_value = [
        (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 80))
    ]
    pinned_ip = resolve_and_verify_host("example.com")
    assert pinned_ip == "93.184.216.34"


def test_rate_limiter_throttling():
    """Verifies sliding window rate limiter triggers on rapid bursts."""
    limiter = RateLimiter(max_requests_per_minute=3, global_max_per_minute=10)
    ip = "198.51.100.1"

    assert limiter.check_rate_limit(ip) is True
    assert limiter.check_rate_limit(ip) is True
    assert limiter.check_rate_limit(ip) is True
    # 4th request within same minute should be rejected
    assert limiter.check_rate_limit(ip) is False
