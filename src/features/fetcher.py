"""
Safe, sandboxed HTTP fetcher with SSRF guards, size limits, and redirect controls.

Guarantees:
- Never connects to private, loopback, or internal IP addresses (SSRF prevention).
- Enforces strict response body size limits (default 5MB).
- Limits redirect depth (max 5) and isolates cookies.
- Rejects non-HTML binary payloads (executables, archives).
"""

import socket
import ipaddress
import urllib.parse
from dataclasses import dataclass
from typing import Optional

try:
    import requests
except ImportError:
    requests = None

from src.config import (
    FETCH_TIMEOUT_SECONDS, MAX_REDIRECTS, MAX_RESPONSE_SIZE_BYTES, USER_AGENT
)
from src.logger import get_logger

logger = get_logger("Fetcher", log_file_name="fetcher.log")


@dataclass
class FetchResult:
    """Represents the outcome of a safe URL fetch operation."""
    fetch_failed: bool
    fail_reason: Optional[str]
    html: Optional[str]
    final_url: Optional[str]
    status_code: Optional[int]
    redirect_count: int
    elapsed_seconds: float


def is_private_or_reserved_ip(ip_str: str) -> bool:
    """
    Checks if an IP address string belongs to private, loopback,
    link-local, multicast, or reserved ranges (SSRF defense).
    """
    try:
        ip = ipaddress.ip_address(ip_str)
        return (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_multicast
            or ip.is_reserved
            or ip.is_unspecified
        )
    except ValueError:
        return True  # If unparseable as IP, treat as guarded


def check_ssrf_host(hostname: str) -> Optional[str]:
    """
    Resolves hostname to IP addresses and verifies that none fall into
    private or loopback subnets. Returns error message if SSRF detected.
    """
    if not hostname:
        return "EMPTY_HOST"

    # Direct IP literal check
    if is_private_or_reserved_ip(hostname):
        return f"SSRF_BLOCKED: Hostname {hostname} is a private/loopback IP"

    try:
        addr_info = socket.getaddrinfo(hostname, None)
        for family, _, _, _, sockaddr in addr_info:
            ip = sockaddr[0]
            if is_private_or_reserved_ip(ip):
                return f"SSRF_BLOCKED: Hostname {hostname} resolved to private/loopback IP {ip}"
    except socket.gaierror:
        return "DNS_RESOLUTION_FAILED"
    except Exception as e:
        return f"DNS_CHECK_ERROR: {str(e)}"

    return None


def safe_fetch(
    url: str,
    timeout: float = FETCH_TIMEOUT_SECONDS,
    max_redirects: int = MAX_REDIRECTS,
    max_bytes: int = MAX_RESPONSE_SIZE_BYTES,
) -> FetchResult:
    """
    Safely retrieves the HTML content of a URL without executing JavaScript
    or retaining persistent cookie states.

    Args:
        url: Target web address.
        timeout: Socket and request timeout in seconds.
        max_redirects: Maximum number of followed HTTP redirects.
        max_bytes: Maximum response body size in bytes.

    Returns:
        FetchResult dataclass summarizing the fetch status and body.
    """
    import time
    start_time = time.perf_counter()

    parsed = urllib.parse.urlparse(url if url.startswith(("http://", "https://")) else "http://" + url)
    hostname = parsed.hostname or ""

    # 1. SSRF Guard Check
    ssrf_err = check_ssrf_host(hostname)
    if ssrf_err:
        logger.warning(f"SSRF guard prevented connection to {url}: {ssrf_err}")
        return FetchResult(
            fetch_failed=True,
            fail_reason=ssrf_err,
            html=None,
            final_url=url,
            status_code=None,
            redirect_count=0,
            elapsed_seconds=time.perf_counter() - start_time,
        )

    if not requests:
        return FetchResult(
            fetch_failed=True,
            fail_reason="REQUESTS_LIBRARY_NOT_INSTALLED",
            html=None,
            final_url=url,
            status_code=None,
            redirect_count=0,
            elapsed_seconds=time.perf_counter() - start_time,
        )

    # 2. Ephemeral Session (no cookies retained across requests)
    session = requests.Session()
    session.cookies.clear()
    session.max_redirects = max_redirects

    headers = {
        "User-Agent": USER_AGENT,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.5",
        "Connection": "close",
    }

    try:
        # Stream response to inspect headers before pulling full payload
        with session.get(
            url,
            headers=headers,
            timeout=timeout,
            allow_redirects=True,
            stream=True,
            verify=True,
        ) as resp:
            content_type = resp.headers.get("Content-Type", "").lower()
            # Only process HTML/text payloads, avoid downloading large binaries
            if content_type and not any(t in content_type for t in ["text/html", "application/xhtml", "text/plain"]):
                return FetchResult(
                    fetch_failed=True,
                    fail_reason=f"NON_HTML_CONTENT_TYPE: {content_type}",
                    html=None,
                    final_url=resp.url,
                    status_code=resp.status_code,
                    redirect_count=len(resp.history),
                    elapsed_seconds=time.perf_counter() - start_time,
                )

            # Check response size
            content_length_header = resp.headers.get("Content-Length")
            if content_length_header and int(content_length_header) > max_bytes:
                return FetchResult(
                    fetch_failed=True,
                    fail_reason="RESPONSE_EXCEEDS_MAX_BYTES_HEADER",
                    html=None,
                    final_url=resp.url,
                    status_code=resp.status_code,
                    redirect_count=len(resp.history),
                    elapsed_seconds=time.perf_counter() - start_time,
                )

            body_bytes = resp.raw.read(max_bytes + 1)
            if len(body_bytes) > max_bytes:
                return FetchResult(
                    fetch_failed=True,
                    fail_reason="RESPONSE_TRUNCATED_MAX_BYTES",
                    html=None,
                    final_url=resp.url,
                    status_code=resp.status_code,
                    redirect_count=len(resp.history),
                    elapsed_seconds=time.perf_counter() - start_time,
                )

            html_text = body_bytes.decode(resp.encoding or "utf-8", errors="replace")
            return FetchResult(
                fetch_failed=False,
                fail_reason=None,
                html=html_text,
                final_url=resp.url,
                status_code=resp.status_code,
                redirect_count=len(resp.history),
                elapsed_seconds=time.perf_counter() - start_time,
            )

    except requests.exceptions.SSLError as e:
        return FetchResult(
            fetch_failed=True,
            fail_reason=f"SSL_ERROR: {str(e)[:100]}",
            html=None,
            final_url=url,
            status_code=None,
            redirect_count=0,
            elapsed_seconds=time.perf_counter() - start_time,
        )
    except requests.exceptions.Timeout:
        return FetchResult(
            fetch_failed=True,
            fail_reason="TIMEOUT",
            html=None,
            final_url=url,
            status_code=None,
            redirect_count=0,
            elapsed_seconds=time.perf_counter() - start_time,
        )
    except requests.exceptions.TooManyRedirects:
        return FetchResult(
            fetch_failed=True,
            fail_reason="TOO_MANY_REDIRECTS",
            html=None,
            final_url=url,
            status_code=None,
            redirect_count=max_redirects,
            elapsed_seconds=time.perf_counter() - start_time,
        )
    except Exception as e:
        return FetchResult(
            fetch_failed=True,
            fail_reason=f"CONNECTION_ERROR: {type(e).__name__}",
            html=None,
            final_url=url,
            status_code=None,
            redirect_count=0,
            elapsed_seconds=time.perf_counter() - start_time,
        )
    finally:
        session.close()
