"""
Multi-Source Feature Extraction Pipeline for Phishing Website Detection.

Extracts features across four orthogonal sources:
1. URL Lexical Features (Statistical & Syntactic)
2. Domain / Host & WHOIS Features
3. SSL / TLS Certificate Security Features
4. HTML & JavaScript DOM Features
"""

import re
import math
import socket
import ssl
from datetime import datetime, timezone
from urllib.parse import urlparse
from typing import Dict, Any, Optional

try:
    import requests
except ImportError:
    requests = None

try:
    from bs4 import BeautifulSoup
except ImportError:
    BeautifulSoup = None

try:
    import tldextract
except ImportError:
    tldextract = None

try:
    import whois
except ImportError:
    whois = None

try:
    import dns.resolver
except ImportError:
    dns = None

from src.config import (
    HTTP_TIMEOUT_SECONDS, DNS_TIMEOUT_SECONDS,
    USER_AGENT
)


def calculate_entropy(text: str) -> float:
    """Calculates Shannon entropy of a string."""
    if not text:
        return 0.0
    freq = {}
    for char in text:
        freq[char] = freq.get(char, 0) + 1
    entropy = 0.0
    length = len(text)
    for count in freq.values():
        p = count / length
        entropy -= p * math.log2(p)
    return float(entropy)


def extract_lexical_features(url: str) -> Dict[str, Any]:
    """
    Extracts structural, lexical, and statistical characteristics from URL string.
    """
    features: Dict[str, Any] = {}
    
    # Normalization
    if not url.startswith(("http://", "https://")):
        url_parsed_str = "http://" + url
    else:
        url_parsed_str = url

    parsed = urlparse(url_parsed_str)
    hostname = parsed.hostname or ""
    path = parsed.path or ""
    query = parsed.query or ""

    if tldextract:
        ext = tldextract.extract(url)
        subdomain_str = ext.subdomain
        suffix_str = ext.suffix
    else:
        # Standard library fallback
        host_parts = hostname.split(".")
        if len(host_parts) > 2:
            subdomain_str = ".".join(host_parts[:-2])
            suffix_str = host_parts[-1]
        elif len(host_parts) == 2:
            subdomain_str = ""
            suffix_str = host_parts[-1]
        else:
            subdomain_str = ""
            suffix_str = ""
    
    # 1. Length features
    features["url_length"] = len(url)
    features["hostname_length"] = len(hostname)
    features["path_length"] = len(path)
    features["query_length"] = len(query)
    
    # 2. Token & character counts
    features["count_dots"] = url.count(".")
    features["count_hyphens"] = url.count("-")
    features["count_at"] = url.count("@")
    features["count_question"] = url.count("?")
    features["count_equal"] = url.count("=")
    features["count_slash"] = url.count("/")
    features["count_underscore"] = url.count("_")
    features["count_percent"] = url.count("%")
    features["count_digits"] = sum(c.isdigit() for c in url)
    features["ratio_digits_url"] = features["count_digits"] / max(len(url), 1)
    
    # 3. Structural checks
    # IP as hostname check
    ip_pattern = r"^(\d{1,3}\.){3}\d{1,3}$"
    features["has_ip_address"] = 1 if re.match(ip_pattern, hostname) else 0
    
    # Subdomain count
    subdomains = subdomain_str.split(".") if subdomain_str else []
    features["count_subdomains"] = len([s for s in subdomains if s])
    
    # TLD length and presence
    features["tld_length"] = len(suffix_str) if suffix_str else 0
    
    # Presence of suspicious keywords
    suspicious_keywords = ["login", "verify", "account", "update", "banking", "secure", "signin", "wallet"]
    url_lower = url.lower()
    features["count_suspicious_keywords"] = sum(1 for kw in suspicious_keywords if kw in url_lower)
    
    # Shannon Entropy
    features["url_entropy"] = calculate_entropy(url)
    features["hostname_entropy"] = calculate_entropy(hostname)
    
    # Scheme indicator
    features["is_https"] = 1 if parsed.scheme == "https" else 0
    
    return features


def extract_host_features(url: str) -> Dict[str, Any]:
    """
    Extracts Domain, DNS, and WHOIS registration metadata.
    Designed with fallback handling for unresolvable/offline domains.
    """
    features: Dict[str, Any] = {
        "domain_age_days": -1,
        "domain_remaining_days": -1,
        "has_dns_a_record": 0,
        "has_dns_mx_record": 0,
        "whois_lookup_success": 0
    }
    
    if tldextract:
        ext = tldextract.extract(url)
        registered_domain = ext.registered_domain
    else:
        parsed = urlparse(url if url.startswith(("http://", "https://")) else "http://" + url)
        host_parts = (parsed.hostname or "").split(".")
        registered_domain = ".".join(host_parts[-2:]) if len(host_parts) >= 2 else (parsed.hostname or "")
    if not registered_domain:
        return features
        
    # DNS Resolution
    if dns:
        resolver = dns.resolver.Resolver()
        resolver.lifetime = DNS_TIMEOUT_SECONDS
        try:
            a_records = resolver.resolve(registered_domain, "A")
            features["has_dns_a_record"] = 1 if len(a_records) > 0 else 0
        except Exception:
            features["has_dns_a_record"] = 0
            
        try:
            mx_records = resolver.resolve(registered_domain, "MX")
            features["has_dns_mx_record"] = 1 if len(mx_records) > 0 else 0
        except Exception:
            features["has_dns_mx_record"] = 0

    # WHOIS Lookup
    if whois:
        try:
            w = whois.whois(registered_domain)
            creation_date = w.creation_date
            expiration_date = w.expiration_date
            
            # Handle multiple dates (whois sometimes returns lists)
            if isinstance(creation_date, list):
                creation_date = creation_date[0]
            if isinstance(expiration_date, list):
                expiration_date = expiration_date[0]
                
            now = datetime.now()
            if creation_date and isinstance(creation_date, datetime):
                # Age in days
                features["domain_age_days"] = max((now - creation_date.replace(tzinfo=None)).days, 0)
                features["whois_lookup_success"] = 1
                
            if expiration_date and isinstance(expiration_date, datetime):
                # Remaining lifetime in days
                features["domain_remaining_days"] = max((expiration_date.replace(tzinfo=None) - now).days, 0)
                features["whois_lookup_success"] = 1
        except Exception:
            features["whois_lookup_success"] = 0

    return features


def extract_ssl_features(url: str) -> Dict[str, Any]:
    """
    Extracts SSL/TLS certificate security parameters.
    """
    features: Dict[str, Any] = {
        "ssl_valid": 0,
        "ssl_days_until_expiration": -1,
        "ssl_is_self_signed": 0,
        "ssl_issuer_trusted": 0
    }
    
    parsed = urlparse(url if url.startswith(("http://", "https://")) else "https://" + url)
    hostname = parsed.hostname
    if not hostname or parsed.scheme != "https":
        return features
        
    ctx = ssl.create_default_context()
    ctx.check_hostname = True
    ctx.verify_mode = ssl.CERT_REQUIRED
    
    try:
        with socket.create_connection((hostname, 443), timeout=HTTP_TIMEOUT_SECONDS) as sock:
            with ctx.wrap_socket(sock, server_hostname=hostname) as ssock:
                cert = ssock.getpeercert()
                features["ssl_valid"] = 1
                
                # Check expiration
                not_after_str = cert.get("notAfter")
                if not_after_str:
                    not_after = datetime.strptime(not_after_str, "%b %d %H:%M:%S %Y %Z")
                    now = datetime.now(timezone.utc).replace(tzinfo=None)
                    features["ssl_days_until_expiration"] = max((not_after - now).days, 0)
                
                # Check common issuer authorities
                issuer = dict(x[0] for x in cert.get("issuer", []))
                common_name = issuer.get("commonName", "").lower()
                organization = issuer.get("organizationName", "").lower()
                trusted_keywords = ["let's encrypt", "digicert", "sectigo", "globalsign", "google", "amazon", "cloudflare"]
                if any(kw in common_name or kw in organization for kw in trusted_keywords):
                    features["ssl_issuer_trusted"] = 1
                    
    except ssl.SSLCertVerificationError:
        features["ssl_valid"] = 0
        features["ssl_is_self_signed"] = 1
    except Exception:
        features["ssl_valid"] = 0
        
    return features


def extract_content_features(url: str, html_content: Optional[str] = None) -> Dict[str, Any]:
    """
    Extracts DOM, HTML tags, and JavaScript behavioral markers.
    """
    features: Dict[str, Any] = {
        "has_password_field": 0,
        "has_external_form_action": 0,
        "ratio_external_hyperlinks": 0.0,
        "count_iframes": 0,
        "count_script_tags": 0,
        "has_hidden_elements": 0,
        "content_fetched_successfully": 0
    }
    
    if not html_content:
        target_url = url if url.startswith(("http://", "https://")) else "http://" + url
        try:
            resp = requests.get(
                target_url,
                timeout=HTTP_TIMEOUT_SECONDS,
                headers={"User-Agent": USER_AGENT},
                allow_redirects=True
            )
            if resp.status_code == 200:
                html_content = resp.text
                features["content_fetched_successfully"] = 1
        except Exception:
            return features
    else:
        features["content_fetched_successfully"] = 1

    if not html_content:
        return features

    try:
        soup = BeautifulSoup(html_content, "html.parser")
        parsed_url = urlparse(url if url.startswith(("http://", "https://")) else "http://" + url)
        base_domain = parsed_url.netloc
        
        # 1. Password input detection
        password_inputs = soup.find_all("input", {"type": "password"})
        features["has_password_field"] = 1 if len(password_inputs) > 0 else 0
        
        # 2. Form actions (external or empty)
        forms = soup.find_all("form")
        for form in forms:
            action = form.get("action", "").strip()
            if action.startswith("http"):
                form_domain = urlparse(action).netloc
                if form_domain and form_domain != base_domain:
                    features["has_external_form_action"] = 1
                    break
            elif action in ["", "#", "about:blank"]:
                features["has_external_form_action"] = 1
                break
                
        # 3. External hyperlink ratio
        anchors = soup.find_all("a", href=True)
        total_links = len(anchors)
        external_links = 0
        for a in anchors:
            href = a["href"].strip()
            if href.startswith("http"):
                link_domain = urlparse(href).netloc
                if link_domain and link_domain != base_domain:
                    external_links += 1
            elif href.startswith(("#", "javascript:void(0)")):
                external_links += 1  # Suspicious dummy link
        features["ratio_external_hyperlinks"] = (external_links / total_links) if total_links > 0 else 0.0
        
        # 4. Iframes count
        features["count_iframes"] = len(soup.find_all("iframe"))
        
        # 5. Script tag count
        features["count_script_tags"] = len(soup.find_all("script"))
        
        # 6. Hidden elements
        hidden_inputs = soup.find_all("input", {"type": "hidden"})
        features["has_hidden_elements"] = 1 if len(hidden_inputs) > 3 else 0
        
    except Exception:
        pass
        
    return features


def extract_all_features(url: str, fetch_live_network: bool = False) -> Dict[str, Any]:
    """
    Unified extraction pipeline returning a fused dictionary of all feature groups.
    If fetch_live_network is False, returns lexical features with neutral fallbacks for network features.
    """
    fused: Dict[str, Any] = {}
    fused.update(extract_lexical_features(url))
    
    if fetch_live_network:
        fused.update(extract_host_features(url))
        fused.update(extract_ssl_features(url))
        fused.update(extract_content_features(url))
    else:
        # Default network features for offline/fast computation
        fused.update({
            "domain_age_days": -1,
            "domain_remaining_days": -1,
            "has_dns_a_record": 0,
            "has_dns_mx_record": 0,
            "whois_lookup_success": 0,
            "ssl_valid": 0,
            "ssl_days_until_expiration": -1,
            "ssl_is_self_signed": 0,
            "ssl_issuer_trusted": 0,
            "has_password_field": 0,
            "has_external_form_action": 0,
            "ratio_external_hyperlinks": 0.0,
            "count_iframes": 0,
            "count_script_tags": 0,
            "has_hidden_elements": 0,
            "content_fetched_successfully": 0
        })
        
    return fused
