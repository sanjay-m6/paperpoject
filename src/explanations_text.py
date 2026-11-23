"""
Plain-text explanation templates for phishing and legitimate website indicators.

Designed for non-technical users in accordance with Phase 10 / Phase 11 requirements.
Provides template generators mapping low-level feature contributions into intuitive,
actionable security summaries.
"""

from typing import Dict, Any, Optional


FEATURE_TEXT_TEMPLATES: Dict[str, Dict[str, str]] = {
    "dom_domain_age_days": {
        "positive": "Domain was registered very recently (only {value:.0f} days old), typical of throwaway phishing setups.",
        "negative": "Domain has an established longevity ({value:.0f} days old), characteristic of legitimate domains.",
    },
    "url_suspicious_token_count": {
        "positive": "URL contains {value:.0f} deceptive credential/security keyword(s) targeting account credentials.",
        "negative": "URL contains no deceptive security or credential keywords.",
    },
    "url_digit_ratio": {
        "positive": "High proportion of numeric digits ({value:.1%}) in URL, frequently used to evade lexical filters.",
        "negative": "Standard low digit ratio ({value:.1%}) consistent with normal web page paths.",
    },
    "url_token_login": {
        "positive": "URL explicitly includes 'login' token targeting authentication credentials.",
        "negative": "URL does not target authentication credentials directly.",
    },
    "url_token_secure": {
        "positive": "URL includes deceptive trust token 'secure' commonly abused in phishing bait.",
        "negative": "URL does not contain misleading security keywords.",
    },
    "url_token_verify": {
        "positive": "URL includes urgency keyword 'verify' frequently seen in credential harvesting.",
        "negative": "URL does not contain verification lure keywords.",
    },
    "url_token_account": {
        "positive": "URL includes sensitive target keyword 'account'.",
        "negative": "URL does not target account management paths.",
    },
    "url_token_bank": {
        "positive": "URL mimics financial institution keyword 'bank'.",
        "negative": "URL does not contain financial institution keywords.",
    },
    "url_is_suspicious_tld": {
        "positive": "Registered under a high-risk or disposable Top-Level Domain (TLD).",
        "negative": "Registered under a standard reputable Top-Level Domain.",
    },
    "url_is_shortener": {
        "positive": "Uses URL shortening service to conceal the true destination address.",
        "negative": "Direct destination URL without obfuscating URL shorteners.",
    },
    "url_host_entropy": {
        "positive": "High character entropy ({value:.2f}) indicating randomized or algorithmically generated hostname.",
        "negative": "Normal character entropy ({value:.2f}) indicating natural brand spelling.",
    },
    "url_path_entropy": {
        "positive": "High path character randomness ({value:.2f}) typical of obfuscated attack paths.",
        "negative": "Standard human-readable URL path structure.",
    },
    "url_has_ip_host": {
        "positive": "Uses a raw numeric IP address instead of a valid domain name.",
        "negative": "Uses a standard registered domain name.",
    },
    "url_subdomain_count": {
        "positive": "Excessive number of subdomains ({value:.0f}) attempting to mimic trusted hostnames.",
        "negative": "Normal single-level or direct apex domain structure.",
    },
    "url_length": {
        "positive": "Abnormally long URL length ({value:.0f} characters) designed to push spoofed subdomains off-screen.",
        "negative": "Standard URL length ({value:.0f} characters).",
    },
    "url_count_dots": {
        "positive": "Multiple dot delimiters ({value:.0f}) indicating complex nested subdomains.",
        "negative": "Standard domain delimiter count.",
    },
    "url_count_hyphens": {
        "positive": "High frequency of hyphens ({value:.0f}) often used in brand-impersonation hostnames.",
        "negative": "Low hyphen usage consistent with standard domains.",
    },
    "url_count_at": {
        "positive": "Contains '@' symbol, which abuses URL browser syntax to obscure the real destination.",
        "negative": "No userinfo '@' symbol present in URL.",
    },
    "ssl_cert_valid": {
        "positive": "SSL/TLS certificate is missing, expired, or untrusted.",
        "negative": "Valid, unexpired SSL/TLS certificate issued by an accredited authority.",
    },
    "ssl_is_self_signed": {
        "positive": "Uses an untrusted self-signed SSL/TLS certificate.",
        "negative": "SSL certificate is signed by an accredited public Certificate Authority.",
    },
    "dom_whois_missing": {
        "positive": "WHOIS registration records are redacted, privacy-masked, or completely absent.",
        "negative": "WHOIS registration records are publicly queryable.",
    },
    "dom_dns_a_count": {
        "positive": "Abnormal DNS resolution record count ({value:.0f}).",
        "negative": "Active, healthy DNS A record resolution ({value:.0f} addresses).",
    },
    "cnt_password_input_count": {
        "positive": "Contains {value:.0f} password input field(s) soliciting sensitive credentials.",
        "negative": "No credential or password input fields detected.",
    },
    "cnt_external_link_ratio": {
        "positive": "High ratio of external resource links ({value:.1%}) pointing outside the host domain.",
        "negative": "Cohesive internal website link structure ({value:.1%} external).",
    },
    "cnt_external_form_action": {
        "positive": "HTML form submits submitted user data to an external, unrelated third-party domain.",
        "negative": "HTML form actions submit securely to the same origin server.",
    },
}


def get_feature_plain_text(feature_name: str, value: Any, contribution: float) -> str:
    """
    Translates a numerical feature value and its SHAP contribution into plain English.

    Args:
        feature_name: Raw feature identifier (e.g. 'url_length', 'dom_domain_age_days').
        value: Observed numerical or boolean value for the feature.
        contribution: Signed SHAP contribution value (positive increases phishing probability).

    Returns:
        Human-readable explanation sentence.
    """
    # Clean one-hot or pipeline prefixes if present
    clean_name = feature_name
    for prefix in ("num__", "cat__", "remainder__"):
        if clean_name.startswith(prefix):
            clean_name = clean_name[len(prefix):]
    if "_" in clean_name and clean_name.split("_")[-1].isdigit():
        # Handle one-hot encoding suffixes like url_tld_0 -> url_tld
        parts = clean_name.rsplit("_", 1)
        clean_name = parts[0]

    direction_key = "positive" if contribution >= 0 else "negative"

    if clean_name in FEATURE_TEXT_TEMPLATES:
        template = FEATURE_TEXT_TEMPLATES[clean_name][direction_key]
        try:
            val_num = float(value)
            return template.format(value=val_num)
        except (ValueError, TypeError):
            return template.replace("{value}", str(value)).replace("{value:.0f}", str(value)).replace("{value:.1%}", str(value))

    # Generic fallback
    dir_str = "increases phishing likelihood" if contribution >= 0 else "supports legitimacy"
    try:
        val_str = f"{float(value):.2f}"
    except (ValueError, TypeError):
        val_str = str(value)
    return f"{clean_name} = {val_str} ({dir_str}, SHAP contribution: {contribution:+.3f})"
