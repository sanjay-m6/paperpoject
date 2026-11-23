"""
HTML DOM and JavaScript structural feature extraction module.

Parses response HTML tree with BeautifulSoup without executing dynamic code.
Extracts form actions, hyperlink ratios, iframes, hidden inputs, obfuscation,
and brand mismatch indicators.
"""

import re
import urllib.parse
from html.parser import HTMLParser
from typing import Dict, Any, Optional, List, Callable

try:
    from bs4 import BeautifulSoup
except ImportError:
    BeautifulSoup = None

try:
    import tldextract
except ImportError:
    tldextract = None


class _SimpleElement:
    """Lightweight DOM element representation for fallback parsing."""
    def __init__(self, tag: str, attrs: List[tuple]):
        self.name = tag.lower()
        self.attrs = {k.lower(): v for k, v in attrs}
        self.text = ""

    def get(self, key: str, default: Any = None) -> Any:
        return self.attrs.get(key.lower(), default)

    def __getitem__(self, key: str) -> Any:
        return self.attrs[key.lower()]

    def __contains__(self, key: str) -> bool:
        return key.lower() in self.attrs

    def get_text(self, separator: str = " ", strip: bool = True) -> str:
        return self.text.strip() if strip else self.text


class _SimpleSoupFallback(HTMLParser):
    """Standard library HTMLParser fallback when BeautifulSoup is not present."""
    def __init__(self, html_text: str):
        super().__init__()
        self.elements: List[_SimpleElement] = []
        self.text_parts: List[str] = []
        self.current_elem: Optional[_SimpleElement] = None
        self.feed(html_text)

    def handle_starttag(self, tag: str, attrs: List[tuple]) -> None:
        elem = _SimpleElement(tag, attrs)
        self.elements.append(elem)
        self.current_elem = elem

    def handle_data(self, data: str) -> None:
        self.text_parts.append(data)
        if self.current_elem:
            self.current_elem.text += data

    def find_all(self, tag_names: Any = None, attrs: Optional[Dict[str, Any]] = None, **kwargs: Any) -> List[_SimpleElement]:
        if isinstance(tag_names, str):
            target_tags = {tag_names.lower()}
        elif isinstance(tag_names, (list, tuple, set)):
            target_tags = {t.lower() for t in tag_names}
        else:
            target_tags = set()

        candidates = [e for e in self.elements if (not target_tags or e.name in target_tags)]
        check_attrs = dict(attrs) if attrs and isinstance(attrs, dict) else {}
        check_attrs.update(kwargs)

        type_check = check_attrs.get("type")
        rel_check = check_attrs.get("rel")
        style_check = check_attrs.get("style")
        href_req = check_attrs.get("href")

        results = []
        for c in candidates:
            keep = True
            if href_req is True and "href" not in c.attrs:
                keep = False
            if type_check:
                val = c.get("type")
                if callable(type_check) and not type_check(val):
                    keep = False
                elif isinstance(type_check, str) and val != type_check:
                    keep = False
            if rel_check:
                val = c.get("rel")
                if callable(rel_check) and not rel_check(val):
                    keep = False
                elif isinstance(rel_check, str) and val != rel_check:
                    keep = False
            if style_check:
                val = c.get("style")
                if callable(style_check) and not style_check(val):
                    keep = False
            if keep:
                results.append(c)

        return results

    def find(self, tag_name: str, attrs: Optional[Dict[str, Any]] = None, **kwargs: Any) -> Optional[_SimpleElement]:
        matches = self.find_all(tag_name, attrs=attrs, **kwargs)
        return matches[0] if matches else None

    def get_text(self, separator: str = " ", strip: bool = True) -> str:
        text = separator.join(self.text_parts)
        return text.strip() if strip else text


# Prominent brands frequently targeted by credential harvesting kits
TARGET_BRANDS = [
    "paypal", "microsoft", "google", "apple", "netflix", "amazon",
    "facebook", "instagram", "chase", "wellsfargo", "bankofamerica"
]


def get_base_domain(url: str) -> str:
    """Extracts base registered domain from URL."""
    if tldextract:
        ext = tldextract.extract(url)
        return (ext.registered_domain or "").lower()
    parsed = urllib.parse.urlparse(url if url.startswith(("http://", "https://")) else "http://" + url)
    parts = (parsed.hostname or "").split(".")
    return ".".join(parts[-2:]).lower() if len(parts) >= 2 else (parsed.hostname or "").lower()


def extract_content_features(
    html: Optional[str],
    url: str,
    final_url: Optional[str] = None,
    redirect_count: int = 0,
) -> Dict[str, Any]:
    """
    Extracts structural DOM and script pattern features from HTML source.

    Args:
        html: Raw HTML string (or None if fetch failed).
        url: Original target URL.
        final_url: Final destination URL after redirects.
        redirect_count: Number of HTTP redirects followed.

    Returns:
        Dictionary of computed features prefixed with 'cnt_'.
    """
    features: Dict[str, Any] = {
        "cnt_form_count": 0,
        "cnt_password_input_count": 0,
        "cnt_external_form_action_ratio": 0.0,
        "cnt_empty_or_hash_form_actions": 0,
        "cnt_iframe_count": 0,
        "cnt_external_link_ratio": 0.0,
        "cnt_null_or_empty_link_ratio": 0.0,
        "cnt_external_resource_ratio": 0.0,
        "cnt_favicon_external": 0,
        "cnt_hidden_element_count": 0,
        "cnt_right_click_disabled": 0,
        "cnt_mouseover_tricks": 0,
        "cnt_popup_script_count": 0,
        "cnt_js_obfuscation_flag": 0,
        "cnt_title_host_mismatch": 0,
        "cnt_page_text_length": 0,
        "cnt_redirect_count": redirect_count,
        "cnt_final_domain_changed": 0,
    }

    if not html:
        return features

    # Redirect domain mismatch
    initial_base = get_base_domain(url)
    if final_url:
        final_base = get_base_domain(final_url)
        features["cnt_final_domain_changed"] = 1 if (final_base and final_base != initial_base) else 0

    if BeautifulSoup:
        try:
            soup = BeautifulSoup(html, "html.parser")
        except Exception:
            soup = _SimpleSoupFallback(html)
    else:
        soup = _SimpleSoupFallback(html)

    # 1. Forms & Password Inputs
    forms = soup.find_all("form")
    features["cnt_form_count"] = len(forms)

    passwords = soup.find_all("input", {"type": lambda t: t and t.lower() == "password"})
    features["cnt_password_input_count"] = len(passwords)

    external_form_actions = 0
    empty_actions = 0
    for form in forms:
        action = (form.get("action") or "").strip().lower()
        if action in ("", "#", "about:blank"):
            empty_actions += 1
        elif action.startswith("http"):
            form_domain = get_base_domain(action)
            if form_domain and form_domain != initial_base:
                external_form_actions += 1

    features["cnt_empty_or_hash_form_actions"] = empty_actions
    features["cnt_external_form_action_ratio"] = round(
        external_form_actions / max(len(forms), 1), 4
    )

    # 2. Iframes
    features["cnt_iframe_count"] = len(soup.find_all("iframe"))

    # 3. Hyperlinks (Anchor tags)
    anchors = soup.find_all("a", href=True)
    total_anchors = len(anchors)
    external_anchors = 0
    null_anchors = 0

    for a in anchors:
        href = a["href"].strip().lower()
        if href in ("", "#", "javascript:void(0)", "javascript:void(0);"):
            null_anchors += 1
        elif href.startswith("http"):
            link_domain = get_base_domain(href)
            if link_domain and link_domain != initial_base:
                external_anchors += 1

    features["cnt_external_link_ratio"] = round(external_anchors / max(total_anchors, 1), 4)
    features["cnt_null_or_empty_link_ratio"] = round(null_anchors / max(total_anchors, 1), 4)

    # 4. External Resources (img, script, stylesheet)
    resources = []
    for tag in soup.find_all(["img", "script"]):
        src = tag.get("src", "")
        if src:
            resources.append(src.strip().lower())
    for link in soup.find_all("link", rel=lambda r: r and "stylesheet" in str(r).lower()):
        href = link.get("href", "")
        if href:
            resources.append(href.strip().lower())

    external_res_count = 0
    for r in resources:
        if r.startswith("http"):
            res_domain = get_base_domain(r)
            if res_domain and res_domain != initial_base:
                external_res_count += 1

    features["cnt_external_resource_ratio"] = round(
        external_res_count / max(len(resources), 1), 4
    )

    # 5. External Favicon
    favicon_tags = soup.find_all("link", rel=lambda r: r and any(icon in str(r).lower() for icon in ["icon", "shortcut"]))
    for fav in favicon_tags:
        fav_href = (fav.get("href") or "").strip().lower()
        if fav_href.startswith("http"):
            fav_domain = get_base_domain(fav_href)
            if fav_domain and fav_domain != initial_base:
                features["cnt_favicon_external"] = 1
                break

    # 6. Hidden elements
    hidden_inputs = soup.find_all("input", {"type": lambda t: t and t.lower() == "hidden"})
    hidden_styles = soup.find_all(style=lambda s: s and ("display:none" in s.lower() or "visibility:hidden" in s.lower()))
    features["cnt_hidden_element_count"] = len(hidden_inputs) + len(hidden_styles)

    # 7. JavaScript behavioral markers
    raw_html_lower = html.lower()

    # Right click disabled
    if "oncontextmenu=\"return false\"" in raw_html_lower or "event.button==2" in raw_html_lower or "contextmenu" in raw_html_lower:
        features["cnt_right_click_disabled"] = 1

    # Mouseover tricks
    if "window.status" in raw_html_lower or "onmouseover=" in raw_html_lower:
        features["cnt_mouseover_tricks"] = 1

    # Popup scripts
    features["cnt_popup_script_count"] = (
        raw_html_lower.count("window.open") + raw_html_lower.count("alert(") + raw_html_lower.count("prompt(")
    )

    # JS Obfuscation indicators
    obfuscation_patterns = [
        r"eval\s*\(",
        r"unescape\s*\(",
        r"atob\s*\(",
        r"string\.fromcharcode",
        r"\\x[0-9a-f]{2}\\x[0-9a-f]{2}\\x[0-9a-f]{2}",  # Hex string runs
    ]
    if any(re.search(p, raw_html_lower) for p in obfuscation_patterns):
        features["cnt_js_obfuscation_flag"] = 1

    # 8. Title / Brand Mismatch
    title_tag = soup.find("title")
    title_text = title_tag.get_text().strip().lower() if title_tag else ""
    for brand in TARGET_BRANDS:
        if brand in title_text and brand not in initial_base:
            features["cnt_title_host_mismatch"] = 1
            break

    # 9. Page Text Length
    text_content = soup.get_text(separator=" ", strip=True)
    features["cnt_page_text_length"] = len(text_content)

    return features
