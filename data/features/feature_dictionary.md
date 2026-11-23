# Feature Dictionary

This document details every feature extracted by the multi-source fusion pipeline across the four orthogonal modalities: URL lexical (`url_`), Domain/WHOIS (`dom_`), SSL/TLS security (`ssl_`), and HTML DOM content (`cnt_`).

---

## Complete Feature Matrix

| Feature Name | Group | Type | Description | Computation Method | Can be None (Y/N) |
|:---|:---:|:---:|:---|:---|:---:|
| `url_length` | `url` | Integer | Total character length of URL string | `len(url)` | N |
| `url_host_length` | `url` | Integer | Character length of fully qualified hostname | `len(hostname)` | N |
| `url_path_length` | `url` | Integer | Character length of URL path component | `len(path)` | N |
| `url_query_length` | `url` | Integer | Character length of URL query parameter string | `len(query)` | N |
| `url_count_dots` | `url` | Integer | Frequency of '.' character | `url.count('.')` | N |
| `url_count_hyphens` | `url` | Integer | Frequency of '-' character | `url.count('-')` | N |
| `url_count_underscores` | `url` | Integer | Frequency of '_' character | `url.count('_')` | N |
| `url_count_at` | `url` | Integer | Frequency of '@' character (auth spoofing) | `url.count('@')` | N |
| `url_count_digits` | `url` | Integer | Total count of numerical digits in URL | `sum(c.isdigit() for c in url)` | N |
| `url_count_special_chars` | `url` | Integer | Count of non-alphanumeric, non-delimiter symbols | Count of symbols outside alphanumeric, dot, and slash | N |
| `url_digit_ratio` | `url` | Float | Ratio of digits to total URL length | `count_digits / url_length` | N |
| `url_has_ip_host` | `url` | Binary (0/1) | Flag indicating IP address used as hostname | Regex matching IPv4 (`\d{1,3}\...`) or IPv6 | N |
| `url_subdomain_count` | `url` | Integer | Count of subdomains preceding apex domain | Count of sub-tokens extracted via `tldextract` | N |
| `url_tld` | `url` | String | Public Top-Level Domain suffix | `tldextract.suffix` (e.g., 'com', 'org', 'xyz') | N |
| `url_is_suspicious_tld` | `url` | Binary (0/1) | Flag indicating high-abuse / disposable TLD | Membership check in `SUSPICIOUS_TLDS` set | N |
| `url_is_shortener` | `url` | Binary (0/1) | Flag indicating known URL redirection shortener | Host/domain membership check in `URL_SHORTENERS` | N |
| `url_host_entropy` | `url` | Float | Shannon entropy of hostname string | $-\sum p \log_2(p)$ over unique hostname characters | N |
| `url_path_entropy` | `url` | Float | Shannon entropy of path string | $-\sum p \log_2(p)$ over unique path characters | N |
| `url_token_login` | `url` | Binary (0/1) | Presence of substring 'login' | Case-insensitive substring search | N |
| `url_token_secure` | `url` | Binary (0/1) | Presence of substring 'secure' | Case-insensitive substring search | N |
| `url_token_verify` | `url` | Binary (0/1) | Presence of substring 'verify' | Case-insensitive substring search | N |
| `url_token_account` | `url` | Binary (0/1) | Presence of substring 'account' | Case-insensitive substring search | N |
| `url_token_update` | `url` | Binary (0/1) | Presence of substring 'update' | Case-insensitive substring search | N |
| `url_token_bank` | `url` | Binary (0/1) | Presence of substring 'bank' | Case-insensitive substring search | N |
| `url_suspicious_token_count` | `url` | Integer | Total count of credential keywords present | Sum of hits across `SUSPICIOUS_TOKENS` list | N |
| `url_is_punycode_idn` | `url` | Binary (0/1) | Flag indicating Punycode/IDN homograph attack | Presence of 'xn--' prefix in hostname | N |
| `url_has_explicit_port` | `url` | Binary (0/1) | Non-standard explicit port in netloc | Non-standard port number check (!= 80, 443) | N |
| `url_double_slash_in_path` | `url` | Binary (0/1) | Presence of redirection indicator '//' in path | Substring check in path | N |
| `url_https_in_host` | `url` | Binary (0/1) | Substring 'https' misleadingly placed in host | Substring search within hostname | N |
| `dom_domain_age_days` | `dom` | Integer | Lifetime of domain in days since creation | Days elapsed between WHOIS creation date and today | Y |
| `dom_registration_length_days` | `dom` | Integer | Total contracted registration period in days | Days elapsed between expiration date and creation date | Y |
| `dom_days_to_expiry` | `dom` | Integer | Days remaining until domain registration expires | Days elapsed between today and WHOIS expiration date | Y |
| `dom_registrar_present` | `dom` | Binary (0/1) | Flag indicating verified registrar present | Non-empty WHOIS registrar field without privacy redaction | N |
| `dom_dns_a_count` | `dom` | Integer | Number of DNS A (IPv4) resolution records | Count of resolved DNS A answers via `dnspython` | N |
| `dom_dns_mx_count` | `dom` | Integer | Number of DNS MX (Mail Exchange) records | Count of resolved DNS MX answers via `dnspython` | N |
| `dom_dns_ns_count` | `dom` | Integer | Number of Authoritative DNS Name Server records | Count of resolved DNS NS answers via `dnspython` | N |
| `dom_dns_ttl` | `dom` | Integer | Time-To-Live of DNS A record in seconds | Minimum TTL parsed from DNS resource record set | Y |
| `dom_whois_missing` | `dom` | Binary (0/1) | Indicator of failed, blocked, or missing WHOIS | Set to 1 if WHOIS query times out, fails, or is redacted | N |
| `ssl_https_used` | `ssl` | Binary (0/1) | Flag indicating HTTPS protocol scheme | `parsed.scheme == 'https'` | N |
| `ssl_cert_valid` | `ssl` | Binary (0/1) | Flag indicating verified, unexpired SSL certificate | Peer certificate validation via Python `ssl` context | Y |
| `ssl_issuer_org` | `ssl` | String | Organization name of certificate authority | Parsed from peer certificate issuer common/org name | N |
| `ssl_validity_period_days` | `ssl` | Integer | Certificate lifetime span in days | Days between certificate `notBefore` and `notAfter` | Y |
| `ssl_days_since_issued` | `ssl` | Integer | Days elapsed since certificate was issued | Days elapsed between certificate `notBefore` and today | Y |
| `ssl_hostname_matches` | `ssl` | Binary (0/1) | Flag verifying certificate matches hostname | Subject Common Name or Subject Alternative Name check | N |
| `ssl_is_self_signed` | `ssl` | Binary (0/1) | Flag indicating self-signed certificate | Issuer organization equals Subject organization | N |
| `ssl_fetch_failed` | `ssl` | Binary (0/1) | Indicator of SSL handshake / socket error | Socket timeout or connection failure on port 443 | N |
| `cnt_form_count` | `cnt` | Integer | Total count of HTML `<form>` tags | `len(soup.find_all('form'))` | N |
| `cnt_password_input_count` | `cnt` | Integer | Total count of password input fields | `soup.find_all('input', {'type': 'password'})` | N |
| `cnt_external_form_action_ratio` | `cnt` | Float | Ratio of forms pointing to external domain | Count of external form actions / total forms | N |
| `cnt_empty_or_hash_form_actions` | `cnt` | Integer | Count of form actions that are empty or '#' | Form action matching '', '#', or 'about:blank' | N |
| `cnt_iframe_count` | `cnt` | Integer | Total count of `<iframe>` tags | `len(soup.find_all('iframe'))` | N |
| `cnt_external_link_ratio` | `cnt` | Float | Ratio of hyperlinks pointing to external domains | External anchor links / total anchor links | N |
| `cnt_null_or_empty_link_ratio` | `cnt` | Float | Ratio of dummy hyperlinks ('#', 'javascript:') | Dummy anchor links / total anchor links | N |
| `cnt_external_resource_ratio` | `cnt` | Float | Ratio of external images, scripts, stylesheets | External resource tags / total media resource tags | N |
| `cnt_favicon_external` | `cnt` | Binary (0/1) | Flag indicating favicon loaded from external domain | Link rel='icon' domain != page base domain | N |
| `cnt_hidden_element_count` | `cnt` | Integer | Count of hidden inputs and hidden styling tags | Sum of hidden inputs and `display:none` styles | N |
| `cnt_right_click_disabled` | `cnt` | Binary (0/1) | Detection of disabled right-click context menu | Detection of `oncontextmenu` or mouse blocking | N |
| `cnt_mouseover_tricks` | `cnt` | Binary (0/1) | Detection of misleading `window.status` manipulation | Search for `window.status` or mouseover handlers | N |
| `cnt_popup_script_count` | `cnt` | Integer | Count of modal dialog / pop-up invocations | Frequency of `window.open`, `alert(`, `prompt(` | N |
| `cnt_js_obfuscation_flag` | `cnt` | Binary (0/1) | Indicator of JavaScript eval/hex obfuscation | Detection of `eval(`, `unescape(`, `atob(`, hex runs | N |
| `cnt_title_host_mismatch` | `cnt` | Binary (0/1) | Flag indicating page title targets a brand not in domain | Brand in `<title>` does not match base domain | N |
| `cnt_page_text_length` | `cnt` | Integer | Total character length of visible body text | `len(soup.get_text())` | N |
| `cnt_redirect_count` | `cnt` | Integer | Total number of HTTP redirects followed | Length of redirect history in response object | N |
| `cnt_final_domain_changed` | `cnt` | Binary (0/1) | Flag indicating landed domain differs from initial | Final response URL apex domain != start domain | N |
| `fetch_failed` | `meta` | Binary (0/1) | Overall network fetch status (dead site vs alive) | 1 if socket/HTTP request failed, 0 if 200 OK | N |
| `fail_reason` | `meta` | String | Categorical error reason for fetch failure | Descriptive status (e.g. TIMEOUT, SSRF_BLOCKED, SUCCESS) | N |
| `extraction_time_ms` | `meta` | Float | Total wall-clock extraction duration in ms | End-to-end timing per sample | N |
