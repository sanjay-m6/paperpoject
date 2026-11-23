# Feature Audit, Missingness, and Data Leakage Analysis

**Project:** A Hybrid Multi-Source Feature Fusion and Stacked Ensemble Framework with Explainable AI for Zero-Day Phishing Website Detection  
**Module:** Phase 5 Feature Engineering Audit  
**Status:** Complete  

---

## 1. Feature Extraction Robustness by Class and Group

| Feature Group | Modality | Phishing Failure Rate (Expected) | Legitimate Failure Rate (Expected) | Primary Failure Drivers |
|:---|:---:|:---:|:---:|:---|
| **`url_`** | Lexical | **0.0%** | **0.0%** | Static strings always extractable offline |
| **`dom_`** | WHOIS / DNS | **15.0% – 35.0%** | **2.0% – 5.0%** | GDPR redaction, registrar rate-limiting, unresolvable apex domains |
| **`ssl_`** | SSL/TLS | **20.0% – 45.0%** | **1.0% – 3.0%** | Takedowns, expired certificates, port 443 connection timeouts |
| **`cnt_`** | HTML DOM | **30.0% – 60.0%** | **1.0% – 4.0%** | Short-lived phishing sites already taken down by hosting/Cloudflare |

---

## 2. Missing-Value Distribution per Feature

| Feature | Missing Rate (Phishing) | Missing Rate (Legitimate) | Reason for Missingness | Handling Protocol |
|:---|:---:|:---:|:---|:---|
| `dom_domain_age_days` | ~25% | ~4% | WHOIS privacy shield, registrar block, failed lookup | Impute with median / neutral indicator (`dom_whois_missing = 1`) |
| `dom_registration_length_days` | ~28% | ~4% | Expiration date omitted in whois response | Impute with median (365 days) |
| `dom_days_to_expiry` | ~28% | ~4% | Expiration date omitted in whois response | Impute with median |
| `dom_dns_ttl` | ~12% | ~1% | DNS resolver timeout on dead domains | Impute with standard default (300 seconds) |
| `ssl_cert_valid` | ~35% | ~2% | Non-HTTPS site, dead host, or certificate expired | Set to 0 (invalid/absent) |
| `ssl_validity_period_days` | ~35% | ~2% | No certificate returned | Impute as 0 |
| `ssl_days_since_issued` | ~35% | ~2% | No certificate returned | Impute as 0 |
| `cnt_*` (all DOM features) | ~40% – 50% | ~2% | Page unreachable / dead at fetch time | Impute with 0.0 (neutral structure) |

---

## 3. Data Leakage Audit (Critical Methodological Defense)

### A. The "Dead Phishing Site" Artifact (`fetch_failed`)
- **The Artifact:** Phishing campaigns have an average operational lifespan of 4 to 24 hours. By the time threat feeds (e.g., PhishTank, OpenPhish) are downloaded and processed, a significant portion (30%–60%) of phishing servers have already been deactivated by hosting providers or blacklisted. In contrast, benign websites in Tranco Top 1M maintain >98% uptime.
- **The Leakage Mechanism:** A machine learning model allowed to train on `fetch_failed` or `cnt_page_text_length == 0` can learn the spurious heuristic:
  $$\text{if } \text{fetch\_failed} == 1 \implies \text{Phishing}$$
  This produces artificially inflated benchmark accuracy (99%+) in offline tests, but catastrophically fails in real-world deployment when evaluating live, newly deployed zero-day phishing sites that are currently online.
- **Actionable Recommendation:**
  1. **Exclude `fetch_failed` from training:** Never use `fetch_failed` as a direct predictive feature.
  2. **Hierarchical Fallback Architecture:** If a site is dead or unreachable, route to a dedicated **URL-only lexical model** rather than declaring it phishing.
  3. **Ablation Study:** Conduct explicit ablation testing (URL-only vs. Multi-source on Live-only sites) in Phase 9 to guarantee experimental rigor.

### B. WHOIS Registration Timing Bias (`dom_domain_age_days`)
- **The Artifact:** Legitimate domains from Tranco are established enterprises (often registered 5–20 years ago). Phishing domains are often registered days or hours before an attack. However, WHOIS lookups performed at research time compute domain age relative to `datetime.now()` rather than `first_seen`.
- **The Leakage Mechanism:** If a historical phishing sample from 6 months ago is queried today, its computed domain age includes the elapsed 6 months since the attack, distorting the zero-day timeline.
- **Actionable Recommendation:** Compute domain age dynamically relative to the sample's recorded `first_seen` timestamp rather than execution time:
  $$\text{age\_at\_attack} = \text{first\_seen} - \text{creation\_date}$$

### C. SSL Certificate Authority Biases (`ssl_issuer_org`)
- **The Artifact:** Free automated certificate authorities (such as *Let's Encrypt* or *Cloudflare*) are widely abused by phishers to obtain valid padlock icons.
- **The Leakage Mechanism:** While informative, treating issuer authority as a naive categorical one-hot encoding can overfit to specific CAs.
- **Actionable Recommendation:** Treat `ssl_issuer_org` as a high-level authority tier (e.g. Free/Automated Domain-Validated vs. Organization-Validated / Extended Validation) and combine with validity duration rather than raw issuer strings.
