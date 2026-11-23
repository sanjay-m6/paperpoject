# Data Sources, Formats, and License Terms

This document provides verified technical documentation, ingestion endpoints, data schemas, update cadences, and legal usage terms for all datasets utilized in this research.

---

## 1. PhishTank
- **Primary Provider:** Cisco Talos Intelligence Group (formerly OpenDNS)
- **Download Endpoint:** `http://data.phishtank.com/data/online-valid.csv` (also `.json`, `.csv.gz`)
- **Format:** CSV / JSON
- **Fields:**
  - `phish_id` (integer): Unique record identifier
  - `url` (string): The reported phishing URL
  - `phish_detail_url` (string): Web link to PhishTank verification page
  - `submission_time` (ISO 8601 string): Exact timestamp when URL was submitted
  - `verified` (string, 'yes'/'no'): Verification state
  - `verification_time` (ISO 8601 string): Exact timestamp of human/community verification
  - `online` (string, 'yes'/'no'): Live operational status at check
  - `target` (string): Targeted brand or institution (e.g., PayPal, Microsoft)
- **Update Frequency:** Hourly
- **License / Terms of Use:**
  - Subject to Cisco / OpenDNS Developer Terms of Use.
  - Granted for non-commercial security research, academic studies, and threat intelligence.
  - Commercial resale or redistribution is restricted.
- **Rate Limits & API Constraints:**
  - **New Developer Registration:** Closed as of 2024.
  - **Without Application Key:** Access is strictly rate-limited (a few manual requests per day).
  - **Required Headers:** PhishTank enforces a descriptive `User-Agent` HTTP header identifying the application (e.g., `PhishResearchBot/1.0`). Generic or absent User-Agents trigger HTTP 509 Bandwidth Exceeded or HTTP 403 Forbidden.

---

## 2. OpenPhish (Community Feed)
- **Primary Provider:** OpenPhish Inc.
- **Download Endpoint:** `https://openphish.com/feed.txt`
- **Format:** Plain text (single URL per line, UTF-8)
- **Fields:** Raw URL string only. Submission timestamps are omitted in the free tier and are assigned at ingestion (`collected_at`).
- **Update Frequency:** Every 12 hours (community free tier).
- **License / Terms of Use:**
  - Strictly limited to non-commercial, personal, or academic evaluation.
  - Commercial redistribution or embedding into commercial appliances requires an OpenPhish Premium license.
- **Rate Limits:** Polling must not exceed the 12-hour refresh cycle (maximum 1–2 requests per day).

---

## 3. Phishing.Database (Backup Feed)
- **Primary Provider:** Phishing-Database (Open-Source Threat Intelligence Community)
- **Repository:** `https://github.com/Phishing-Database/Phishing.Database`
- **Download Endpoint:** `https://raw.githubusercontent.com/Phishing-Database/Phishing.Database/master/phishing-links-ACTIVE.txt`
- **Format:** Plain text (newline-delimited active phishing URLs)
- **Fields:** Raw URL string
- **Update Frequency:** Continuously updated (every 2–6 hours via automated GitHub Actions)
- **License / Terms of Use:** Open source threat intelligence under MIT License.
- **Rate Limits:** Governed by GitHub raw content delivery CDN rate limits.

---

## 4. Tranco Top Sites (Legitimate Baseline)
- **Primary Provider:** Tranco Research Consortium (P. Le Pochat et al., NDSS 2019)
- **Download Endpoint:**
  - Standard Latest: `https://tranco-list.eu/top-1m.csv.zip`
  - Permanent Dated Snapshots: `https://tranco-list.eu/api/lists/date/{YYYY-MM-DD}` (e.g., `https://tranco-list.eu/download/{list_id}/1000000`)
- **Format:** ZIP containing CSV (`rank,domain`)
- **Fields:**
  - `rank` (integer): Hardened consensus ranking (1 to 1,000,000)
  - `domain` (string): Apex registered domain (e.g., `google.com`)
- **Update Frequency:** Daily at 00:00 UTC
- **License / Terms of Use:**
  - Aggregates underlying data providers (Cloudflare Radar, Chrome UX Report, Majestic) under Creative Commons licenses (CC BY 3.0, CC BY-SA 4.0, CC BY-NC 4.0).
  - Open for academic, educational, and benchmarking purposes with academic citation.
- **Rate Limits:** Approximately 1 request per second for REST API endpoints.

---

## 5. Summary Matrix & Unconfirmed Fields

| Source | Default Format | Has Timestamp | Update Cadence | Rate Limit | Verified License |
|:---|:---|:---:|:---:|:---:|:---:|
| **PhishTank** | CSV | Yes (`submission_time`) | Hourly | Strict (few/day without key) | Cisco Non-commercial TOS |
| **OpenPhish** | Plain Text | No (`collected_at` assigned) | 12 hours | Max 2 req/day | Non-commercial evaluation |
| **Phishing.Database** | Plain Text | No (`collected_at` assigned) | 2–6 hours | GitHub CDN standard | MIT License |
| **Tranco** | ZIP / CSV | Yes (Date of List ID) | Daily | 1 req/sec API | CC BY / CC BY-NC |
