"""
Data collection pipeline for Phishing Website Detection Framework.

Downloads active phishing feeds from PhishTank, OpenPhish, and Phishing.Database,
and legitimate domains from Tranco. Does NOT visit or render any URL.
"""

import os
import csv
import io
import time
import zipfile
import urllib.request
import urllib.error
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Dict, Any, Optional

from src.config import (
    RAW_DATA_DIR, SEED, HTTP_TIMEOUT_SECONDS, USER_AGENT
)
from src.logger import get_logger

logger = get_logger("CollectData", log_file_name="collect_data.log")

# Ingestion Source URLs
PHISHTANK_URL: str = "http://data.phishtank.com/data/online-valid.csv"
OPENPHISH_URL: str = "https://openphish.com/feed.txt"
PHISHING_DB_URL: str = (
    "https://raw.githubusercontent.com/Phishing-Database/Phishing.Database/"
    "master/phishing-links-ACTIVE.txt"
)
TRANCO_TOP_1M_URL: str = "https://tranco-list.eu/top-1m.csv.zip"

# Sample deep path suffixes for legitimate sites to prevent "homepage = legit" bias
LEGITIMATE_PATH_TEMPLATES: List[str] = [
    "/about", "/contact", "/privacy", "/terms", "/help", "/faq",
    "/services", "/products", "/login", "/security", "/blog", "/support"
]


def fetch_with_retry(
    url: str,
    max_retries: int = 3,
    backoff_factor: float = 2.0,
    timeout: float = 30.0,
) -> bytes:
    """
    Downloads content from a URL with exponential backoff and timeout.
    Does NOT follow unsafe links or execute scripts.

    Args:
        url: Target download URL.
        max_retries: Maximum download attempts.
        backoff_factor: Multiplier for backoff interval.
        timeout: Network socket timeout in seconds.

    Returns:
        Raw bytes of the response body.
    """
    headers = {"User-Agent": USER_AGENT}
    req = urllib.request.Request(url, headers=headers)

    for attempt in range(1, max_retries + 1):
        try:
            logger.info(f"Downloading {url} (Attempt {attempt}/{max_retries})...")
            with urllib.request.urlopen(req, timeout=timeout) as response:
                return response.read()
        except urllib.error.HTTPError as e:
            logger.warning(f"HTTP error {e.code} on {url}: {e.reason}")
            if e.code in [403, 429, 509]:
                # Rate limited or bandwidth exceeded
                logger.error(f"Rate limited or forbidden by {url}: HTTP {e.code}")
                raise
        except Exception as e:
            logger.warning(f"Error fetching {url}: {e}")
            if attempt == max_retries:
                raise
            sleep_time = backoff_factor ** attempt
            time.sleep(sleep_time)

    raise RuntimeError(f"Failed to fetch {url} after {max_retries} retries.")


def collect_phishtank(download_date: str) -> List[Dict[str, Any]]:
    """
    Downloads and parses the active PhishTank CSV feed.
    """
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    raw_path = RAW_DATA_DIR / f"phishtank_{download_date}.csv"

    if raw_path.exists():
        logger.info(f"Loading cached PhishTank data from {raw_path}")
        content = raw_path.read_bytes()
    else:
        try:
            content = fetch_with_retry(PHISHTANK_URL, max_retries=2, timeout=20.0)
            raw_path.write_bytes(content)
            logger.info(f"Saved raw PhishTank data to {raw_path}")
        except Exception as e:
            logger.error(f"Could not download live PhishTank data: {e}")
            return []

    records: List[Dict[str, Any]] = []
    collected_at = datetime.now(timezone.utc).isoformat()

    try:
        reader = csv.DictReader(io.StringIO(content.decode("utf-8", errors="ignore")))
        for row in reader:
            url = row.get("url", "").strip()
            if not url:
                continue
            first_seen = row.get("submission_time", "") or row.get("verification_time", "") or collected_at
            records.append({
                "url": url,
                "label": 1,
                "source": "phishtank",
                "first_seen": first_seen,
                "collected_at": collected_at,
            })
    except Exception as e:
        logger.error(f"Error parsing PhishTank CSV: {e}")

    logger.info(f"Parsed {len(records)} records from PhishTank.")
    return records


def collect_openphish(download_date: str) -> List[Dict[str, Any]]:
    """
    Downloads and parses the OpenPhish community feed.
    """
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    raw_path = RAW_DATA_DIR / f"openphish_{download_date}.txt"

    if raw_path.exists():
        logger.info(f"Loading cached OpenPhish data from {raw_path}")
        text = raw_path.read_text(encoding="utf-8", errors="ignore")
    else:
        try:
            content = fetch_with_retry(OPENPHISH_URL, max_retries=2, timeout=15.0)
            raw_path.write_bytes(content)
            logger.info(f"Saved raw OpenPhish data to {raw_path}")
            text = content.decode("utf-8", errors="ignore")
        except Exception as e:
            logger.error(f"Could not download live OpenPhish data: {e}")
            return []

    records: List[Dict[str, Any]] = []
    collected_at = datetime.now(timezone.utc).isoformat()

    for line in text.splitlines():
        url = line.strip()
        if url and url.startswith(("http://", "https://")):
            records.append({
                "url": url,
                "label": 1,
                "source": "openphish",
                "first_seen": collected_at,  # Community feed does not provide timestamp
                "collected_at": collected_at,
            })

    logger.info(f"Parsed {len(records)} records from OpenPhish.")
    return records


def collect_phishing_database(download_date: str) -> List[Dict[str, Any]]:
    """
    Downloads and parses the Phishing.Database active links feed as a backup.
    """
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    raw_path = RAW_DATA_DIR / f"phishing_database_{download_date}.txt"

    if raw_path.exists():
        logger.info(f"Loading cached Phishing.Database from {raw_path}")
        text = raw_path.read_text(encoding="utf-8", errors="ignore")
    else:
        try:
            content = fetch_with_retry(PHISHING_DB_URL, max_retries=2, timeout=20.0)
            raw_path.write_bytes(content)
            logger.info(f"Saved raw Phishing.Database to {raw_path}")
            text = content.decode("utf-8", errors="ignore")
        except Exception as e:
            logger.error(f"Could not download Phishing.Database: {e}")
            return []

    records: List[Dict[str, Any]] = []
    collected_at = datetime.now(timezone.utc).isoformat()

    for line in text.splitlines():
        url = line.strip()
        if url and url.startswith(("http://", "https://")):
            records.append({
                "url": url,
                "label": 1,
                "source": "phishing_database",
                "first_seen": collected_at,
                "collected_at": collected_at,
            })

    logger.info(f"Parsed {len(records)} records from Phishing.Database.")
    return records


def collect_tranco(download_date: str, top_n: int = 50000) -> List[Dict[str, Any]]:
    """
    Downloads the Tranco Top 1M list, extracts the top N legitimate domains,
    and constructs both root URLs and internal path URLs.
    """
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    raw_path = RAW_DATA_DIR / f"tranco_{download_date}.zip"

    if raw_path.exists():
        logger.info(f"Loading cached Tranco ZIP from {raw_path}")
        zip_bytes = raw_path.read_bytes()
    else:
        try:
            zip_bytes = fetch_with_retry(TRANCO_TOP_1M_URL, max_retries=3, timeout=30.0)
            raw_path.write_bytes(zip_bytes)
            logger.info(f"Saved raw Tranco ZIP to {raw_path}")
        except Exception as e:
            logger.error(f"Could not download live Tranco Top 1M: {e}")
            return []

    records: List[Dict[str, Any]] = []
    collected_at = datetime.now(timezone.utc).isoformat()
    tranco_list_date = download_date  # Format: YYYY-MM-DD

    try:
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as z:
            csv_filename = z.namelist()[0]
            with z.open(csv_filename) as f:
                reader = csv.reader(io.TextIOWrapper(f, encoding="utf-8"))
                for idx, row in enumerate(reader):
                    if idx >= top_n:
                        break
                    if len(row) < 2:
                        continue
                    domain = row[1].strip()
                    if not domain:
                        continue

                    # Construct root URL
                    root_url = f"https://{domain}"
                    records.append({
                        "url": root_url,
                        "label": 0,
                        "source": "tranco",
                        "first_seen": tranco_list_date,
                        "collected_at": collected_at,
                    })

                    # Construct deeper path for 35% of domains to mitigate "homepage = legit" bias
                    if idx % 3 == 0:
                        path_suffix = LEGITIMATE_PATH_TEMPLATES[idx % len(LEGITIMATE_PATH_TEMPLATES)]
                        deep_url = f"https://{domain}{path_suffix}"
                        records.append({
                            "url": deep_url,
                            "label": 0,
                            "source": "tranco",
                            "first_seen": tranco_list_date,
                            "collected_at": collected_at,
                        })
    except Exception as e:
        logger.error(f"Error parsing Tranco ZIP archive: {e}")

    logger.info(f"Collected {len(records)} legitimate URLs from Tranco Top {top_n}.")
    return records


def run_collection(top_n_tranco: int = 50000) -> Path:
    """
    Executes full collection across all sources and writes raw combined CSV.
    """
    download_date = datetime.now(timezone.utc).strftime("%Y%m%d")
    logger.info(f"Initiating dataset collection for date {download_date}...")

    all_records: List[Dict[str, Any]] = []

    # 1. Phishing feeds
    all_records.extend(collect_phishtank(download_date))
    all_records.extend(collect_openphish(download_date))
    all_records.extend(collect_phishing_database(download_date))

    # 2. Legitimate feed
    all_records.extend(collect_tranco(download_date, top_n=top_n_tranco))

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    output_path = RAW_DATA_DIR / f"raw_combined_{download_date}.csv"

    headers = ["url", "label", "source", "first_seen", "collected_at"]
    with open(output_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerows(all_records)

    logger.info(f"Saved {len(all_records)} raw records to {output_path}")
    return output_path


if __name__ == "__main__":
    run_collection(top_n_tranco=1000)
