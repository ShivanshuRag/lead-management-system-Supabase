"""RSS feed monitor that extracts, enriches, and upserts discovered companies to Supabase."""

from __future__ import annotations

import argparse
import html
import json
import logging
import os
import re
import signal
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import feedparser
import requests
from dotenv import load_dotenv
from supabase import Client, create_client

DEFAULT_ENRICHMENT_API_URL = "https://company.clearbit.com/v2/companies/find"
DEFAULT_POLL_INTERVAL_SECONDS = 300
DEFAULT_REQUEST_TIMEOUT_SECONDS = 15
DEFAULT_MAX_RETRIES = 3
DEFAULT_BACKOFF_BASE_SECONDS = 1.0
RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})

_STOPWORDS = frozenset({
    "a", "an", "the", "and", "or", "but", "for", "with", "from", "into", "onto",
    "why", "how", "what", "when", "where", "who", "which", "while", "inside",
    "exclusive", "report", "breaking", "update", "opinion", "review", "analysis",
    "startup", "startups", "company", "companies", "techcrunch", "venture", "vc",
    "series", "seed", "round", "new", "here", "more", "most", "top", "best",
    "first", "last", "next", "this", "that", "these", "those", "their", "its",
    "us", "uk", "eu", "ai", "ml", "saas", "b2b", "b2c", "ipo", "ceo", "cto", "cfo",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december",
})

_LEAD_VERB_PATTERN = re.compile(
    r"(?:^|[:\-–—]\s+)([A-Z][A-Za-z0-9&.\-]*(?:\s+[A-Z][A-Za-z0-9&.\-]*){0,3})\s+"
    r"(?:raises|secures|closes|lands|bags|nabs|snags|launches|announces|unveils|"
    r"releases|acquires|buys|merges|partners|expands|wins|hits|reaches|debuts|"
    r"introduces|builds|wants|bets|is|has)\b"
)
_POSSESSIVE_PATTERN = re.compile(
    r"\b([A-Z][A-Za-z0-9&.\-]*(?:\s+[A-Z][A-Za-z0-9&.\-]*){0,2})['’]s\b"
)
_CORP_SUFFIX_PATTERN = re.compile(
    r"\b([A-Z][A-Za-z0-9&.\-]*(?:\s+[A-Z][A-Za-z0-9&.\-]*){0,3}\s+"
    r"(?:Inc\.?|LLC|Ltd\.?|Corp\.?|Corporation|Labs|Bio|Technologies|"
    r"Software|Systems|Robotics|Health|Cloud|Security|AI))\b"
)
_TARGET_ACTION_PATTERN = re.compile(
    r"\b(?:acquires|buys|backs|invests in|acquired|bought)\s+"
    r"([A-Z][A-Za-z0-9&.\-]*(?:\s+[A-Z][A-Za-z0-9&.\-]*){0,2})\b"
)
_HTML_TAG_PATTERN = re.compile(r"<[^>]+>")


@dataclass(frozen=True)
class Settings:
    """Validated runtime configuration loaded from environment variables."""

    rss_feed_url: str
    enrichment_api_key: str
    supabase_url: str
    supabase_key: str
    enrichment_api_url: str = DEFAULT_ENRICHMENT_API_URL
    poll_interval_seconds: int = DEFAULT_POLL_INTERVAL_SECONDS
    request_timeout_seconds: int = DEFAULT_REQUEST_TIMEOUT_SECONDS
    max_retries: int = DEFAULT_MAX_RETRIES
    backoff_base_seconds: float = DEFAULT_BACKOFF_BASE_SECONDS
    state_file: Path = Path("seen_articles.json")
    log_file: Path = Path("rss_pipeline.log")


@dataclass(frozen=True)
class ArticleMention:
    """A newly discovered company mention paired with its source article URL."""

    company_name: str
    article_url: str
    article_id: str


@dataclass(frozen=True)
class EnrichedCompany:
    """Enriched company payload prepared for Supabase upsert."""

    company_name: str
    domain: str
    employee_count: int | None
    industry: str | None
    article_url: str
    discovered_at: str

    def to_record(self) -> dict[str, Any]:
        """Convert to a Supabase-compatible column dictionary."""
        return {
            "company_name": self.company_name,
            "domain": self.domain,
            "employee_count": self.employee_count,
            "industry": self.industry,
            "article_url": self.article_url,
            "discovered_at": self.discovered_at,
        }


def setup_logging(log_file: Path | None = None, level: int = logging.INFO) -> logging.Logger:
    """Configure and return the pipeline logger."""
    logger = logging.getLogger("rss_enrichment_pipeline")
    logger.setLevel(level)
    logger.propagate = False

    if logger.handlers:
        return logger

    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def load_settings(env_path: Path | None = None) -> Settings:
    """Load and validate configuration from .env and environment variables."""
    resolved_env = env_path or (Path(__file__).resolve().parent / ".env")
    if resolved_env.exists():
        load_dotenv(dotenv_path=resolved_env, override=False)
    else:
        load_dotenv(override=False)

    required_keys = ("RSS_FEED_URL", "ENRICHMENT_API_KEY", "SUPABASE_URL", "SUPABASE_KEY")
    values: dict[str, str] = {}
    missing: list[str] = []

    for key in required_keys:
        raw = os.getenv(key, "").strip()
        if not raw:
            missing.append(key)
        else:
            values[key] = raw

    if missing:
        raise ValueError(f"Missing required environment variable(s): {', '.join(missing)}")

    base_dir = Path(__file__).resolve().parent
    return Settings(
        rss_feed_url=values["RSS_FEED_URL"],
        enrichment_api_key=values["ENRICHMENT_API_KEY"],
        supabase_url=values["SUPABASE_URL"],
        supabase_key=values["SUPABASE_KEY"],
        enrichment_api_url=os.getenv("ENRICHMENT_API_URL", DEFAULT_ENRICHMENT_API_URL).strip()
        or DEFAULT_ENRICHMENT_API_URL,
        poll_interval_seconds=int(
            os.getenv("POLL_INTERVAL_SECONDS", str(DEFAULT_POLL_INTERVAL_SECONDS))
        ),
        request_timeout_seconds=int(
            os.getenv("REQUEST_TIMEOUT_SECONDS", str(DEFAULT_REQUEST_TIMEOUT_SECONDS))
        ),
        max_retries=int(os.getenv("MAX_RETRIES", str(DEFAULT_MAX_RETRIES))),
        backoff_base_seconds=float(
            os.getenv("BACKOFF_BASE_SECONDS", str(DEFAULT_BACKOFF_BASE_SECONDS))
        ),
        state_file=Path(os.getenv("STATE_FILE", str(base_dir / "seen_articles.json"))),
        log_file=Path(os.getenv("LOG_FILE", str(base_dir / "rss_pipeline.log"))),
    )


def _compute_retry_delay(
    response: requests.Response | None,
    attempt: int,
    backoff_base_seconds: float,
) -> float:
    """Calculate sleep delay using Retry-After header when present or exponential backoff."""
    if response is not None:
        retry_after = response.headers.get("Retry-After")
        if retry_after:
            try:
                parsed = float(retry_after)
                if parsed >= 0:
                    return parsed
            except ValueError:
                pass
    return backoff_base_seconds * (2 ** (attempt - 1))


def request_with_retry(
    session: requests.Session,
    method: str,
    url: str,
    *,
    max_retries: int = DEFAULT_MAX_RETRIES,
    backoff_base_seconds: float = DEFAULT_BACKOFF_BASE_SECONDS,
    timeout: int = DEFAULT_REQUEST_TIMEOUT_SECONDS,
    allow_404: bool = False,
    logger: logging.Logger | None = None,
    **kwargs: Any,
) -> requests.Response | None:
    """Execute an HTTP request with exponential backoff and 429 Retry-After support."""
    log = logger or logging.getLogger("rss_enrichment_pipeline")
    total_attempts = max(1, max_retries)

    for attempt in range(1, total_attempts + 1):
        response: requests.Response | None = None
        try:
            response = session.request(method=method, url=url, timeout=timeout, **kwargs)
            if allow_404 and response.status_code == 404:
                log.info("Resource not found (404) at %s", url)
                return None

            if response.status_code in RETRYABLE_STATUS_CODES:
                delay = _compute_retry_delay(response, attempt, backoff_base_seconds)
                if attempt < total_attempts:
                    log.warning(
                        "Retryable HTTP %s from %s (attempt %d/%d); retrying in %.2fs",
                        response.status_code,
                        url,
                        attempt,
                        total_attempts,
                        delay,
                    )
                    time.sleep(delay)
                    continue
                response.raise_for_status()

            response.raise_for_status()
            return response

        except (requests.Timeout, requests.ConnectionError) as exc:
            if attempt < total_attempts:
                delay = _compute_retry_delay(None, attempt, backoff_base_seconds)
                log.warning(
                    "Network error calling %s (attempt %d/%d): %s; retrying in %.2fs",
                    url,
                    attempt,
                    total_attempts,
                    exc,
                    delay,
                )
                time.sleep(delay)
                continue
            log.error("All %d attempts failed for %s: %s", total_attempts, url, exc)
            raise
        except requests.HTTPError as exc:
            log.error("HTTP request failed for %s: %s", url, exc)
            raise

    return None


def _strip_html(raw_text: str) -> str:
    """Remove HTML tags and unescape entities."""
    cleaned = _HTML_TAG_PATTERN.sub(" ", html.unescape(raw_text or ""))
    return re.sub(r"\s+", " ", cleaned).strip()


def _is_valid_company_candidate(candidate: str) -> bool:
    """Filter out common English stopwords and malformed candidates."""
    cleaned = candidate.strip(" .,:;\"'()[]{}")
    if len(cleaned) < 2:
        return False
    tokens = cleaned.split()
    if len(tokens) > 5:
        return False
    if cleaned.lower() in _STOPWORDS:
        return False
    if len(tokens) == 1 and tokens[0].lower() in _STOPWORDS:
        return False
    if all(token.lower() in _STOPWORDS for token in tokens):
        return False
    return True


def extract_company_names(title: str, summary: str = "") -> list[str]:
    """Extract likely company names from an RSS article title and summary."""
    clean_title = _strip_html(title)
    clean_summary = _strip_html(summary)
    candidates: list[str] = []

    for pattern in (
        _LEAD_VERB_PATTERN,
        _POSSESSIVE_PATTERN,
        _CORP_SUFFIX_PATTERN,
        _TARGET_ACTION_PATTERN,
    ):
        candidates.extend(pattern.findall(clean_title))

    if clean_summary:
        for pattern in (_CORP_SUFFIX_PATTERN, _TARGET_ACTION_PATTERN):
            candidates.extend(pattern.findall(clean_summary))

    seen_lower: set[str] = set()
    unique_names: list[str] = []
    for raw in candidates:
        cleaned = raw.strip(" .,:;\"'()[]{}")
        if not _is_valid_company_candidate(cleaned):
            continue
        key = cleaned.lower()
        if key not in seen_lower:
            seen_lower.add(key)
            unique_names.append(cleaned)

    return unique_names


def load_seen_articles(state_file: Path, logger: logging.Logger | None = None) -> set[str]:
    """Load previously processed article IDs from disk."""
    log = logger or logging.getLogger("rss_enrichment_pipeline")
    if not state_file.exists():
        return set()
    try:
        data = json.loads(state_file.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return {str(item) for item in data if item}
    except (OSError, json.JSONDecodeError) as exc:
        log.warning("Could not load state file %s: %s; starting fresh.", state_file, exc)
    return set()


def save_seen_articles(
    state_file: Path,
    seen_ids: set[str],
    logger: logging.Logger | None = None,
) -> None:
    """Persist processed article IDs to disk."""
    log = logger or logging.getLogger("rss_enrichment_pipeline")
    try:
        state_file.parent.mkdir(parents=True, exist_ok=True)
        state_file.write_text(json.dumps(sorted(seen_ids), indent=2), encoding="utf-8")
    except OSError as exc:
        log.error("Failed to save state file %s: %s", state_file, exc)


def fetch_and_parse_feed(
    session: requests.Session,
    settings: Settings,
    seen_articles: set[str] | None = None,
    logger: logging.Logger | None = None,
) -> tuple[list[ArticleMention], set[str]]:
    """Fetch RSS_FEED_URL, parse with feedparser, and extract unseen company mentions."""
    log = logger or logging.getLogger("rss_enrichment_pipeline")
    already_seen = seen_articles if seen_articles is not None else set()

    response = request_with_retry(
        session,
        "GET",
        settings.rss_feed_url,
        max_retries=settings.max_retries,
        backoff_base_seconds=settings.backoff_base_seconds,
        timeout=settings.request_timeout_seconds,
        headers={"User-Agent": "RSS-Company-Enrichment-Pipeline/1.0"},
        logger=log,
    )
    if response is None:
        return [], set()

    feed = feedparser.parse(response.text)
    if getattr(feed, "bozo", False):
        bozo_exc = getattr(feed, "bozo_exception", None)
        if not feed.entries:
            raise ValueError(f"Failed to parse RSS feed {settings.rss_feed_url}: {bozo_exc}")
        log.warning("RSS feed reported minor parse issue (%s); continuing.", bozo_exc)

    mentions: list[ArticleMention] = []
    discovered_article_ids: set[str] = set()

    for entry in feed.entries:
        article_url = str(entry.get("link") or "").strip()
        article_id = str(entry.get("id") or entry.get("guid") or article_url).strip()
        if not article_url or not article_id:
            continue
        if article_id in already_seen or article_url in already_seen:
            continue

        discovered_article_ids.add(article_id)
        title = str(entry.get("title") or "")
        summary = str(entry.get("summary") or entry.get("description") or "")
        companies = extract_company_names(title, summary)
        for company_name in companies:
            mentions.append(
                ArticleMention(
                    company_name=company_name,
                    article_url=article_url,
                    article_id=article_id,
                )
            )

    log.info(
        "Parsed %d RSS entries (%d unseen articles, %d company mentions).",
        len(feed.entries),
        len(discovered_article_ids),
        len(mentions),
    )
    return mentions, discovered_article_ids


def normalize_domain(raw_domain: str | None) -> str | None:
    """Normalize a domain or URL string to a lowercase bare hostname."""
    if not raw_domain or not isinstance(raw_domain, str):
        return None
    candidate = raw_domain.strip().lower()
    if not candidate:
        return None
    if "://" not in candidate:
        candidate = f"https://{candidate}"
    parsed = urlparse(candidate)
    host = (parsed.hostname or "").strip(".")
    if host.startswith("www."):
        host = host[4:]
    if not host or "." not in host:
        return None
    return host


def _parse_employee_count(payload: dict[str, Any]) -> int | None:
    """Extract an integer employee count from flat or nested enrichment responses."""
    metrics = payload.get("metrics") if isinstance(payload.get("metrics"), dict) else {}
    raw_value = (
        payload.get("employee_count")
        or payload.get("employees")
        or payload.get("estimated_num_employees")
        or metrics.get("employees")
    )
    if raw_value is None or isinstance(raw_value, bool):
        return None
    try:
        count = int(raw_value)
        return count if count >= 0 else None
    except (TypeError, ValueError):
        return None


def _parse_industry(payload: dict[str, Any]) -> str | None:
    """Extract an industry string from flat or nested enrichment responses."""
    category = payload.get("category") if isinstance(payload.get("category"), dict) else {}
    raw_value = payload.get("industry") or category.get("industry")
    if not raw_value or not isinstance(raw_value, str):
        return None
    cleaned = raw_value.strip()
    return cleaned or None


def enrich_company(
    session: requests.Session,
    settings: Settings,
    mention: ArticleMention,
    logger: logging.Logger | None = None,
) -> EnrichedCompany | None:
    """Call the enrichment API for a discovered company and normalize the output."""
    log = logger or logging.getLogger("rss_enrichment_pipeline")
    headers = {
        "Authorization": f"Bearer {settings.enrichment_api_key}",
        "Accept": "application/json",
    }

    try:
        response = request_with_retry(
            session,
            "GET",
            settings.enrichment_api_url,
            max_retries=settings.max_retries,
            backoff_base_seconds=settings.backoff_base_seconds,
            timeout=settings.request_timeout_seconds,
            allow_404=True,
            headers=headers,
            params={"name": mention.company_name},
            logger=log,
        )
    except requests.RequestException as exc:
        log.error("Enrichment failed for %s: %s", mention.company_name, exc)
        return None

    if response is None:
        return None

    try:
        data = response.json()
    except ValueError as exc:
        log.error("Invalid JSON from enrichment API for %s: %s", mention.company_name, exc)
        return None

    if not isinstance(data, dict):
        log.warning("Unexpected enrichment payload type for %s", mention.company_name)
        return None

    domain = normalize_domain(
        data.get("domain") or data.get("website_domain") or data.get("primary_domain")
    )
    if not domain:
        log.warning("No valid domain returned for %s; skipping.", mention.company_name)
        return None

    resolved_name = str(data.get("name") or data.get("company_name") or mention.company_name).strip()
    return EnrichedCompany(
        company_name=resolved_name or mention.company_name,
        domain=domain,
        employee_count=_parse_employee_count(data),
        industry=_parse_industry(data),
        article_url=mention.article_url,
        discovered_at=datetime.now(timezone.utc).isoformat(),
    )


def deduplicate_by_domain(companies: list[EnrichedCompany]) -> list[EnrichedCompany]:
    """Keep one record per normalized domain to prevent intra-batch upsert conflicts."""
    unique: dict[str, EnrichedCompany] = {}
    for company in companies:
        if company.domain not in unique:
            unique[company.domain] = company
    return list(unique.values())


def upsert_companies(
    supabase_client: Client,
    companies: list[EnrichedCompany],
    *,
    max_retries: int = DEFAULT_MAX_RETRIES,
    backoff_base_seconds: float = DEFAULT_BACKOFF_BASE_SECONDS,
    logger: logging.Logger | None = None,
) -> list[dict[str, Any]]:
    """Upsert deduplicated companies into Supabase discovered_companies on domain conflict."""
    log = logger or logging.getLogger("rss_enrichment_pipeline")
    deduped = deduplicate_by_domain(companies)
    if not deduped:
        log.info("No enriched companies to upsert.")
        return []

    records = [company.to_record() for company in deduped]
    total_attempts = max(1, max_retries)

    for attempt in range(1, total_attempts + 1):
        try:
            response = (
                supabase_client.table("discovered_companies")
                .upsert(records, on_conflict="domain")
                .execute()
            )
            data = getattr(response, "data", None)
            result = list(data) if isinstance(data, list) else records
            log.info(
                "Upserted %d unique company record(s) into discovered_companies.",
                len(records),
            )
            return result
        except Exception as exc:
            err_msg = str(exc).lower()
            is_retryable = any(
                token in err_msg for token in ("429", "rate limit", "timeout", "502", "503", "504")
            )
            if is_retryable and attempt < total_attempts:
                delay = backoff_base_seconds * (2 ** (attempt - 1))
                log.warning(
                    "Supabase upsert transient error (attempt %d/%d): %s; retrying in %.2fs",
                    attempt,
                    total_attempts,
                    exc,
                    delay,
                )
                time.sleep(delay)
                continue
            log.error("Supabase upsert failed: %s", exc)
            raise

    return []


def run_once(
    settings: Settings,
    *,
    session: requests.Session | None = None,
    supabase_client: Client | None = None,
    logger: logging.Logger | None = None,
) -> list[dict[str, Any]]:
    """Execute one poll -> extract -> enrich -> upsert cycle."""
    log = logger or setup_logging(settings.log_file)
    own_session = session is None
    http_session = session or requests.Session()
    db_client = supabase_client or create_client(settings.supabase_url, settings.supabase_key)

    try:
        seen_articles = load_seen_articles(settings.state_file, logger=log)
        mentions, new_article_ids = fetch_and_parse_feed(
            http_session,
            settings,
            seen_articles=seen_articles,
            logger=log,
        )
        if not mentions:
            if new_article_ids:
                seen_articles.update(new_article_ids)
                save_seen_articles(settings.state_file, seen_articles, logger=log)
            return []

        enriched: list[EnrichedCompany] = []
        enriched_by_name: dict[str, EnrichedCompany | None] = {}

        for mention in mentions:
            cache_key = mention.company_name.lower()
            if cache_key in enriched_by_name:
                cached = enriched_by_name[cache_key]
                if cached is not None:
                    enriched.append(cached)
                continue

            company = enrich_company(http_session, settings, mention, logger=log)
            enriched_by_name[cache_key] = company
            if company is not None:
                enriched.append(company)

        upserted = upsert_companies(
            db_client,
            enriched,
            max_retries=settings.max_retries,
            backoff_base_seconds=settings.backoff_base_seconds,
            logger=log,
        )

        if new_article_ids:
            seen_articles.update(new_article_ids)
            save_seen_articles(settings.state_file, seen_articles, logger=log)

        return upserted
    finally:
        if own_session:
            http_session.close()


def monitor_feed(
    settings: Settings,
    *,
    once: bool = False,
    max_cycles: int | None = None,
    logger: logging.Logger | None = None,
) -> int:
    """Monitor RSS_FEED_URL continuously or for a fixed number of cycles."""
    log = logger or setup_logging(settings.log_file)
    stop_requested = False

    def _handle_stop(signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        log.info("Received signal %d; shutting down after current cycle.", signum)
        stop_requested = True

    signal.signal(signal.SIGINT, _handle_stop)
    signal.signal(signal.SIGTERM, _handle_stop)

    cycle = 0
    total_upserted = 0
    while not stop_requested:
        cycle += 1
        log.info("Starting RSS monitor cycle %d.", cycle)
        try:
            records = run_once(settings, logger=log)
            total_upserted += len(records)
        except Exception as exc:
            log.error("Cycle %d failed: %s", cycle, exc)
            if once:
                raise

        if once or (max_cycles is not None and cycle >= max_cycles) or stop_requested:
            break

        log.info("Sleeping %ds before next poll.", settings.poll_interval_seconds)
        time.sleep(settings.poll_interval_seconds)

    return total_upserted


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for the RSS enrichment pipeline."""
    parser = argparse.ArgumentParser(
        description="Monitor an RSS feed, enrich discovered companies, and upsert to Supabase."
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Run a single poll/enrich/upsert cycle and exit.",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=None,
        help="Optional path to a .env file.",
    )
    args = parser.parse_args(argv)

    settings = load_settings(env_path=args.env_file)
    logger = setup_logging(settings.log_file)
    monitor_feed(settings, once=args.once, logger=logger)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
