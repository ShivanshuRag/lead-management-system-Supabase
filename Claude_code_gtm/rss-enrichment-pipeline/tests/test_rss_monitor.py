"""Pytest suite for rss_monitor using mocked RSS, enrichment API, and Supabase responses."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import rss_monitor  # noqa: E402

SAMPLE_RSS_XML = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <title>Startups Feed</title>
    <link>https://example.com/feed</link>
    <description>Latest startup funding and launches</description>
    <item>
      <title>Acme Labs raises $15M Series A for developer tools</title>
      <link>https://example.com/articles/acme-labs-series-a</link>
      <guid>article-1</guid>
      <description><![CDATA[<p>Acme Labs announced a new round led by seed investors.</p>]]></description>
    </item>
    <item>
      <title>Stripe's new billing engine targets AI startups</title>
      <link>https://example.com/articles/stripe-billing</link>
      <guid>article-2</guid>
      <description><![CDATA[<p>Coverage of FinFlow Inc. partnering with payment providers.</p>]]></description>
    </item>
    <item>
      <title>Why founders love simple tools</title>
      <link>https://example.com/articles/why-founders</link>
      <guid>article-3</guid>
      <description><![CDATA[<p>General commentary without any company name.</p>]]></description>
    </item>
  </channel>
</rss>
"""


def _make_response(
    status_code: int = 200,
    *,
    text: str = "",
    json_data: object = None,
    headers: dict[str, str] | None = None,
) -> requests.Response:
    response = requests.Response()
    response.status_code = status_code
    response.url = "https://mock.local/endpoint"
    response.headers.update(headers or {})
    if json_data is not None:
        response._content = json.dumps(json_data).encode("utf-8")
        response.headers.setdefault("Content-Type", "application/json")
    else:
        response._content = text.encode("utf-8")
    return response


@pytest.fixture
def settings(tmp_path: Path) -> rss_monitor.Settings:
    return rss_monitor.Settings(
        rss_feed_url="https://example.com/rss.xml",
        enrichment_api_key="test-enrichment-key",
        supabase_url="https://example.supabase.co",
        supabase_key="test-supabase-key",
        enrichment_api_url="https://enrichment.mock/v1/companies/find",
        poll_interval_seconds=1,
        request_timeout_seconds=5,
        max_retries=3,
        backoff_base_seconds=0.01,
        state_file=tmp_path / "seen_articles.json",
        log_file=tmp_path / "pipeline.log",
    )


def test_load_settings_from_env_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "RSS_FEED_URL",
        "ENRICHMENT_API_KEY",
        "SUPABASE_URL",
        "SUPABASE_KEY",
        "ENRICHMENT_API_URL",
    ):
        monkeypatch.delenv(var, raising=False)

    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join([
            "RSS_FEED_URL=https://news.example.com/rss",
            "ENRICHMENT_API_KEY=secret-key",
            "SUPABASE_URL=https://proj.supabase.co",
            "SUPABASE_KEY=sb-key",
        ]),
        encoding="utf-8",
    )

    loaded = rss_monitor.load_settings(env_path=env_file)
    assert loaded.rss_feed_url == "https://news.example.com/rss"
    assert loaded.enrichment_api_key == "secret-key"
    assert loaded.supabase_url == "https://proj.supabase.co"
    assert loaded.supabase_key == "sb-key"


def test_load_settings_missing_required_vars(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for var in ("RSS_FEED_URL", "ENRICHMENT_API_KEY", "SUPABASE_URL", "SUPABASE_KEY"):
        monkeypatch.delenv(var, raising=False)

    empty_env = tmp_path / ".env"
    empty_env.write_text("RSS_FEED_URL=https://news.example.com/rss\n", encoding="utf-8")

    with pytest.raises(ValueError, match="ENRICHMENT_API_KEY, SUPABASE_URL, SUPABASE_KEY"):
        rss_monitor.load_settings(env_path=empty_env)


def test_extract_company_names_and_stopword_filtering() -> None:
    assert rss_monitor.extract_company_names(
        "Acme Labs raises $15M Series A",
        "Acme Labs builds workflow tools.",
    ) == ["Acme Labs"]
    assert rss_monitor.extract_company_names(
        "Stripe's new feature",
        "Built in collaboration with FinFlow Inc.",
    ) == ["Stripe", "FinFlow Inc"]
    assert rss_monitor.extract_company_names(
        "Why TechCrunch thinks Monday is great",
        "Startups are growing fast.",
    ) == []


def test_normalize_domain() -> None:
    assert rss_monitor.normalize_domain("https://www.Acme.com/about") == "acme.com"
    assert rss_monitor.normalize_domain("  SUB.Example.IO ") == "sub.example.io"
    assert rss_monitor.normalize_domain("localhost") is None
    assert rss_monitor.normalize_domain("") is None


def test_fetch_and_parse_feed_retries_on_429_and_skips_seen(
    settings: rss_monitor.Settings,
) -> None:
    session = MagicMock(spec=requests.Session)
    session.request.side_effect = [
        _make_response(429, headers={"Retry-After": "0"}),
        _make_response(200, text=SAMPLE_RSS_XML),
    ]

    with patch("rss_monitor.time.sleep") as sleep_mock:
        mentions, article_ids = rss_monitor.fetch_and_parse_feed(
            session, settings, seen_articles={"article-2"}
        )

    sleep_mock.assert_called_once_with(0.0)
    assert article_ids == {"article-1", "article-3"}
    assert [(m.company_name, m.article_url) for m in mentions] == [
        ("Acme Labs", "https://example.com/articles/acme-labs-series-a")
    ]


def test_fetch_and_parse_feed_raises_on_malformed_empty_xml(
    settings: rss_monitor.Settings,
) -> None:
    session = MagicMock(spec=requests.Session)
    session.request.return_value = _make_response(200, text="<not-valid-xml")

    with pytest.raises(ValueError, match="Failed to parse RSS feed"):
        rss_monitor.fetch_and_parse_feed(session, settings)


def test_enrich_company_handles_nested_payload_and_rate_limit(
    settings: rss_monitor.Settings,
) -> None:
    session = MagicMock(spec=requests.Session)
    session.request.side_effect = [
        _make_response(429, headers={"Retry-After": "0.02"}),
        _make_response(
            200,
            json_data={
                "name": "Acme Labs",
                "domain": "https://www.acmelabs.com/",
                "metrics": {"employees": 48},
                "category": {"industry": "Developer Tools"},
            },
        ),
    ]
    mention = rss_monitor.ArticleMention(
        company_name="Acme Labs",
        article_url="https://example.com/articles/acme-labs-series-a",
        article_id="article-1",
    )

    with patch("rss_monitor.time.sleep") as sleep_mock:
        result = rss_monitor.enrich_company(session, settings, mention)

    sleep_mock.assert_called_once_with(0.02)
    assert result is not None
    assert result.company_name == "Acme Labs"
    assert result.domain == "acmelabs.com"
    assert result.employee_count == 48
    assert result.industry == "Developer Tools"
    assert result.article_url == "https://example.com/articles/acme-labs-series-a"


def test_enrich_company_returns_none_on_404_or_missing_domain(
    settings: rss_monitor.Settings,
) -> None:
    session = MagicMock(spec=requests.Session)
    session.request.side_effect = [
        _make_response(404),
        _make_response(200, json_data={"name": "Mystery Co", "employee_count": 10}),
    ]
    mention = rss_monitor.ArticleMention(
        company_name="Mystery Co",
        article_url="https://example.com/articles/mystery",
        article_id="article-x",
    )

    assert rss_monitor.enrich_company(session, settings, mention) is None
    assert rss_monitor.enrich_company(session, settings, mention) is None


def test_upsert_companies_deduplicates_by_domain_and_retries() -> None:
    mock_table = MagicMock()
    mock_upsert = MagicMock()
    mock_table.upsert.return_value = mock_upsert
    mock_upsert.execute.side_effect = [
        RuntimeError("429 rate limit exceeded"),
        SimpleNamespace(
            data=[
                {
                    "company_name": "Acme Labs",
                    "domain": "acmelabs.com",
                    "employee_count": 48,
                    "industry": "Developer Tools",
                    "article_url": "https://example.com/1",
                    "discovered_at": "2026-12-02T00:00:00+00:00",
                }
            ]
        ),
    ]
    mock_supabase = MagicMock()
    mock_supabase.table.return_value = mock_table

    companies = [
        rss_monitor.EnrichedCompany(
            company_name="Acme Labs",
            domain="acmelabs.com",
            employee_count=48,
            industry="Developer Tools",
            article_url="https://example.com/1",
            discovered_at="2026-12-02T00:00:00+00:00",
        ),
        rss_monitor.EnrichedCompany(
            company_name="Acme Duplicate",
            domain="acmelabs.com",
            employee_count=50,
            industry="Software",
            article_url="https://example.com/2",
            discovered_at="2026-12-02T00:01:00+00:00",
        ),
    ]

    with patch("rss_monitor.time.sleep") as sleep_mock:
        upserted = rss_monitor.upsert_companies(
            mock_supabase, companies, max_retries=2, backoff_base_seconds=0.01
        )

    sleep_mock.assert_called_once_with(0.01)
    mock_supabase.table.assert_called_with("discovered_companies")
    assert mock_table.upsert.call_count == 2
    sent_records, kwargs = mock_table.upsert.call_args[0][0], mock_table.upsert.call_args[1]
    assert kwargs == {"on_conflict": "domain"}
    assert len(sent_records) == 1
    assert sent_records[0]["domain"] == "acmelabs.com"
    assert len(upserted) == 1


def test_run_once_end_to_end_and_state_persistence(settings: rss_monitor.Settings) -> None:
    session = MagicMock(spec=requests.Session)
    session.request.side_effect = [
        _make_response(200, text=SAMPLE_RSS_XML),
        _make_response(
            200,
            json_data={"domain": "acmelabs.com", "employee_count": 48, "industry": "DevTools"},
        ),
        _make_response(
            200,
            json_data={"domain": "stripe.com", "employee_count": 8000, "industry": "FinTech"},
        ),
        _make_response(
            200,
            json_data={"domain": "finflow.io", "employee_count": 25, "industry": "FinTech"},
        ),
        # Second run fetches same feed -> no new unseen articles, no extra enrichment calls.
        _make_response(200, text=SAMPLE_RSS_XML),
    ]

    mock_table = MagicMock()
    mock_upsert = MagicMock()
    mock_table.upsert.return_value = mock_upsert
    mock_upsert.execute.side_effect = lambda: SimpleNamespace(
        data=mock_table.upsert.call_args[0][0]
    )
    mock_supabase = MagicMock()
    mock_supabase.table.return_value = mock_table

    first_run = rss_monitor.run_once(settings, session=session, supabase_client=mock_supabase)
    assert [row["domain"] for row in first_run] == ["acmelabs.com", "stripe.com", "finflow.io"]
    assert settings.state_file.exists()

    second_run = rss_monitor.run_once(settings, session=session, supabase_client=mock_supabase)
    assert second_run == []
    assert session.request.call_count == 5


def test_monitor_feed_respects_max_cycles(settings: rss_monitor.Settings) -> None:
    with (
        patch("rss_monitor.run_once", side_effect=[[{"domain": "a.com"}], [{"domain": "b.com"}]]) as run_mock,
        patch("rss_monitor.time.sleep") as sleep_mock,
    ):
        total = rss_monitor.monitor_feed(settings, max_cycles=2)

    assert total == 2
    assert run_mock.call_count == 2
    sleep_mock.assert_called_once_with(settings.poll_interval_seconds)
