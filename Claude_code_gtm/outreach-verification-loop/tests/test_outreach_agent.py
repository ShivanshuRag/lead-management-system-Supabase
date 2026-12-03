"""Pytest suite for the agentic outreach verification loop."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import outreach_agent  # noqa: E402


@pytest.fixture
def prospect() -> outreach_agent.ProspectContext:
    return outreach_agent.ProspectContext(
        company_name="Acme Labs",
        contact_name="Maya",
        role="VP of Growth",
        pain_point="manual lead enrichment slowing down outbound follow-ups",
        value_prop="automated RSS signal enrichment and instant CRM routing",
    )


@pytest.fixture
def strict_rules() -> outreach_agent.LengthRules:
    return outreach_agent.LengthRules(
        min_words=15,
        max_words=30,
        min_chars=60,
        max_chars=240,
        max_subject_chars=45,
        require_subject=True,
        max_sentences=4,
    )


def test_length_rules_validation() -> None:
    with pytest.raises(ValueError, match="max_words"):
        outreach_agent.LengthRules(min_words=50, max_words=20)
    with pytest.raises(ValueError, match="max_chars"):
        outreach_agent.LengthRules(min_chars=200, max_chars=100)
    with pytest.raises(ValueError, match="max_subject_chars"):
        outreach_agent.LengthRules(max_subject_chars=0)


def test_verify_outreach_copy_detects_all_violations(
    strict_rules: outreach_agent.LengthRules,
) -> None:
    # Missing subject, too short body (< 15 words, < 60 chars)
    short_result = outreach_agent.verify_outreach_copy("Hi Maya, quick note.", strict_rules)
    assert short_result.passed is False
    violation_rules = {v.rule for v in short_result.violations}
    assert {"require_subject", "min_words", "min_chars"} <= violation_rules
    assert "expand by at least" in short_result.feedback

    # Subject too long + body too many words, chars & sentences
    long_subject = "Subject: " + ("X" * 60)
    long_body = "One. Two. Three. Four. Five. " + ("word " * 50)
    long_result = outreach_agent.verify_outreach_copy(f"{long_subject}\n{long_body}", strict_rules)
    assert long_result.passed is False
    long_violation_rules = {v.rule for v in long_result.violations}
    assert {"max_subject_chars", "max_words", "max_chars", "max_sentences"} <= long_violation_rules
    assert "trim at least" in long_result.feedback


def test_verification_loop_refines_with_feedback_and_saves(
    tmp_path: Path,
    prospect: outreach_agent.ProspectContext,
    strict_rules: outreach_agent.LengthRules,
) -> None:
    seen_feedbacks: list[str | None] = []

    class SequenceGenerator:
        def __init__(self) -> None:
            self.drafts = [
                # Attempt 1: too long (> 30 words) and subject too long (> 45 chars)
                (
                    "Subject: Super long subject line that exceeds forty five characters easily\n\n"
                    "Hi Maya, " + ("extra " * 35) + "let us connect."
                ),
                # Attempt 2: compliant (15..30 words, <= 240 chars, subject <= 45 chars, <= 4 sentences)
                (
                    "Subject: Faster lead routing for Acme Labs\n\n"
                    "Hi Maya, I saw Acme Labs scaling outbound. We automate RSS signal enrichment "
                    "and CRM routing so teams reply faster. Open to a quick chat next week?"
                ),
            ]

        def generate(
            self,
            prospect: outreach_agent.ProspectContext,
            rules: outreach_agent.LengthRules,
            *,
            attempt: int,
            previous_copy: str | None = None,
            feedback: str | None = None,
        ) -> str:
            seen_feedbacks.append(feedback)
            return self.drafts[attempt - 1]

    output_file = tmp_path / "approved_outreach.json"
    agent = outreach_agent.OutreachVerificationAgent(SequenceGenerator(), max_attempts=3)
    result = agent.run(prospect, strict_rules, output_path=output_file)

    assert result.passed is True
    assert result.saved is True
    assert result.attempts_used == 2
    assert len(result.history) == 2
    assert seen_feedbacks[0] is None
    assert seen_feedbacks[1] is not None
    assert "max_subject_chars" in seen_feedbacks[1] or "Shorten" in seen_feedbacks[1] or "trim" in seen_feedbacks[1]
    assert output_file.exists()

    saved_records = json.loads(output_file.read_text(encoding="utf-8"))
    assert len(saved_records) == 1
    assert saved_records[0]["company_name"] == "Acme Labs"
    assert saved_records[0]["attempts_used"] == 2
    assert saved_records[0]["approved_copy"] == result.approved_copy


def test_verification_gate_blocks_saving_when_attempts_exhausted(
    tmp_path: Path,
    prospect: outreach_agent.ProspectContext,
    strict_rules: outreach_agent.LengthRules,
) -> None:
    class AlwaysTooShortGenerator:
        def generate(
            self,
            prospect: outreach_agent.ProspectContext,
            rules: outreach_agent.LengthRules,
            *,
            attempt: int,
            previous_copy: str | None = None,
            feedback: str | None = None,
        ) -> str:
            return "Subject: Hi\n\nToo short."

    output_file = tmp_path / "approved_outreach.json"
    agent = outreach_agent.OutreachVerificationAgent(AlwaysTooShortGenerator(), max_attempts=3)
    result = agent.run(prospect, strict_rules, output_path=output_file)

    assert result.passed is False
    assert result.saved is False
    assert result.approved_copy is None
    assert result.attempts_used == 3
    assert not output_file.exists()

    with pytest.raises(outreach_agent.VerificationFailedError):
        agent.run(prospect, strict_rules, output_path=output_file, raise_on_failure=True)
    assert not output_file.exists()


def test_gemini_copy_generator_retries_429_and_parses_response(
    prospect: outreach_agent.ProspectContext,
    strict_rules: outreach_agent.LengthRules,
) -> None:
    rate_limit_resp = requests.Response()
    rate_limit_resp.status_code = 429

    ok_resp = requests.Response()
    ok_resp.status_code = 200
    ok_resp._content = json.dumps(
        {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "text": (
                                    "Subject: Acme Labs outbound speed\n\n"
                                    "Hi Maya, noticed Acme Labs is scaling outbound. "
                                    "We automate RSS enrichment and CRM routing. "
                                    "Open to a 15-minute chat next week?"
                                )
                            }
                        ]
                    }
                }
            ]
        }
    ).encode("utf-8")

    session = MagicMock(spec=requests.Session)
    session.post.side_effect = [rate_limit_resp, ok_resp]

    generator = outreach_agent.GeminiCopyGenerator(
        api_key="test-gemini-key", max_retries=2, session=session
    )
    with patch("outreach_agent.time.sleep") as sleep_mock:
        text = generator.generate(
            prospect,
            strict_rules,
            attempt=2,
            previous_copy="Subject: Old\n\nShort.",
            feedback="- Body has 1 words (min 15); expand by at least 14 words.",
        )

    sleep_mock.assert_called_once_with(1.0)
    assert text.startswith("Subject: Acme Labs outbound speed")
    sent_payload = session.post.call_args.kwargs["json"]
    prompt_sent = sent_payload["contents"][0]["parts"][0]["text"]
    assert "expand by at least 14 words" in prompt_sent


def test_dry_run_cli_refines_and_saves_output(tmp_path: Path) -> None:
    output_file = tmp_path / "out.json"
    exit_code = outreach_agent.main([
        "--dry-run",
        "--company",
        "Nova Cloud",
        "--min-words",
        "40",
        "--max-words",
        "80",
        "--output",
        str(output_file),
    ])
    assert exit_code == 0
    assert output_file.exists()
    records = json.loads(output_file.read_text(encoding="utf-8"))
    assert len(records) == 1
    assert records[0]["company_name"] == "Nova Cloud"
    assert records[0]["attempts_used"] == 2
    assert 40 <= records[0]["metrics"]["body_words"] <= 80
