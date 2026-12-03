"""Agentic verification loop that checks generated outreach copy against length rules before saving."""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Protocol

import requests
from dotenv import load_dotenv

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_MAX_ATTEMPTS = 4
DEFAULT_TIMEOUT_SECONDS = 20
RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})

_WORD_PATTERN = re.compile(r"\b[\w'-]+\b")
_SENTENCE_SPLIT_PATTERN = re.compile(r"[.!?]+(?:\s|$)")
_SUBJECT_LINE_PATTERN = re.compile(r"^\s*subject\s*:\s*(.*)$", re.IGNORECASE)


class VerificationFailedError(RuntimeError):
    """Raised when outreach copy fails verification across all allowed attempts."""


@dataclass(frozen=True)
class LengthRules:
    """Explicit length and structure constraints enforced before saving outreach copy."""

    min_words: int = 50
    max_words: int = 120
    min_chars: int | None = None
    max_chars: int | None = 850
    max_subject_chars: int | None = 60
    require_subject: bool = True
    max_sentences: int | None = 7

    def __post_init__(self) -> None:
        if self.min_words < 1:
            raise ValueError("min_words must be >= 1")
        if self.max_words < self.min_words:
            raise ValueError("max_words must be >= min_words")
        if self.min_chars is not None and self.min_chars < 1:
            raise ValueError("min_chars must be >= 1")
        if (
            self.min_chars is not None
            and self.max_chars is not None
            and self.max_chars < self.min_chars
        ):
            raise ValueError("max_chars must be >= min_chars")
        if self.max_subject_chars is not None and self.max_subject_chars < 1:
            raise ValueError("max_subject_chars must be >= 1")
        if self.max_sentences is not None and self.max_sentences < 1:
            raise ValueError("max_sentences must be >= 1")


@dataclass(frozen=True)
class ProspectContext:
    """Input context describing the prospect and outreach angle."""

    company_name: str
    pain_point: str
    value_prop: str
    contact_name: str = "there"
    role: str = "Leader"
    channel: Literal["email", "linkedin_dm"] = "email"
    cta: str = "Open to a quick 15-minute chat next week?"


@dataclass(frozen=True)
class CopyMetrics:
    """Measured deterministic length metrics for generated outreach copy."""

    body_words: int
    body_chars: int
    total_words: int
    total_chars: int
    subject_chars: int | None
    sentence_count: int
    has_subject: bool


@dataclass(frozen=True)
class RuleViolation:
    """Single length or formatting rule violation."""

    rule: str
    message: str
    actual: int
    limit: int


@dataclass(frozen=True)
class VerificationResult:
    """Outcome of verifying one outreach draft against LengthRules."""

    passed: bool
    metrics: CopyMetrics
    violations: list[RuleViolation]
    feedback: str


@dataclass(frozen=True)
class AttemptTrace:
    """Audit record for one generate/verify iteration."""

    attempt: int
    copy_text: str
    verification: VerificationResult


@dataclass(frozen=True)
class VerificationRunResult:
    """Final result of running the agentic verification loop."""

    prospect: ProspectContext
    rules: LengthRules
    passed: bool
    saved: bool
    output_path: Path | None
    approved_copy: str | None
    attempts_used: int
    history: list[AttemptTrace] = field(default_factory=list)


class CopyGenerator(Protocol):
    """Protocol for generating or refining outreach copy."""

    def generate(
        self,
        prospect: ProspectContext,
        rules: LengthRules,
        *,
        attempt: int,
        previous_copy: str | None = None,
        feedback: str | None = None,
    ) -> str:
        """Return an outreach draft tailored to the prospect and length rules."""


def setup_logging(log_file: Path | None = None, level: int = logging.INFO) -> logging.Logger:
    """Configure and return the verification loop logger."""
    logger = logging.getLogger("outreach_verification_loop")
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


def _split_subject_and_body(copy_text: str) -> tuple[str | None, str]:
    """Extract an optional leading 'Subject: ...' line and return (subject, body)."""
    lines = copy_text.strip().splitlines()
    if not lines:
        return None, ""

    match = _SUBJECT_LINE_PATTERN.match(lines[0])
    if not match:
        return None, copy_text.strip()

    subject = match.group(1).strip()
    body = "\n".join(lines[1:]).strip()
    return subject, body


def measure_copy(copy_text: str) -> CopyMetrics:
    """Compute exact word, character, subject, and sentence counts."""
    normalized = copy_text.strip()
    subject, body = _split_subject_and_body(normalized)
    body_words = len(_WORD_PATTERN.findall(body))
    total_words = len(_WORD_PATTERN.findall(normalized))
    sentences = [segment.strip() for segment in _SENTENCE_SPLIT_PATTERN.split(body) if segment.strip()]
    return CopyMetrics(
        body_words=body_words,
        body_chars=len(body),
        total_words=total_words,
        total_chars=len(normalized),
        subject_chars=len(subject) if subject is not None else None,
        sentence_count=len(sentences),
        has_subject=subject is not None and len(subject) > 0,
    )


def verify_outreach_copy(copy_text: str, rules: LengthRules) -> VerificationResult:
    """Verify outreach copy deterministically against all configured LengthRules."""
    metrics = measure_copy(copy_text)
    violations: list[RuleViolation] = []

    if rules.require_subject and not metrics.has_subject:
        violations.append(
            RuleViolation(
                rule="require_subject",
                message="Missing non-empty 'Subject: ...' line at the start of the outreach copy.",
                actual=0,
                limit=1,
            )
        )

    if (
        rules.max_subject_chars is not None
        and metrics.subject_chars is not None
        and metrics.subject_chars > rules.max_subject_chars
    ):
        excess = metrics.subject_chars - rules.max_subject_chars
        violations.append(
            RuleViolation(
                rule="max_subject_chars",
                message=(
                    f"Subject line is {metrics.subject_chars} chars "
                    f"(max {rules.max_subject_chars}); shorten by {excess} chars."
                ),
                actual=metrics.subject_chars,
                limit=rules.max_subject_chars,
            )
        )

    if metrics.body_words < rules.min_words:
        deficit = rules.min_words - metrics.body_words
        violations.append(
            RuleViolation(
                rule="min_words",
                message=(
                    f"Body has {metrics.body_words} words (min {rules.min_words}); "
                    f"expand by at least {deficit} words."
                ),
                actual=metrics.body_words,
                limit=rules.min_words,
            )
        )

    if metrics.body_words > rules.max_words:
        excess = metrics.body_words - rules.max_words
        violations.append(
            RuleViolation(
                rule="max_words",
                message=(
                    f"Body has {metrics.body_words} words (max {rules.max_words}); "
                    f"trim at least {excess} words."
                ),
                actual=metrics.body_words,
                limit=rules.max_words,
            )
        )

    if rules.min_chars is not None and metrics.body_chars < rules.min_chars:
        deficit = rules.min_chars - metrics.body_chars
        violations.append(
            RuleViolation(
                rule="min_chars",
                message=(
                    f"Body has {metrics.body_chars} chars (min {rules.min_chars}); "
                    f"add at least {deficit} chars."
                ),
                actual=metrics.body_chars,
                limit=rules.min_chars,
            )
        )

    if rules.max_chars is not None and metrics.body_chars > rules.max_chars:
        excess = metrics.body_chars - rules.max_chars
        violations.append(
            RuleViolation(
                rule="max_chars",
                message=(
                    f"Body has {metrics.body_chars} chars (max {rules.max_chars}); "
                    f"cut at least {excess} chars."
                ),
                actual=metrics.body_chars,
                limit=rules.max_chars,
            )
        )

    if rules.max_sentences is not None and metrics.sentence_count > rules.max_sentences:
        excess = metrics.sentence_count - rules.max_sentences
        violations.append(
            RuleViolation(
                rule="max_sentences",
                message=(
                    f"Body has {metrics.sentence_count} sentences (max {rules.max_sentences}); "
                    f"merge or remove {excess} sentence(s)."
                ),
                actual=metrics.sentence_count,
                limit=rules.max_sentences,
            )
        )

    if not violations:
        return VerificationResult(
            passed=True,
            metrics=metrics,
            violations=[],
            feedback="All length and formatting rules passed.",
        )

    feedback_lines = [
        f"Verification failed ({len(violations)} violation(s); "
        f"body_words={metrics.body_words}, body_chars={metrics.body_chars}, "
        f"sentences={metrics.sentence_count}):"
    ]
    feedback_lines.extend(f"- {violation.message}" for violation in violations)
    return VerificationResult(
        passed=False,
        metrics=metrics,
        violations=violations,
        feedback="\n".join(feedback_lines),
    )


def _build_generation_prompt(
    prospect: ProspectContext,
    rules: LengthRules,
    *,
    attempt: int,
    previous_copy: str | None,
    feedback: str | None,
) -> str:
    """Build either an initial outreach prompt or a critique-driven revision prompt."""
    subject_rule = (
        f"Include a first line formatted exactly as 'Subject: <text>' with at most {rules.max_subject_chars} chars."
        if rules.require_subject
        else "Do NOT include a Subject line."
    )
    char_rule = f"Body characters <= {rules.max_chars}." if rules.max_chars is not None else ""
    sentence_rule = (
        f"Body sentences <= {rules.max_sentences}." if rules.max_sentences is not None else ""
    )

    base_context = (
        f"Write personalized B2B {prospect.channel} outreach copy.\n"
        f"Prospect:\n"
        f"- Company: {prospect.company_name}\n"
        f"- Contact: {prospect.contact_name} ({prospect.role})\n"
        f"- Pain point: {prospect.pain_point}\n"
        f"- Value proposition: {prospect.value_prop}\n"
        f"- CTA: {prospect.cta}\n\n"
        f"Strict Length Rules:\n"
        f"- {subject_rule}\n"
        f"- Body word count MUST be between {rules.min_words} and {rules.max_words} words "
        f"(aim near {(rules.min_words + rules.max_words) // 2} words).\n"
        f"- {char_rule} {sentence_rule}\n"
        "Return ONLY the outreach copy text, with no commentary or markdown fences."
    ).strip()

    if attempt == 1 or not previous_copy or not feedback:
        return base_context

    return (
        f"{base_context}\n\n"
        f"Your previous draft (attempt {attempt - 1}) failed length verification:\n"
        f"{feedback}\n\n"
        f"Previous Draft:\n"
        f"\"\"\"\n{previous_copy}\n\"\"\"\n\n"
        "Revise the draft to fix every violation above while keeping the personalization and CTA."
    )


class GeminiCopyGenerator:
    """Outreach copy generator backed by the Gemini generateContent REST API."""

    def __init__(
        self,
        api_key: str | None = None,
        *,
        model: str = DEFAULT_GEMINI_MODEL,
        timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
        max_retries: int = 3,
        session: requests.Session | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self.api_key = api_key or _load_gemini_api_key()
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY (or GOOGLE_API_KEY) is not set.")
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.max_retries = max(1, max_retries)
        self.session = session or requests.Session()
        self.logger = logger or logging.getLogger("outreach_verification_loop")

    def generate(
        self,
        prospect: ProspectContext,
        rules: LengthRules,
        *,
        attempt: int,
        previous_copy: str | None = None,
        feedback: str | None = None,
    ) -> str:
        prompt = _build_generation_prompt(
            prospect,
            rules,
            attempt=attempt,
            previous_copy=previous_copy,
            feedback=feedback,
        )
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent"
        )
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.6, "maxOutputTokens": 1024},
        }
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self.api_key,
        }

        for retry in range(1, self.max_retries + 1):
            try:
                response = self.session.post(
                    url,
                    headers=headers,
                    json=payload,
                    timeout=self.timeout_seconds,
                )
                if response.status_code in RETRYABLE_STATUS_CODES and retry < self.max_retries:
                    delay = 1.0 * (2 ** (retry - 1))
                    self.logger.warning(
                        "Gemini returned HTTP %s (retry %d/%d); sleeping %.1fs",
                        response.status_code,
                        retry,
                        self.max_retries,
                        delay,
                    )
                    time.sleep(delay)
                    continue
                response.raise_for_status()
                body = response.json()
                candidates = body.get("candidates") or []
                parts = (candidates[0].get("content") or {}).get("parts") or []
                text = "".join(str(part.get("text") or "") for part in parts).strip()
                if not text:
                    raise ValueError("Gemini returned an empty outreach draft.")
                return text
            except (requests.Timeout, requests.ConnectionError) as exc:
                if retry < self.max_retries:
                    delay = 1.0 * (2 ** (retry - 1))
                    self.logger.warning(
                        "Network error calling Gemini (retry %d/%d): %s",
                        retry,
                        self.max_retries,
                        exc,
                    )
                    time.sleep(delay)
                    continue
                raise

        raise RuntimeError("Exhausted Gemini generation retries.")


class DryRunRefiningGenerator:
    """Offline generator that simulates an over-long draft refined into compliance."""

    def generate(
        self,
        prospect: ProspectContext,
        rules: LengthRules,
        *,
        attempt: int,
        previous_copy: str | None = None,
        feedback: str | None = None,
    ) -> str:
        subject_prefix = f"Subject: Fixing {prospect.company_name}'s workflow\n\n" if rules.require_subject else ""
        if attempt == 1:
            # Intentionally exceed max_words on attempt 1 so the verification loop demonstrates self-correction.
            filler = " ".join(["streamlining operations and eliminating manual bottlenecks"] * 12)
            return (
                f"{subject_prefix}Hi {prospect.contact_name},\n\n"
                f"I noticed {prospect.company_name} is navigating {prospect.pain_point}. "
                f"Many teams in your position spend way too much engineering and operations bandwidth {filler}. "
                f"Our platform helps by delivering {prospect.value_prop}. "
                f"{prospect.cta}"
            )

        core_sentences = [
            f"Hi {prospect.contact_name},",
            f"I saw how {prospect.company_name} is tackling {prospect.pain_point}.",
            f"We help {prospect.role}s achieve {prospect.value_prop} without extra overhead.",
            f"Teams typically cut manual handoffs within two weeks.",
            prospect.cta,
            "Best,\nAlex",
        ]
        body = " ".join(core_sentences)
        words = body.split()
        target_min = rules.min_words
        target_max = rules.max_words
        if len(words) < target_min:
            padding = (
                " Happy to share concrete benchmarks from similar B2B teams that automated "
                "their outbound enrichment and routing workflows in under an hour."
            )
            while len((body + padding).split()) <= target_max and len(body.split()) < target_min:
                body = f"{body}{padding}"
        elif len(words) > target_max:
            body = " ".join(words[:target_max]).rstrip(",;:") + "."

        return f"{subject_prefix}{body}".strip()


def _load_gemini_api_key(env_path: Path | None = None) -> str:
    """Load GEMINI_API_KEY or GOOGLE_API_KEY from .env files or environment."""
    candidates = [
        env_path,
        Path(__file__).resolve().parent / ".env",
        Path(__file__).resolve().parent.parent / ".env",
    ]
    for path in candidates:
        if path is not None and path.exists():
            load_dotenv(dotenv_path=path, override=False)
    return (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()


def save_approved_outreach(
    output_path: Path,
    prospect: ProspectContext,
    copy_text: str,
    verification: VerificationResult,
    attempts_used: int,
) -> Path:
    """Persist verified outreach copy to JSON, updating existing entries by company_name."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    existing: list[dict[str, Any]] = []
    if output_path.exists():
        try:
            loaded = json.loads(output_path.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                existing = [item for item in loaded if isinstance(item, dict)]
        except (OSError, json.JSONDecodeError):
            existing = []

    record = {
        "company_name": prospect.company_name,
        "contact_name": prospect.contact_name,
        "channel": prospect.channel,
        "approved_copy": copy_text,
        "metrics": asdict(verification.metrics),
        "attempts_used": attempts_used,
        "verified_at": datetime.now(timezone.utc).isoformat(),
    }

    updated = [
        item
        for item in existing
        if str(item.get("company_name", "")).lower() != prospect.company_name.lower()
    ]
    updated.append(record)
    output_path.write_text(json.dumps(updated, indent=2), encoding="utf-8")
    return output_path


class OutreachVerificationAgent:
    """Runs the generate -> verify -> critique/refine loop and gates saving on rule compliance."""

    def __init__(
        self,
        generator: CopyGenerator,
        *,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        logger: logging.Logger | None = None,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        self.generator = generator
        self.max_attempts = max_attempts
        self.logger = logger or logging.getLogger("outreach_verification_loop")

    def run(
        self,
        prospect: ProspectContext,
        rules: LengthRules,
        *,
        output_path: Path | None = None,
        raise_on_failure: bool = False,
    ) -> VerificationRunResult:
        """Generate and verify outreach copy up to max_attempts; save only if verification passes."""
        history: list[AttemptTrace] = []
        previous_copy: str | None = None
        feedback: str | None = None

        for attempt in range(1, self.max_attempts + 1):
            draft = self.generator.generate(
                prospect,
                rules,
                attempt=attempt,
                previous_copy=previous_copy,
                feedback=feedback,
            )
            verification = verify_outreach_copy(draft, rules)
            history.append(AttemptTrace(attempt=attempt, copy_text=draft, verification=verification))

            self.logger.info(
                "Attempt %d/%d for %s: passed=%s, body_words=%d, body_chars=%d, subject_chars=%s",
                attempt,
                self.max_attempts,
                prospect.company_name,
                verification.passed,
                verification.metrics.body_words,
                verification.metrics.body_chars,
                verification.metrics.subject_chars,
            )

            if verification.passed:
                saved = False
                if output_path is not None:
                    save_approved_outreach(
                        output_path,
                        prospect,
                        draft,
                        verification,
                        attempts_used=attempt,
                    )
                    saved = True
                    self.logger.info("Approved outreach saved to %s", output_path)

                return VerificationRunResult(
                    prospect=prospect,
                    rules=rules,
                    passed=True,
                    saved=saved,
                    output_path=output_path if saved else None,
                    approved_copy=draft,
                    attempts_used=attempt,
                    history=history,
                )

            self.logger.warning(
                "Attempt %d/%d rejected for %s:\n%s",
                attempt,
                self.max_attempts,
                prospect.company_name,
                verification.feedback,
            )
            previous_copy = draft
            feedback = verification.feedback

        self.logger.error(
            "Verification failed for %s after %d attempts; blocking save.",
            prospect.company_name,
            self.max_attempts,
        )
        if raise_on_failure:
            raise VerificationFailedError(
                f"Outreach copy for {prospect.company_name} failed length rules after {self.max_attempts} attempts."
            )

        return VerificationRunResult(
            prospect=prospect,
            rules=rules,
            passed=False,
            saved=False,
            output_path=None,
            approved_copy=None,
            attempts_used=self.max_attempts,
            history=history,
        )


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for running the outreach verification loop."""
    base_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Run an agentic verification loop checking outreach copy against length rules before saving."
    )
    parser.add_argument("--company", default="Acme Labs", help="Prospect company name.")
    parser.add_argument("--contact", default="Maya", help="Prospect contact first name.")
    parser.add_argument("--role", default="VP of Growth", help="Prospect contact role.")
    parser.add_argument(
        "--pain-point",
        default="manual lead enrichment slowing down outbound follow-ups",
        help="Prospect pain point.",
    )
    parser.add_argument(
        "--value-prop",
        default="automated RSS signal enrichment and instant CRM routing",
        help="Product value proposition.",
    )
    parser.add_argument("--min-words", type=int, default=45, help="Minimum body words.")
    parser.add_argument("--max-words", type=int, default=90, help="Maximum body words.")
    parser.add_argument("--max-chars", type=int, default=650, help="Maximum body characters.")
    parser.add_argument("--max-subject-chars", type=int, default=60, help="Maximum subject chars.")
    parser.add_argument("--max-attempts", type=int, default=DEFAULT_MAX_ATTEMPTS, help="Max loop attempts.")
    parser.add_argument(
        "--output",
        type=Path,
        default=base_dir / "output" / "approved_outreach.json",
        help="Path to save verified outreach JSON.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Use the deterministic offline generator instead of calling Gemini.",
    )
    args = parser.parse_args(argv)

    logger = setup_logging(base_dir / "outreach_loop.log")
    rules = LengthRules(
        min_words=args.min_words,
        max_words=args.max_words,
        max_chars=args.max_chars,
        max_subject_chars=args.max_subject_chars,
    )
    prospect = ProspectContext(
        company_name=args.company,
        contact_name=args.contact,
        role=args.role,
        pain_point=args.pain_point,
        value_prop=args.value_prop,
    )
    generator: CopyGenerator = (
        DryRunRefiningGenerator() if args.dry_run else GeminiCopyGenerator(logger=logger)
    )
    agent = OutreachVerificationAgent(generator, max_attempts=args.max_attempts, logger=logger)
    result = agent.run(prospect, rules, output_path=args.output)
    print(
        json.dumps(
            {
                "passed": result.passed,
                "saved": result.saved,
                "attempts_used": result.attempts_used,
                "output_path": str(result.output_path) if result.output_path else None,
            },
            indent=2,
        )
    )
    return 0 if result.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
