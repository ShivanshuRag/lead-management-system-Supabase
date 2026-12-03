# Agentic Outreach Verification Loop

Generates B2B outreach copy and runs an iterative **generate -> verify -> critique/refine** loop against explicit length and formatting rules before allowing persistence to disk.

## Key Guarantees
- **Deterministic Length Gate**: Counts words, characters, sentences, and subject line length programmatically—never relies on LLM self-reported counts.
- **Targeted Refinement Feedback**: On any rule violation, computes exact deltas (e.g., `+18 words needed` or `-42 words to trim`) and feeds them back into the next generation attempt.
- **Strict Save Gate**: Unverified copy is never written to the approved output file (`approved_outreach.json`). If `max_attempts` is exhausted without passing, saving is blocked.

## Run
```bash
# Offline demo run (uses deterministic template refiner, no API key needed)
../rss-enrichment-pipeline/.venv/bin/python outreach_agent.py --dry-run

# Live Gemini run (reads GEMINI_API_KEY from .env)
../rss-enrichment-pipeline/.venv/bin/python outreach_agent.py
```

## Run Tests
```bash
../rss-enrichment-pipeline/.venv/bin/pytest -v tests/test_outreach_agent.py
```
