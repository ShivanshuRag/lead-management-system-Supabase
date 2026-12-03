import json
import os
import re
from typing import Any, Dict, List, Literal, Optional

import requests
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field, ValidationError, field_validator

# Load environment variables from .env if present
load_dotenv()

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")

# Lazily initialized Gemini client so importing this module without a key does not crash
gemini_client: Optional[genai.Client] = None


def _get_api_key(current_value: Optional[str], *env_names: str) -> Optional[str]:
    """Return an explicit API key or look it up from the given environment variables."""
    if current_value:
        return current_value
    for name in env_names:
        value = os.getenv(name)
        if value:
            return value
    return None


def get_gemini_client() -> genai.Client:
    """Return a configured Gemini client, initializing it on first use."""
    global gemini_client
    if gemini_client is not None:
        return gemini_client

    api_key = _get_api_key(GEMINI_API_KEY, "GEMINI_API_KEY", "GOOGLE_API_KEY")
    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY (or GOOGLE_API_KEY) is not set. "
            "Set it in your environment or .env file."
        )

    gemini_client = genai.Client(api_key=api_key)
    return gemini_client


def _normalize_tech_stack_list(value: Any) -> List[str]:
    """Normalize tech_stack values (None, comma-separated string, or list) into a list of strings."""
    if value is None:
        return []
    if isinstance(value, str):
        return [item.strip() for item in value.split(",") if item.strip()]
    if isinstance(value, list):
        return [
            str(item).strip()
            for item in value
            if item is not None and str(item).strip()
        ]
    raise ValueError("tech_stack must be a list of strings")


class ExtractedData(BaseModel):
    """Validated structure for prospect insights extracted by DeepSeek."""

    company_name: str = Field(min_length=1, description="Extracted company name")
    tech_stack: List[str] = Field(
        default_factory=list,
        description="List of technologies identified",
    )
    sentiment: Literal["Positive", "Neutral", "Negative"] = Field(
        description="Overall sentiment: Positive, Neutral, or Negative"
    )

    @field_validator("company_name")
    @classmethod
    def _validate_company_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("company_name must not be empty")
        return cleaned

    @field_validator("tech_stack", mode="before")
    @classmethod
    def _normalize_tech_stack(cls, value: Any) -> List[str]:
        return _normalize_tech_stack_list(value)

    @field_validator("sentiment", mode="before")
    @classmethod
    def _normalize_sentiment(cls, value: Any) -> str:
        if not isinstance(value, str):
            raise ValueError("sentiment must be a string")
        normalized = value.strip().capitalize()
        if normalized not in {"Positive", "Neutral", "Negative"}:
            raise ValueError("sentiment must be Positive, Neutral, or Negative")
        return normalized


def _strip_json_fences(raw_content: str) -> str:
    """Remove optional Markdown code fences around a JSON payload."""
    stripped = raw_content.strip()
    match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", stripped, flags=re.DOTALL | re.IGNORECASE)
    return match.group(1) if match else stripped


def route_to_deepseek_extraction(raw_text: str) -> Dict[str, Any]:
    """
    Task 1: Bulk data extraction & structuring using DeepSeek API.
    DeepSeek handles structured JSON extraction cost-effectively.
    """
    if not raw_text or not raw_text.strip():
        print("DeepSeek Extraction Error: Input text is empty.")
        return {}

    api_key = _get_api_key(DEEPSEEK_API_KEY, "DEEPSEEK_API_KEY")
    if not api_key:
        print("DeepSeek Extraction Error: DEEPSEEK_API_KEY is not set.")
        return {}

    url = "https://api.deepseek.com/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    payload = {
        "model": "deepseek-chat",
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a data extraction engine. Extract insights from the text into strict JSON "
                    "matching this exact schema: "
                    '{"company_name": string, "tech_stack": string[], '
                    '"sentiment": "Positive" | "Neutral" | "Negative"}.'
                ),
            },
            {
                "role": "user",
                "content": raw_text,
            },
        ],
        "response_format": {"type": "json_object"},
        "temperature": 0.1,
    }

    try:
        response = requests.post(url, headers=headers, json=payload, timeout=30)
        response.raise_for_status()
        result = response.json()
        content = result["choices"][0]["message"]["content"]
        parsed = json.loads(_strip_json_fences(content))
        validated = ExtractedData.model_validate(parsed)
        return validated.model_dump()
    except (
        requests.RequestException,
        KeyError,
        IndexError,
        TypeError,
        json.JSONDecodeError,
        ValidationError,
    ) as e:
        print(f"DeepSeek Extraction Error: {e}")
        return {}


def route_to_gemini_copywriting(structured_data: Dict[str, Any]) -> str:
    """
    Task 2: High-tier copywriting and creative synthesis using Gemini.
    Gemini generates personalized outreach copy based on extracted insights.
    """
    company_name = structured_data.get("company_name") or "Unknown Company"
    try:
        tech_stack_list = _normalize_tech_stack_list(structured_data.get("tech_stack"))
    except ValueError:
        tech_stack_list = []

    tech_stack_str = ", ".join(tech_stack_list) if tech_stack_list else "Not specified"
    sentiment = structured_data.get("sentiment") or "Neutral"

    prompt = f"""
    Using the following extracted prospect data, write a highly engaging, personalized B2B outreach email copy:
    - Company Name: {company_name}
    - Tech Stack: {tech_stack_str}
    - Sentiment: {sentiment}

    Keep the tone professional, friendly, and conversion-focused.
    """

    try:
        client = get_gemini_client()
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.7,
                max_output_tokens=1024,
            ),
        )
        generated_text = (response.text or "").strip()
        if not generated_text:
            raise ValueError("Gemini returned an empty response.")
        return generated_text
    except Exception as e:
        print(f"Gemini Copywriting Error: {e}")
        return ""


def hybrid_pipeline_processor(raw_data_batch: List[str]) -> List[Dict[str, Any]]:
    """
    Orchestrator function routing items to DeepSeek (extraction)
    and then handing structured insights to Gemini (generation).
    """
    processed_results: List[Dict[str, Any]] = []

    for idx, raw_text in enumerate(raw_data_batch, 1):
        print(f"\n--- Processing Record {idx} ---")

        # Step 1: Route to DeepSeek for heavy structural data extraction
        print("Routing to DeepSeek for data extraction...")
        extracted_info = route_to_deepseek_extraction(raw_text)
        print(f"Extracted: {extracted_info}")

        if not extracted_info:
            continue

        # Step 2: Route structured output to Gemini for high-tier copy generation
        print("Routing structured insights to Gemini for copy generation...")
        generated_copy = route_to_gemini_copywriting(extracted_info)
        if not generated_copy:
            continue

        processed_results.append({
            "record_id": idx,
            "extraction": extracted_info,
            "copy": generated_copy,
        })
        print(f"Generated Copy Preview:\n{generated_copy[:150]}...")

    return processed_results


if __name__ == "__main__":
    # Sample bulk raw data inputs (e.g., messy customer feedback / scraped CRM notes)
    sample_batch = [
        "Acme Corp recently migrated their backend infrastructure to Python and Docker. The engineering team expressed massive satisfaction with the speed improvements.",
        "Nexus Software is currently struggling with legacy PHP systems and monolithic architecture, showing quite a lot of friction and negative developer sentiment.",
    ]

    results = hybrid_pipeline_processor(sample_batch)
    print(f"\nSuccessfully processed {len(results)} records through the hybrid pipeline.")