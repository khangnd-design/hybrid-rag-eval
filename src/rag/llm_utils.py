import time
from typing import TypeVar

from google import genai
from google.genai import errors, types
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)

RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


def generate_structured_with_fallback(
    client: genai.Client,
    models: list[str],
    prompt: str,
    system_instruction: str,
    response_schema: type[T],
    max_retries_per_model: int = 2,
    base_delay_sec: float = 1.0,
) -> T:
    """Call Gemini Structured Outputs with retry + model fallback on transient 429/503 errors."""
    last_error: Exception | None = None

    for model_name in models:
        for attempt in range(max_retries_per_model):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction,
                        temperature=0.0,
                        response_mime_type="application/json",
                        response_schema=response_schema,
                    ),
                )
                if not response.text:
                    raise RuntimeError(f"Model '{model_name}' returned an empty response.")
                return response_schema.model_validate_json(response.text)
            except errors.APIError as exc:
                last_error = exc
                status_code = getattr(exc, "code", None)
                if status_code not in RETRYABLE_STATUS_CODES:
                    raise
                if attempt + 1 < max_retries_per_model:
                    time.sleep(base_delay_sec * (2**attempt))
                # Otherwise move on to the next fallback model

    raise RuntimeError(f"All Gemini models failed ({models}). Last error: {last_error}") from last_error
