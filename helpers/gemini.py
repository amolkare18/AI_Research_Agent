"""
helpers/gemini.py
Small wrapper around Gemini's text-generation API.
"""

import json
import os
import logging
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from langsmith import traceable
from langsmith.run_helpers import get_current_run_tree

from helpers.logging_utils import get_logger, preview_text
from helpers.telemetry import record_gemini_usage

DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash")
FALLBACK_MODELS = [
    "gemini-3.5-flash",
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
]

logger = get_logger(__name__)
RETRYABLE_HTTP_STATUS_CODES = {429, 500, 502, 503, 504}


def _first_int(mapping: dict, keys: tuple[str, ...]):
    for key in keys:
        value = mapping.get(key)
        if value is not None:
            try:
                return int(value)
            except (TypeError, ValueError):
                continue
    return None


def _extract_usage(payload: dict) -> dict:
    usage = payload.get("usageMetadata") or payload.get("usage_metadata") or {}
    prompt_tokens = _first_int(
        usage,
        (
            "promptTokenCount",
            "prompt_token_count",
            "inputTokenCount",
            "input_tokens",
        ),
    )
    output_tokens = _first_int(
        usage,
        (
            "candidatesTokenCount",
            "candidates_token_count",
            "outputTokenCount",
            "output_tokens",
        ),
    )
    total_tokens = _first_int(
        usage,
        ("totalTokenCount", "total_token_count", "total_tokens"),
    )
    if total_tokens is None and prompt_tokens is not None and output_tokens is not None:
        total_tokens = prompt_tokens + output_tokens
    return {
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
    }


def _extract_text(payload: dict) -> str:
    candidates = payload.get("candidates", [])
    for candidate in candidates:
        content = candidate.get("content", {})
        for part in content.get("parts", []):
            text = part.get("text")
            if text:
                return text.strip()
    return ""


@traceable(name="gemini_generate", run_type="llm")
def generate_gemini_text(
    prompt: str,
    *,
    max_output_tokens: int,
    model: str | None = None,
    temperature: float = 0.2,
    response_schema: dict | None = None,
) -> str:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set")

    requested_model = model or DEFAULT_MODEL
    model_candidates = [requested_model, *FALLBACK_MODELS]
    seen = set()
    unique_candidates = []
    for candidate in model_candidates:
        if candidate not in seen:
            seen.add(candidate)
            unique_candidates.append(candidate)

    logger.info(
        "Gemini request started model=%s fallbacks=%s max_output_tokens=%s temperature=%s",
        requested_model,
        unique_candidates,
        max_output_tokens,
        temperature,
    )

    last_error = None
    for model_name in unique_candidates:
        for structured_output in (True, False) if response_schema is not None else (False,):
            payload = {
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {
                    "maxOutputTokens": max_output_tokens,
                    "temperature": temperature,
                },
            }

            if structured_output:
                payload["generationConfig"]["responseFormat"] = {
                    "text": {
                        "mimeType": "application/json",
                        "schema": response_schema,
                    }
                }

            url = (
                "https://generativelanguage.googleapis.com/v1beta/models/"
                f"{model_name}:generateContent"
            )
            request = Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "x-goog-api-key": api_key,
                },
                method="POST",
            )

            try:
                with urlopen(request, timeout=120) as response:
                    response_payload = json.loads(response.read().decode("utf-8"))
                text = _extract_text(response_payload)
                if text:
                    usage = _extract_usage(response_payload)
                    record_gemini_usage(
                        model=model_name,
                        structured_output=structured_output,
                        prompt_tokens=usage["prompt_tokens"],
                        output_tokens=usage["output_tokens"],
                        total_tokens=usage["total_tokens"],
                    )
                    run_tree = get_current_run_tree()
                    if run_tree is not None:
                        run_tree.add_metadata(
                            {
                                "model": model_name,
                                "structured_output": structured_output,
                                "usage": usage,
                            }
                        )
                    logger.info(
                        "Gemini response received model=%s structured_output=%s chars=%s preview=%r",
                        model_name,
                        structured_output,
                        len(text),
                        preview_text(text, 200),
                    )
                    return text
                last_error = RuntimeError(
                    f"Gemini response did not contain text: {response_payload}"
                )
                logger.error(
                    "Gemini response had no text model=%s structured_output=%s payload=%s",
                    model_name,
                    structured_output,
                    response_payload,
                )
            except HTTPError as exc:
                detail = ""
                if exc.fp is not None:
                    detail = exc.fp.read().decode("utf-8", errors="ignore")
                if exc.code in (400, 404):
                    logger.warning(
                        "Gemini request rejected model=%s structured_output=%s status=%s detail=%s",
                        model_name,
                        structured_output,
                        exc.code,
                        detail or exc.reason,
                    )
                    last_error = RuntimeError(
                        f"Gemini request rejected for model '{model_name}': {detail or exc.reason}"
                    )
                    if structured_output:
                        logger.info(
                            "Retrying Gemini model=%s without structured output after schema rejection",
                            model_name,
                        )
                        continue
                    break
                if exc.code in RETRYABLE_HTTP_STATUS_CODES:
                    logger.warning(
                        "Gemini request temporarily unavailable model=%s structured_output=%s status=%s detail=%s",
                        model_name,
                        structured_output,
                        exc.code,
                        detail or exc.reason,
                    )
                    last_error = RuntimeError(
                        f"Gemini request temporarily unavailable for model '{model_name}': {detail or exc.reason}"
                    )
                    if structured_output:
                        logger.info(
                            "Retrying Gemini model=%s without structured output after transient failure",
                            model_name,
                        )
                        time.sleep(1)
                        continue
                    break
                logger.error(
                    "Gemini request failed model=%s structured_output=%s status=%s detail=%s",
                    model_name,
                    structured_output,
                    exc.code,
                    detail or exc.reason,
                )
                raise RuntimeError(
                    f"Gemini request failed with status {exc.code}: {detail or exc.reason}"
                ) from exc
            except URLError as exc:
                logger.error(
                    "Gemini network error model=%s structured_output=%s reason=%s",
                    model_name,
                    structured_output,
                    exc.reason,
                )
                raise RuntimeError(f"Gemini request failed: {exc.reason}") from exc

    if last_error is not None:
        logger.error("Gemini request exhausted all models last_error=%s", last_error)
        raise last_error

    raise RuntimeError("Gemini request failed for all candidate models")
