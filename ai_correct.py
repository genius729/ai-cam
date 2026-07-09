from __future__ import annotations

import json
import logging
import re
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

import requests

from config import CONFIG, AppConfig
from utils import normalize_text


SYSTEM_PROMPT = """당신은 OCR 문장 보정 전문가입니다.

다음 규칙을 반드시 지키세요.

1. OCR 오타를 수정합니다.
2. 맞춤법을 수정합니다.
3. 띄어쓰기를 자연스럽게 수정합니다.
4. 문법을 자연스럽게 수정합니다.
5. 줄바꿈을 제거하고 읽기 좋은 한 문장 또는 문단으로 정리합니다.
6. OCR 과정에서 섞인 불필요한 특수문자를 제거합니다.
7. 원문의 의미를 변경하지 않습니다.
8. 숫자는 원문 그대로 유지합니다.
9. 영어와 고유명사는 원문 그대로 유지합니다.
10. 새 내용을 추가하거나 추측하지 않습니다.
11. 출력은 수정된 문장만 합니다.
12. 설명, 머리말, 따옴표, 목록 표시는 출력하지 않습니다.
13. 하나의 글이 자연스러워야 합니다. 문장이 끊기거나 어색하면 안 됩니다.
"""


_CACHE_LIMIT = 128
_CORRECTION_CACHE: OrderedDict[str, str] = OrderedDict()


class OpenAIError(RuntimeError):
    pass


class RateLimitError(OpenAIError):
    pass


class AuthenticationError(OpenAIError):
    pass


class APITimeoutError(OpenAIError):
    pass


class GeminiError(RuntimeError):
    pass


class AICorrectionError(RuntimeError):
    def __init__(self, message: str, *, user_message: str | None = None) -> None:
        super().__init__(message)
        self.user_message = user_message


@dataclass(frozen=True)
class WordConfidence:
    text: str
    confidence: float


def clean_text(text: str | None) -> str:
    """Clean OCR/AI text without changing its meaning."""

    if text is None:
        return ""

    cleaned = str(text).strip()
    cleaned = re.sub(r"[|_#@`~^*=<>\\{}\[\]\"'“”‘’]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    cleaned = re.sub(r"\s+([,.!?;:])", r"\1", cleaned)
    cleaned = cleaned.strip()

    if cleaned and not re.search(r"[.!?。！？]$", cleaned):
        cleaned += "."

    return cleaned


def validate_text(text: str | None, *, allow_numbers_only: bool = False, min_length: int = 2) -> bool:
    """Return False for empty, one-letter, special-only, or numeric-only OCR text."""

    cleaned = normalize_text(text)
    if len(cleaned) < min_length:
        return False

    has_letter = bool(re.search(r"[A-Za-z가-힣]", cleaned))
    has_digit = bool(re.search(r"\d", cleaned))
    has_readable_char = has_letter or has_digit
    if not has_readable_char:
        return False

    if not allow_numbers_only and has_digit and not has_letter:
        return False

    return True


def local_correct_text(text: str | None) -> str:
    """Deterministic fallback when AI providers are unavailable."""

    if text is None:
        return ""

    cleaned = str(text)
    cleaned = re.sub(r"[^\w\s가-힣.,:;!?()/%+-]", " ", cleaned, flags=re.UNICODE)
    cleaned = re.sub(r"\s+([.,:;!?])", r"\1", cleaned)
    cleaned = re.sub(r"([.,:;!?])(?=[^\s])", r"\1 ", cleaned)
    cleaned = re.sub(r"[ \t]+", " ", cleaned)

    lines = []
    for line in cleaned.splitlines():
        line = normalize_text(line)
        if line:
            lines.append(line)

    joined = " ".join(lines)
    joined = re.sub(r"\s+", " ", joined).strip()
    if joined and not re.search(r"[.!?]$", joined):
        joined += "."
    return joined


def cache_result(raw_text: str, corrected_text: str) -> None:
    key = normalize_text(raw_text)
    value = clean_text(corrected_text)
    if not key or not value:
        return

    # Small LRU cache prevents repeated API calls for identical OCR output.
    _CORRECTION_CACHE[key] = value
    _CORRECTION_CACHE.move_to_end(key)
    while len(_CORRECTION_CACHE) > _CACHE_LIMIT:
        _CORRECTION_CACHE.popitem(last=False)


def correct_text(
    raw_text: str,
    *,
    config: AppConfig = CONFIG,
    confidence: float | None = None,
    word_confidences: list[WordConfidence] | None = None,
    logger: logging.Logger | None = None,
) -> str:
    """Correct OCR text through OpenAI, then Gemini fallback, and return only corrected text."""

    active_logger = logger or logging.getLogger("ocr_voice_glasses")

    if not validate_text(raw_text, min_length=config.min_ocr_length):
        raise AICorrectionError("Invalid OCR text", user_message=config.ai_correction_failed_message)

    cache_key = normalize_text(raw_text)
    cached = _CORRECTION_CACHE.get(cache_key)
    if cached:
        active_logger.info("AI cache hit")
        _CORRECTION_CACHE.move_to_end(cache_key)
        return cached

    active_logger.info("AI Start")
    errors: list[str] = []
    openai_exhausted = False

    if config.openai_api_key:
        try:
            corrected_text = _correct_with_openai(
                raw_text,
                config=config,
                confidence=confidence,
                word_confidences=word_confidences,
                logger=active_logger,
            )
            return _validate_cache_and_return(raw_text, corrected_text)
        except AICorrectionError as exc:
            openai_exhausted = True
            errors.append(f"OpenAI: {exc}")
            active_logger.exception("OpenAI correction failed")
    else:
        active_logger.warning("OPENAI_API_KEY is not set. Skipping OpenAI provider.")

    if config.gemini_api_key:
        try:
            corrected_text = _correct_with_gemini(
                raw_text,
                config=config,
                confidence=confidence,
                word_confidences=word_confidences,
                logger=active_logger,
            )
            return _validate_cache_and_return(raw_text, corrected_text)
        except AICorrectionError as exc:
            errors.append(f"Gemini: {exc}")
            active_logger.exception("Gemini correction failed")
    else:
        active_logger.warning("GEMINI_API_KEY is not set. Skipping Gemini provider.")

    message = "; ".join(errors) or "No AI provider is configured"
    if openai_exhausted and not config.gemini_api_key:
        user_message = config.ai_server_unavailable_message
    else:
        user_message = config.ai_correction_failed_message
    raise AICorrectionError(message, user_message=user_message)


def validate_ai_result(text: str | None) -> bool:
    return bool(normalize_text(text))


def _validate_cache_and_return(raw_text: str, corrected_text: str) -> str:
    if not validate_ai_result(corrected_text):
        raise AICorrectionError("AI returned empty or invalid text", user_message=CONFIG.ai_correction_failed_message)

    cleaned = clean_text(corrected_text)
    cache_result(raw_text, cleaned)
    return cleaned


def _correct_with_openai(
    raw_text: str,
    *,
    config: AppConfig,
    confidence: float | None,
    word_confidences: list[WordConfidence] | None,
    logger: logging.Logger,
) -> str:
    url = "https://api.openai.com/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {config.openai_api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": config.openai_model,
        "temperature": 0.1,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": _build_user_prompt(raw_text, confidence, word_confidences)},
        ],
    }

    return _post_with_retry(
        provider_name="OpenAI",
        url=url,
        headers=headers,
        payload=payload,
        timeout=config.openai_timeout,
        max_retries=config.openai_max_retries,
        initial_delay=config.ai_retry_initial_delay,
        max_delay=config.ai_retry_max_delay,
        logger=logger,
        parser=lambda data: data["choices"][0]["message"]["content"],
    )


def _correct_with_gemini(
    raw_text: str,
    *,
    config: AppConfig,
    confidence: float | None,
    word_confidences: list[WordConfidence] | None,
    logger: logging.Logger,
) -> str:
    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"{config.gemini_model}:generateContent?key={config.gemini_api_key}"
    )
    payload = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {
                        "text": (
                            f"{SYSTEM_PROMPT}\n\n"
                            f"{_build_user_prompt(raw_text, confidence, word_confidences)}"
                        )
                    }
                ],
            }
        ],
        "generationConfig": {"temperature": 0.1},
    }

    return _post_with_retry(
        provider_name="Gemini",
        url=url,
        headers={"Content-Type": "application/json"},
        payload=payload,
        timeout=config.gemini_timeout,
        max_retries=config.gemini_max_retries,
        initial_delay=config.ai_retry_initial_delay,
        max_delay=config.ai_retry_max_delay,
        logger=logger,
        parser=lambda data: data["candidates"][0]["content"]["parts"][0]["text"],
    )


def _post_with_retry(
    *,
    provider_name: str,
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout: int,
    max_retries: int,
    initial_delay: float,
    max_delay: float,
    logger: logging.Logger,
    parser,
) -> str:
    delay = initial_delay
    last_error: Exception | None = None

    for attempt in range(1, max_retries + 1):
        try:
            response = requests.post(url, headers=headers, json=payload, timeout=timeout)
            if response.status_code == 401:
                raise AuthenticationError(f"{provider_name} authentication failed")
            if response.status_code == 429:
                raise RateLimitError(f"{provider_name} rate limit: HTTP 429")
            if response.status_code >= 500:
                raise OpenAIError(f"{provider_name} server error: HTTP {response.status_code}")

            response.raise_for_status()
            data: dict[str, Any] = response.json()
            corrected_text = parser(data)
            if not isinstance(corrected_text, str) or not corrected_text.strip():
                raise AICorrectionError(f"{provider_name} returned empty response")

            logger.info("AI Success (%s)", provider_name)
            return corrected_text

        except (RateLimitError, APITimeoutError, OpenAIError) as exc:
            last_error = exc
            if attempt >= max_retries:
                break
            logger.warning("AI Retry %s (%s): %s", attempt, provider_name, exc)
            time.sleep(delay)
            delay = min(delay * 2, max_delay)
        except requests.exceptions.Timeout as exc:
            last_error = APITimeoutError(f"{provider_name} timeout")
            if attempt >= max_retries:
                break
            logger.warning("AI Retry %s (%s): timeout", attempt, provider_name)
            time.sleep(delay)
            delay = min(delay * 2, max_delay)
        except requests.exceptions.ConnectionError as exc:
            last_error = exc
            if attempt >= max_retries:
                break
            logger.warning("AI Retry %s (%s): connection error", attempt, provider_name)
            time.sleep(delay)
            delay = min(delay * 2, max_delay)
        except requests.exceptions.HTTPError as exc:
            last_error = exc
            raise AICorrectionError(f"{provider_name} API HTTP error: {exc}") from exc
        except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as exc:
            last_error = exc
            raise AICorrectionError(f"{provider_name} response parsing error") from exc
        except (KeyError, IndexError, TypeError) as exc:
            last_error = exc
            raise AICorrectionError(f"{provider_name} response format error") from exc
        except requests.exceptions.RequestException as exc:
            last_error = exc
            raise AICorrectionError(f"{provider_name} API request error") from exc

    raise AICorrectionError(
        f"{provider_name} retry exhausted: {last_error}",
        user_message=CONFIG.ai_server_unavailable_message,
    )


def _build_user_prompt(
    raw_text: str,
    confidence: float | None,
    word_confidences: list[WordConfidence] | None,
) -> str:
    confidence_lines: list[str] = []
    if confidence is not None:
        confidence_lines.append(f"전체 OCR 평균 confidence: {confidence:.2f}")

    if word_confidences:
        confidence_lines.append("단어별 confidence:")
        for item in word_confidences[:80]:
            confidence_lines.append(f"- {item.text}: {item.confidence:.2f}")

    confidence_guide = "\n".join(confidence_lines) or "confidence 정보 없음"

    return (
        "아래 OCR 결과를 보정하세요.\n"
        "confidence가 높은 단어는 최대한 유지하고, confidence가 낮은 단어만 문맥에 맞게 조심스럽게 수정하세요.\n\n"
        f"{confidence_guide}\n\n"
        "OCR 원문:\n"
        f"{raw_text}"
    )


class AICorrector:
    """Correct OCR text through AI providers and cache repeated results."""

    def __init__(self, config: AppConfig = CONFIG, logger: logging.Logger | None = None) -> None:
        self.config = config
        self.logger = logger or logging.getLogger("ocr_voice_glasses")

    def correct(
        self,
        raw_text: str,
        *,
        confidence: float | None = None,
        word_confidences: list[WordConfidence] | None = None,
    ) -> str:
        return correct_text(
            raw_text,
            config=self.config,
            confidence=confidence,
            word_confidences=word_confidences,
            logger=self.logger,
        )
