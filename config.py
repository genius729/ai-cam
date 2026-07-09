from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # Keeps the app runnable until python-dotenv is installed.
    load_dotenv = None


BASE_DIR = Path(__file__).resolve().parent

# Load .env before AppConfig reads environment variables.
# API keys must be provided through the environment, never hardcoded in source.
if load_dotenv:
    load_dotenv(BASE_DIR / ".env")


def _default_tesseract_cmd() -> str | None:
    env_cmd = os.getenv("TESSERACT_CMD")
    if env_cmd and Path(env_cmd).exists():
        return env_cmd

    candidates = (
        Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe"),
        Path(r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"),
    )
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    return env_cmd


@dataclass(frozen=True)
class AppConfig:
    """Application settings kept in one place for easy maintenance."""

    base_dir: Path = BASE_DIR
    capture_dir: Path = BASE_DIR / "capture"
    temp_dir: Path = BASE_DIR / "temp"
    logs_dir: Path = BASE_DIR / "logs"
    debug_dir: Path = BASE_DIR / "debug"

    camera_index: int = int(os.getenv("CAMERA_INDEX", "0"))
    camera_scan_indices: tuple[int, ...] = tuple(
        int(value.strip())
        for value in os.getenv("CAMERA_SCAN_INDICES", "0,1,2,3,4").split(",")
        if value.strip()
    )
    camera_width: int = int(os.getenv("CAMERA_WIDTH", "1280"))
    camera_height: int = int(os.getenv("CAMERA_HEIGHT", "720"))
    camera_use_highest_resolution: bool = os.getenv("CAMERA_USE_HIGHEST_RESOLUTION", "true").lower() == "true"
    preview_max_width: int = int(os.getenv("PREVIEW_MAX_WIDTH", "960"))
    preview_max_height: int = int(os.getenv("PREVIEW_MAX_HEIGHT", "540"))
    camera_resolution_candidates: tuple[tuple[int, int], ...] = (
        (1920, 1080),
        (1600, 900),
        (1280, 720),
        (640, 480),
    )
    camera_focus_delay_seconds: float = float(os.getenv("CAMERA_FOCUS_DELAY_SECONDS", "0.4"))
    camera_focus_sample_count: int = int(os.getenv("CAMERA_FOCUS_SAMPLE_COUNT", "8"))
    preview_document_min_area_ratio: float = float(os.getenv("PREVIEW_DOCUMENT_MIN_AREA_RATIO", "0.16"))
    preview_document_ready_area_ratio: float = float(os.getenv("PREVIEW_DOCUMENT_READY_AREA_RATIO", "0.24"))
    preview_guidance_tts_interval_seconds: float = float(os.getenv("PREVIEW_GUIDANCE_TTS_INTERVAL_SECONDS", "8.0"))
    camera_window_name: str = "OCR Voice Glasses - SPACE/ENTER: Capture, Q/ESC: Exit"
    result_window_name: str = "OCR Result"
    result_display_seconds: float = float(os.getenv("RESULT_DISPLAY_SECONDS", "2.0"))
    camera_backend_timeout_seconds: float = float(os.getenv("CAMERA_BACKEND_TIMEOUT_SECONDS", "2.0"))
    camera_total_timeout_seconds: float = float(os.getenv("CAMERA_TOTAL_TIMEOUT_SECONDS", "30.0"))
    camera_retry_seconds: float = float(os.getenv("CAMERA_RETRY_SECONDS", "3.0"))

    capture_keys: tuple[int, ...] = (13, 32)  # Enter, Space
    exit_keys: tuple[int, ...] = (27, ord("q"), ord("Q"))  # ESC, q, Q

    min_text_components: int = int(os.getenv("MIN_TEXT_COMPONENTS", "8"))
    min_ocr_length: int = int(os.getenv("MIN_OCR_LENGTH", "2"))
    dark_threshold: float = float(os.getenv("DARK_THRESHOLD", "45"))
    bright_threshold: float = float(os.getenv("BRIGHT_THRESHOLD", "235"))
    blur_threshold: float = float(os.getenv("BLUR_THRESHOLD", "35"))

    tesseract_cmd: str | None = _default_tesseract_cmd()
    tessdata_dir: Path = Path(os.getenv("TESSDATA_DIR", str(BASE_DIR / "tessdata")))
    tesseract_lang: str = os.getenv("TESSERACT_LANG", "kor+eng")
    tesseract_config: str = os.getenv("TESSERACT_CONFIG", "--oem 3 --psm 6")
    ocr_confidence_threshold: float = float(os.getenv("OCR_CONFIDENCE_THRESHOLD", "60"))
    ocr_min_hangul_ratio: float = float(os.getenv("OCR_MIN_HANGUL_RATIO", "0.20"))
    ocr_max_noise_ratio: float = float(os.getenv("OCR_MAX_NOISE_RATIO", "0.28"))
    ocr_max_retries: int = int(os.getenv("OCR_MAX_RETRIES", "3"))
    ocr_use_easyocr: bool = os.getenv("OCR_USE_EASYOCR", "true").lower() == "true"
    ocr_use_paddleocr: bool = os.getenv("OCR_USE_PADDLEOCR", "true").lower() == "true"
    ocr_try_tesseract_variants: bool = os.getenv("OCR_TRY_TESSERACT_VARIANTS", "true").lower() == "true"
    preprocess_use_easyocr_detection: bool = os.getenv("PREPROCESS_USE_EASYOCR_DETECTION", "false").lower() == "true"
    ocr_upscale_factor: int = int(os.getenv("OCR_UPSCALE_FACTOR", "3"))
    ocr_small_text_upscale_factor: int = int(os.getenv("OCR_SMALL_TEXT_UPSCALE_FACTOR", "4"))
    roi_upscale_factor: int = int(os.getenv("ROI_UPSCALE_FACTOR", "3"))
    roi_small_text_upscale_factor: int = int(os.getenv("ROI_SMALL_TEXT_UPSCALE_FACTOR", "3"))
    roi_padding_pixels: int = int(os.getenv("ROI_PADDING_PIXELS", "10"))
    roi_min_text_density: float = float(os.getenv("ROI_MIN_TEXT_DENSITY", "0.015"))
    roi_max_text_density: float = float(os.getenv("ROI_MAX_TEXT_DENSITY", "0.45"))
    roi_min_score: float = float(os.getenv("ROI_MIN_SCORE", "0.12"))
    small_roi_height_threshold: int = int(os.getenv("SMALL_ROI_HEIGHT_THRESHOLD", "60"))

    openai_api_key: str | None = os.getenv("OPENAI_API_KEY") or None
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    openai_timeout: int = int(os.getenv("OPENAI_TIMEOUT", "12"))
    openai_max_retries: int = int(os.getenv("OPENAI_MAX_RETRIES", "2"))
    ai_retry_initial_delay: float = float(os.getenv("AI_RETRY_INITIAL_DELAY", "0.5"))
    ai_retry_max_delay: float = float(os.getenv("AI_RETRY_MAX_DELAY", "2.0"))
    gemini_api_key: str | None = os.getenv("GEMINI_API_KEY") or None
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")
    gemini_timeout: int = int(os.getenv("GEMINI_TIMEOUT", "12"))
    gemini_max_retries: int = int(os.getenv("GEMINI_MAX_RETRIES", "1"))
    require_ai_api: bool = os.getenv("REQUIRE_AI_API", "false").lower() == "true"

    tts_voice: str = os.getenv("TTS_VOICE", "ko-KR-SunHiNeural")
    tts_rate: str = os.getenv("TTS_RATE", "+0%")
    tts_volume: str = os.getenv("TTS_VOLUME", "+0%")

    no_text_message: str = "\uae00\uc790\ub97c \ucc3e\uc9c0 \ubabb\ud588\uc2b5\ub2c8\ub2e4."
    ocr_failed_message: str = "\uae00\uc790\ub97c \uc77d\uc9c0 \ubabb\ud588\uc2b5\ub2c8\ub2e4."
    ocr_retry_message: str = (
        "\uae00\uc790\ub97c \uc815\ud655\ud788 \uc778\uc2dd\ud558\uc9c0 \ubabb\ud588\uc2b5\ub2c8\ub2e4.\n"
        "\uce74\uba54\ub77c\ub97c \uc870\uae08 \ub354 \uac00\uae4c\uc774 \uac00\uc838\uac00\uace0\n"
        "\ubb38\uc11c\ub97c \ud654\uba74 \uc911\uc559\uc5d0 \ub9de\ucd98 \ub4a4 \ub2e4\uc2dc \ucd2c\uc601\ud574\uc8fc\uc138\uc694."
    )
    ai_failed_message: str = "AI \ubb38\uc7a5 \ubcf4\uc815\uc5d0 \uc2e4\ud328\ud588\uc2b5\ub2c8\ub2e4."
    ai_server_unavailable_message: str = (
        "AI \uc11c\ubc84\uc5d0 \uc77c\uc2dc\uc801\uc73c\ub85c \uc5f0\uacb0\ud560 \uc218 \uc5c6\uc2b5\ub2c8\ub2e4.\n"
        "\uc7a0\uc2dc \ud6c4 \ub2e4\uc2dc \uc2dc\ub3c4\ud574\uc8fc\uc138\uc694."
    )
    ai_correction_failed_message: str = "\ubb38\uc7a5\uc744 \ubcf4\uc815\ud558\uc9c0 \ubabb\ud588\uc2b5\ub2c8\ub2e4."
    tts_failed_message: str = "\uc74c\uc131 \ucd9c\ub825\uc5d0 \uc2e4\ud328\ud588\uc2b5\ub2c8\ub2e4."
    ocr_model_failed_message: str = "OCR \ubaa8\ub378 \ub85c\ub529\uc5d0 \uc2e4\ud328\ud588\uc2b5\ub2c8\ub2e4."
    camera_failed_message: str = "\uce74\uba54\ub77c \uc624\ub958\uac00 \ubc1c\uc0dd\ud588\uc2b5\ub2c8\ub2e4."
    image_save_failed_message: str = "\uc774\ubbf8\uc9c0 \uc800\uc7a5\uc5d0 \uc2e4\ud328\ud588\uc2b5\ub2c8\ub2e4."
    processing_failed_message: str = "\ucc98\ub9ac \uc911 \uc624\ub958\uac00 \ubc1c\uc0dd\ud588\uc2b5\ub2c8\ub2e4."


CONFIG = AppConfig()
