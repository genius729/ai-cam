from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
import pytesseract
from pytesseract import Output

from config import CONFIG, AppConfig
from utils import normalize_text


class OCRLoadError(RuntimeError):
    pass


@dataclass(frozen=True)
class OCRResult:
    raw_text: str
    confidence: float
    word_confidences: list[tuple[str, float]]
    engine: str = "Tesseract"
    hangul_ratio: float = 0.0
    noise_ratio: float = 1.0
    final_score: float = 0.0
    failure_reason: str = ""


@dataclass(frozen=True)
class _CandidateResult:
    text: str
    confidence: float
    word_confidences: list[tuple[str, float]]
    engine: str
    hangul_ratio: float = 0.0
    noise_ratio: float = 1.0
    final_score: float = 0.0


class TesseractOCREngine:
    """Hybrid ROI OCR engine: Paddle/EasyOCR first, Tesseract fallback."""

    BAD_PATTERNS = ("amg", "llll", "lll", "|||", "....", "____", "%%%%", "□□□□", "■■■")

    def __init__(self, config: AppConfig = CONFIG, logger: logging.Logger | None = None) -> None:
        self.config = config
        self.logger = logger or logging.getLogger("ocr_voice_glasses")
        self.easyocr_reader: Any | None = None
        self.paddle_ocr: Any | None = None

    def initialize(self) -> None:
        if self.config.tesseract_cmd:
            pytesseract.pytesseract.tesseract_cmd = self.config.tesseract_cmd
        if self.config.tessdata_dir.exists():
            os.environ["TESSDATA_PREFIX"] = str(self.config.tessdata_dir)

        tesseract_error: Exception | None = None
        tesseract_loaded = False
        try:
            version = pytesseract.get_tesseract_version()
            tesseract_loaded = True
            self.logger.info("Tesseract OCR Loaded: %s", version)
            self.logger.info("Tesseract tessdata: %s", self.config.tessdata_dir)
            self.logger.info("Tesseract language: %s", self.config.tesseract_lang)
        except Exception as exc:
            tesseract_error = exc
            self.logger.exception("Tesseract OCR loading failed")

        if self.config.ocr_use_easyocr:
            self._initialize_easyocr()
        else:
            self.logger.info("EasyOCR disabled for OCR. Set OCR_USE_EASYOCR=true to enable.")

        if self.config.ocr_use_paddleocr:
            self._initialize_paddleocr()
        else:
            self.logger.info("PaddleOCR disabled for OCR. Set OCR_USE_PADDLEOCR=true to enable.")

        if not tesseract_loaded and self.easyocr_reader is None and self.paddle_ocr is None:
            raise OCRLoadError("No OCR engine could be loaded") from tesseract_error

    def _initialize_easyocr(self) -> None:
        try:
            import easyocr

            self.easyocr_reader = easyocr.Reader(["ko", "en"], gpu=False, download_enabled=False)
            self.logger.info("EasyOCR Loaded")
        except ImportError:
            self.logger.info("EasyOCR is not installed. Skipping EasyOCR.")
        except Exception:
            self.easyocr_reader = None
            self.logger.exception("EasyOCR loading failed. Skipping EasyOCR.")

    def _initialize_paddleocr(self) -> None:
        try:
            from paddleocr import PaddleOCR

            self.paddle_ocr = PaddleOCR(use_angle_cls=True, lang="korean", show_log=False)
            self.logger.info("PaddleOCR Loaded")
        except ImportError:
            self.logger.info("PaddleOCR is not installed. Skipping PaddleOCR.")
        except Exception:
            self.paddle_ocr = None
            self.logger.exception("PaddleOCR loading failed. Skipping PaddleOCR.")

    def read(self, image: np.ndarray | Any) -> OCRResult:
        regions = getattr(image, "text_regions", None)
        if regions:
            return self._read_regions(regions)

        candidates = self._extract_candidate_images(image)
        best = self._read_best_from_candidates(candidates)
        if best is None:
            return OCRResult(raw_text="", confidence=0.0, word_confidences=[], failure_reason="No OCR engine returned text")
        failure_reason = "" if self._is_acceptable(best) else self._failure_reason(best)
        return OCRResult(
            best.text,
            best.confidence,
            best.word_confidences,
            best.engine,
            best.hangul_ratio,
            best.noise_ratio,
            best.final_score,
            failure_reason,
        )

    def _read_regions(self, regions: list[Any]) -> OCRResult:
        ordered_regions = sorted(regions, key=lambda region: (region.box[1], region.box[0]))
        lines: list[str] = []
        confidences: list[float] = []
        word_confidences: list[tuple[str, float]] = []
        engines: list[str] = []

        for index, region in enumerate(ordered_regions, start=1):
            self.logger.info("OCR Running")
            self.logger.info("ROI %s OCR Running", index)
            best = self._read_best_from_candidates(region.candidates[: self.config.ocr_max_retries])
            if best is None:
                continue

            if not self._is_acceptable(best):
                self.logger.warning("ROI %s rejected: %s", index, self._failure_reason(best))
                continue

            lines.append(best.text)
            confidences.append(best.confidence)
            word_confidences.extend(best.word_confidences)
            engines.append(best.engine)
            self.logger.info("Confidence : %.2f", best.confidence)

        raw_text = "\n".join(lines).strip()
        avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0
        hangul_ratio, noise_ratio = self._text_metrics(raw_text)
        final_score = self._combined_score(avg_confidence, hangul_ratio, noise_ratio, len(raw_text))
        engine = "ROI Hybrid OCR"
        if engines:
            engine = f"ROI Hybrid OCR ({', '.join(sorted(set(engines)))})"

        self.logger.info("OCR Engine")
        self.logger.info(engine)
        self.logger.info("Final OCR Completed")
        failure_reason = "" if raw_text and avg_confidence >= self.config.ocr_confidence_threshold else "Confidence below threshold"
        if raw_text and hangul_ratio < self.config.ocr_min_hangul_ratio:
            failure_reason = "Hangul ratio below threshold"
        if raw_text and noise_ratio > self.config.ocr_max_noise_ratio:
            failure_reason = "Too much OCR noise"
        return OCRResult(raw_text, avg_confidence, word_confidences, engine, hangul_ratio, noise_ratio, final_score, failure_reason)

    def _extract_candidate_images(self, source: np.ndarray | Any) -> list[np.ndarray]:
        if isinstance(source, np.ndarray):
            return [source]
        images = getattr(source, "ocr_candidates", None)
        if images:
            return [image for image in images if image is not None and image.size > 0]
        processed = getattr(source, "processed", None)
        if isinstance(processed, np.ndarray):
            return [processed]
        return []

    def _read_best_from_candidates(self, candidates: list[np.ndarray]) -> _CandidateResult | None:
        results: list[_CandidateResult] = []
        for candidate in candidates[: max(1, self.config.ocr_max_retries)]:
            results.extend(self._read_single_image_all_engines(candidate))
            best_so_far = self._select_best(results)
            if best_so_far and self._is_acceptable(best_so_far):
                self._save_debug_image("11_selected.jpg", candidate)
                break
        return self._select_best(results)

    def _read_single_image_all_engines(self, image: np.ndarray) -> list[_CandidateResult]:
        results: list[_CandidateResult] = []
        for reader in (self._read_paddleocr, self._read_easyocr, self._read_tesseract):
            result = reader(image)
            if result and normalize_text(result.text):
                result = self._with_scores(result)
                results.append(result)
                self._log_candidate(result)
                if self._is_acceptable(result):
                    break
        return results

    def _read_easyocr(self, image: np.ndarray) -> _CandidateResult | None:
        if self.easyocr_reader is None:
            return None
        try:
            self.logger.info("OCR Engine: EasyOCR")
            self._save_debug_image("08_easyocr.jpg", image)
            data = self.easyocr_reader.readtext(self._to_rgb(image), detail=1, paragraph=False)
        except Exception:
            self.logger.exception("EasyOCR failed")
            return None

        items: list[tuple[float, float, str, float]] = []
        for box, text, conf in data:
            clean = normalize_text(text)
            if not clean:
                continue
            ys = [point[1] for point in box]
            xs = [point[0] for point in box]
            items.append((float(min(ys)), float(min(xs)), clean, float(conf) * 100.0))
        return self._result_from_items(items, "EasyOCR")

    def _read_paddleocr(self, image: np.ndarray) -> _CandidateResult | None:
        if self.paddle_ocr is None:
            return None
        try:
            self.logger.info("OCR Engine: PaddleOCR")
            self._save_debug_image("09_paddle.jpg", image)
            data = self.paddle_ocr.ocr(self._to_rgb(image), cls=True)
        except Exception:
            self.logger.exception("PaddleOCR failed")
            return None

        items: list[tuple[float, float, str, float]] = []
        for page in data or []:
            for line in page or []:
                if len(line) < 2:
                    continue
                box, text_info = line[0], line[1]
                if not text_info:
                    continue
                clean = normalize_text(text_info[0])
                if not clean:
                    continue
                ys = [point[1] for point in box]
                xs = [point[0] for point in box]
                items.append((float(min(ys)), float(min(xs)), clean, float(text_info[1]) * 100.0))
        return self._result_from_items(items, "PaddleOCR")

    def _read_tesseract(self, image: np.ndarray) -> _CandidateResult | None:
        if image is None or image.size == 0:
            return None

        try:
            self.logger.info("OCR Engine: Tesseract")
            self._save_debug_image("10_tesseract.jpg", image)
            ocr_image = self._to_rgb(image)
            best: _CandidateResult | None = None
            config_variants = (self.config.tesseract_config,)
            if self.config.ocr_try_tesseract_variants:
                config_variants = (
                    self.config.tesseract_config,
                    "--oem 3 --psm 7",
                    "--oem 3 --psm 6",
                    "--oem 3 --psm 11",
                )
            for tesseract_config in dict.fromkeys(config_variants):
                data = pytesseract.image_to_data(
                    ocr_image,
                    lang=self.config.tesseract_lang,
                    config=tesseract_config,
                    output_type=Output.DICT,
                )
                result = self._parse_tesseract_data(data, "Tesseract")
                if result and (best is None or self._score(result) > self._score(best)):
                    best = result
            return best
        except Exception:
            self.logger.exception("Tesseract OCR failed")
            return None

    def _parse_tesseract_data(self, data: dict[str, list[Any]], engine: str) -> _CandidateResult | None:
        lines: dict[tuple[int, int, int], list[tuple[int, str]]] = {}
        confidences: list[float] = []
        word_confidences: list[tuple[str, float]] = []

        for i, text in enumerate(data.get("text", [])):
            clean = normalize_text(text)
            if not clean:
                continue
            try:
                conf = float(data["conf"][i])
            except (ValueError, TypeError):
                conf = -1.0

            if conf >= 0:
                confidences.append(conf)
                word_confidences.append((clean, conf))

            key = (int(data["block_num"][i]), int(data["par_num"][i]), int(data["line_num"][i]))
            lines.setdefault(key, []).append((int(data["left"][i]), clean))

        ordered_lines: list[str] = []
        for key in sorted(lines):
            words = [word for _, word in sorted(lines[key], key=lambda item: item[0])]
            ordered_lines.append(" ".join(words))

        raw_text = "\n".join(ordered_lines).strip()
        if not raw_text:
            return None

        confidence = sum(confidences) / len(confidences) if confidences else 0.0
        return _CandidateResult(raw_text, confidence, word_confidences, engine)

    @staticmethod
    def _result_from_items(items: list[tuple[float, float, str, float]], engine: str) -> _CandidateResult | None:
        if not items:
            return None

        items.sort(key=lambda item: (item[0], item[1]))
        lines: list[list[tuple[float, str, float]]] = []
        last_y: float | None = None
        for y, x, text, conf in items:
            if last_y is None or abs(y - last_y) > 18:
                lines.append([])
                last_y = y
            lines[-1].append((x, text, conf))

        text_lines: list[str] = []
        confidences: list[float] = []
        word_confidences: list[tuple[str, float]] = []
        for line in lines:
            line.sort(key=lambda item: item[0])
            words = [item[1] for item in line]
            text_lines.append(" ".join(words))
            for _, text, conf in line:
                confidences.append(conf)
                word_confidences.append((text, conf))

        confidence = sum(confidences) / len(confidences) if confidences else 0.0
        return _CandidateResult("\n".join(text_lines).strip(), confidence, word_confidences, engine)

    def _select_best(self, results: list[_CandidateResult]) -> _CandidateResult | None:
        valid = [result for result in results if normalize_text(result.text)]
        if not valid:
            return None
        return max(valid, key=self._score)

    def _score(self, result: _CandidateResult) -> float:
        if result.final_score:
            return result.final_score
        hangul_ratio, noise_ratio = self._text_metrics(result.text)
        return self._combined_score(result.confidence, hangul_ratio, noise_ratio, len(normalize_text(result.text)))

    def _is_acceptable(self, result: _CandidateResult) -> bool:
        text = normalize_text(result.text)
        if len(text) < self.config.min_ocr_length:
            return False
        if result.confidence < self.config.ocr_confidence_threshold:
            return False
        if result.hangul_ratio < self.config.ocr_min_hangul_ratio:
            return False
        if result.noise_ratio > self.config.ocr_max_noise_ratio:
            return False
        return not self._looks_like_ocr_noise(result.text)

    def _with_scores(self, result: _CandidateResult) -> _CandidateResult:
        hangul_ratio, noise_ratio = self._text_metrics(result.text)
        final_score = self._combined_score(result.confidence, hangul_ratio, noise_ratio, len(normalize_text(result.text)))
        return _CandidateResult(
            result.text,
            result.confidence,
            result.word_confidences,
            result.engine,
            hangul_ratio,
            noise_ratio,
            final_score,
        )

    def _combined_score(self, confidence: float, hangul_ratio: float, noise_ratio: float, text_length: int) -> float:
        length_bonus = min(max(text_length, 0), 160) / 160.0
        language_score = max(hangul_ratio, 0.05)
        clean_score = max(0.0, 1.0 - noise_ratio)
        return confidence * language_score * clean_score + length_bonus * 8.0

    def _failure_reason(self, result: _CandidateResult) -> str:
        text = normalize_text(result.text)
        if len(text) < self.config.min_ocr_length:
            return "Text length below minimum"
        if result.confidence < self.config.ocr_confidence_threshold:
            return "Confidence below threshold"
        if result.hangul_ratio < self.config.ocr_min_hangul_ratio:
            return "Hangul ratio below threshold"
        if result.noise_ratio > self.config.ocr_max_noise_ratio:
            return "Too much OCR noise"
        if self._looks_like_ocr_noise(result.text):
            return "OCR text matches noise pattern"
        return ""

    def _log_candidate(self, result: _CandidateResult) -> None:
        self.logger.info(
            "OCR Candidate Engine=%s Confidence=%.2f Hangul Ratio=%.3f Noise Ratio=%.3f Final Score=%.3f",
            result.engine,
            result.confidence,
            result.hangul_ratio,
            result.noise_ratio,
            result.final_score,
        )

    @staticmethod
    def _text_metrics(text: str) -> tuple[float, float]:
        clean = normalize_text(text)
        compact = re.sub(r"\s+", "", clean)
        compact_len = max(len(compact), 1)
        hangul_count = len(re.findall(r"[\uac00-\ud7a3]", compact))
        allowed_count = len(re.findall(r"[0-9A-Za-z\uac00-\ud7a3.,:;!?()/-]", compact))
        noise_count = max(0, compact_len - allowed_count)
        return hangul_count / compact_len, noise_count / compact_len

    def _looks_like_ocr_noise(self, text: str) -> bool:
        clean = normalize_text(text)
        if not clean:
            return True

        lowered = clean.lower()
        if any(pattern in lowered for pattern in self.BAD_PATTERNS):
            return True

        hangul_count = len(re.findall(r"[\uac00-\ud7a3]", clean))
        alpha_count = len(re.findall(r"[A-Za-z]", clean))
        digit_count = len(re.findall(r"\d", clean))
        special_count = len(re.findall(r"[^0-9A-Za-z\uac00-\ud7a3\s.,:;!?()/-]", clean))
        compact_len = max(len(re.sub(r"\s+", "", clean)), 1)

        if special_count / compact_len > 0.35:
            return True
        if alpha_count > 0 and hangul_count == 0 and digit_count == 0:
            return True
        if compact_len <= 4 and hangul_count == 0 and digit_count == 0:
            return True
        if compact_len >= 3 and hangul_count / compact_len < 0.15 and digit_count == 0:
            return True
        return False

    @staticmethod
    def _to_rgb(image: np.ndarray) -> np.ndarray:
        if len(image.shape) == 2:
            return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    def _save_debug_image(self, filename: str, image: np.ndarray) -> None:
        try:
            self.config.debug_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(self.config.debug_dir / filename), image)
        except Exception:
            self.logger.debug("Failed to save OCR debug image: %s", filename, exc_info=True)
