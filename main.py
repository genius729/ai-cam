from __future__ import annotations

import logging
import textwrap
import time
from datetime import datetime

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ai_correct import AICorrectionError, AICorrector, WordConfidence, local_correct_text, validate_text
from camera import CameraError, CameraManager, CameraNotFound, CameraTimeout
from config import CONFIG
from ocr import OCRLoadError, TesseractOCREngine
from preprocess import ImagePreprocessor, TextPresenceDetector
from tts import TTSError, TTSPlayer
from utils import ensure_directories, setup_logging


class OCRVoiceGlassesApp:
    """Main workflow for OCR voice glasses."""

    def __init__(self) -> None:
        ensure_directories(CONFIG)
        self.logger = setup_logging(CONFIG)
        self._add_dated_log_handler()
        self.camera = CameraManager(CONFIG, self.logger)
        self.preprocessor = ImagePreprocessor(CONFIG, self.logger)
        self.text_detector = TextPresenceDetector(CONFIG, self.logger)
        self.ocr = TesseractOCREngine(CONFIG, self.logger)
        self.ai_corrector = AICorrector(CONFIG, self.logger)
        self.tts = TTSPlayer(CONFIG, self.logger)
        self._last_preview_check_at = 0.0
        self._last_guidance_tts_at = 0.0
        self._last_ready_tts_at = 0.0

    def initialize(self) -> bool:
        self.logger.info("Program Initializing...")

        try:
            self.tts.initialize()
        except Exception:
            self.logger.exception("TTS initialization failed")

        try:
            self.ocr.initialize()
        except OCRLoadError:
            self.logger.exception("OCR model loading failed")
            self._safe_speak(CONFIG.ocr_model_failed_message)

        while True:
            try:
                self.camera.start()
                self.logger.info("Camera Started")
                break
            except (CameraNotFound, CameraTimeout):
                self.logger.exception("카메라를 찾을 수 없습니다. USB 카메라 연결을 확인해주세요.")
                time.sleep(CONFIG.camera_retry_seconds)
            except CameraError:
                self.logger.exception("Camera connection failed")
                time.sleep(CONFIG.camera_retry_seconds)

        return True

    def run(self) -> None:
        if not self.initialize():
            return

        try:
            while True:
                self.logger.info("Waiting Button...")
                frame = self._wait_for_capture()
                if frame is None:
                    break
                self._process_capture(frame)
        finally:
            self.camera.release()

    def _wait_for_capture(self):
        while True:
            try:
                frame = self.camera.read_frame()
                if frame is None:
                    self.logger.warning("Empty camera frame")
                    time.sleep(0.1)
                    continue

                preview = frame.copy()
                status_message = self._update_preview_guidance(frame)
                cv2.putText(
                    preview,
                    "SPACE/ENTER: Capture  Q/ESC: Exit",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA,
                )
                if status_message:
                    cv2.putText(
                        preview,
                        status_message,
                        (20, 82),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 220, 255),
                        2,
                        cv2.LINE_AA,
                    )
                key = self.camera.show_preview(preview)

                if key in CONFIG.exit_keys:
                    self.logger.info("Exit requested")
                    return None
                if key in CONFIG.capture_keys:
                    self.logger.info("Capture Success")
                    stabilized = self.camera.capture_stabilized_frame()
                    return stabilized if stabilized is not None else frame
            except CameraError:
                self.logger.exception("Camera error while waiting")
                self._safe_speak(CONFIG.camera_failed_message)
                time.sleep(1)
            except Exception:
                self.logger.exception("Unexpected preview error")
                time.sleep(1)

    def _process_capture(self, frame) -> None:
        try:
            capture_path = self.camera.save_capture(frame)
            self.logger.info("Image Saved: %s", capture_path)
        except (OSError, PermissionError, ValueError):
            self.logger.exception("Image save failed")
            self._safe_speak(CONFIG.image_save_failed_message)
            return

        try:
            self.logger.info("Preprocess")
            started = time.perf_counter()
            result = self.preprocessor.run(frame)
            self.logger.info("Preprocess took %.2fs", time.perf_counter() - started)

            if result.quality.is_empty:
                self.logger.warning("Empty image")
                self._safe_speak(CONFIG.no_text_message)
                return
            if result.quality.is_too_dark:
                self.logger.warning("Too dark image: %.2f", result.quality.mean_brightness)
            if result.quality.is_too_bright:
                self.logger.warning("Too bright image: %.2f", result.quality.mean_brightness)
            if result.quality.is_blurry:
                self.logger.warning("Blurry image: %.2f", result.quality.blur_score)
            if not result.document_found:
                self.logger.warning("Document outline was not found. OCR will use full frame.")

            self.logger.info("Text Detection...")
            started = time.perf_counter()
            if not self.text_detector.has_text(result.processed):
                self.logger.info("Text Detection took %.2fs", time.perf_counter() - started)
                self._show_status_result(CONFIG.no_text_message)
                self._safe_speak(CONFIG.no_text_message)
                self.logger.info("Done")
                return
            self.logger.info("Text Detection took %.2fs", time.perf_counter() - started)

            self.logger.info("OCR Start")
            started = time.perf_counter()
            ocr_result = self.ocr.read(result)
            self.logger.info("OCR took %.2fs", time.perf_counter() - started)
            raw_text = ocr_result.raw_text

            if not self._is_ocr_success(ocr_result):
                reason = ocr_result.failure_reason or "OCR quality below threshold"
                self.logger.warning(
                    "OCR Failed: %s | Confidence %.2f Hangul Ratio %.3f Noise Ratio %.3f Final Score %.3f",
                    reason,
                    ocr_result.confidence,
                    ocr_result.hangul_ratio,
                    ocr_result.noise_ratio,
                    ocr_result.final_score,
                )
                self._show_status_result(CONFIG.ocr_retry_message)
                self._safe_speak(CONFIG.ocr_retry_message)
                self.logger.info("Done")
                return

            self.logger.info("OCR Success")
            self.logger.info("OCR Engine: %s", ocr_result.engine)
            self.logger.info("OCR confidence: %.2f", ocr_result.confidence)
            self.logger.info("OCR Hangul Ratio: %.3f", ocr_result.hangul_ratio)
            self.logger.info("OCR Noise Ratio: %.3f", ocr_result.noise_ratio)
            self.logger.info("OCR Final Score: %.3f", ocr_result.final_score)
            for text, confidence in ocr_result.word_confidences[:80]:
                self.logger.info("Word Confidence: %s %.2f", text, confidence)
            self.logger.info("Raw Text:\n%s", raw_text)

            self.logger.info("AI Correcting")
            self.logger.info("AI Start")
            word_confidences = [
                WordConfidence(text=text, confidence=confidence)
                for text, confidence in ocr_result.word_confidences
            ]
            try:
                started = time.perf_counter()
                corrected_text = self.ai_corrector.correct(
                    raw_text,
                    confidence=ocr_result.confidence,
                    word_confidences=word_confidences,
                )
                self.logger.info("AI Correction took %.2fs", time.perf_counter() - started)
            except AICorrectionError:
                self.logger.info("AI Correction took %.2fs", time.perf_counter() - started)
                if CONFIG.require_ai_api:
                    raise
                self.logger.exception("AI correction failed. Falling back to local OCR cleanup.")
                corrected_text = local_correct_text(raw_text)

            if not corrected_text or not corrected_text.strip():
                raise AICorrectionError("AI corrected text is empty")
            self.logger.info("AI Correction Success")
            self.logger.info("Corrected Text:\n%s", corrected_text)

            self._show_text_result(raw_text, corrected_text)

            self.logger.info("TTS Start")
            self.logger.info("TTS Playing")
            self.logger.info("Playing Voice...")
            started = time.perf_counter()
            self.tts.speak(corrected_text)
            self.logger.info("TTS took %.2fs", time.perf_counter() - started)
            self._keep_result_visible()
            self.logger.info("Done")

        except AICorrectionError as exc:
            self.logger.exception("AI Correction Failed")
            message = exc.user_message or CONFIG.ai_correction_failed_message
            self._show_status_result(message)
            self._safe_speak(message)
        except TTSError:
            self.logger.exception("TTS failed")
            self._show_status_result(CONFIG.tts_failed_message)
        except Exception:
            self.logger.exception("Processing failed")
            self._show_status_result(CONFIG.processing_failed_message)
            self._safe_speak(CONFIG.processing_failed_message)

    @staticmethod
    def _is_ocr_success(ocr_result) -> bool:
        return (
            validate_text(ocr_result.raw_text, min_length=CONFIG.min_ocr_length)
            and ocr_result.confidence >= CONFIG.ocr_confidence_threshold
            and ocr_result.hangul_ratio >= CONFIG.ocr_min_hangul_ratio
            and ocr_result.noise_ratio <= CONFIG.ocr_max_noise_ratio
        )

    def _update_preview_guidance(self, frame) -> str:
        now = time.time()
        if now - self._last_preview_check_at < 0.7:
            return ""

        self._last_preview_check_at = now
        try:
            status = self.preprocessor.assess_preview_document(frame)
        except Exception:
            self.logger.exception("Preview document guidance failed")
            return ""

        if not status.message:
            return ""

        self.logger.info("Preview Guidance: %s (area %.3f)", status.message, status.area_ratio)
        if status.too_small and now - self._last_guidance_tts_at > CONFIG.preview_guidance_tts_interval_seconds:
            self._last_guidance_tts_at = now
            self._safe_speak(status.message)
        elif status.ready and now - self._last_ready_tts_at > CONFIG.preview_guidance_tts_interval_seconds:
            self._last_ready_tts_at = now
            self._safe_speak(status.message)

        if status.too_small:
            return "Move document closer"
        if status.ready:
            return "Document detected"
        return "Center the document"

    def _show_text_result(self, raw_text: str, corrected_text: str) -> None:
        """Show OCR text and AI-corrected text in a separate window."""

        sections = (
            ("RAW OCR TEXT", raw_text, (35, 35, 35)),
            ("AI CORRECTED TEXT - TTS READS THIS", corrected_text, (20, 80, 45)),
        )
        self._render_result_window(sections)

    def _show_status_result(self, message: str) -> None:
        self._render_result_window((("STATUS", message, (70, 35, 35)),))
        self._keep_result_visible()

    def _render_result_window(self, sections: tuple[tuple[str, str, tuple[int, int, int]], ...]) -> None:
        width, height = 1100, 720
        image = Image.new("RGB", (width, height), "white")
        draw = ImageDraw.Draw(image)
        title_font = self._load_font(34)
        body_font = self._load_font(24)
        small_font = self._load_font(18)

        draw.rectangle((0, 0, width, 74), fill=(20, 35, 55))
        draw.text((28, 18), "OCR Result", fill="white", font=title_font)
        draw.text((830, 28), "Q/ESC: Exit", fill=(210, 225, 240), font=small_font)

        y = 105
        for index, (title, text, color) in enumerate(sections):
            if index > 0:
                draw.line((32, y - 25, width - 32, y - 25), fill=(210, 210, 210), width=2)
            draw.text((32, y), title, fill=color, font=title_font)
            y += 50
            y = self._draw_wrapped_text(draw, text, 32, y, 52, body_font, color, max_lines=8)
            y += 42

        result_frame = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        cv2.imshow(CONFIG.result_window_name, result_frame)
        cv2.waitKey(1)

    def _keep_result_visible(self) -> None:
        end_time = time.time() + CONFIG.result_display_seconds
        while time.time() < end_time:
            key = cv2.waitKey(50) & 0xFF
            if key in CONFIG.exit_keys:
                break

    @staticmethod
    def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
        font_candidates = (
            r"C:\Windows\Fonts\malgun.ttf",
            r"C:\Windows\Fonts\gulim.ttc",
            r"C:\Windows\Fonts\arial.ttf",
        )
        for font_path in font_candidates:
            try:
                return ImageFont.truetype(font_path, size)
            except OSError:
                continue
        return ImageFont.load_default()

    @staticmethod
    def _draw_wrapped_text(
        draw: ImageDraw.ImageDraw,
        text: str,
        x: int,
        y: int,
        wrap_width: int,
        font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
        fill: tuple[int, int, int],
        max_lines: int,
    ) -> int:
        clean_text = text.strip() or "(empty)"
        lines: list[str] = []
        for paragraph in clean_text.splitlines():
            lines.extend(textwrap.wrap(paragraph, width=wrap_width) or [""])

        for line in lines[:max_lines]:
            draw.text((x, y), line, fill=fill, font=font)
            y += 34

        if len(lines) > max_lines:
            draw.text((x, y), "...", fill=fill, font=font)
            y += 34

        return y

    def _safe_speak(self, text: str) -> None:
        try:
            self.logger.info("TTS Start")
            self.logger.info("Playing Voice...")
            self.tts.speak(text)
        except Exception:
            self.logger.exception("TTS failed while speaking: %s", text)

    def _add_dated_log_handler(self) -> None:
        log_file = CONFIG.logs_dir / f"app_{datetime.now():%Y%m%d}.log"
        if any(
            isinstance(handler, logging.FileHandler)
            and getattr(handler, "baseFilename", None) == str(log_file)
            for handler in self.logger.handlers
        ):
            return

        formatter = logging.Formatter(
            fmt="%(asctime)s [%(levelname)s] %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        # A dated log file makes E2E failures easier to inspect without losing app.log compatibility.
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(formatter)
        self.logger.addHandler(file_handler)


def main() -> None:
    app = OCRVoiceGlassesApp()
    app.run()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted by user.")

