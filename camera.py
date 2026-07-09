from __future__ import annotations

import logging
from pathlib import Path
import subprocess
import sys
import time

import cv2
import numpy as np

from config import CONFIG, AppConfig
from utils import timestamp_name


class CameraError(RuntimeError):
    pass


class CameraNotFound(CameraError):
    pass


class CameraTimeout(CameraError):
    pass


class CameraManager:
    """USB camera wrapper for preview, button waiting, capture, and save."""

    def __init__(self, config: AppConfig = CONFIG, logger: logging.Logger | None = None) -> None:
        self.config = config
        self.logger = logger or logging.getLogger("ocr_voice_glasses")
        self.cap: cv2.VideoCapture | None = None
        self.selected_index: int | None = None
        self.current_resolution: tuple[int, int] | None = None

    def start(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None

        self.logger.info("Searching Camera...")
        deadline = time.monotonic() + self.config.camera_total_timeout_seconds
        scan_indices = self._ordered_scan_indices()
        backends = (
            ("MSMF", cv2.CAP_MSMF),
            ("DSHOW", cv2.CAP_DSHOW),
            ("ANY", cv2.CAP_ANY),
        )

        for backend_name, backend in backends:
            if time.monotonic() >= deadline:
                raise CameraTimeout("Camera search timed out")

            self.logger.info("Backend : %s", backend_name)

            for index in scan_indices:
                if time.monotonic() >= deadline:
                    raise CameraTimeout("Camera search timed out")

                self.logger.info("Index : %s", index)
                if self._probe_camera(index, backend):
                    cap = self._open_camera(index, backend)
                    if not self._can_read(cap):
                        self.logger.info("Fail")
                        cap.release()
                        continue

                    self.cap = cap
                    self.selected_index = index
                    if self.config.camera_use_highest_resolution:
                        self.current_resolution = self._select_best_resolution(cap)
                    else:
                        self.current_resolution = self._current_resolution(cap)
                    self.logger.info("Success")
                    self.logger.info("Using Camera %s", index)
                    if self.current_resolution:
                        self.logger.info("Camera Resolution")
                        self.logger.info("%s x %s", self.current_resolution[0], self.current_resolution[1])
                    self.logger.info("Camera Start")
                    return

                self.logger.info("Fail")

        raise CameraNotFound("카메라를 찾을 수 없습니다. USB 카메라 연결을 확인해주세요.")

    def _ordered_scan_indices(self) -> tuple[int, ...]:
        """Try the preferred camera index first, then the remaining scan indices."""

        ordered: list[int] = []
        for index in (self.config.camera_index, *self.config.camera_scan_indices):
            if index not in ordered:
                ordered.append(index)
        return tuple(ordered)

    def _probe_camera(self, index: int, backend: int) -> bool:
        # OpenCV camera open can block on Windows, so probing runs in a minimal subprocess.
        # A multiprocessing child would re-import main.py on Windows spawn, dragging in OCR/TTS/AI
        # modules for every index probe before it even reaches OpenCV.
        probe_script = Path(__file__).with_name("camera_probe.py")
        command = [
            sys.executable,
            str(probe_script),
            str(index),
            str(backend),
            str(self.config.camera_width),
            str(self.config.camera_height),
        ]
        try:
            result = subprocess.run(
                command,
                check=False,
                capture_output=True,
                text=True,
                timeout=self.config.camera_backend_timeout_seconds,
            )
        except (OSError, subprocess.TimeoutExpired):
            return False

        return result.returncode == 0 and result.stdout.strip() == "1"

    def _open_camera(self, index: int, backend: int) -> cv2.VideoCapture:
        cap = cv2.VideoCapture()
        # Open/read timeouts keep missing devices from blocking the whole E2E loop.
        timeout_ms = int(self.config.camera_backend_timeout_seconds * 1000)
        cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, timeout_ms)
        cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, timeout_ms)
        cap.open(index, backend)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.camera_width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.camera_height)
            cap.set(cv2.CAP_PROP_AUTOFOCUS, 1)
        return cap

    @staticmethod
    def _current_resolution(cap: cv2.VideoCapture) -> tuple[int, int]:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return width, height

    def _select_best_resolution(self, cap: cv2.VideoCapture) -> tuple[int, int]:
        best_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or self.config.camera_width
        best_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or self.config.camera_height

        for width, height in self.config.camera_resolution_candidates:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            time.sleep(0.08)
            ok, frame = cap.read()
            if not ok or frame is None or frame.size == 0:
                continue

            actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or frame.shape[1]
            actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or frame.shape[0]
            if actual_width >= width * 0.9 and actual_height >= height * 0.9:
                return actual_width, actual_height

            if actual_width * actual_height > best_width * best_height:
                best_width, best_height = actual_width, actual_height

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, best_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, best_height)
        return best_width, best_height

    @staticmethod
    def _can_read(cap: cv2.VideoCapture) -> bool:
        if not cap.isOpened():
            return False
        for _ in range(3):
            ok, frame = cap.read()
            if ok and frame is not None and frame.size > 0:
                return True
        return False

    def read_frame(self) -> np.ndarray | None:
        if self.cap is None or not self.cap.isOpened():
            raise CameraError("Camera is not started")

        ok, frame = self.cap.read()
        if not ok or frame is None or frame.size == 0:
            return None
        return frame

    def capture_stabilized_frame(self) -> np.ndarray | None:
        if self.cap is None or not self.cap.isOpened():
            raise CameraError("Camera is not started")

        self.logger.info("Auto Focus Stabilizing...")
        self.cap.set(cv2.CAP_PROP_AUTOFOCUS, 1)
        time.sleep(self.config.camera_focus_delay_seconds)

        best_frame: np.ndarray | None = None
        best_score = -1.0
        for _ in range(max(1, self.config.camera_focus_sample_count)):
            frame = self.read_frame()
            if frame is None:
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            if score > best_score:
                best_score = score
                best_frame = frame
            time.sleep(0.03)

        self.logger.info("Sharpest frame score: %.2f", best_score)
        return best_frame

    def show_preview(self, frame: np.ndarray) -> int:
        preview = self._fit_preview(frame)
        cv2.imshow(self.config.camera_window_name, preview)
        return cv2.waitKey(1) & 0xFF

    def _fit_preview(self, frame: np.ndarray) -> np.ndarray:
        height, width = frame.shape[:2]
        scale = min(
            self.config.preview_max_width / max(width, 1),
            self.config.preview_max_height / max(height, 1),
            1.0,
        )
        if scale >= 1.0:
            return frame
        new_size = (int(width * scale), int(height * scale))
        return cv2.resize(frame, new_size, interpolation=cv2.INTER_AREA)

    def save_capture(self, frame: np.ndarray) -> Path:
        if frame is None or frame.size == 0:
            raise ValueError("Empty image cannot be saved")

        self.config.capture_dir.mkdir(parents=True, exist_ok=True)
        path = self.config.capture_dir / timestamp_name(".jpg")
        ok = cv2.imwrite(str(path), frame)
        if not ok:
            raise OSError(f"Image save failed: {path}")
        return path

    def release(self) -> None:
        if self.cap is not None:
            self.cap.release()
        cv2.destroyAllWindows()
