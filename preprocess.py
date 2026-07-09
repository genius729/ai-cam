from __future__ import annotations

import logging
from dataclasses import dataclass, field

import cv2
import numpy as np

from config import CONFIG, AppConfig


@dataclass(frozen=True)
class ImageQuality:
    is_empty: bool
    is_too_dark: bool
    is_too_bright: bool
    is_blurry: bool
    mean_brightness: float
    blur_score: float


@dataclass(frozen=True)
class TextRegion:
    box: tuple[int, int, int, int]
    crop: np.ndarray
    upscaled: np.ndarray
    candidates: list[np.ndarray]
    score: float = 0.0
    text_density: float = 0.0
    component_count: int = 0
    reason: str = ""


@dataclass(frozen=True)
class RegionMetrics:
    box: tuple[int, int, int, int]
    score: float
    text_density: float
    component_count: int
    blank_ratio: float
    stroke_width: float
    reason: str = ""


@dataclass(frozen=True)
class PreviewDocumentStatus:
    document_found: bool
    too_small: bool
    ready: bool
    area_ratio: float
    message: str


@dataclass(frozen=True)
class PreprocessResult:
    original: np.ndarray
    processed: np.ndarray
    gray: np.ndarray
    quality: ImageQuality
    document_found: bool
    document: np.ndarray
    perspective: np.ndarray
    upscaled: np.ndarray
    threshold: np.ndarray
    morphology: np.ndarray
    final_input: np.ndarray
    ocr_candidates: list[np.ndarray] = field(default_factory=list)
    text_blocks: list[tuple[int, int, int, int]] = field(default_factory=list)
    text_regions: list[TextRegion] = field(default_factory=list)
    roi_scores: list[RegionMetrics] = field(default_factory=list)
    small_text_detected: bool = False
    failure_reason: str = ""


class ImagePreprocessor:
    """Preprocess camera captures for document OCR."""

    def __init__(self, config: AppConfig = CONFIG, logger: logging.Logger | None = None) -> None:
        self.config = config
        self.logger = logger or logging.getLogger("ocr_voice_glasses")
        self._easyocr_reader = None
        self._easyocr_attempted = False

    def run(self, image: np.ndarray) -> PreprocessResult:
        if image is None or image.size == 0:
            raise ValueError("Empty image")

        self._save_debug("01_original.jpg", image)
        self.logger.info("Original Resolution")
        self.logger.info("%s x %s", image.shape[1], image.shape[0])

        original_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        quality = self._check_quality(original_gray)

        document, document_found = self._crop_document(image)
        self._save_debug("02_document.jpg", document)
        self.logger.info("Document Detected: %s", document_found)

        perspective = self._deskew(document)
        self._save_debug("03_warp.jpg", perspective)
        self.logger.info("Perspective Success: %s", document_found)

        gray = cv2.cvtColor(perspective, cv2.COLOR_BGR2GRAY)
        line_removed = self._remove_table_lines_hough(gray)
        self._save_debug("05_line_removed.jpg", line_removed)
        threshold = self._select_best_threshold(line_removed)
        self._save_debug("04_threshold.jpg", threshold)

        metrics: list[RegionMetrics] = []
        if self.config.preprocess_use_easyocr_detection:
            easy_boxes = self._detect_text_blocks_with_easyocr(perspective)
            metrics = [self._score_roi(threshold, box, "easyocr-detector") for box in easy_boxes]
            metrics = [metric for metric in metrics if metric.score >= self.config.roi_min_score]
        if not metrics:
            metrics = self._detect_text_blocks_from_document(perspective, threshold)
        if not metrics:
            self.logger.warning("Failure Reason: no text-like ROI after line removal")
            metrics = [self._score_roi(threshold, (0, 0, perspective.shape[1], perspective.shape[0]), "fallback-full-page")]

        boxes = [metric.box for metric in metrics]
        boxed = self._draw_boxes(perspective, boxes)
        self._save_debug("04_text_boxes.jpg", boxed)
        self.logger.info("Text Region Detected")
        self.logger.info("ROI Count : %s", len(boxes))
        for index, metric in enumerate(metrics, start=1):
            self.logger.info(
                "ROI %s Score %.3f Text Density %.3f Components %s Blank %.3f Reason %s",
                index,
                metric.score,
                metric.text_density,
                metric.component_count,
                metric.blank_ratio,
                metric.reason,
            )

        regions = self._build_text_regions(perspective, metrics)
        final_input = self._compose_final_input(regions, perspective)
        self._save_debug("07_final_input.jpg", final_input)
        self._save_debug("08_final_ocr_input.jpg", final_input)

        threshold = regions[0].candidates[0] if regions else gray
        morphology = threshold
        small_text_detected = any(region.crop.shape[0] < 60 for region in regions)
        failure_reason = "" if regions else "No usable ROI"

        return PreprocessResult(
            original=image,
            processed=final_input,
            gray=gray,
            quality=quality,
            document_found=document_found,
            document=document,
            perspective=perspective,
            upscaled=perspective,
            threshold=threshold,
            morphology=morphology,
            final_input=final_input,
            ocr_candidates=[final_input],
            text_blocks=boxes,
            text_regions=regions,
            roi_scores=metrics,
            small_text_detected=small_text_detected,
            failure_reason=failure_reason,
        )

    def assess_preview_document(self, frame: np.ndarray) -> PreviewDocumentStatus:
        if frame is None or frame.size == 0:
            return PreviewDocumentStatus(False, False, False, 0.0, "")

        box = self._find_document_box(frame)
        if box is None:
            return PreviewDocumentStatus(False, False, False, 0.0, "문서를 화면 중앙에 맞춰 주세요.")

        _, _, w, h = box
        area_ratio = (w * h) / float(frame.shape[0] * frame.shape[1])
        too_small = area_ratio < self.config.preview_document_min_area_ratio
        ready = area_ratio >= self.config.preview_document_ready_area_ratio
        if too_small:
            message = "문서를 조금 더 가까이 가져와 주세요."
        elif ready:
            message = "문서가 인식되었습니다."
        else:
            message = "문서를 화면 중앙에 맞춰 주세요."

        return PreviewDocumentStatus(True, too_small, ready, area_ratio, message)

    def _check_quality(self, gray: np.ndarray) -> ImageQuality:
        mean_brightness = float(np.mean(gray))
        blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())

        return ImageQuality(
            is_empty=gray.size == 0,
            is_too_dark=mean_brightness < self.config.dark_threshold,
            is_too_bright=mean_brightness > self.config.bright_threshold,
            is_blurry=blur_score < self.config.blur_threshold,
            mean_brightness=mean_brightness,
            blur_score=blur_score,
        )

    def _crop_document(self, image: np.ndarray) -> tuple[np.ndarray, bool]:
        points = self._find_document_points(image)
        if points is None:
            return image, False
        return self._four_point_transform(image, points), True

    def _find_document_box(self, image: np.ndarray) -> tuple[int, int, int, int] | None:
        points = self._find_document_points(image)
        if points is None:
            return None
        x, y, w, h = cv2.boundingRect(points.astype("int32"))
        return x, y, w, h

    def _find_document_points(self, image: np.ndarray) -> np.ndarray | None:
        target_height = 900.0
        ratio = image.shape[0] / target_height
        resized = cv2.resize(image, (int(image.shape[1] / ratio), int(target_height)))
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edged = cv2.Canny(blurred, 40, 140)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        edged = cv2.morphologyEx(edged, cv2.MORPH_CLOSE, kernel, iterations=2)

        contours, _ = cv2.findContours(edged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None

        page_area = resized.shape[0] * resized.shape[1]
        for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:10]:
            peri = cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, 0.02 * peri, True)
            area = cv2.contourArea(approx)
            if len(approx) == 4 and area > page_area * 0.08:
                return (approx.reshape(4, 2) * ratio).astype("float32")

        return None

    def _four_point_transform(self, image: np.ndarray, points: np.ndarray) -> np.ndarray:
        rect = self._order_points(points)
        tl, tr, br, bl = rect

        width_a = np.linalg.norm(br - bl)
        width_b = np.linalg.norm(tr - tl)
        max_width = max(int(width_a), int(width_b))

        height_a = np.linalg.norm(tr - br)
        height_b = np.linalg.norm(tl - bl)
        max_height = max(int(height_a), int(height_b))

        if max_width < 50 or max_height < 50:
            return image

        dst = np.array(
            [[0, 0], [max_width - 1, 0], [max_width - 1, max_height - 1], [0, max_height - 1]],
            dtype="float32",
        )
        matrix = cv2.getPerspectiveTransform(rect, dst)
        return cv2.warpPerspective(image, matrix, (max_width, max_height))

    @staticmethod
    def _order_points(points: np.ndarray) -> np.ndarray:
        rect = np.zeros((4, 2), dtype="float32")
        sums = points.sum(axis=1)
        diffs = np.diff(points, axis=1)
        rect[0] = points[np.argmin(sums)]
        rect[2] = points[np.argmax(sums)]
        rect[1] = points[np.argmin(diffs)]
        rect[3] = points[np.argmax(diffs)]
        return rect

    def _deskew(self, image: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        inverted = cv2.bitwise_not(cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1])
        coords = np.column_stack(np.where(inverted > 0))
        if len(coords) < 100:
            return image

        angle = cv2.minAreaRect(coords)[-1]
        angle = -(90 + angle) if angle < -45 else -angle
        if abs(angle) < 0.5 or abs(angle) > 20:
            return image

        h, w = image.shape[:2]
        matrix = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
        return cv2.warpAffine(image, matrix, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    def _detect_text_blocks_from_document(self, image: np.ndarray, threshold: np.ndarray) -> list[RegionMetrics]:
        # Work from character-sized connected components, not from the largest contour.
        # This keeps table borders and blank cells from becoming preferred OCR regions.
        binary_inv = cv2.bitwise_not(threshold)
        binary_inv = cv2.morphologyEx(
            binary_inv,
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_RECT, (1, 1)),
            iterations=1,
        )

        num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(binary_inv, 8)
        image_area = image.shape[0] * image.shape[1]
        components: list[tuple[int, int, int, int, int, float, float]] = []
        for index in range(1, num_labels):
            x, y, w, h, area = stats[index]
            if not self._is_text_component(w, h, area, image_area):
                continue
            components.append((int(x), int(y), int(w), int(h), int(area), float(centroids[index][0]), float(centroids[index][1])))

        if not components:
            self.logger.warning("Failure Reason: no text components after filtering")
            return []

        median_height = float(np.median([component[3] for component in components]))
        line_gap = max(12.0, median_height * 1.8)
        components.sort(key=lambda item: (item[6], item[5]))

        lines: list[list[tuple[int, int, int, int, int, float, float]]] = []
        for component in components:
            if not lines:
                lines.append([component])
                continue
            current_center = float(np.mean([item[6] for item in lines[-1]]))
            if abs(component[6] - current_center) <= line_gap:
                lines[-1].append(component)
            else:
                lines.append([component])

        metrics: list[RegionMetrics] = []
        for line in lines:
            if len(line) < 2:
                continue
            xs = [item[0] for item in line]
            ys = [item[1] for item in line]
            x2s = [item[0] + item[2] for item in line]
            y2s = [item[1] + item[3] for item in line]
            pad = max(self.config.roi_padding_pixels, 12)
            x0 = max(0, min(xs) - pad)
            y0 = max(0, min(ys) - pad)
            x1 = min(image.shape[1], max(x2s) + pad)
            y1 = min(image.shape[0], max(y2s) + pad)
            metric = self._score_roi(threshold, (x0, y0, x1 - x0, y1 - y0), "component-line")
            if metric.score >= self.config.roi_min_score:
                metrics.append(metric)

        if not metrics:
            self.logger.warning("Failure Reason: ROI contains mostly table lines or blanks")
            return []

        metrics.sort(key=lambda metric: (metric.box[1], metric.box[0]))
        return self._merge_region_metrics(metrics)

    def _is_text_component(self, w: int, h: int, area: int, image_area: int) -> bool:
        if area < 6 or area > image_area * 0.015:
            return False
        if w < 2 or h < 5:
            return False
        aspect = w / max(h, 1)
        if aspect > 8.0 or aspect < 0.05:
            return False
        # Thin long components are usually table lines, underlines, or page borders.
        if (w > 90 and h <= 4) or (h > 90 and w <= 4):
            return False
        fill_ratio = area / max(w * h, 1)
        return 0.04 <= fill_ratio <= 0.90

    def _detect_text_blocks_with_easyocr(self, image: np.ndarray) -> list[tuple[int, int, int, int]]:
        reader = self._get_easyocr_reader()
        if reader is None:
            return []

        try:
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            detections = reader.readtext(rgb, detail=1, paragraph=False)
        except Exception:
            self.logger.exception("EasyOCR text detection failed. Falling back to OpenCV text detection.")
            return []

        boxes: list[tuple[int, int, int, int]] = []
        image_area = image.shape[0] * image.shape[1]
        for box, text, confidence in detections:
            if confidence < 0.10:
                continue
            xs = [int(point[0]) for point in box]
            ys = [int(point[1]) for point in box]
            x0 = max(0, min(xs) - self.config.roi_padding_pixels)
            y0 = max(0, min(ys) - self.config.roi_padding_pixels)
            x1 = min(image.shape[1], max(xs) + self.config.roi_padding_pixels)
            y1 = min(image.shape[0], max(ys) + self.config.roi_padding_pixels)
            w = x1 - x0
            h = y1 - y0
            if w < 12 or h < 10:
                continue
            if w * h > image_area * 0.35:
                continue
            boxes.append((x0, y0, w, h))

        if boxes:
            self.logger.info("Text Detection Engine: EasyOCR")
        return self._merge_and_sort_boxes(boxes)

    def _get_easyocr_reader(self):
        if self._easyocr_attempted:
            return self._easyocr_reader

        self._easyocr_attempted = True
        try:
            import easyocr

            self._easyocr_reader = easyocr.Reader(["ko", "en"], gpu=False, download_enabled=False)
        except ImportError:
            self.logger.info("EasyOCR is not installed for text detection. Falling back to OpenCV.")
        except Exception:
            self.logger.exception("EasyOCR detector loading failed. Falling back to OpenCV.")
            self._easyocr_reader = None
        return self._easyocr_reader

    @staticmethod
    def _merge_and_sort_boxes(boxes: list[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int]]:
        if not boxes:
            return []

        boxes = sorted(boxes, key=lambda box: (box[1], box[0]))
        merged: list[tuple[int, int, int, int]] = []
        for box in boxes:
            x, y, w, h = box
            if not merged:
                merged.append(box)
                continue
            px, py, pw, ph = merged[-1]
            same_line = abs(y - py) <= max(h, ph) * 0.7
            close = x <= px + pw + max(w, pw) * 0.4
            if same_line and close:
                x0 = min(px, x)
                y0 = min(py, y)
                x1 = max(px + pw, x + w)
                y1 = max(py + ph, y + h)
                merged[-1] = (x0, y0, x1 - x0, y1 - y0)
            else:
                merged.append(box)

        return sorted(merged, key=lambda box: (box[1], box[0]))

    def _build_text_regions(self, image: np.ndarray, metrics: list[RegionMetrics]) -> list[TextRegion]:
        regions: list[TextRegion] = []
        for index, metric in enumerate(metrics, start=1):
            x, y, w, h = metric.box
            crop = image[y : y + h, x : x + w]
            if crop.size == 0:
                continue

            scale = self.config.roi_upscale_factor
            if min(crop.shape[:2]) < self.config.small_roi_height_threshold:
                scale = max(scale, self.config.roi_small_text_upscale_factor)

            upscaled = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_LANCZOS4)
            candidates = self._build_roi_candidates(upscaled)

            if index == 1:
                self._save_debug("06_roi.jpg", crop)
                self._save_debug("06_roi_1_upscaled.jpg", upscaled)
                self._save_debug("07_roi_1_threshold.jpg", candidates[0])

            self.logger.info("ROI Upscaled x%s", scale)
            regions.append(
                TextRegion(
                    (x, y, w, h),
                    crop,
                    upscaled,
                    candidates,
                    score=metric.score,
                    text_density=metric.text_density,
                    component_count=metric.component_count,
                    reason=metric.reason,
                )
            )

        return regions

    def _build_roi_candidates(self, roi: np.ndarray) -> list[np.ndarray]:
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if len(roi.shape) == 3 else roi
        gray = self._deskew_gray(gray)
        clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        denoised = cv2.fastNlMeansDenoising(enhanced, None, 16, 7, 21)
        denoised = cv2.convertScaleAbs(denoised, alpha=1.18, beta=0)
        denoised = self._sharpen(denoised)
        denoised = self._remove_table_lines_hough(denoised)

        selected = self._select_best_threshold(denoised)
        variants = [
            selected,
            cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1],
            cv2.adaptiveThreshold(denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 35, 9),
        ]
        return [cv2.copyMakeBorder(self._morphology(image), 28, 28, 28, 28, cv2.BORDER_CONSTANT, value=255) for image in variants]

    @staticmethod
    def _compose_final_input(regions: list[TextRegion], fallback: np.ndarray) -> np.ndarray:
        if not regions:
            return fallback

        width = max(region.candidates[0].shape[1] for region in regions)
        height = sum(region.candidates[0].shape[0] + 28 for region in regions) + 28
        canvas = np.full((height, width + 56), 255, dtype=np.uint8)
        y = 28
        for region in regions:
            image = region.candidates[0]
            h, w = image.shape[:2]
            canvas[y : y + h, 28 : 28 + w] = image
            y += h + 28
        return canvas

    @staticmethod
    def _draw_boxes(image: np.ndarray, boxes: list[tuple[int, int, int, int]]) -> np.ndarray:
        output = image.copy()
        for x, y, w, h in boxes:
            cv2.rectangle(output, (x, y), (x + w, y + h), (0, 255, 0), 2)
        return output

    @staticmethod
    def _sharpen(gray: np.ndarray) -> np.ndarray:
        kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
        return cv2.filter2D(gray, -1, kernel)

    def _select_best_threshold(self, gray: np.ndarray) -> np.ndarray:
        candidates = [
            ("otsu", cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]),
            ("sauvola", self._sauvola_threshold(gray)),
            ("adaptive-gaussian", cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 35, 9)),
        ]
        best_name, best_image = max(candidates, key=lambda item: self._threshold_score(item[1]))
        self.logger.info("Threshold Selected: %s", best_name)
        return best_image

    @staticmethod
    def _sauvola_threshold(gray: np.ndarray, window: int = 31, k: float = 0.25, r: float = 128.0) -> np.ndarray:
        gray_float = gray.astype(np.float32)
        mean = cv2.boxFilter(gray_float, cv2.CV_32F, (window, window), normalize=True)
        sq_mean = cv2.boxFilter(gray_float * gray_float, cv2.CV_32F, (window, window), normalize=True)
        std = cv2.sqrt(cv2.max(sq_mean - mean * mean, 0))
        threshold = mean * (1 + k * ((std / r) - 1))
        return np.where(gray_float > threshold, 255, 0).astype(np.uint8)

    def _threshold_score(self, threshold: np.ndarray) -> float:
        binary_inv = cv2.bitwise_not(threshold)
        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary_inv, 8)
        image_area = threshold.shape[0] * threshold.shape[1]
        components = 0
        text_area = 0
        line_penalty = 0
        speckle_penalty = 0
        for index in range(1, num_labels):
            _, _, w, h, area = stats[index]
            if self._is_text_component(int(w), int(h), int(area), image_area):
                components += 1
                text_area += int(area)
            elif (w > threshold.shape[1] * 0.35 and h <= 5) or (h > threshold.shape[0] * 0.35 and w <= 5):
                line_penalty += 1
            elif area <= 6:
                speckle_penalty += 1
        density = np.count_nonzero(binary_inv) / max(image_area, 1)
        density_penalty = max(0.0, density - 0.065) * 1600.0
        return components * 0.35 + (text_area / max(image_area, 1)) * 120.0 - line_penalty * 6.0 - speckle_penalty * 0.03 - density_penalty

    def _score_roi(self, threshold: np.ndarray, box: tuple[int, int, int, int], reason: str) -> RegionMetrics:
        x, y, w, h = box
        x0 = max(0, x)
        y0 = max(0, y)
        x1 = min(threshold.shape[1], x + w)
        y1 = min(threshold.shape[0], y + h)
        roi = threshold[y0:y1, x0:x1]
        if roi.size == 0:
            return RegionMetrics((x0, y0, 0, 0), 0.0, 0.0, 0, 1.0, 0.0, "empty")

        binary_inv = cv2.bitwise_not(roi)
        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary_inv, 8)
        roi_area = roi.shape[0] * roi.shape[1]
        component_count = 0
        text_area = 0
        heights: list[int] = []
        widths: list[int] = []
        line_like = 0
        for index in range(1, num_labels):
            _, _, cw, ch, area = stats[index]
            if (cw > roi.shape[1] * 0.45 and ch <= 5) or (ch > roi.shape[0] * 0.45 and cw <= 5):
                line_like += 1
                continue
            if self._is_text_component(int(cw), int(ch), int(area), roi_area):
                component_count += 1
                text_area += int(area)
                heights.append(int(ch))
                widths.append(int(cw))

        text_density = text_area / max(roi_area, 1)
        blank_ratio = 1.0 - text_density
        stroke_width = float(np.median(widths)) if widths else 0.0
        projection = self._projection_score(binary_inv)
        char_height_score = 1.0
        if heights:
            median_height = float(np.median(heights))
            char_height_score = min(1.0, median_height / 12.0) * min(1.0, 45.0 / max(median_height, 1.0))

        aspect = roi.shape[1] / max(roi.shape[0], 1)
        density_ok = self.config.roi_min_text_density <= text_density <= self.config.roi_max_text_density
        aspect_penalty = 0.45 if aspect > 30 or aspect < 0.15 else 1.0
        line_penalty = max(0.15, 1.0 - line_like * 0.25)
        blank_score = max(0.05, 1.0 - max(0.0, blank_ratio - 0.985) * 20.0)
        score = text_density * max(component_count, 1) * projection * blank_score * char_height_score
        score *= aspect_penalty * line_penalty
        if not density_ok:
            score *= 0.35
        if component_count < 2:
            score *= 0.2
        return RegionMetrics((x0, y0, x1 - x0, y1 - y0), float(score), float(text_density), component_count, float(blank_ratio), stroke_width, reason)

    @staticmethod
    def _projection_score(binary_inv: np.ndarray) -> float:
        rows = np.count_nonzero(binary_inv, axis=1)
        cols = np.count_nonzero(binary_inv, axis=0)
        if rows.size == 0 or cols.size == 0:
            return 0.0
        active_rows = np.count_nonzero(rows > max(1, binary_inv.shape[1] * 0.01))
        active_cols = np.count_nonzero(cols > 0)
        row_score = active_rows / max(binary_inv.shape[0], 1)
        col_score = active_cols / max(binary_inv.shape[1], 1)
        return max(0.2, min(1.5, row_score * 2.0 + col_score))

    def _merge_region_metrics(self, metrics: list[RegionMetrics]) -> list[RegionMetrics]:
        boxes = self._merge_and_sort_boxes([metric.box for metric in metrics])
        merged = [self._score_roi_from_existing(metrics, box) for box in boxes]
        return sorted(merged, key=lambda metric: (metric.box[1], metric.box[0]))

    @staticmethod
    def _score_roi_from_existing(metrics: list[RegionMetrics], box: tuple[int, int, int, int]) -> RegionMetrics:
        overlapping = []
        bx, by, bw, bh = box
        for metric in metrics:
            x, y, w, h = metric.box
            if x < bx + bw and x + w > bx and y < by + bh and y + h > by:
                overlapping.append(metric)
        if not overlapping:
            return RegionMetrics(box, 0.0, 0.0, 0, 1.0, 0.0, "merged")
        score = sum(item.score for item in overlapping)
        density = sum(item.text_density for item in overlapping) / len(overlapping)
        count = sum(item.component_count for item in overlapping)
        blank = sum(item.blank_ratio for item in overlapping) / len(overlapping)
        stroke = sum(item.stroke_width for item in overlapping) / len(overlapping)
        return RegionMetrics(box, score, density, count, blank, stroke, "merged-lines")

    @staticmethod
    def _deskew_gray(gray: np.ndarray) -> np.ndarray:
        inverted = cv2.bitwise_not(cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1])
        coords = np.column_stack(np.where(inverted > 0))
        if len(coords) < 100:
            return gray
        angle = cv2.minAreaRect(coords)[-1]
        angle = -(90 + angle) if angle < -45 else -angle
        if abs(angle) < 0.5 or abs(angle) > 15:
            return gray
        h, w = gray.shape[:2]
        matrix = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
        return cv2.warpAffine(gray, matrix, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    def _remove_table_lines_hough(self, gray: np.ndarray) -> np.ndarray:
        binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
        h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(25, gray.shape[1] // 8), 1))
        v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(25, gray.shape[0] // 8)))
        horizontal = cv2.morphologyEx(binary, cv2.MORPH_OPEN, h_kernel, iterations=1)
        vertical = cv2.morphologyEx(binary, cv2.MORPH_OPEN, v_kernel, iterations=1)
        line_mask = cv2.bitwise_or(horizontal, vertical)

        edges = cv2.Canny(gray, 50, 150)
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=80, minLineLength=max(40, min(gray.shape[:2]) // 3), maxLineGap=8)
        if lines is not None:
            for line in lines.reshape(-1, 4):
                x1, y1, x2, y2 = [int(value) for value in line]
                if abs(y2 - y1) <= 3 or abs(x2 - x1) <= 3:
                    cv2.line(line_mask, (x1, y1), (x2, y2), 255, 3)

        if np.count_nonzero(line_mask) == 0:
            return gray
        return cv2.inpaint(gray, line_mask, 3, cv2.INPAINT_TELEA)

    @staticmethod
    def _remove_table_lines(gray: np.ndarray) -> np.ndarray:
        binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
        horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (45, 1))
        vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 45))
        horizontal = cv2.morphologyEx(binary, cv2.MORPH_OPEN, horizontal_kernel, iterations=1)
        vertical = cv2.morphologyEx(binary, cv2.MORPH_OPEN, vertical_kernel, iterations=1)
        lines = cv2.bitwise_or(horizontal, vertical)
        return cv2.inpaint(gray, lines, 3, cv2.INPAINT_TELEA)

    @staticmethod
    def _morphology(image: np.ndarray) -> np.ndarray:
        close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        open_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 1))
        closed = cv2.morphologyEx(image, cv2.MORPH_CLOSE, close_kernel, iterations=1)
        return cv2.morphologyEx(closed, cv2.MORPH_OPEN, open_kernel, iterations=1)

    def _save_debug(self, filename: str, image: np.ndarray) -> None:
        self.config.debug_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(self.config.debug_dir / filename), image)


class TextPresenceDetector:
    """Connected-component based text existence check before OCR."""

    def __init__(self, config: AppConfig = CONFIG, logger: logging.Logger | None = None) -> None:
        self.config = config
        self.logger = logger or logging.getLogger("ocr_voice_glasses")

    def has_text(self, processed: np.ndarray) -> bool:
        if processed is None or processed.size == 0:
            return False

        binary = cv2.bitwise_not(processed)
        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
        image_area = processed.shape[0] * processed.shape[1]
        candidates = 0

        for i in range(1, num_labels):
            _, _, w, h, area = stats[i]
            if area < 8 or area > image_area * 0.08:
                continue
            if h < 6 or w < 2:
                continue
            aspect = w / max(h, 1)
            if 0.05 <= aspect <= 12:
                candidates += 1

        self.logger.info("Text components detected: %s", candidates)
        return candidates >= self.config.min_text_components
