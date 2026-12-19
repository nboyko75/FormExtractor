"""Locate image templates and return upright crops from the target page."""

import cv2
import numpy as np
from PIL import Image

from .errors import ExtractionError
from .field_images import intersecting_bottom_border, pen_stroke_mask
from .form_alignment import RuledPage
from .recognition_types import AreaSourceType
from .text_regions import TextRegions, table_border_mask


def _nontext_mask(shape, text_regions) -> np.ndarray:
    mask = np.full(shape, 255, dtype=np.uint8)
    for polygon in text_regions:
        points = np.asarray(polygon, dtype=np.float64)
        if (
            points.ndim != 2
            or points.shape[1] != 2
            or len(points) < 3
            or not np.isfinite(points).all()
        ):
            raise ExtractionError("Invalid text detection polygon")
        cv2.fillPoly(mask, [np.rint(points).astype(np.int32)], 0)
    # Exclude antialiased pixels just outside the detected boundary as well.
    return cv2.erode(mask, np.ones((3, 3), dtype=np.uint8))


def _matching_mask(gray, text_regions):
    if not isinstance(text_regions, TextRegions):
        return _nontext_mask(gray.shape, text_regions)
    mask = _nontext_mask(gray.shape, text_regions.excluded)
    # Text detection can include a cell edge. Keep verified grid segments as
    # anchors even inside those boxes; printed labels are already unmasked.
    if text_regions.excluded:
        mask[table_border_mask(gray) != 0] = 255
    return mask


def _features(gray, mask, count):
    clean = np.where(mask, gray, 0).astype(np.uint8)
    points, descriptors = cv2.SIFT_create(nfeatures=count).detectAndCompute(clean, mask)
    if descriptors is None or np.all(mask):
        return points, descriptors
    distance = cv2.distanceTransform(mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    # SIFT descriptors sample a neighbourhood, not just the keypoint's centre.
    keep = [
        index
        for index, point in enumerate(points)
        if distance[round(point.pt[1]), round(point.pt[0])] > 6 * point.size
    ]
    return [points[index] for index in keep], descriptors[keep] if keep else None


def _resize_mask(mask, size):
    return (cv2.resize(mask, size, interpolation=cv2.INTER_AREA) == 255).astype(np.uint8) * 255


def _match_scores(search, needle, search_mask, needle_mask):
    if np.all(search_mask) and np.all(needle_mask):
        return cv2.matchTemplate(search, needle, cv2.TM_CCOEFF_NORMED)
    # Normalized correlation over only pixels valid in BOTH images. Filling
    # text boxes with white would otherwise let their shapes influence matching.
    valid = (search_mask != 0).astype(np.float32)
    weight = (needle_mask != 0).astype(np.float32)
    target = search.astype(np.float32) * valid / 255
    source = needle.astype(np.float32) * weight / 255

    def correlate(image, template):
        return cv2.matchTemplate(image, template, cv2.TM_CCORR)

    count = correlate(valid, weight)
    denominator = np.maximum(count, 1)
    target_sum = correlate(target, weight)
    source_sum = correlate(valid, source)
    target_variance = np.maximum(
        correlate(target * target, weight) - target_sum**2 / denominator, 0
    )
    source_variance = np.maximum(correlate(valid, source * source) - source_sum**2 / denominator, 0)
    covariance = correlate(target, source) - target_sum * source_sum / denominator
    scores = covariance / np.maximum(np.sqrt(target_variance * source_variance), 1e-8)
    reliable = (
        (count >= max(weight.sum() * 0.6, weight.size * 0.1))
        & (target_variance / denominator > (3 / 255) ** 2)
        & (source_variance / denominator > (3 / 255) ** 2)
    )
    return np.where(reliable, np.clip(scores, -1, 1), -1)


def _resize_transform(shape, size):
    """Map pixel centres exactly as cv2.resize, including rounded dimensions."""
    height, width = shape
    sx, sy = size[0] / width, size[1] / height
    return np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]])


class PageTemplate:
    """Shared page context keeps repetitive fields in the same coordinate system."""

    def __init__(self, page: Image.Image, *, text_regions=()) -> None:
        self.gray = cv2.cvtColor(np.asarray(page), cv2.COLOR_RGB2GRAY)
        self.mask = _matching_mask(self.gray, text_regions)
        self.features = None
        self.ruled_page = None


class AreaTemplate:
    def __init__(self, page: Image.Image, area, *, text_regions=(), reference=None) -> None:
        self.area = area
        self.page_size = page.size
        self.reference = (
            reference if reference is not None else PageTemplate(page, text_regions=text_regions)
        )
        page_mask = self.reference.mask
        self.has_text = not np.all(page_mask)
        x1, y1, x2, y2 = area.pixel_box(*page.size)
        self.mask = page_mask[y1:y2, x1:x2].copy()
        with page.crop(area.pixel_box(*page.size)) as crop:
            self.gray = cv2.cvtColor(np.asarray(crop), cv2.COLOR_RGB2GRAY)
        self.page_thumbnail = cv2.resize(np.asarray(page), (128, 128), interpolation=cv2.INTER_AREA)
        self.points, self.descriptors = _features(self.gray, self.mask, 2000)


class PageMatcher:
    def __init__(self, image: Image.Image, *, text_regions=()) -> None:
        self.rgb = np.asarray(image)
        self.crop_pixels = (
            np.dstack((self.rgb, text_regions.crop_mask()))
            if isinstance(text_regions, TextRegions) else self.rgb
        )
        self.gray = cv2.cvtColor(self.rgb, cv2.COLOR_RGB2GRAY)
        self.mask = _matching_mask(self.gray, text_regions)
        self.has_text = not np.all(self.mask)
        self.features = None
        self.ruled_page = None
        self.alignments = {}

    def orient_to(self, reference: PageTemplate) -> Image.Image:
        """Match the template's quarter-turn orientation before text detection."""
        # Orientation needs less exact agreement than crop registration: field
        # values can differ while the overall page layout remains recognizable.
        h, w = reference.gray.shape
        factor = min(1.0, 500 / max(h, w))
        size = (max(1, round(w * factor)), max(1, round(h * factor)))
        source = cv2.resize(reference.gray, size, interpolation=cv2.INTER_AREA)
        scores = []
        if source.std() >= 3:
            for turns in range(4):
                gray = np.rot90(self.gray, turns)
                if abs((gray.shape[1] / gray.shape[0]) / (w / h) - 1) > 0.1:
                    continue
                target = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
                score = float(cv2.matchTemplate(target, source, cv2.TM_CCOEFF_NORMED)[0, 0])
                scores.append((score, turns))
        scores.sort(reverse=True)
        if scores and scores[0][0] >= 0.88:
            if len(scores) == 1 or scores[0][0] - scores[1][0] >= 0.08:
                return Image.fromarray(np.rot90(self.rgb, scores[0][1]).copy())
        alignment = self._page_alignment(reference)
        if alignment is None:
            alignment = self._cropped_form_alignment(reference)
        turns = 0
        if alignment is not None:
            turns, transform = alignment
            if turns is None:
                # Alignment maps template coordinates into the input page.
                # Measure its horizontal direction at the page centre, also
                # supporting perspective transforms from photographed forms.
                h, w = reference.gray.shape
                points = np.float32([[[w / 2, h / 2], [w / 2 + 1, h / 2]]])
                mapped = (
                    cv2.perspectiveTransform(points, transform)
                    if transform.shape == (3, 3) else cv2.transform(points, transform)
                )[0]
                dx, dy = mapped[1] - mapped[0]
                turns = int(np.rint(np.arctan2(dy, dx) / (np.pi / 2))) % 4
        return Image.fromarray(np.rot90(self.rgb, turns).copy())

    def crop(
        self, template: AreaTemplate, *, prefer_handwriting=False,
        source_type: AreaSourceType | None = None,
        remove_bottom_border=False,
    ) -> Image.Image:
        """Align all pixels together, then apply this area's source-type selection."""
        with self._crop(template) as crop:
            pixels = np.asarray(crop)
            rgb = pixels[:, :, :3].copy()
            bottom = intersecting_bottom_border(rgb) if remove_bottom_border else None
            pen = pen_stroke_mask(rgb) if source_type == "handwritten" else None
            if pen is not None:
                rgb[~pen] = 255
                if bottom is not None:
                    rgb[bottom] = 255
                return Image.fromarray(rgb)
            if source_type == "printed" and pixels.shape[2] == 4:
                # Retain print and uncertain text, removing only positively
                # classified handwriting. Matching always uses the full form.
                rgb[pixels[:, :, 3] >= 192] = 255
            elif (
                source_type == "handwritten" or (source_type is None and prefer_handwriting)
            ) and pixels.shape[2] == 4:
                # An explicit source type supplies the evidence that short
                # values (often only two or three characters) cannot provide.
                # Automatic preference still requires classified handwriting.
                # Retain uncertain strokes in either case, and leave wholly
                # undetected fields intact rather than erasing their values.
                selected = pixels[:, :, 3] >= 32
                handwriting = pixels[:, :, 3] >= 192
                ink = np.min(rgb, axis=2) < 210
                evidence = selected if source_type == "handwritten" else handwriting
                if np.count_nonzero(evidence & ink) >= 3:
                    rgb[~selected] = 255
            if bottom is not None:
                rgb[bottom] = 255
            return Image.fromarray(rgb)

    def _crop(self, template: AreaTemplate) -> Image.Image:
        # Identical pages (including changed resolution and quarter turns) have
        # a known alignment, even when the selected area itself is blank.
        # Excluded handwriting/unknown text must not influence this shortcut.
        for turns in range(4) if not (self.has_text or template.has_text) else ():
            oriented = np.rot90(self.rgb, turns)
            thumbnail = cv2.resize(oriented, (128, 128), interpolation=cv2.INTER_AREA)
            if np.array_equal(thumbnail, template.page_thumbnail):
                h, w = oriented.shape[:2]
                x1, y1, x2, y2 = template.area.pixel_box(w, h)
                pixels = np.rot90(self.crop_pixels, turns)
                return Image.fromarray(pixels[y1:y2, x1:x2].copy())
        reference = template.reference
        if reference not in self.alignments:
            alignment = self._page_alignment(reference)
            if alignment is None:
                alignment = self._cropped_form_alignment(reference)
            self.alignments[reference] = alignment
        alignment = self.alignments[reference]
        if alignment is not None:
            turns, transform = alignment
            if turns is not None:
                oriented = np.rot90(self.crop_pixels, turns)
                h, w = oriented.shape[:2]
                x1, y1, x2, y2 = template.area.pixel_box(w, h)
                return Image.fromarray(oriented[y1:y2, x1:x2].copy())
            x1, y1, _, _ = template.area.pixel_box(*template.page_size)
            local = transform.copy()
            local[:, 2] += transform[:, :2] @ np.array([x1, y1])
            crop = self._warp_crop(local, template.gray.shape)
            if crop is None:
                raise ExtractionError("Aligned area lies outside the target page")
            return crop
        crop = self._feature_crop(template)
        if crop is not None:
            return crop
        crop = self._template_crop(template)
        if crop is not None:
            return crop
        raise ExtractionError("No reliable image match found")

    def _page_alignment(self, reference):
        # Compare stable page structure and printed labels, never excluded text
        # or the shapes of its masks. This also handles narrow text-only cells.
        candidates = []
        h, w = reference.gray.shape
        factor = min(1.0, 1000 / max(h, w))
        size = (max(1, round(w * factor)), max(1, round(h * factor)))
        source = cv2.resize(
            np.where(reference.mask, reference.gray, 0), size, interpolation=cv2.INTER_AREA
        )
        source_mask = _resize_mask(reference.mask, size)
        visible = source[source_mask != 0]
        if visible.size < source.size * 0.1 or visible.std() < 3:
            return None
        for turns in range(4):
            gray, mask = np.rot90(self.gray, turns), np.rot90(self.mask, turns)
            # A changed aspect ratio needs geometric registration, not stretching.
            if abs((gray.shape[1] / gray.shape[0]) / (w / h) - 1) > 0.01:
                continue
            target = cv2.resize(np.where(mask, gray, 0), size, interpolation=cv2.INTER_AREA)
            target_mask = _resize_mask(mask, size)
            score = float(_match_scores(target, source, target_mask, source_mask)[0, 0])
            candidates.append((score, turns))
        candidates.sort(reverse=True)
        if candidates and candidates[0][0] >= 0.995:
            if len(candidates) == 1 or candidates[0][0] - candidates[1][0] >= 0.04:
                return candidates[0][1], None

        # Photographs need perspective correction. The outline supplies an
        # initial pose; internal ruling verifies both orientation and alignment.
        if reference.ruled_page is None:
            reference.ruled_page = RuledPage(reference.gray, reference.mask)
        if self.ruled_page is None:
            self.ruled_page = RuledPage(self.gray, self.mask)
        perspective = reference.ruled_page.align(self.ruled_page)
        if perspective is not None:
            return None, perspective

        if reference.features is None:
            reference.features = _features(reference.gray, reference.mask, 6000)
        transform = self._feature_transform(*reference.features, reference.gray.shape, spread=0.5)
        if transform is None:
            return None
        # Distributed feature votes alone can still describe only part of a
        # different form. Verify the surrounding structure before sharing it.
        # Reduce both scans with the same anti-aliasing before comparing print.
        # Warping the full-resolution target straight into a reduced template
        # aliases thin strokes and can reject otherwise consistent landmarks.
        target_h, target_w = self.gray.shape
        target_size = (max(1, round(target_w * factor)), max(1, round(target_h * factor)))
        reduced = cv2.resize(
            np.where(self.mask, self.gray, 0), target_size, interpolation=cv2.INTER_AREA
        )
        reduced_mask = _resize_mask(self.mask, target_size)
        inverse = (
            _resize_transform(reference.gray.shape, size)
            @ np.linalg.inv(np.vstack((transform, [0, 0, 1])))
            @ np.linalg.inv(_resize_transform(self.gray.shape, target_size))
        )[:2]
        target = cv2.warpAffine(
            reduced, inverse, size, flags=cv2.INTER_LINEAR
        )
        target_mask = cv2.warpAffine(reduced_mask, inverse, size, flags=cv2.INTER_LINEAR)
        target_mask = (target_mask == 255).astype(np.uint8) * 255
        score = float(_match_scores(target, source, target_mask, source_mask)[0, 0])
        if score < 0.88:
            return None
        return None, transform

    def _cropped_form_alignment(self, reference):
        # Preserve every successful existing alignment. This fallback is only
        # needed when a complete paper outline is unavailable in one scan.
        source_paper, target_paper = reference.ruled_page, self.ruled_page
        if source_paper is None or target_paper is None:
            return None
        if source_paper.quad is not None and target_paper.quad is not None:
            return None
        source = RuledPage.from_ruling(reference.gray, reference.mask, paper=source_paper)
        target = RuledPage.from_ruling(self.gray, self.mask, paper=target_paper)
        transform = source.align(target)
        return None if transform is None else (None, transform)

    def _feature_crop(self, template: AreaTemplate) -> Image.Image | None:
        transform = self._feature_transform(
            template.points, template.descriptors, template.gray.shape
        )
        return None if transform is None else self._warp_crop(transform, template.gray.shape)

    def _feature_transform(self, source_points, source_descriptors, shape, *, spread=0.2):
        if source_descriptors is None or len(source_points) < 6:
            return None
        if self.features is None:
            self.features = _features(self.gray, self.mask, 6000)
        points, descriptors = self.features
        if descriptors is None or len(points) < 6:
            return None
        pairs = cv2.BFMatcher().knnMatch(source_descriptors, descriptors, k=2)
        matches = [
            pair[0]
            for pair in pairs
            if len(pair) == 2 and pair[0].distance < 0.7 * pair[1].distance
        ]
        # A target feature must not vote more than once for a transformation.
        matches = list({match.trainIdx: match for match in matches}.values())
        if len(matches) < 6:
            return None
        source = np.float32([source_points[m.queryIdx].pt for m in matches])
        target = np.float32([points[m.trainIdx].pt for m in matches])
        transform, inliers = cv2.estimateAffinePartial2D(
            source, target, method=cv2.RANSAC, ransacReprojThreshold=3.0
        )
        if transform is None or inliers is None:
            return None
        accepted = inliers.ravel().astype(bool)
        if accepted.sum() < 6 or accepted.mean() < 0.6:
            return None
        h, w = shape
        # Reject accidental matches concentrated on a single character or line.
        extent = np.ptp(source[accepted], axis=0)
        if extent[0] < w * spread or extent[1] < h * spread:
            return None
        scale = float(np.linalg.norm(transform[:, 0]))
        if not 0.25 <= scale <= 4:
            return None
        return transform

    def _warp_crop(self, transform, shape):
        h, w = shape
        corners = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
        perspective = transform.shape == (3, 3)
        mapped = (
            cv2.perspectiveTransform(corners[None], transform)[0]
            if perspective
            else cv2.transform(corners[None], transform)[0]
        )
        height, width = self.gray.shape
        if (
            not np.isfinite(mapped).all()
            or (mapped < -1).any()
            or (mapped[:, 0] > width).any()
            or (mapped[:, 1] > height).any()
        ):
            return None
        if perspective:
            horizontal = (
                np.linalg.norm(mapped[1] - mapped[0]) + np.linalg.norm(mapped[2] - mapped[3])
            ) / 2
            vertical = (
                np.linalg.norm(mapped[3] - mapped[0]) + np.linalg.norm(mapped[2] - mapped[1])
            ) / 2
            sx, sy = horizontal / max(1, w - 1), vertical / max(1, h - 1)
            if not (0.25 <= sx <= 4 and 0.25 <= sy <= 4):
                return None
            output_size = (max(1, round(w * sx)), max(1, round(h * sy)))
            inverse = np.diag([sx, sy, 1.0]) @ np.linalg.inv(transform)
            upright = cv2.warpPerspective(
                self.crop_pixels,
                inverse,
                output_size,
                flags=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_REPLICATE,
            )
            return Image.fromarray(upright)
        # Preserve the target scan's resolution while undoing its rotation.
        scale = float(np.linalg.norm(transform[:, 0]))
        output_size = (max(1, round(w * scale)), max(1, round(h * scale)))
        inverse = cv2.invertAffineTransform(transform) * scale
        upright = cv2.warpAffine(
            self.crop_pixels, inverse, output_size,
            flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
        )
        return Image.fromarray(upright)

    def _template_crop(self, template: AreaTemplate) -> Image.Image | None:
        # Small templates sometimes lack enough features. Search all quarter
        # turns at the original and expected scan resolutions in that case.
        visible = template.gray[template.mask != 0]
        if visible.size < template.gray.size * 0.1 or visible.std() < 3:
            return None
        search_scale = min(1.0, 1000 / max(self.gray.shape))
        best = None
        for turns in range(4):
            oriented = np.rot90(np.where(self.mask, self.gray, 0).astype(np.uint8), turns)
            h, w = oriented.shape
            search = cv2.resize(
                oriented,
                (round(w * search_scale), round(h * search_scale)),
                interpolation=cv2.INTER_AREA,
            )
            search_mask = _resize_mask(
                np.rot90(self.mask, turns), (search.shape[1], search.shape[0])
            )
            expected = min(w / template.page_size[0], h / template.page_size[1])
            for scale in sorted({1.0, expected * 0.9, expected, expected * 1.1}):
                th, tw = template.gray.shape
                size = (round(tw * scale * search_scale), round(th * scale * search_scale))
                if min(size) < 4 or size[0] > search.shape[1] or size[1] > search.shape[0]:
                    continue
                needle = cv2.resize(
                    np.where(template.mask, template.gray, 0).astype(np.uint8),
                    size,
                    interpolation=cv2.INTER_AREA,
                )
                needle_mask = _resize_mask(template.mask, size)
                visible = needle[needle_mask != 0]
                if visible.size < needle.size * 0.1 or visible.std() < 3:
                    continue
                scores = _match_scores(search, needle, search_mask, needle_mask)
                _, score, _, location = cv2.minMaxLoc(scores)
                if score < 0.88 or (best is not None and score <= best[0]):
                    continue
                # Repeated identical fields are ambiguous; do not choose one
                # merely because it occurs earlier on the page.
                x, y = location
                scores[
                    max(0, y - size[1] // 2) : y + size[1] // 2 + 1,
                    max(0, x - size[0] // 2) : x + size[0] // 2 + 1,
                ] = -1
                if float(scores.max()) > score - 0.04:
                    continue
                best = (score, turns, x, y, size)
        if best is None:
            return None
        _, turns, x, y, size = best
        oriented = np.rot90(self.crop_pixels, turns)
        left, top = round(x / search_scale), round(y / search_scale)
        right, bottom = round((x + size[0]) / search_scale), round((y + size[1]) / search_scale)
        return Image.fromarray(oriented[top:bottom, left:right].copy())
