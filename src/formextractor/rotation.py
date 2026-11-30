"""Preview rotation and transactional replacement of a document's selected page."""

import math
import os
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path

import pymupdf
from PIL import Image, ImageOps

from .errors import ExtractionError


def _rotate_pdf(source, destination, number, angle):
    with pymupdf.open(source) as document:
        if document.needs_pass:
            raise ExtractionError("Unlock this PDF before rotating it.")
        page = document[number - 1]
        if angle % 90 == 0:
            page.set_rotation((page.rotation + int(angle)) % 360)
        else:
            # Page rotation metadata only supports quarter turns. For free
            # rotation, place the original vector content into the same page
            # object, retaining other pages, metadata, and bookmark destinations.
            if list(page.annots() or ()) or list(page.widgets() or ()) or page.get_links():
                raise ExtractionError(
                    "This PDF page has annotations, links, or form fields. "
                    "Use a multiple of 90 degrees to preserve them."
                )
            with pymupdf.open(source) as original:
                original_page = original[number - 1]
                original_page.remove_rotation()
                width, height = original_page.rect.width, original_page.rect.height
                sine, cosine = (
                    abs(math.sin(math.radians(angle))),
                    abs(math.cos(math.radians(angle))),
                )
                page.set_rotation(0)
                page.set_mediabox(
                    pymupdf.Rect(
                        0, 0, width * cosine + height * sine, width * sine + height * cosine
                    )
                )
                empty = document.get_new_xref()
                document.update_object(empty, "<<>>")
                document.update_stream(empty, b"")
                page.set_contents(empty)
                if original_page.get_contents():
                    page.show_pdf_page(page.rect, original, number - 1, rotate=-angle)
        document.save(destination, garbage=3, deflate=True, encryption=pymupdf.PDF_ENCRYPT_KEEP)


def _rotate_image(source, destination, number, angle):
    frames = []
    try:
        with Image.open(source) as image:
            image_format = image.format
            options = {key: image.info[key] for key in ("dpi", "icc_profile") if key in image.info}
            count = getattr(image, "n_frames", 1)
            if not 1 <= number <= count:
                raise ExtractionError("The selected page no longer exists")
            for index in range(count):
                image.seek(index)
                frame = ImageOps.exif_transpose(image)
                if index == number - 1:
                    with frame:
                        with frame.convert("RGBA" if "A" in frame.getbands() else "RGB") as rgb:
                            frame = rotate_page(rgb, angle)
                frames.append(frame)
            if image_format == "JPEG":
                options.update(quality=95, subsampling=0)
            elif image_format == "WEBP":
                options.update(lossless=True)
                if count > 1:
                    options.update(
                        loop=image.info.get("loop", 0),
                        duration=[frame.info.get("duration", 100) for frame in frames],
                    )
            exif = image.getexif()
            if exif and image_format != "TIFF":
                exif[274] = 1  # Pixels have already been oriented.
                options["exif"] = exif.tobytes()
            if count > 1:
                options.update(save_all=True, append_images=frames[1:])
            frames[0].save(destination, format=image_format, **options)
    finally:
        for frame in frames:
            frame.close()


@contextmanager
def rotated_document(source: Path, number: int, angle: float):
    """Atomically rewrite the original, rolling back if related area saving fails."""
    if not math.isfinite(angle) or number < 1:
        raise ExtractionError("Invalid page rotation")
    source = Path(source)
    before = source.stat()
    temporary = backup = None
    recovery_needed = False
    try:
        with tempfile.NamedTemporaryFile(
            dir=source.parent, suffix=source.suffix, prefix=".rotation-", delete=False
        ) as handle:
            temporary = Path(handle.name)
        if source.suffix.lower() == ".pdf":
            _rotate_pdf(source, temporary, number, angle % 360)
        else:
            _rotate_image(source, temporary, number, angle % 360)
        after = source.stat()
        if (after.st_size, after.st_mtime_ns) != (before.st_size, before.st_mtime_ns):
            raise ExtractionError(
                "The document changed while rotating it. Reopen it and try again."
            )
        with tempfile.NamedTemporaryFile(
            dir=source.parent, suffix=source.suffix, prefix=".rotation-backup-", delete=False
        ) as handle:
            backup = Path(handle.name)
        shutil.copy2(source, backup)
        shutil.copymode(source, temporary)
        os.replace(temporary, source)
        try:
            yield
        except BaseException:
            try:
                os.replace(backup, source)
            except OSError:
                recovery_needed = True
                raise
            raise
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        # Keep the recovery copy if restoring the original itself failed.
        if backup is not None and not recovery_needed:
            backup.unlink(missing_ok=True)


def rotate_page(image: Image.Image, angle: float) -> Image.Image:
    """Return an owned clockwise rotation with white expanded margins."""
    return image.rotate(
        -angle % 360, resample=Image.Resampling.BICUBIC, expand=True, fillcolor="white"
    )


def rotate_areas(areas, page, old_size, new_size, delta):
    """Keep each existing field enclosed when its page orientation changes."""
    cosine, sine = math.cos(math.radians(delta)), math.sin(math.radians(delta))
    ow, oh = old_size
    nw, nh = new_size
    result = []
    for area in areas:
        if area.page != page:
            result.append(area)
            continue
        corners = []
        for x, y in (
            (area.x1, area.y1),
            (area.x2, area.y1),
            (area.x2, area.y2),
            (area.x1, area.y2),
        ):
            x, y = (x - 0.5) * ow, (y - 0.5) * oh
            corners.append(((cosine * x - sine * y) / nw + 0.5, (sine * x + cosine * y) / nh + 0.5))
        xs, ys = zip(*corners, strict=True)
        result.append(
            area.model_copy(
                update={
                    "x1": max(0, min(xs)),
                    "y1": max(0, min(ys)),
                    "x2": min(1, max(xs)),
                    "y2": min(1, max(ys)),
                }
            )
        )
    return result
