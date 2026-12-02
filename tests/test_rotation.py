import numpy as np
import pymupdf
import pytest
from PIL import Image, ImageDraw

from formextractor.areas import RecognitionArea, recognize_batch
from formextractor.documents import iter_pages
from formextractor.errors import ExtractionError
from formextractor.paddle import LayoutResult
from formextractor.rotation import rotate_page, rotated_document


@pytest.mark.parametrize("angle", [13.5, 90, 180, 270])
def test_original_image_is_rotated_at_full_resolution(tmp_path, angle):
    path = tmp_path / "form.png"
    with Image.new("RGB", (120, 80), "white") as image:
        ImageDraw.Draw(image).rectangle((5, 10, 40, 25), fill="blue")
        image.save(path)
        with rotate_page(image, angle) as expected:
            with rotated_document(path, 1, angle):
                for page in iter_pages(path):
                    np.testing.assert_array_equal(np.asarray(page.image), np.asarray(expected))
                    if angle == 13.5:
                        assert page.image.getpixel((0, 0)) == (255, 255, 255)
    assert list(tmp_path.iterdir()) == [path]


def test_batch_reads_the_rewritten_original(tmp_path, no_text_detector):
    path = tmp_path / "form.png"
    with Image.new("RGB", (120, 80), "white") as image:
        ImageDraw.Draw(image).rectangle((5, 10, 40, 25), fill="blue")
        image.save(path)
    with rotated_document(path, 1, 90):
        pass
    area = RecognitionArea(number=1, page=1, x1=0, y1=0, x2=1, y2=1)

    class OCR:
        def analyze(self, image):
            assert image.size == (80, 120)
            assert image.getpixel((60, 20)) == (0, 0, 255)
            return LayoutResult("rotated", {})

    result = recognize_batch(
        str(path),
        [str(path)],
        [area],
        "*.png",
        layout=OCR(),
        text_detector=no_text_detector,
    )
    assert result.rows[0].error is None
    assert result.rows[0].values == ["rotated"]


@pytest.mark.parametrize("extension", ["jpg", "bmp", "webp", "tiff"])
def test_supported_image_formats_can_be_rewritten(tmp_path, extension):
    path = tmp_path / f"form.{extension}"
    with Image.new("RGB", (120, 80), "white") as image:
        image.save(path)
    with rotated_document(path, 1, 90):
        with Image.open(path) as saved:
            assert saved.size == (80, 120)


def test_only_selected_tiff_page_changes(tmp_path):
    path = tmp_path / "scan.tiff"
    with Image.new("RGB", (120, 80), "red") as first:
        with Image.new("RGB", (100, 60), "blue") as second:
            first.save(path, save_all=True, append_images=[second])
    with rotated_document(path, 2, 90):
        with Image.open(path) as saved:
            assert saved.n_frames == 2
            assert saved.size == (120, 80)
            assert saved.getpixel((10, 10)) == (255, 0, 0)
            saved.seek(1)
            assert saved.size == (60, 100)
            assert saved.getpixel((10, 10)) == (0, 0, 255)


@pytest.mark.parametrize("angle", [13.5, 90, 180, 270])
def test_pdf_rotation_preserves_text_other_pages_and_metadata(tmp_path, angle):
    path = tmp_path / "scan.pdf"
    with pymupdf.open() as doc:
        first = doc.new_page(width=300, height=200)
        first.insert_text((30, 40), "Selected page")
        second = doc.new_page(width=200, height=300)
        second.insert_text((20, 40), "Keep this page")
        doc.set_metadata({"title": "Original title"})
        doc.set_toc([[1, "Selected", 1], [1, "Other", 2]])
        doc.save(path)
    with rotated_document(path, 1, angle):
        with pymupdf.open(path) as saved:
            assert len(saved) == 2
            assert "Selected page" in saved[0].get_text()
            assert "Keep this page" in saved[1].get_text()
            assert saved[1].rect == pymupdf.Rect(0, 0, 200, 300)
            assert saved.metadata["title"] == "Original title"
            assert saved.get_toc() == [[1, "Selected", 1], [1, "Other", 2]]
            if angle == 90:
                assert saved[0].rect == pymupdf.Rect(0, 0, 200, 300)


@pytest.mark.parametrize("existing_rotation", [0, 90, 180, 270])
@pytest.mark.parametrize("angles", [(17, -17), (17, 90, -17, -90), (13.5, 22.2, -35.7)])
def test_pdf_inverse_rotations_restore_bounds_and_content(tmp_path, existing_rotation, angles):
    path = tmp_path / "roundtrip.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page(width=320, height=220)
        page.draw_rect(pymupdf.Rect(25, 35, 85, 65), color=None, fill=(0, 0, 1))
        page.insert_text((100, 100), "Original content")
        page.set_cropbox(pymupdf.Rect(10, 20, 310, 200))
        page.set_rotation(existing_rotation)
        original_rect = page.rect
        original_cropbox = page.cropbox
        original_pixels = page.get_pixmap().samples
        doc.save(path)
    for _ in range(3):
        for angle in angles:
            with rotated_document(path, 1, angle):
                pass
        with pymupdf.open(path) as doc:
            assert doc[0].rect == original_rect
            assert doc[0].cropbox == original_cropbox
            assert doc[0].get_pixmap().samples == original_pixels
            assert "Original content" in doc[0].get_text()


def test_repeated_pdf_rotation_matches_a_single_total_rotation(tmp_path):
    path = tmp_path / "repeated.pdf"
    direct = tmp_path / "direct.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page(width=300, height=200)
        page.draw_rect(pymupdf.Rect(20, 30, 80, 60), color=None, fill=(0, 0, 1))
        doc.save(path)
    direct.write_bytes(path.read_bytes())
    for angle in (17, 10, -5):
        with rotated_document(path, 1, angle):
            pass
    with rotated_document(direct, 1, 22):
        pass
    with pymupdf.open(path) as repeated, pymupdf.open(direct) as expected:
        assert repeated[0].rect == expected[0].rect
        assert repeated[0].get_pixmap().samples == expected[0].get_pixmap().samples


def test_pdf_annotations_are_preserved_or_rotation_is_rejected_without_changes(tmp_path):
    path = tmp_path / "notes.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((40, 40), "Keep note")
        page.add_text_annot((50, 70), "Important note")
        doc.save(path)
    original = path.read_bytes()
    with pytest.raises(ExtractionError, match="multiple of 90"):
        with rotated_document(path, 1, 15):
            pytest.fail("Unsupported rotation must not replace the file")
    assert path.read_bytes() == original
    with rotated_document(path, 1, 90):
        with pymupdf.open(path) as saved:
            assert next(saved[0].annots()).info["content"] == "Important note"


def test_annotations_added_after_free_rotation_are_not_discarded(tmp_path):
    path = tmp_path / "annotated.pdf"
    with pymupdf.open() as doc:
        doc.new_page().insert_text((40, 40), "Original")
        doc.save(path)
    with rotated_document(path, 1, 17):
        pass
    with pymupdf.open(path) as doc:
        doc[0].add_text_annot((50, 70), "New note")
        doc.saveIncr()
    for angle in (90, -90):
        with rotated_document(path, 1, angle):
            pass
        with pymupdf.open(path) as doc:
            assert next(doc[0].annots()).info["content"] == "New note"
    original = path.read_bytes()
    with pytest.raises(ExtractionError, match="multiple of 90"):
        with rotated_document(path, 1, -17):
            pytest.fail("Restoring the original must not discard newly added annotations")
    assert path.read_bytes() == original


def test_failed_pdf_area_save_preserves_rotation_state(tmp_path):
    path = tmp_path / "rollback.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page(width=300, height=200)
        page.insert_text((30, 40), "Original")
        original_pixels = page.get_pixmap().samples
        doc.save(path)
    with rotated_document(path, 1, 17):
        pass
    before = path.read_bytes()
    with pytest.raises(OSError, match="settings"):
        with rotated_document(path, 1, -17):
            raise OSError("Cannot save settings")
    assert path.read_bytes() == before
    with rotated_document(path, 1, -17):
        pass
    with pymupdf.open(path) as doc:
        assert doc[0].get_pixmap().samples == original_pixels
    assert list(tmp_path.iterdir()) == [path]


def test_failed_related_save_rolls_back_the_original_bytes(tmp_path):
    path = tmp_path / "form.png"
    with Image.new("RGB", (120, 80), "red") as image:
        image.save(path)
    original = path.read_bytes()
    with pytest.raises(OSError, match="settings"):
        with rotated_document(path, 1, 90):
            assert path.read_bytes() != original
            raise OSError("Cannot save settings")
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("existing_rotation", [0, 90])
def test_free_pdf_rotation_matches_clockwise_preview(tmp_path, existing_rotation):
    path = tmp_path / "scan.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page(width=300, height=200)
        page.draw_rect(pymupdf.Rect(20, 30, 80, 60), color=None, fill=(0, 0, 1))
        page.set_rotation(existing_rotation)
        doc.save(path)
    with pymupdf.open(path) as doc:
        pixmap = doc[0].get_pixmap()
        with Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples) as original:
            expected = rotate_page(original, 17)
    try:
        with rotated_document(path, 1, 17):
            with pymupdf.open(path) as doc:
                pixmap = doc[0].get_pixmap()
                with Image.frombytes(
                    "RGB", (pixmap.width, pixmap.height), pixmap.samples
                ) as actual:
                    with actual.resize(expected.size) as resized:
                        difference = np.abs(
                            np.asarray(resized).astype(float) - np.asarray(expected)
                        )
                        assert difference.mean() < 2
    finally:
        expected.close()


def test_exif_orientation_is_not_applied_twice_after_saving(tmp_path):
    path = tmp_path / "photo.jpg"
    with Image.new("RGB", (120, 80), "white") as image:
        exif = Image.Exif()
        exif[274] = 6
        image.save(path, exif=exif)
    with rotated_document(path, 1, 90):
        for page in iter_pages(path):
            assert page.image.size == (120, 80)
        with Image.open(path) as image:
            assert image.getexif()[274] == 1
