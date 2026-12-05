These are city-field crops from the locally supplied NIST SD19 sample forms
`f0065_00.png` (Dundee) and `f0251_00.png` (Los Angeles). They were cropped from
the application's saved area images without changing the handwriting.

The tests exercise preprocessing and fallback decisions without downloading OCR
models. Actual OCR readings are checked separately with the locally cached models.

`r0000_00_name.png` is the first 78 rows of the locally supplied
`Forms2/r0000/areas/r0000_00_areas.png` (RGB conversion only). It reproduces a
printed instruction above black handwritten names, with overlapping detector
boxes and some touching strokes. The regression checks removal of printed ink
and retention of the handwritten body in all four quarter-turn orientations.

`r0004_00_header.png` is the name and address block from the locally supplied
`Forms2/r0004/r0004_00.png`, after the normal four-million-pixel page rendering,
cropped at `(350, 225, 1250, 445)`. Its companion JSON stores the actual Paddle
detector polygons translated into crop coordinates. It reproduces regular
cursive incorrectly classified as print and a bold address label incorrectly
classified as handwriting. Tests check body retention and label removal in all
four orientations and both detection orders, plus the saved recognition crops.

`r0006_00_spouse.png` is the spouse-number field from the locally supplied
`Forms2/r0006/r0006_00.png`, after normal four-million-pixel page rendering,
cropped at `(1300, 215, 1645, 305)`. The companion JSON contains the intersecting
detector polygons translated to that crop (including overlapping detections).
The number's style is uncertain while the heading triggers handwriting
selection. Regression tests preserve all three selected number groups in the
recognition input and saved areas, in all four orientations and both detection
orders. Ink comparisons remove cell borders before measuring retention.

`r0001_00_numbers.png` is the two number rows from the current local
`Forms2/r0001/r0001_00.png`, rendered at the normal four-million-pixel limit
and cropped at `(1280, 175, 1690, 415)`. The companion JSON contains intersecting
Paddle detector polygons translated into this crop. The saved selections for
areas 4–9 reproduce erased `A51`, `88`, and `7626`, the retained spouse heading,
and the small `22` field. Tests check handwriting retention, printed heading
removal, strokes beyond the detector's truncated boxes, all four rotations,
both detection orders, and parity between saved crops and recognition inputs.

The `r0001` regression also checks a detector box split at the first number-cell
divider: `A51` has too few characters for a positive handwriting classification,
but an explicitly handwritten selection must still remove the printed heading.
The saved crops are checked for heading removal as well as stroke retention.

`r0000_00_numbers.png` uses the same rendering and crop coordinates as `r0001`.
Its companion JSON contains the intersecting Paddle detector polygons. The
bold `Your social security number` label joins into only six components and was
left uncertain, leaking into the screenshot's first result row. Tests check
label removal and retention of the handwritten digits in every orientation and
both detection orders.

`r0005_00_numbers.png` is the number block from the locally supplied
`Forms2/r0005/r0005_00.png`, rendered at the normal four-million-pixel limit
and cropped at `(1280, 175, 1690, 415)`. Its companion JSON stores the actual
Paddle detector polygons translated to crop coordinates. The partial bold
heading joins into seven uneven components and was classified as handwriting.
Tests verify that area 4 excludes this heading while retaining its short value,
in all four rotations and both detection orders. They also check printed-source
label retention and parity between the saved area and the crop sent to OCR.

`r0003_00_numbers.png` is the number block from the locally supplied
`Forms2/r0003/r0003_00.png`, rendered at the normal four-million-pixel limit
and cropped at `(1280, 175, 1690, 415)`. Its companion JSON contains the actual
Paddle detector polygons translated to crop coordinates. The bold spouse-number
heading has uneven joined characters whose fitted edge differs by nearly two
pixels, causing it to be classified as handwriting. Tests check heading removal
and handwritten body retention in areas 4–9, in all four rotations and both
detection orders. Printed-source areas retain the headings, and saved area
images contain exactly the filtered pixels passed to recognition.
