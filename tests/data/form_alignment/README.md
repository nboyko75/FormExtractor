These fixtures reproduce the independently scanned forms reported in the area
matching issue. `template.png` and `target.png` come from the locally supplied
`Forms2/r0000/r0000_00.png` and `Forms2/r0001/r0001_00.png`, respectively.

The normal document renderer limits each page to four million pixels.
The fixtures are then converted to grayscale without resizing again. Preserving
that resolution reproduces the anti-aliasing mismatch during verification.
The corresponding `*-mask.png` files are the production matching masks from
cached PaddleOCR text detection and handwriting classification.

The tests need no OCR models. They verify one shared alignment for all eight
header fields, including blank fields, plus manually checked printed frame
corners in all four orientations. The matching masks exclude variable text;
the test does not use the matching handwriting to establish correspondence.
