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
