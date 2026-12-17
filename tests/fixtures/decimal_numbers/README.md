These numeric crops come from the user-supplied Haysyn acceptance/transfer form.
They contain only numeric handwriting, cropped using the table's detected grid,
with the application's pen selection and border removal applied.

The cached PP-OCRv5 server recognizer originally read `360,0` as `3600` despite
both preprocessing variants scoring above 0.98. Other lost-comma examples were
`-1,7` -> `-17` and `1,6` -> `16`. The `731,0` control already read as `731.0`;
the numeric formatter now retains the decimal as `731.0`.

The `single_1`, `65_touching_comma_0`, `8_touching_comma_5`, and `65_comma_0`
crops are numeric rows from the supplied Test2_areas.png. They reproduce a
missed single digit, commas connected to digit strokes, and faint handwriting.
Only the numeric crop pixels are retained; the montage labels are excluded.

`test2_360_comma_0` and `test2_800_comma_0` are the reported
Table1.Area4.Row4 and Table1.Area7.Row5 crops from Test2_areas.png.
Their commas touch the preceding zero and need stronger separation during
mark detection. The original digit pixels remain intact for OCR retries.

Tests verify the recovery decision with controlled OCR responses and actual
punctuation geometry, without downloading models. A real cached-model run also
verified corrected readings for these crops.
