These four crops come from the user-supplied Haysyn transfer form dated
19 June 2025. They contain areas 2 (`06`), 6 (`1`), 11 (`130,0`), and
12 (`65,0`). Printed column numbers and rules share some selections.

Regression coverage checks retention of blue/violet pen strokes and removal
of neutral print for explicitly handwritten areas, including missed detections,
incorrect masks, and all quarter-turn orientations. All-types crops retain both.
The tests check preprocessing, not OCR transcription accuracy.

`area4_name.png` is the source-filtered and border-cleaned area 4 from the
user-supplied PDF and sidecar, rendered by the application at its normal
four-million-pixel limit. It includes tiny clipped pieces of the next handwritten
line at the lower right. These widened the TrOCR line crop and produced an extra
letter after the initials. Regression coverage verifies removal of that group
without changing any pixels in the name, initials or nearby punctuation. It does
not hard-code a surname or replace repeated letters in recognized text.
