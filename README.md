# FormExtractor

FormExtractor app is the recognition tool to quick import data from scanned forms.
FormExtractor recognizes selected fields locally using **PaddleOCR for printed text,
numbers and dates**, and **TrOCR for handwritten text**. The desktop keeps its OCR
worker and models loaded between jobs; switching recognition language replaces the
cached engine. Printed text uses direct line recognition, without document layout
or table analysis. Compatible lines within a field are recognized in batches of up
to eight. Full-page CLI recognition still uses PP-StructureV3. CPU is the default.

Select the correct **Source type** for each field. A field marked Handwritten text
uses TrOCR even if its contents are actually printed. New and older unclassified
areas currently default to Handwritten text. TrOCR supports English, Ukrainian
and Russian; printed fields retain PaddleOCR's language catalog.

To accelerate handwriting with an installed CUDA-enabled PyTorch runtime, set
`FORMEXTRACTOR_HANDWRITING_DEVICE=cuda:0` before launching the app. PaddleOCR stays
on CPU, so this does not require installing a second GPU runtime. An unavailable
CUDA device produces an error rather than silently changing the selected device.
Stopping recognition terminates the worker immediately; the next job reloads models.
Closing the application releases the cached worker and models.

## Installation

Use Python 3.10 or 3.11 for the pinned PaddleOCR 3.3.x / PaddlePaddle 3.2.x dependencies.

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
```

This installs PaddleOCR's document parsing dependencies and the CPU PaddlePaddle runtime. On first recognition, PaddleOCR downloads its models. After the models are cached, recognition can run offline. No scans are submitted to a remote recognition service.

On Linux/macOS, use `python3 -m venv .venv` and `.venv/bin/python` instead of the Windows executable path. Runtime wheel availability depends on OS and Python version. See the [PaddleOCR installation instructions](https://github.com/PaddlePaddle/PaddleOCR/blob/v3.3.2/docs/version3.x/installation.en.md).

## Desktop application

```powershell
.\.venv\Scripts\python.exe main.py
```

Alternatively, use `python -m formextractor.mainform` or the installed `formextractor-gui` command. Tkinter is included with standard Windows Python; Linux installations may require the distribution's Tkinter package.

- **Import...** opens a PDF, JPG, PNG, TIFF, BMP, or WebP in the left preview pane.
- **Previous / Next** browse pages of a PDF or multi-frame image.
- **Magnifying-glass + / − buttons** below the preview, before Previous / Next,
  or the mouse wheel over the preview,
  enlarge or reduce the scan from 25% to 400% of its fitted size. Use the scrollbars
  or drag the scan to move around an enlarged page. The zoom percentage is preserved
  when importing another document, browsing pages, or restarting the application.
- **Recognition language**, with its label and selector on one line below the preview, selects the language used
  by PaddleOCR. The choices match PP-StructureV3 in PaddleOCR 3.3, with native names
  and language codes. English is selected initially; subsequent launches restore the selection.
  The selection is locked while
  recognition is running; a newly selected language may require downloading models.
- **Import**, with the hint **select template**, sits immediately before the template's short
  filename above the preview. **Select folder** and the recognition folder's full path follow it.
  The folder initially defaults to the template's folder; a chosen folder is remembered across
  template changes and application restarts. The folder button uses an open-folder icon with a
  **Select folder** hint. Filename and folder labels shrink to keep all controls on one row,
  ending with **Exit**; hover over either label to read its full value.
  Drag the raised 2 mm divider strip to resize the preview and results panes.
- **Text / Number / Date** groups on the left of the recognition-language row each have
  compact **+** (Add) and **−** (Remove) buttons. Add enables a crosshair; drag over the value to create a
  numbered rectangle labelled with its type. Text areas are red, numbers blue,
  and dates green. Drawings work at any zoom; very small accidental drags are ignored.
  Areas belong to the currently displayed page. Remove deletes only the chosen type
  on that page, even when areas overlap. Remaining areas are renumbered sequentially across all pages.
  Press Escape or click the active button again to return to dragging/panning.
  On narrow windows, page navigation wraps below the zoom controls.
- **Areas**, below the recognition results, lists every area's serial number, name, type,
  and **Source type** as the last column.
  Edited area names become column headers in the recognition text table and exported tables.
  Double-click a Name, Type, or Source type cell to edit it; names default to **Area N**,
  and types are **Text**, **Number**, or **Date**. Serial numbers are read-only. Select a row and use
  **↑ / ↓** to change recognition order; numbers stay sequential. Names, types, and order
  are saved with the document's areas. Source type is a dropdown with **Handwritten text**
  and **Printed text**. New areas and older templates without this setting default to
  **Handwritten text**. Each area's source type is saved and applies independently to
  Text, Number, and Date areas. Handwritten selections remove identified printed
  labels even when a short value has too few characters to classify its style;
  uncertain value strokes are retained. Drag the divider above Areas to resize the panel;
  both divider positions are restored when the application reopens.
- **Ctrl+C**, **Ctrl+X**, and **Ctrl+V** work in result editors and editable fields
  on Windows with English and non-English keyboard layouts. Read-only fields remain protected.
- **Table** areas use the fields drawn in the first data row as column selections.
  When the template has a reliable visible grid, each repeated row follows its own
  horizontal borders, including rows of different heights. Slightly overdrawn field
  edges are clipped inside nearby column borders. Keep the table's lower edge near
  the bottom border of its last data row. Tables without verified grid lines retain
  fixed spacing based on the first-row selection height.
- **Number** areas restrict character decoding to digits, decimal points/commas,
  signs (`+`, `-`), and spaces. **Date** areas allow digits, `.`, `/`, `-`, and spaces.
  When OCR drops a visible separate decimal comma or dot, the number reader retries
  with that mark clarified as a dot. Two confident readings must agree and retain
  the original digits and sign. Unresolved marks are reported as errors instead of
  silently accepting an integer. Results use a dot and omit trailing decimal zeros
  (`360,0` becomes `360`, while `1,6` becomes `1.6`).
  Select a single value per number/date area. These types use PP-OCRv5's text
  recognizer with a restricted character set before decoding. Printed-only text areas
  use direct PaddleOCR line recognition with the selected language. Before recognizing any selected
  Text, Number, or Date area, long table/cell borders are removed from a copy of the
  matched crop. Its dimensions stay unchanged, and strokes crossing a rule are
  interpolated to avoid cutting off handwriting below the cell border.
  With **Handwritten text**, each matched area is checked for likely handwriting.
  When found, recognition receives the handwriting and text whose style is uncertain. Printed labels
  remain available for locating the area but are omitted from its recognized value. Areas without
  detected handwriting retain normal printed-text recognition. With **Printed text**,
  detected handwriting is removed while printed and uncertain text are retained. This separation
  uses ink colour and character-shape regularity, not a trained handwriting
  classifier: faint writing, short values, unusual fonts, and overlapping black
  handwriting/print can remain ambiguous or be misclassified.
- When a recognition job contains **Handwritten text** or **All types** Text areas,
  it loads the selected language's TrOCR handwriting model once and reuses it.
  Models download on first use; subsequent runs use the Hugging Face cache.
  Printed-only and Number/Date jobs do not load the handwriting model.
  Model loading failures are reported instead of silently reverting to printed OCR.
  Handwritten names still require review. The older PaddleLayout API remains
  available separately, including its optional PaddleOCR-VL handwriting path.
  Joined cursive with regular letter heights is also checked for ink density,
  so a straight baseline alone does not cause handwritten values to be removed.
  Uncertain text is preserved when another part of the area triggers handwriting
  selection, but does not trigger selection itself.
  Field text recognition splits lines at blank row gaps and trims excess whitespace.
  Difficult handwriting can still remain unreadable; the desktop does not run
  document layout or table recognition on individual Text fields.
  Dates are formatted as
  `DD.MM.YYYY`, removing extra punctuation and year suffixes such as `р.`.
  If restricted decoding produces an empty, invalid or ambiguous date, the same crop is retried with
  the normal alphabet and validated again. Successful date readings keep their path.
  Accepted formats include day-first dates with dots, slashes, hyphens or spaces,
  year-first dates (`YYYY-MM-DD`), unambiguous US dates (`03/21/2026`), compact
  `DDMMYYYY`, `YYYYMMDD`, `DDMMYY`, and recognized English/Ukrainian/Russian month
  names. Ambiguous numeric order is day-first (`06/04/2026` means 6 April).
  Two-digit years use 2000–2049 for `00`–`49` and 1950–1999 for `50`–`99`.
  Invalid dates, multiple dates and ambiguous compact dates are reported as errors.
  This includes slash/one confusion: `08105189` can mean `08/05/89` or `08.10.5189`.
  Such readings are retried and reported as errors if OCR cannot resolve the ambiguity.
  Failed Date areas also get a fallback for boxed handwriting: remove edge rules, locate
  two separate slash strokes, and recognize the three digit groups independently.
  Grayscale and binary versions must agree, with every group scoring at least 0.80.
  This fallback never runs for Number/Text areas or already successful date readings.
  The numeric recognizer is downloaded on
  first use if it is not already cached. Existing saved areas default to Text;
  newly selected types are saved with their coordinates and included in JSON results.
- **File mask**, after the template and folder controls, selects supported files in the selected
  recognition folder. Use `*.pdf`, `scan*.png`, or multiple masks such as `*.png;*.jpg`.
  Matching is case-insensitive and alphabetical. Enable **Include subfolders** to search recursively.
  The default `*` matches all supported documents and images in that folder.
- **Rotate page**, immediately before Previous Page, shows curved draggable arrows
  at the right of the preview. Drag around their centre to rotate freely. Dropping
  an arrow immediately rewrites the selected page in the original PDF or image and
  updates its recognition areas. Other pages remain in the document. Esc cancels
  the current drag without changing the file; outside a drag it closes the controls
  and retains saved rotations. The overlay includes an Esc hint. A failed save
  restores the original document. PDF pages with annotations, links, or form fields
  support multiples of 90 degrees; other angles are rejected to preserve those objects.
- **Recognize** requires at least one area. It first aligns the surrounding form on the
  corresponding page of every matching file, allowing rotation, movement, and changes
  in scale. Photos of ruled forms also use the paper outline and internal table lines
  to correct perspective; the outline alone is never enough to accept a match.
  If a tightly cropped scan hides the paper outline and the usual alignment fails,
  a fallback uses the internal ruling to align the form. Successful existing
  alignments are kept as they are.
  All selected areas use that shared alignment, so small or repeated table
  cells keep their positions. Likely printed labels, table borders, and graphics
  establish alignment; handwriting and unclassified text are excluded from matching.
  Long intersecting table rules are retained even when text detection boxes overlap
  them. If page alignment
  cannot be verified, individual areas are matched using their own visual detail.
  Matched crops are rotated back to the template's orientation, then each area's
  source type controls the text selection for recognition with the selected
  language. Results appear after each area, then processing
  continues through the remaining areas and files. Unmatched areas are reported as errors
  without stopping the batch. Text-only, small, or repetitive regions need enough
  surrounding form structure to establish page alignment. Recognition runs in a
  separate process, and the status bar displays the file currently being processed.
- **Save areas**, on the right of the recognition-language row, saves the matched crops after
  source-type filtering and border cleanup, as supplied to recognition, after each file finishes
  recognition.
  The checkbox wraps below that row in narrow panes.
  One PNG is written in an automatically created `areas` subfolder, for example `areas/invoice_areas.png`
  for `invoice.pdf`. Crops are stacked in area-number order, including matches from different
  pages, with white padding when widths differ. Unmatched regions are omitted. Matching crops
  are still saved if OCR fails for an area; failures remain in the results. The checkbox is
  remembered between sessions. Generated `*_areas.png` files are excluded from batch inputs.
  Existing output images are replaced only after the new PNG is complete; source files are
  protected, and conflicting output names are reported as errors.
- **Stop**, immediately before Save, terminates the recognition worker without waiting
  for the current page to finish. Results already displayed remain available for saving;
  unfinished areas remain empty. Recognition can be started again immediately.
- The right pane shows a scrollable results table styled like the areas panel,
  with one row per file and one column per area, ordered by area number. Errors appear
  in a separate **Errors** tab, with the source file, result/table name and row number.
  The tab updates during recognition and retains worker failure messages.
  Results update during recognition; after completion or Stop,
  double-click a value to correct it. Enter commits the edit and Escape cancels it.
  Select rows and press Ctrl+C to copy them with their headers as tab-separated text.
- **Save...** offers `.txt`, `.json`, and `.xlsx` exports, defaulting to `.txt`.
  All formats include the same corrected table values. Text exports use the selected
  delimiter; JSON and Excel preserve the original value types and leading zeros.
  Saving includes every results tab: Excel contains a `Results` sheet plus `Table1`,
  `Table2`, etc. Text and JSON also save each table to a separate file, for example
  `results_table1.txt` or `results_table1.json`. The main JSON retains its nested
  `tables` data as well. Pending cell edits in all tabs are committed before saving.
  For each input document with recognition errors, saving also creates
  `<original filename>_errors.txt` beside the results (for example, `scan.pdf_errors.txt`).
  These UTF-8 reports include the errors without duplicate table-row messages.
  Error reports identify the input filename. Text table exports include the File column
  and put each row on its own line, replacing cell line breaks with spaces.
  The areas grid has an editable **Format** column after **Type**. Defaults are `*`
  (unrestricted text with digits), `[^0-9]+` (text without digits),
  `[-]?[0-9]+([.,][0-9]+)?` (integers or decimal numbers), and
  `(0[1-9]|[12][0-9]|3[01])\.(0[1-9]|1[0-2])\.[0-9]{4}` (dates).
  Patterns must match the entire recognition value. Common OCR confusions such as
  `O`/`0`, `I`/`1`, `S`/`5`, and `B`/`8` are corrected when the pattern determines a
  unique best match. Corrections use heuristic character similarity scores and a
  minimum score of 0.85 per substitution; the highest-scoring complete match wins.
  The Python helper `fit_field_format` accepts a `min_similarity` override.
  These scores are not OCR confidence probabilities. Missing digits are never invented,
  equally scored alternatives and unrelated or unreadable characters
  remain errors, and dates must still be valid calendar dates. Custom precision and
  separators are retained when required by the pattern. Unresolved mismatches leave
  the value empty and produce an error report. Custom formats are saved with the template.
  Default formats follow type changes; a custom format stays until edited again.
- **Exit** closes the window and stops its recognition worker.

The menu provides **File → Import, Recognize, Save, Settings, Exit** and **Help → App manual (F1), About**.

The Settings window can be resized and remembers its size and position, including
when closed with Cancel. Its **Recognition** panel contains **Comparison confidence threshold**
(0.01–0.9, default 0.5). For handwritten fields (including numbers and dates),
the desktop scores four TrOCR beam candidates and their format-compatible repairs.
When no candidate fits, it retries with format-guided decoding, retaining only
digits supported by the original readings. It selects the **valid value with the highest comparison confidence**
when its relative confidence is **at or above the threshold**; otherwise the field reports
an error. Confidence normalizes full-vocabulary sequence likelihoods over distinct
candidate values, counting comma/dot spellings once. This avoids rejecting clear
digits for having high probabilities or long fields for having small sequence
probabilities. Confidence is relative to the finite candidate set, not calibrated
accuracy: a single candidate has confidence 1 even if the model missed alternatives.
Diagnostics retain the unnormalized sequence likelihood including BOS/EOS alongside
relative confidence. Equal scores for different values remain errors. A higher
threshold rejects more ambiguous readings; lowering it cannot recover a value
that the OCR model did not propose. Decimal punctuation variants are generated
only between digits, so initials retain their punctuation. When the image clearly
locates a missing decimal mark, it is restored before candidates are compared;
digits are retained. Printed fields retain their existing OCR path.
For a weak positive numeric reading, a short leading stroke can be checked
separately. Two nearby splits must both recognize it as `1` and separately
reproduce the original remaining number before the leading digit is recovered.
The result records the split evidence and original reading. This bounded retry
can take longer on difficult fields; it changes decoding, not the model weights.
The setting applies to the next recognition request without restarting the app.
The menu actions perform the same actions as the corresponding buttons; Recognize
and Save become available when areas and results are ready. About shows the application
version and author contact details, using the same layout as DocExplorer. App manual
opens the bundled offline English guide in the default browser, with a printable PDF link.
The guide includes the supplied `store/Screenshots/Main_01.png` screenshot.

Read the [HTML manual](src/formextractor/manual/index.html) or
[PDF manual](src/formextractor/manual/FormExtractor_User_Manual.pdf).
To regenerate both, install the development dependencies and run
`python tools/build_manual.py` (Arial on Windows or DejaVu Sans on Linux).
The wheel and Windows executable include the HTML, PDF and screenshot.

In **File → Settings → Main**, select the interface language: English, German,
French, Spanish, Portuguese (Portugal), Italian, Ukrainian, or Russian. **OK** saves
a changed language, displays a restart warning, and restarts the desktop session.
The current document closes and any running recognition stops; unsaved result edits
must be confirmed before restarting. **Cancel**, Escape, and the window close button
discard settings changes. An unchanged language does not require a restart.

Preferences are saved per user in `%APPDATA%\FormExtractor\settings.json` on Windows,
or `$XDG_CONFIG_HOME/FormExtractor/settings.json` (default `~/.config/FormExtractor/settings.json`)
on other systems. The interface language does not change the OCR recognition language.
Window size, position, maximized state, pane divider, OCR language, file mask, and
zoom percentage are restored on startup. Splitter, mask, language-selection, and
zoom changes are saved automatically after a short delay, as well as on exit.
Area definitions are saved immediately after changes and again before closing in a
UTF-8 JSON text file beside the source: `invoice.pdf` uses `invoice_areas.json`.
Copy the source document and its `_areas.json` file together to another computer;
opening the document automatically restores all areas, including page numbers,
names, field types, and text source types. Area definitions are stored only in this
file, never in settings. Delete or rename the `_areas.json` file before reopening
the document to clear its area definitions. Older copies in settings are ignored
and removed when settings are saved. Invalid area files are reported rather than
silently ignored.
On startup, the last document and page reopen with their
saved areas; importing another document restores that document's own areas. If the last
document is unavailable, the form opens empty and keeps its saved areas. Coordinates are stored
relative to page dimensions, so they survive zoom changes and scale across matching files.
Native file dialogs use the operating system's language; technical library diagnostics
and recognized document contents retain their original text.

`Ctrl+O` imports a document and `Ctrl+S` saves results. Previewing does not load OCR models.

## Windows executable

With a 64-bit Python 3.10 or 3.11 environment in `.venv`, run:

```powershell
.\build.cmd
```

The script installs the project and PyInstaller, using compatible wheels in `Whl/`
when available and pip's configured index for missing packages. It builds the desktop
app at `dist/FormExtractor/FormExtractor.exe` and replaces any previous build there.
Distribute the entire `dist/FormExtractor/` folder. OCR models are downloaded on first
recognition unless already cached; the build does not bundle model weights.
Run `.\build.cmd --help` for usage.

The build includes a PaddleX hook in `packaging/hooks/` that copies metadata for
the OCR optional dependencies. PaddleX requires this metadata at runtime, even
when the package code is already bundled. If an older executable reports
"A dependency error occurred during pipeline creation", rebuild with `build.cmd`
and replace the entire application folder (and rebuild the MSIX if used).
Installing packages into `.venv` alone does not update an existing executable.

If first recognition reports a model download failure with
`AttributeError: 'NoneType' object has no attribute 'write'`, rebuild with
`build.cmd` and then rebuild/reinstall the MSIX if used. The OCR adapter now
provides writable output streams when running without a console, so PaddleX's
download progress cannot fail on a missing `stderr`. `build_dev.cmd` packages
the existing executable; it does not rebuild Python code. Model downloads still
require a working internet connection. If a model host is unavailable, PaddleX
can use an alternative source; see its
[model source settings](https://paddlepaddle.github.io/PaddleX/3.5/en/module_usage/tutorials/ocr_modules/layout_analysis.html).

If recognition reports `Cannot open file ... inference.json` even though the file
exists, a non-ASCII Windows user-folder name can prevent Paddle's native runtime
from opening the model. The app now uses the cache folder's ASCII Windows short
path before importing PaddleOCR, reusing existing downloads. Rebuild with
`build.cmd`, then rebuild/reinstall the MSIX if used. If Windows short names are
unavailable, set `PADDLE_PDX_CACHE_HOME` to a writable ASCII-only path (for example
`D:\FormExtractorModels`) before launching the app; models will download there.

To package that build as MSIX, run `.\build_dev.cmd` for a developer-signed installer
or `.\build_store.cmd` for a Partner Center upload package. Outputs are written to
`store/`. The package identity is configured as `NickBoiko.FormExtractor`;
see [MSIX packaging](store/README.md) for SDK requirements, signing, and installation.

## Command line

```powershell
# Recognized text
.\.venv\Scripts\python.exe -m formextractor form.pdf --format text -o output/result.txt

# JSON with text, simple field pairs, and full OCR evidence
.\.venv\Scripts\python.exe -m formextractor form.png -o output/result.json

# Selected pages, additional clockwise rotation, and OCR language
.\.venv\Scripts\python.exe -m formextractor form.pdf --pages 1,3-5 --rotate 90 --ocr-lang en

.\.venv\Scripts\python.exe -m formextractor --help
```

| Option | Default | Purpose |
| --- | --- | --- |
| `--format` | `json` | `text` or `json` |
| `--output`, `-o` | stdout | UTF-8 output path |
| `--pages` | All | One-based pages, such as `1,3-5` |
| `--dpi` | `200` | PDF rendering resolution |
| `--max-pixels` | `4000000` | Maximum processed page image area |
| `--rotate` | `0` | Additional clockwise rotation: 0, 90, 180, 270 |
| `--ocr-device` | `cpu` | Paddle device; GPU needs a compatible GPU runtime |
| `--ocr-lang` | `en` | PaddleOCR recognition language code |
| `--verbose` | Off | Detailed error diagnostics |

PDF rotation and EXIF orientation are respected; transparency is flattened onto white. Pages are processed in document order. A failure on any page leaves an existing output file intact. Exit codes: `0` success, `1` recognition failure, `2` invalid CLI arguments, `130` cancellation.

## Output and limitations

Desktop batch JSON contains `source` (the template file), `mode: "areas"`, `model`,
`language`, `file_mask`, the numbered `areas` with page numbers and relative coordinates,
`columns` (ascending area numbers), and `rows`. Each row contains `file`, an ordered
`values` array, and an optional `error`. Unreadable files, failed crops, and missing
template pages are reported per file without discarding other files' results; values
that could not be recognized are `null`. The results table displays empty cells for these
missing values. Recognized values omit HTML tags, retaining their
text content; table cells are separated by tabs. JSON retains multiline values. Files should
share the template's layout; no automatic alignment between different form layouts is performed.
If layout detection exports a text area as an image placeholder, an otherwise empty
value is recovered from the same prediction's OCR text. This fallback does not
replace existing nonempty text values or use unrestricted OCR for number/date areas.
Number values remove surrounding text, digit-grouping spaces, leading zeros and
redundant decimal zeros; decimal commas become dots (for example, `-001,50 km`
becomes `-1.5`). Ambiguous numeric expressions are reported as recognition errors.
Values remain strings in batch JSON, including normalized numbers and dates.

The CLI/Python whole-document API retains its existing output: JSON contains `source`,
`mode: "paddle"`, `model: "PP-StructureV3"`, and `pages`. Each page includes:

- `page`, `image_width`, `image_height`: page identity and processed image dimensions.
- `text`: Recognized text with HTML tags and leading heading markers removed.
- `fields`: simple explicit `Name: value` lines split into `number`, `name`, and `value`. Repeated labels and leading zeros are preserved. This is a heuristic; review the results.
- `ocr.markdown` and `ocr.raw`: full PaddleOCR output, including detected layout regions, text coordinates, recognition scores, and table structures where available.

Text export uses the complete recognized page text, including text that does not form a field pair. Coordinates refer to the processed page image after rotation and resizing.

PaddleOCR recognizes content and layout; arbitrary label-to-value matching is not inferred. Labels and values in separate regions remain in the OCR text. The compatibility fields `document_type` and `tables` are currently `null` and `[]`: table structure is retained in `ocr.raw` and Markdown rather than converted into the previous normalized table schema. No field-level confidence or bounding boxes are invented.

Recognition accuracy depends on scan quality and language. Small text, handwriting, merged cells, and unusual layouts need review. Pages are independent; tables spanning pages are not merged. Automatic deskew and password unlocking are not implemented.

## Python API

```python
from formextractor import extract_document
from formextractor.paddle import PaddleLayout

result = extract_document("form.pdf", layout=PaddleLayout(device="cpu", lang="en"))
for page in result.pages:
    print(page.text)
print(result.model_dump_json(indent=2))
```

## Development

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m ruff format --check .
```

Tests use simulated Paddle predictions for integration checks; they do not measure recognition accuracy. To generate a synthetic scanned form for real OCR testing:

```powershell
.\.venv\Scripts\python.exe examples/create_sample.py
.\.venv\Scripts\python.exe -m formextractor output/sample/vehicle_form.pdf --format text
```

The sample includes `Skoda Yeti`, `2011`, `102000 km`, `00123`, and a two-row condition table. Generated files are under the ignored `output/` directory.

Reference: [PP-StructureV3 API and result format](https://github.com/PaddlePaddle/PaddleOCR/blob/v3.3.2/docs/version3.x/pipeline_usage/PP-StructureV3.en.md).

### Field OCR and benchmarking

The desktop chooses the recognizer from each area's Source type and Type.
Printed Text uses PaddleOCR; Handwritten/All types Text uses TrOCR. Number and
Date fields use constrained PaddleOCR decoding and validation. Paddle's detector
still supports form alignment and is reused along with the recognizers.

TrOCR downloads its model on first use and reuses the Hugging Face cache:
Ukrainian uses [Hukyl/trocr-large-rukopys-hw](https://huggingface.co/Hukyl/trocr-large-rukopys-hw),
English uses `microsoft/trocr-base-handwritten`, and Russian uses
`kazars24/trocr-base-handwritten-ru`. Other handwriting languages produce an explicit error.
TrOCR uses PyTorch and Transformers, installed with the application dependencies.
Crops are split at blank horizontal gaps into lines before recognition; touching
lines and complex layouts may need smaller selected areas. Model availability
does not guarantee accurate names; review handwritten results.
Groups of tiny clipped fragments from a neighbouring row are removed before
TrOCR line cropping when they touch the selection edge and extend well beyond
the main text. Dots, accents, full-height letters and isolated marks are retained;
recognized strings are not deduplicated or replaced with known names.

For measurements, create a JSON manifest of representative field crops with verified
transcriptions. Image paths are relative to the manifest:

```json
[
  {"image": "printed.png", "language": "en", "source_type": "printed",
   "kind": "text", "expected": "Sample text"},
  {"image": "date.png", "language": "uk", "source_type": "handwritten",
   "kind": "date", "expected": "12.12.2026"}
]
```

```powershell
$env:PYTHONPATH = 'src'
.\.venv\Scripts\python.exe -m formextractor.benchmark manifest.json --output optimized.json
.\.venv\Scripts\python.exe -m formextractor.benchmark manifest.json --engine trocr --output baseline.json
```

The benchmark compares original crops with border removal, records each prediction,
error and duration, and reports exact field accuracy plus warm median inference time.
The first pass includes model initialization; subsequent passes reuse models.
The original variant runs first, so first-pass variant times are not directly
comparable. Increase `--repeats` for steadier warm measurements. These field timings
exclude page rendering, alignment and UI work; use the same forms and hardware for
end-to-end comparisons with Foxit. Add representative names, dates, numbers and
printed text rather than treating synthetic samples as an accuracy guarantee.
