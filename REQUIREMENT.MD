# Multilingual Handwriting Recognition and Writer Identification

## Project goal

Build a local EDI project that checks one handwritten page at a time. The app detects the languages on the page, compares the handwriting with a dataset of saved writers, and shows the likely writer when there is a strong match. When a readable page has no strong match, the user can enter the writer’s name and save the page as a new sample for future checks.

## 1. First-version scope

| Item | Requirement |
| --- | --- |
| Languages | English, Marathi, Hindi, and Bengali. Detect two or three supported languages on the same page, including switches within a line. |
| Uploads | One JPG, JPEG, PNG, or single-page PDF. Start with a 10 MB upload limit. |
| Writers | Show likely matches from saved profiles. Warn when separate sections of a page match different writers. Show a no-match or retake message when appropriate. |
| Text recognition | Use recognized words internally where they help detect the language. A full editable transcript is an optional later feature. |
| Deployment | Run the first version locally from VS Code with a browser-based interface. |

## 2. User interface and flow

Use one screen titled **Handwriting Check**. Keep the upload, results, and new-writer form in the same place so the user can complete the entire task without navigating away.

1. **Upload a handwritten page.** Show the accepted formats and a small page preview. Enable **Check page** after the upload passes validation. Replacing the upload clears the previous result.
2. **Check the page.** Show **Checking your page…** during processing. Disable repeat submissions while a check is running.
3. **Show results.** List the detected languages separately from the likely writer. Use plain messages for uncertain languages, unknown writers, and unreadable pages. Display an example result only when using a clearly labeled development fixture.
4. **Save a new writer when needed.** After **No strong writer match**, show a **Writer name** field and a **Save writer** button. Explain that saving adds a sample for future comparisons. Show **Writer saved** only after storage succeeds. If the name already exists, let the user confirm it is the same writer before adding a sample, or choose another name.
5. **Give a useful retry.** For blank, blurry, or low-detail pages, ask for a clearer photo or more handwriting. For a corrupted, unsupported, oversized, or multi-page file, explain what to upload. Keep registration unavailable when the page carries too little handwriting to make a useful sample.

Make the screen usable on a phone or laptop. Use visible input labels, keyboard-accessible controls, readable contrast, and text for every result state. Use **Likely writer** in the UI because the model estimates a match.

## 3. Processing and machine learning

### Prepare the page

- Validate the file by decoding it. Reject oversized files before expensive processing. Limit decoded image dimensions and PDF render size. Apply image orientation, deskew if needed, and normalize contrast while preserving handwriting strokes.
- Detect handwriting regions and segment into lines, words, or smaller text regions as needed. Keep enough information about where a region is on the page to handle language switches within one line. Estimate page quality before checking the writer.

### Detect the languages

- Classify script at region level. English generally uses Latin, Bengali uses Bengali script, and both Hindi and Marathi use Devanagari. Use script to narrow down language candidates and combine evidence across regions to return the set of languages present.
- For Devanagari, recognize words with a handwriting recognition model, then apply word or character sequence language identification to distinguish Hindi and Marathi. Check across adjacent words while retaining boundaries where the language changes. If evidence is weak, report **Hindi or Marathi** as uncertain. Return both Hindi and Marathi when different regions independently support both.
- Aggregate results across the page. Preserve a well-supported short language segment. Keep script or language uncertainty separate from writer matching so the app can still compare the writing style.

### Compare writing styles

- Start with an explainable baseline. Extract handwriting style features from several regions, such as stroke direction, slant, spacing, and local texture. Use OpenCV or scikit-image for features and scikit-learn for similarity or nearest-neighbor matching. Compare regions with reference samples from the same script where possible, and combine scores across usable regions. A mixed-language page can identify a writer through a shared script even when other scripts on the page have no reference samples for that writer.
- Return a likely writer only if there is enough evidence, the best score passes a threshold, and the result is sufficiently ahead of a competing writer when one exists. Calibrate these rules with held-out samples from both enrolled and unenrolled writers. Store thresholds in configuration. When the reference set is empty or the evidence gives no strong match, use the registration flow for readable pages.
- A newly saved sample must be searchable immediately, without retraining. If the baseline confuses writers too often, improve the features or replace them with a trained writing-style model. Keep the same upload, match, and save workflow.

## 4. Dataset and storage

- Use consented handwritten samples and a display name or alias for each writer. Collect several distinct pages per writer with different text, and collect multiple scripts from writers who use them. Include monolingual pages in all four languages, pages with two or three languages, pages with same-line switches, and pages that mix Hindi and Marathi. Label the writer and annotate the language by region for the language evaluation set.
- Keep training, threshold calibration, and final test pages separate. Keep all crops, copies, and augmented versions of a page in the same split. For known-writer tests, check pages different from those enrolled for that writer. For unknown-writer tests, use writers absent from the searchable reference set. Include different photo and scan conditions.
- Store writer profiles in SQLite with a stable ID, display name, and creation date. Store samples with a writer ID, image path, file hash, language metadata, feature data or a feature path, and model version. Save files under a local data directory using generated filenames. Keep the database and uploads out of Git.
- Process ordinary uploads temporarily. Store a page as a reference sample only after confirmation. Handle repeat clicks or reopening the same upload so they do not create duplicate records. If saving fails, show a retry message and avoid leaving a partial writer profile.

## 5. Suggested VS Code setup and build order

Use **Python 3.11**, **Streamlit** for the UI, **Pillow** and **OpenCV** for images, **pypdfium2** for single-page PDFs, **scikit-learn** for the baseline, and Python’s **sqlite3** module for storage. Evaluate handwriting recognition models on real samples before choosing one for each script. Run locally after installing packages and model files.

```text
handwriting-edi/
├── REQUIREMENTS.md
├── README.md
├── requirements.txt
├── app.py
├── handwriting/
│   ├── preprocessing.py
│   ├── language_detection.py
│   ├── writer_matching.py
│   └── storage.py
├── data/                  # Local samples, model files, and database
└── tests/
```

1. Open the project folder in VS Code. Create a `.venv` with Python 3.11 and select its interpreter using **Python: Select Interpreter**. Build `app.py` first with the upload, preview, and four UI states for match, unknown writer, poor-quality page, and save confirmation. Use labeled test fixtures while building the screen.
2. Add file validation and page preparation. Implement SQLite persistence and verify a saved writer survives an app restart.
3. Connect real language detection and writer matching. Verify mixed-script pages, then tune the Hindi–Marathi distinction with labeled Devanagari examples. Evaluate unknown-writer rejection before enabling registration in the demo.
4. Pin the working dependencies in `requirements.txt`. Create the run instructions in `README.md`, including model setup and commands to install packages and start the app.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## 6. Acceptance checks

| Scenario | Expected result |
| --- | --- |
| A held-out page from a saved writer | Shows the likely writer from a separate reference page. |
| A page with English and Bengali, or English, Marathi, and Bengali on the same line | Lists the supported languages present and checks the writer. |
| A page with distinguishable Hindi and Marathi passages | Lists both languages. Brief ambiguous Devanagari text shows an uncertainty message. |
| A readable page from an unknown writer | Shows no strong match. Submitting a name saves one profile and sample. A separate page from that writer can match later if it provides enough comparable handwriting. |
| Blank or blurry page, invalid file, or multi-page PDF | Shows the relevant retry message and creates no record. |
| Duplicate save or interrupted save | Avoids duplicate or partial records, and shows confirmation only when the sample is saved. |
| A narrow phone layout or keyboard-only use | Upload, results, and save controls are readable and operable. |

Report language detection precision and recall by language, known-writer match accuracy, and the share of unknown writers incorrectly assigned to a saved profile. Also report how many readable known-writer pages receive no match. Include sample counts and a few representative failures so the EDI demo describes measured results.

