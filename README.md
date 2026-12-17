# Handwriting Check

Handwriting Check is a local EDI project for handwritten images and PDFs. It looks for English, Marathi, Hindi, and Bengali and compares each page's writing style with samples saved on the computer.

## Run from VS Code

This is a local Streamlit application. The Streamlit UI and handwriting analysis run in one Python process; MongoDB Community Server stores writer profiles, saved pages, upload history, and approved file contents through GridFS. The browser opens at http://127.0.0.1:8501 when port 8501 is available. The app does not expose a separate HTTP API or include user login.

The current virtual environment uses Python 3.12.10 and the pinned dependencies pass pip check. The py launcher has no system Python registered on this workstation, so keep using the existing .venv. To recreate it on a fresh setup, install Python 3.11 x64 and the Python launcher from [Python for Windows](https://www.python.org/downloads/windows/), then create the environment and install the pinned dependencies:

~~~powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m handwriting.models
~~~

The model setup downloads the CPU OCR weights to data/models/indra-ocr if they are missing. OCR and inference run locally. On a fresh checkout, create the ignored environment file with Copy-Item .env.example .env. The local MongoDB values are already set in this file; do not replace an existing .env that contains other local settings.

MongoDB Community Server must be running at 127.0.0.1:27017. On this workstation, MongoDB Community Server 9.0 is installed as the automatic Windows service named MongoDB. Check it with Get-Service MongoDB. If it is stopped, run net start MongoDB from an administrator terminal. For a new Windows installation, use the official [MongoDB Community Server Windows guide](https://www.mongodb.com/docs/manual/administration/install-community-windows/) and select the option to install MongoDB as a service.

Start the app by double-clicking `start-local.bat` or running this command from the project folder in Command Prompt or PowerShell:

~~~bat
.\start-local.bat
~~~

The launcher uses `.venv\Scripts\python.exe`, which has the project's OCR dependencies. Streamlit picks the next available port if port 8501 is in use.

With MongoDB running, you can also enter `streamlit run app.py` in Command Prompt from the project folder. The local `streamlit.cmd` runs Streamlit through `.venv`. In PowerShell, enter `.\streamlit.cmd run app.py` to use the same launcher.

To start Streamlit manually after MongoDB is running:

~~~powershell
$env:MONGODB_URI = "mongodb://127.0.0.1:27017/writer_identifier"
$env:MONGODB_DATABASE = "writer_identifier"
$env:HANDWRITING_STORAGE_BACKEND = "mongodb"
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
~~~

Open the URL printed by Streamlit. The local connection uses mongodb://127.0.0.1:27017/writer_identifier, and the MongoDB database name is writer_identifier. The app loads .env automatically. The ignored .env file must not be committed.

## Local MongoDB persistence

The app uses the local MongoDB database by default. It stores writer profiles and page references in MongoDB, and saved page images and approved original PDFs in the handwriting_files GridFS bucket. The OCR models, datasets, SQLite source database, and app assets remain local files. The app does not upload documents to an external file service.

The project includes a one-time, explicit migration from the existing local SQLite store. First preview the available records, then apply the migration:

~~~powershell
$env:MONGODB_URI = "mongodb://127.0.0.1:27017/writer_identifier"
$env:MONGODB_DATABASE = "writer_identifier"
$env:HANDWRITING_STORAGE_BACKEND = "mongodb"
.\.venv\Scripts\python.exe -m handwriting.migrate_mongodb --data-dir data
.\.venv\Scripts\python.exe -m handwriting.migrate_mongodb --data-dir data --apply
~~~

The migration skips records already present in MongoDB and repairs sample/profile links when a matching writer profile exists under another ID. It copies profile metadata, page references, upload history, handwriting labels, saved page images, and any original PDFs referenced by SQLite. Earlier app versions did not save original PDFs, so those historical files cannot be recovered. Migration never runs automatically at app startup. The SQLite backend remains available for tests by setting HANDWRITING_STORAGE_BACKEND=sqlite.

To install MongoDB Database Tools on another Windows computer, download the Windows x86_64 ZIP from the [official Database Tools download center](https://www.mongodb.com/try/download/database-tools), extract its bin folder, and add that folder to PATH. Verify the installation with mongodump --version. This workstation has Database Tools 100.20.1 installed under LocalAppData.

To create a local database backup outside the repository, use a new destination each time:

~~~powershell
$toolBin = Join-Path $env:LOCALAPPDATA "HandwritingCheck\mongodb-database-tools\unpacked\mongodb-database-tools-windows-x86_64-100.20.1\bin"
$env:Path = "$toolBin;$env:Path"
$backup = Join-Path $env:LOCALAPPDATA ("HandwritingCheck\migration-backups\writer_identifier-" + (Get-Date -Format "yyyyMMdd-HHmmss"))
mongodump --uri "mongodb://127.0.0.1:27017/writer_identifier" --gzip --out $backup
~~~

Keep the backup directory private. Restore only into an empty database after verifying the destination; do not use mongorestore with --drop on an existing database.

Writer profiles are local to this computer and shared with anyone who can access the local app. Use pages from people who agreed to contribute, and verify each writer label before saving.

## Run the trained model demo

```powershell
.\.venv\Scripts\python.exe -m streamlit run demo.py --server.port 8502
```

Open [Trained Handwriting Demo](http://127.0.0.1:8502). Choose **Page language detection** to try six labeled pages, including mixed handwriting and a challenging photo. Choose **Single-word transcription** to try labeled word crops from the validation Parquet files. The demo runs inference when you select an example and shows its prediction beside the dataset label. The word mode uses the language supplied by the dataset.

The demo images and their provenance are in `datasets/demo/`. The photographed pages come from the ICDAR 2024 page recognition test set. The Marathi and mixed examples come from the project's labeled test set. [ICDAR page datasets](https://ilocr.iiit.ac.in/icdar_2024_hwd/dataset.html)

## Handwritten numbers

Upload your PDF and choose **Check page** or **Check all pages**. The app shows **This page contains handwritten numbers** when it verifies handwritten digits and estimates that digits account for at least 80% of the page's recognized letters and numbers. Punctuation and blank space are excluded from the estimate. Verified digit shapes still contribute to writer matching on mixed pages. The app uses OCR internally and checks separable `0–9` glyphs with the digit models. It keeps the original OCR when the crop or prediction is uncertain. Use **Handwritten digits** in the demo to compare the digit model with any of the 10,000 labeled test examples. Full-PDF transcription accuracy has not been measured on a labeled benchmark.

The MNIST archive is stored in `datasets/mnist/mnist.npz`. The trainer checks its published SHA-256, fits a convolutional network on 55,000 images, selects a checkpoint and confidence cutoff on 5,000 validation images, and evaluates the exported ONNX model on the original 10,000-image test split. The app loads `data/models/mnist-digits.onnx`. The report includes per-digit accuracy, upload coverage, and a separate five-digit test with strips composed from held-out digits. [Keras MNIST dataset and license](https://keras.io/api/datasets/mnist/)

To reproduce the dataset download and train the model in PowerShell:

```powershell
New-Item -ItemType Directory -Force datasets/mnist
curl.exe -fL https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz -o datasets/mnist/mnist.npz
.\.venv\Scripts\python.exe -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install onnx==1.20.1
.\.venv\Scripts\python.exe -m handwriting.train_digits
```

The project also includes a [local digit dataset](datasets/local-digits/README.md) labeled from a handwritten PDF. The fine-tuned model helps verify digit evidence and refine zeros and ones within likely binary table cells. See the dataset instructions to add crops, retrain, and evaluate the models.

The `datasets/english-characters/` folder holds the original archive and the extracted `english.csv` manifest with its images. The manifest labels isolated digits, uppercase letters, and lowercase letters. Train the English character verifier with the command below. The app uses the resulting ONNX model to corroborate digit and letter shapes for writer matching. This dataset labels characters, so writer profiles still come from pages with verified writer names.

```powershell
.\.venv\Scripts\python.exe -m handwriting.train_characters --manifest datasets/english-characters/english.csv
```

The trainer removes identical normalized glyphs before splitting the dataset, selects a confidence cutoff on validation images, and reports held-out accuracy in `data/models/english-characters-evaluation.json`.

### Marathi letters and numerals

The Marathi `datasets/marathi/archive.zip` labels 34 isolated Devanagari letters and all 10 numerals. The trainer reads its CSV files, removes the canvas border and duplicate glyphs, then creates stratified training, validation, and test splits. It uses validation data to select a checkpoint and a confidence cutoff for both letters and numerals. [DEVA-C-SET dataset](https://www.kaggle.com/dsv/9820160)

```powershell
.\.venv\Scripts\python.exe -m handwriting.train_devanagari
```

The main app uses `data/models/devanagari-characters.onnx` to verify Devanagari numerals located by OCR and compare their shapes for writer matching. The demo opens in **Devanagari letters and numerals**. Choose a labeled example or upload a cropped image of a single symbol. Held-out scores by symbol are in `data/models/devanagari-characters-evaluation.json`. The test measures isolated symbols from this dataset. The archive provides glyph labels, and the app learns writer profiles from confirmed pages.

Choose **Marathi word transcription** in the demo to read labeled Marathi word crops or upload your own. The demo uses `data/models/marathi-words.npz` for these known-Marathi crops. The trainer combines Marathi Parquet crops with isolated glyphs from the archive's training split. `data/models/marathi-words-evaluation.json` reports exact transcription and character error rate on the Marathi Parquet holdout and records the separate automatic page-language check.

```powershell
.\.venv\Scripts\python.exe -m handwriting.train_visual Marathi datasets/marathi/Marathi-train.parquet datasets/marathi/Marathi.parquet --devanagari-archive datasets/marathi/archive.zip --output-dir data/marathi-candidate
```

## Use the app

1. Upload a JPG, JPEG, PNG, or PDF up to 100 MB. Files over 10 MB are compressed automatically when possible. Use **Download compressed file** to keep the smaller copy. For a multi-page PDF, use **PDF page** to preview a page.
2. Select **Check page** to compare one page or **Check all pages** to compare the full PDF. Matching compares region shapes, repeated letters, and handwritten digits across each writer's saved styles. A unique match above 70% appears as **Closest writer**. At 70% or below, the writer-name dialog opens when the page has enough handwriting to save. Use **Enter writer name** to reopen the dialog or verify a readable page that automatic matching skipped. Previously confirmed pages show the saved writer.
3. **Detected languages** shows a shared language once and lists languages by page when they differ. A PDF with one identified writer shows that name once. When pages match different profiles, **Writers by page** lists the names beside their pages. Pages that need writer review are labeled **Name needed**.
4. Check all PDF pages before saving. A PDF can include multiple languages in one writer's profile. Select **All pages are by the same writer** only if you can verify the whole PDF, then confirm the profile. If pages match different writers, save each verified page separately to its writer's profile; the app blocks saving the entire PDF as one writer.
5. The app checks each page for printed text or a program screenshot. If a handwriting page is labeled **Output**, open **Page label** and choose **Mark this page as handwriting**. This restores any previously confirmed writer reference for that page.
6. The writer result shows the distinct languages saved in that profile. Open **Saved uploads** to view the files and pages you approved for it.

When separate sections of a page strongly match different saved writers, **Likely writers** shows a warning and lists the matching names. Use one person's handwriting per saved reference page.

Use pages from people who agreed to contribute and verify each writer label before saving. This local app has no user login; anyone with access to the local instance can use its writer profiles. Confirmed PDFs and page samples persist in local MongoDB. The local data folder is still used for OCR models and is ignored by Git; set HANDWRITING_DATA_DIR before model setup and launch if you want a different local folder.

## How the check works

- The decoder validates file contents, respects image orientation, and bounds PDF rendering and image dimensions. OpenCV evens out lighting, checks focus and ink coverage, straightens slight tilt, and finds word regions. On scans where notebook rules join ink across rows, Indra locates text lines before word segmentation.
- Indra reads word regions and wider lines. Unicode script evidence identifies Latin and Bengali text, with corroborating text required for Bengali. For Hindi and Marathi, the app groups Devanagari text in reading order and uses the wording and grammar of each sentence or passage. When there is too little context, it identifies the script as Devanagari and leaves the language undecided. Language percentages estimate the share of recognized letters assigned to each language.
- PDF writer matching excludes native printed text from the image used for style extraction. For scans, the app also removes long diagram and table rules in a separate analysis pass and scans the resulting text lines for handwritten passages. Short labels and uncertain handwriting may provide too little evidence for writer matching.
- Writer matching compares word and letter proportions, stroke direction, slant, thickness, and spacing. When several matching Latin letters can be segmented and read reliably, the app also compares their individual shapes. It compares the upload with individual and pooled reference pages, so the words can differ between samples. The visual similarity score and held-out identification accuracy are measured separately. See `matching.json` for the configured cutoff and required lead.

## Handwriting datasets and OCR training

The top-level `datasets/` folder has a subfolder for each language. The English, Hindi, and Bengali datasets each contain 2,016 training words and 504 validation words. They are subsets of the official IHWWR-1.0 word recognition training archives from IIIT Hyderabad. Words from the same source page stay together, and each row includes the original filename and source page ID. [ICDAR 2024 handwriting dataset](https://ilocr.iiit.ac.in/icdar_2024_hwd/dataset.html) · [Dataset paper](https://cvit.iiit.ac.in/images/ConferencePapers/2024/Competition_on_Recognition_and_VQA_on_Handwritten_Documents.pdf)

- `datasets/english/` contains `English-train.parquet` and `English-validation.parquet`.
- `datasets/hindi/` contains `Hindi-train.parquet` and `Hindi-validation.parquet`.
- `datasets/bengali/` contains `Bengali-train.parquet` and `Bengali-validation.parquet`.
- `datasets/marathi/` contains `Marathi-train.parquet` and `Marathi.parquet`. [Marathi Handwritten OCR dataset](https://huggingface.co/datasets/Process-Venue/Marathi_Handwritten/tree/e16a3fe/data)

Set `HANDWRITING_DATASET_DIR` to use a dataset folder at a different path. The dataset files and demo images are stored locally and ignored by Git.

If the English, Hindi, or Bengali Parquet files are missing, download that language's **Task A training ZIP** from the ICDAR dataset page. The example below restores the English split. Substitute `Hindi` or `Bengali` in both places to restore another split. The original ZIP files are about 1.6–1.9 GB per language.

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install pyarrow
.\.venv\Scripts\python.exe -m handwriting.prepare_ihwwr English .\Word_Level_English_Training_Set.zip
```

The visual decoders learn from intermediate Indra features and the labeled word crops. The trainer removes duplicate images, keeps crops from each known source page together, uses an internal development split to select weights and decoding settings, and reports character error rate and exact matches on the held-out validation files. Marathi provides filenames for its source images. The other three datasets provide source page IDs.

```powershell
.\.venv\Scripts\python.exe -m pip install onnx==1.20.1
.\.venv\Scripts\python.exe -m handwriting.train_visual English datasets/english/English-train.parquet datasets/english/English-validation.parquet
.\.venv\Scripts\python.exe -m handwriting.train_visual Hindi datasets/hindi/Hindi-train.parquet datasets/hindi/Hindi-validation.parquet
.\.venv\Scripts\python.exe -m handwriting.train_visual Bengali datasets/bengali/Bengali-train.parquet datasets/bengali/Bengali-validation.parquet
.\.venv\Scripts\python.exe -m handwriting.train_visual Marathi datasets/marathi/Marathi-train.parquet datasets/marathi/Marathi.parquet
.\.venv\Scripts\python.exe -m handwriting.train_scripts
```

To train a script candidate with extra letter samples from both the English and Marathi archives, use `handwriting.train_scripts --archive-glyphs --output-dir data/script-candidate`. Writer labels still come from confirmed pages. The archive training uses script labels and leaves the archive holdouts out of the training input.

The app loads the visual decoders, their shared `visual-encoder.onnx`, and the script classifier from `data/models/indra-ocr/`. The earlier `*-decoder.npz` weights also support the OCR pipeline. They can be reproduced with `handwriting.train_ocr`. Restart Streamlit after replacing weights. Writer profiles come from reference pages saved in the app.

Use the page check to count pages where the app found the complete expected set of languages. It compares the visual models with the earlier decoders. The first manifest includes mixed-language pages. The audit manifest uses eight test pages each for English, Hindi, and Bengali from the ICDAR 2024 Page Level Recognition and Reading task. [ICDAR page datasets](https://ilocr.iiit.ac.in/icdar_2024_hwd/dataset.html)

```powershell
.\.venv\Scripts\python.exe -m handwriting.verify_pages data/multilingual-test/expected-pages.json data/multilingual-test/page-audit/expected-pages.json --details
```

The installed visual models reduced held-out character error from 30.5% to 19.4% for English, 41.7% to 31.8% for Hindi, 65.8% to 55.4% for Bengali, and 51.0% to 33.9% for Marathi. The app matched the complete expected language set on 18 of 24 existing pages, up from 10, and on 18 of 24 ICDAR audit pages, up from 14. The word check uses labeled crops with their language given. The page check runs automatic segmentation, script routing, and language detection.

## Evaluate with consented pages

Collect several distinct pages per writer and several writers for each script. Include all four languages, mixed pages with same-line switches, Hindi–Marathi passages, short ambiguous segments, and varied photos or scans. Use writer aliases for labels. Keep each original page and its crops, copies, or augmentations together under one `source_id`.

Create a JSON manifest with a `pages` array. Each page has the fields shown below. Use `reference` for enrolled samples, `calibration` to select thresholds, and `test` only for final scoring. Both held-out splits need enrolled and unenrolled writers, with different unenrolled writers in each split. The example entry illustrates the file format.

```json
{
  "pages": [
    {
      "id": "sample-001",
      "source_id": "original-001",
      "writer": "writer-a",
      "split": "reference",
      "path": "pages/sample-001.png",
      "readable": true,
      "languages": ["English", "Marathi"],
      "regions": [
        {"box": [0.10, 0.10, 0.45, 0.25], "language": "English"},
        {"box": [0.46, 0.10, 0.88, 0.25], "language": "Marathi"}
      ]
    }
  ]
}
```

Paths are relative to the manifest. For multi-page PDFs, set `page` to the page number starting from 1. Region coordinates are `[left, top, right, bottom]` as fractions of the upright page dimensions. Annotate each language passage, including passages on the same line. The evaluator derives page labels from the region annotations when `languages` is omitted and scores each language as present or absent on a page. Set `readable` to `false` for pages that a human annotator cannot read.

To fit the visual comparison model, also supply pages in a `train` split from writers outside the reference, calibration, and test splits. Use distinct writer IDs across datasets and set `dataset` on each page so the training comparisons stay within their source corpus. The fitted comparisons apply to Latin-script handwriting. Confirmed writer profiles in the app come from the pages you save locally.

```powershell
.\.venv\Scripts\python.exe -m handwriting.evaluate data/manifest.json --output data/report.json --write-settings data/calibrated-matching.json
$env:HANDWRITING_MATCH_CONFIG = "data/calibrated-matching.json"
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Saving a verified sample adds a reference to that writer's profile. Model fitting and threshold selection run offline with `handwriting.evaluate`. Use different writers for training and evaluation. The reference writers can appear in calibration and test on separate pages, and each held-out split needs different unenrolled writers. The evaluator reports known-writer results and the unknown-writer false-match rate. Its default calibration target is at most 5%, adjustable with `--unknown-target`.

The report includes sample and writer counts, precision and recall for every language, correct and missed known-writer matches, the unknown-writer false-match rate, and example failures.

### Writer benchmark

`datasets/writer-benchmark/manifest.json` records source files and writer aliases for 218 English handwriting pages from the CSAFE and CVL corpora. CVL pages are cropped to remove printed prompts and identifiers. The model fits separate training writers, enrolls two references per benchmark writer, and calibrates on separate pages. The independent test split uses new writing from the enrolled writers and distinct unenrolled writers. [CSAFE Handwriting Database](https://iastate.figshare.com/articles/dataset/CSAFE_Handwriting_Database/10062203) · [CVL Database](https://zenodo.org/records/1492267)

The deployed settings require 97% similarity and a lead of six percentage points. In the held-out test, 8 of 16 enrolled writers were identified correctly (50%). Seven received no match and one received the wrong name. Two of 44 unknown-writer pages were falsely matched (4.5%). The results apply to these English image samples. Hindi, Marathi, and Bengali still need independent writer-labeled reference, calibration, and test pages before their writer accuracy can be measured. The per-upload similarity shown in the app measures visual resemblance.

```powershell
.\.venv\Scripts\python.exe -m handwriting.evaluate datasets/writer-benchmark/manifest.json --output datasets/writer-benchmark/report.json
```

## Run the automated checks

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-test.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
