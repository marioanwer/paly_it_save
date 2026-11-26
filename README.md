# Question Bank – AI Pipeline

Converts exam **images or PDFs** (Arabic or English, multiple-choice) into **structured JSON** for the Backend:

```
file (image / PDF)  ->  text (OCR or direct PDF text)  ->  questions + 4 choices (+ answer from the answer key)  ->  JSON
```

The pipeline never touches the database and uses **no LLM** – it is rule-based. It returns (and saves) a JSON object;
the Backend decides what to store. `department`, `level` and `subject` are **not** part of this JSON – the Backend
adds them when saving (it knows them from the subject page the user uploaded from).

---

## 1. Requirements

- Python 3.10
- Everything installs with `pip` (no external programs, works on Linux)
- NVIDIA GPU recommended (about 20–25 s for a 6-page PDF). Without a GPU it still works, but slower.

## 2. Installation

With an NVIDIA GPU:

```bash
pip install -r requirements.txt
```

Without a GPU:

```bash
pip install -r requirements-cpu.txt
```

Do **not** install `paddlepaddle` and `paddlepaddle-gpu` together. Libraries used: `paddlepaddle(-gpu)==3.2.0`,
`paddleocr==3.7.0`, `paddlex==3.7.2`, `pymupdf`. Everything else is installed automatically as a dependency.

**First run:** PaddleOCR downloads its models (hundreds of MB) and caches them (`~/.paddlex`), so the machine needs
internet access the first time. If the connectivity check hangs, set this first:

```bash
# Windows PowerShell
$env:PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK="True"
# Linux
export PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True
```

On a headless Linux server, if you get `libGL.so.1` errors:

```bash
pip uninstall -y opencv-contrib-python
pip install opencv-contrib-python-headless==4.10.0.84
```

## 3. Usage

Run from the `ai_pipeline` folder.

### Command line

```bash
python -m src.pipeline path/to/file.pdf en        # English file
python -m src.pipeline path/to/file.jpg ar        # Arabic file
python -m src.pipeline path/to/folder en          # every image/PDF in a folder
python -m src.pipeline path/to/file.pdf en raw    # also include the raw page text (debugging)
```

The language is `en`, `ar` or `auto` (`auto` runs both OCR models and is about twice as slow – prefer `en`/`ar`).
Output is written to `output/<file name>.json`.

To re-run only the question-extraction step on an existing JSON (no OCR), the JSON must contain `pages`,
so create it with `raw` first:

```bash
python -m src.pipeline "tests/samples/file.pdf" en raw
python -m src.restructure "output/file.json"
```

### From Python (Backend)

```python
from src.pipeline import run_pipeline

result = run_pipeline("uploads/midterm.pdf", lang="ar", output_path=f"tmp/{job_id}.json")   # returns a dict
questions = result["questions"]
```

`run_pipeline(file_path, lang="auto", output_path=None, use_gpu=True, include_raw=False)` never raises on bad input;
problems are reported in `errors`. It saves the JSON to `output/` (or `output_path`) and also returns it as a dict, so the
Backend does not need to read the file. Supported files: `.jpg .jpeg .png .bmp .webp .pdf`.

Call it from inside the Backend process (not a new `python -m` per request): the OCR models load once and are reused.
Processing takes ~20–25 s, so run it as a background job and let the site poll for the result.
Without a GPU pass `use_gpu=False`.

## 4. Output format

```json
{
  "status": "success",
  "source_file": "midterm.pdf",
  "questions": [
    {
      "question": "Which of the following is a supervised learning algorithm?",
      "choices": ["K-Means", "Linear Regression", "DBSCAN", "Apriori"],
      "correct_answer": "Linear Regression",
      "page": 1,
      "confidence": 0.97,
      "needs_review": false,
      "issues": []
    }
  ],
  "errors": []
}
```

With `include_raw=True` (or `raw` on the command line) the JSON also has
`"pages": [{"page": 1, "raw_text": "...", "ocr_confidence": 0.97}]`.

| Field | Meaning |
|---|---|
| `status` | `success`, `partial` (some step failed) or `failed` (nothing usable; see `errors`) |
| `questions[].choices` | exactly 4 strings (empty only when `issues` contains `parse_failed`) |
| `questions[].correct_answer` | one of the choices, or `""` when unknown (most exams have no printed answer key) |
| `questions[].page` | page where the question starts |
| `questions[].confidence` | OCR confidence 0–1, or `null` when the PDF page had real text |
| `questions[].needs_review` | `true` when `issues` is not empty |
| `errors[]` | `{file, stage, message}` objects. If no multiple-choice question is found: `stage: "structuring"`, `"no multiple-choice questions found"` |

**Rules for the Backend:**
- Do not publish a question with `needs_review: true` before an admin reviews it.
- Most exams have no answer key, so `correct_answer` will usually be empty: the UI must let the admin pick the right answer.
- Duplicate detection is only inside one file (e.g. exam Model A and Model B). Detecting duplicates across files of the same subject is the Backend's job.

### `issues` values

| Value | Meaning |
|---|---|
| `no_answer` | no answer key in the file, or this question's answer was not readable |
| `low_ocr_confidence` | OCR confidence below 0.80 |
| `choices_not_in_text` | a choice does not appear in the page text (possible OCR error) |
| `bad_choices` | not exactly 4 different choices (e.g. OCR missed a choice) |
| `empty_question` / `short_question` | question text missing or too short |
| `duplicate_question` | same question text appears twice in the file |
| `answer_key_mismatch` | the answer key has a different number of answers than questions found, so no answer was applied |
| `parse_failed` | the block could not be understood; kept for the admin instead of being dropped |

## 5. How it works

1. **Read the file.** Image: OCR. PDF: pages with real text are read directly; scanned pages and any page containing
   Arabic are rendered to an image (capped at 3500 px on the longest side) and OCR'd, because direct Arabic text
   extraction loses letters such as the *lam* in *lam-alef*.
2. **OCR** (PaddleOCR) groups words into lines in reading order (right-to-left for Arabic) and marks wide gaps with tabs,
   so choices placed side by side stay separate.
3. **Structure** all pages together (a question may continue on the next page), with rules only:
   - Arabic papers with choices `أ ب ج د`
   - papers with choices `A B C D` (or `a. b. c. d.`): read as a stream – every 4 choices make a question; handles scrambled
     choice order, lost question numbers, stray labels, and headers/footers
   - papers without numbering or letters – short-line rules
   - anything else (essays, code, tables, forms) is ignored
4. **Answer key.** A section titled `Answer Key`, `Answers:`, `الإجابات`, `مفتاح`... is parsed (`1-B`, `1. B`, `1-ب`, `ب-1`)
   and applied by question order. Answers are **never guessed**; without a key `correct_answer` stays empty.

## 6. Project structure

```
ai_pipeline/
  src/
    ingestion/image_extractor.py   OCR for one image
    ingestion/pdf_extractor.py     PDF pages -> text or OCR
    extraction/structurer.py       text -> questions, answer key, issues
    pipeline.py                    run_pipeline() and the command line
    restructure.py                 re-run the question step on an existing JSON (needs "pages")
  tests/samples/                   sample English files
  tests/samples_ar/                sample Arabic files
  output/                          generated JSON (not committed)
requirements.txt                   GPU install
requirements-cpu.txt               CPU install
```

## 7. Known limits

- Answer keys in table form (numbers in one row, letters in the next) and tick marks beside choices are not read.
- Arabic OCR is weaker on low-quality photos: expect `low_ocr_confidence` and `choices_not_in_text`.
- Watermarks, underlines and noisy scans can add stray characters, drop a choice, or lose a question's text; such
  questions get `bad_choices` or `empty_question` and need admin review.
- Only 4-choice multiple-choice questions are extracted (true/false, fill-in-the-blank and essay questions are ignored).
- Different layouts can still fail; rules were tuned on the sample exams. New layouts may need a small rule change.