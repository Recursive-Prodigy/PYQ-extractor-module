# PYQ Extractor & Priority Study Guide Pipeline

A local-first **Python + Streamlit** pipeline that extracts Previous Year Questions (PYQs) from exam PDFs and images, lets you verify them side-by-side against the original scan, deduplicates repeated papers, semantically clusters differently worded questions across exam years, and exports clean study guides optimized for **Google NotebookLM**.

---

## Key Features

### 1. Dual-Pass Extraction & Human-in-the-Loop Workbench
- **Batch Queue & 1-Click Extraction:** Upload multiple PDFs, PNGs, or JPGs at once and extract all pending papers sequentially (`⚡ Extract All Pending`) with automatic rate-limit pacing.
- **Hybrid Local + Vision Pipeline:** Combines local PyMuPDF + RapidOCR text extraction with Gemini Vision structured verification (`Pydantic` schemas) to capture question numbers, units/topics, marks, `OR` choices, and diagram flags accurately.
- **Split-Pane Verification UI:** Inspect high-DPI rendered exam pages (with page filtering and zoom up to 250%) side-by-side with editable question cards, row merging (`⬆️ Merge with Above`), and filename-scoped widget states.
- **Smart Duplicate Detection:** Prevents identical question papers from being saved twice using SHA-256 content fingerprints and `(subject, filename)` keys, reporting exact duplicate merge pairs in the batch summary.
- **Subject Archiving:** Reset the active question bank between subjects while automatically archiving previous subjects as compact JSON snapshots in `data/archives/` for instant restoration or `.md` export.

### 2. Semantic Frequency Sorter & NotebookLM Exporter
- **Cross-Year Question Clustering:** Groups differently worded versions of the same underlying concept across multiple years and ranks them by appearance frequency:
  - **Tier 1 (3+ Appearances):** High-frequency must-prepare subjective questions.
  - **Tier 2 (2 Appearances):** Repeated subjective questions.
  - **Tier 3 (1 Appearance):** Single-appearance subjective topics.
  - **1-Mark Objective Bank:** Separates MCQs and fill-in-the-blanks from subjective questions, complete with completed statements and inline `[Ans: ...]` keys.
- **CO-to-Topic Normalization:** Maps raw Course Outcome codes (`CO1`–`CO7`) into readable syllabus topic names.
- **Dual Markdown Exports:**
  - **Clean NotebookLM Guide (`*_NotebookLM_Guide.md`):** Strips PDF filename noise and redundant MCQ option clutter for clean RAG retrieval and Audio Overview podcasts.
  - **Full Audit Guide (`*_Full_Audit_Guide.md`):** Preserves exact source PDF filenames and every verbatim past-paper wording.
- **Multi-Source Ranking:** Run the frequency sorter on the Active Master Bank, any Archived Subject, or uploaded `.md` / `.json` bank files.

---

## Project Architecture

```text
PYQ-extractor-module/
├── app.py              # Streamlit UI: batch extraction workbench, review pane & frequency sorter
├── extractor.py        # PyMuPDF + RapidOCR baseline & Gemini Vision structured extraction
├── ranker.py           # Semantic clustering, CO normalization, answer key generation & MD builder
├── schemas.py          # Pydantic data models for papers, questions & ranked clusters
├── storage.py          # JSON/Markdown persistence, SHA-256 fingerprinting & subject archiving
├── requirements.txt    # Python dependencies
├── .env.example        # Environment variable template
└── .gitignore          # Excludes .env, local data/ banks, archives & caches
