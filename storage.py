import os
import re
import json
import shutil
import hashlib
from datetime import datetime
from schemas import PaperExtraction

DATA_DIR = "data"
ARCHIVE_DIR = os.path.join(DATA_DIR, "archives")
JSON_BANK_PATH = os.path.join(DATA_DIR, "pyq_bank.json")
MD_EXPORT_PATH = os.path.join(DATA_DIR, "pyq_bank.md")
TXT_EXPORT_PATH = os.path.join(DATA_DIR, "pyq_bank.txt")
RANKED_JSON_PATH = os.path.join(DATA_DIR, "pyq_ranked.json")
STUDY_GUIDE_MD_PATH = os.path.join(DATA_DIR, "pyq_study_guide.md")


def ensure_data_dir():
    os.makedirs(DATA_DIR, exist_ok=True)


def compute_paper_fingerprint(paper_dict: dict) -> str:
    """Creates a normalized content hash of a paper's questions so identical PDFs can't be saved twice."""
    norm_questions = sorted(
        re.sub(r"\W+", "", q.get("question_text", "").lower())
        for q in paper_dict.get("questions", [])
        if q.get("question_text", "").strip()
    )
    if len(norm_questions) < 3:
        return ""
    payload = "|".join(norm_questions)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

def load_bank() -> list[dict]:
    ensure_data_dir()
    if not os.path.exists(JSON_BANK_PATH):
        return []
    with open(JSON_BANK_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def save_bank(bank: list[dict]):
    ensure_data_dir()
    with open(JSON_BANK_PATH, "w", encoding="utf-8") as f:
        json.dump(bank, f, indent=2, ensure_ascii=False)
    export_notebook_docs(bank)


def append_approved_paper(paper: PaperExtraction, source_filename: str) -> tuple[str, str | None]:
    """
    Appends a human-verified PaperExtraction to the master JSON bank and regenerates pyq_bank.md.
    If the exact same file or identical question-set fingerprint already exists, updates it in-place
    to prevent duplicates, returning ('updated', matched_source_file) or ('added', None).
    """
    bank = load_bank()
    entry = paper.model_dump()
    entry["source_file"] = source_filename
    new_fp = compute_paper_fingerprint(entry)
    entry["fingerprint"] = new_fp

    action = "added"
    matched_file: str | None = None
    for idx, existing in enumerate(bank):
        existing_fp = existing.get("fingerprint") or compute_paper_fingerprint(existing)
        same_subject_and_file = (
            existing.get("source_file") == source_filename
            and existing.get("subject", "").strip().lower() == entry["subject"].strip().lower()
        )
        if same_subject_and_file or (new_fp and existing_fp == new_fp):
            matched_file = existing.get("source_file")
            bank[idx] = entry
            action = "updated"
            break
    else:
        bank.append(entry)

    save_bank(bank)
    return action, matched_file


def deduplicate_bank(bank: list[dict] | None = None) -> tuple[list[dict], int]:
    """Removes duplicate papers (by content fingerprint or subject+filename), keeping the latest version."""
    target_bank = load_bank() if bank is None else bank
    seen_fps: dict[str, int] = {}
    seen_files: dict[tuple[str, str], int] = {}
    unique_papers: list[dict] = []

    for paper in target_bank:
        fp = paper.get("fingerprint") or compute_paper_fingerprint(paper)
        paper["fingerprint"] = fp
        fname = paper.get("source_file", "")
        subj = paper.get("subject", "").strip().lower()
        file_key = (subj, fname)

        if fp in seen_fps:
            unique_papers[seen_fps[fp]] = paper
        elif fname and file_key in seen_files:
            unique_papers[seen_files[file_key]] = paper
        else:
            idx = len(unique_papers)
            unique_papers.append(paper)
            seen_fps[fp] = idx
            if fname:
                seen_files[file_key] = idx

    removed = len(target_bank) - len(unique_papers)
    if bank is None and removed > 0:
        save_bank(unique_papers)
    return unique_papers, removed


def build_markdown_text(bank: list[dict]) -> str:
    """Builds formatted Markdown text from any bank list in memory."""
    md_lines = ["# Master PYQ Question Bank\n"]

    for paper in bank:
        header = f"## {paper['subject']} — {paper['exam_session']} {paper['exam_year']} (`{paper.get('source_file', '')}`)"
        md_lines.append(header)
        for q in paper["questions"]:
            marks_str = f" [{q['marks']} Marks]" if q.get("marks") else ""
            or_str = " *(OR Choice)*" if q.get("is_or_choice") else ""
            diag_str = " `[Has Diagram]`" if q.get("has_diagram") else ""
            md_lines.append(
                f"- **{q['question_no']}** ({q['unit_or_topic']}){marks_str}{or_str}{diag_str}: {q['question_text']}"
            )
        md_lines.append("")

    return "\n".join(md_lines)

def parse_markdown_bank(md_text: str) -> list[dict]:
    """Parses an exported pyq_bank.md back into the structured paper bank list."""
    header_re = re.compile(r"^##\s+(.+?)\s+—\s+(.+?)\s+(\S+)\s+\(`([^`]*)`\)\s*$")
    q_re = re.compile(
        r"^-\s+\*\*(.+?)\*\*\s+\((.+?)\)(?:\s+\[(\d+)\s+Marks\])?(?:\s+\*\(OR Choice\)\*)?(?:\s+`\[Has Diagram\]`)?:\s+(.+)$"
    )

    papers: list[dict] = []
    current_paper: dict | None = None

    for raw_line in md_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("# "):
            continue

        h_match = header_re.match(line)
        if h_match:
            if current_paper and current_paper["questions"]:
                current_paper["fingerprint"] = compute_paper_fingerprint(current_paper)
                papers.append(current_paper)
            current_paper = {
                "subject": h_match.group(1).strip(),
                "exam_session": h_match.group(2).strip(),
                "exam_year": h_match.group(3).strip(),
                "source_file": h_match.group(4).strip(),
                "questions": [],
            }
            continue

        q_match = q_re.match(line)
        if q_match and current_paper is not None:
            marks_val = int(q_match.group(3)) if q_match.group(3) else None
            current_paper["questions"].append(
                {
                    "question_no": q_match.group(1).strip(),
                    "unit_or_topic": q_match.group(2).strip(),
                    "marks": marks_val,
                    "is_or_choice": "*(OR Choice)*" in line,
                    "has_diagram": "`[Has Diagram]`" in line,
                    "question_text": q_match.group(4).strip(),
                }
            )

    if current_paper and current_paper["questions"]:
        current_paper["fingerprint"] = compute_paper_fingerprint(current_paper)
        papers.append(current_paper)

    return papers


def export_notebook_docs(bank: list[dict]):
    """Exports clean Markdown and TXT files directly ingestible by Gemini Notebook."""
    ensure_data_dir()
    full_text = build_markdown_text(bank)
    with open(MD_EXPORT_PATH, "w", encoding="utf-8") as f:
        f.write(full_text)
    with open(TXT_EXPORT_PATH, "w", encoding="utf-8") as f:
        f.write(full_text)


def reset_bank(archive_first: bool = True) -> str | None:
    """
    Clears active pyq_bank.json, pyq_bank.md, pyq_bank.txt, and ranked outputs.
    Archives ONLY the compact JSON file (Markdown is generated on-demand).
    """
    bank = load_bank()
    archive_path = None

    if archive_first and bank:
        os.makedirs(ARCHIVE_DIR, exist_ok=True)
        raw_subj = bank[0].get("subject", "subject").strip() or "subject"
        safe_subj = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in raw_subj)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        archive_path = os.path.join(ARCHIVE_DIR, f"{safe_subj}_{stamp}.json")

        if os.path.exists(JSON_BANK_PATH):
            shutil.copy2(JSON_BANK_PATH, archive_path)

    for path in (JSON_BANK_PATH, MD_EXPORT_PATH, TXT_EXPORT_PATH, RANKED_JSON_PATH, STUDY_GUIDE_MD_PATH):
        if os.path.exists(path):
            os.remove(path)

    return archive_path


def list_archives() -> list[str]:
    """Returns archived JSON filenames sorted newest-first."""
    if not os.path.exists(ARCHIVE_DIR):
        return []
    files = [f for f in os.listdir(ARCHIVE_DIR) if f.endswith(".json")]
    return sorted(files, reverse=True)


def restore_archive(archive_filename: str, archive_current_first: bool = True) -> bool:
    """
    Restores an archived JSON bank as the active pyq_bank.json and regenerates .md/.txt exports.
    If an active bank already exists, archives it first so nothing is lost.
    """
    src_json = os.path.join(ARCHIVE_DIR, archive_filename)
    if not os.path.exists(src_json):
        return False

    if archive_current_first and load_bank():
        reset_bank(archive_first=True)

    ensure_data_dir()
    shutil.copy2(src_json, JSON_BANK_PATH)
    restored_bank = load_bank()
    export_notebook_docs(restored_bank)
    return True


def get_archive_markdown(archive_filename: str) -> str:
    """Generates Markdown on-the-fly from an archived JSON without storing extra .md files."""
    src_json = os.path.join(ARCHIVE_DIR, archive_filename)
    if not os.path.exists(src_json):
        return ""
    with open(src_json, "r", encoding="utf-8") as f:
        archived_bank = json.load(f)
    return build_markdown_text(archived_bank)


def delete_archive(archive_filename: str) -> bool:
    """Deletes an archived JSON (and any legacy .md/.txt copies if present)."""
    stem = os.path.splitext(archive_filename)[0]
    deleted = False
    for ext in (".json", ".md", ".txt"):
        target = os.path.join(ARCHIVE_DIR, f"{stem}{ext}")
        if os.path.exists(target):
            os.remove(target)
            deleted = True
    return deleted