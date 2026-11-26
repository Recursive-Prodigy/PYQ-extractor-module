import os
import re
import time
import fitz  # PyMuPDF
from dotenv import load_dotenv
from google import genai
from google.genai import types
from rapidocr_onnxruntime import RapidOCR
from schemas import PaperExtraction, ExtractedQuestion

ocr_engine = RapidOCR()

# Free-tier multimodal models ranked best-to-fastest for PYQ image/PDF -> JSON extraction
FREE_VISION_PRIORITY = [
    "gemini-flash-latest",       # Auto-tracks the newest Flash model (if exposed on key)
    "gemini-flash-lite-latest",  # Auto-tracks the newest Flash-Lite model (if exposed on key)
    "gemini-3.8-flash",          # Best free layout & 2-up booklet accuracy
    "gemini-3.6-flash",          # Strong multimodal fallback
    "gemini-3.5-flash-lite",     # High daily quota document parser
    "gemini-3.1-flash-lite",     # Fast lightweight extraction fallback
    "gemma-4-31b-it",            # Open multimodal fallback (free tier)
    "gemma-4-26b-a4b-it",        # Lightweight open multimodal fallback (free tier)
]

# Paid-tier multimodal models ranked best-to-fastest (requires active AI Studio billing)
PAID_VISION_PRIORITY = [
    "gemini-4-carbon",
    "gemini-4-neon",
    "gemini-4-hydrogen",
    "gemini-4-argon",
    "gemini-3.1-pro-preview",
]

PAID_DIVIDER = "──── PAID TIER (Billing Required) ────"

# Exclude non-document/non-vision/deprecated models from dropdown
BLOCKED_KEYWORDS = (
    "tts", "live", "image", "transcribe", "omni", "embedding",
    "veo", "lyria", "deep-research", "antigravity", "decision",
    "2.0", "2.5", "1.5"
)


def _discover_valid_vision_ids(api_key: str) -> set[str]:
    """Queries your API key for live generateContent models capable of image/PDF -> text."""
    if not api_key:
        return set(FREE_VISION_PRIORITY + PAID_VISION_PRIORITY)
    try:
        client = genai.Client(api_key=api_key)
        valid = set()
        for m in client.models.list():
            model_id = m.name.replace("models/", "")
            low = model_id.lower()
            actions = getattr(m, "supported_actions", None) or []
            if actions and "generateContent" not in actions:
                continue
            if any(bad in low for bad in BLOCKED_KEYWORDS):
                continue
            if low.startswith(("gemini-", "gemma-4")):
                valid.add(model_id)
        return valid if valid else set(FREE_VISION_PRIORITY + PAID_VISION_PRIORITY)
    except Exception:
        return set(FREE_VISION_PRIORITY + PAID_VISION_PRIORITY)


def get_free_vision_models(api_key: str) -> list[str]:
    """Returns Free-Tier vision-to-text models (including newly released Flash/Gemma models) ordered by accuracy."""
    live = _discover_valid_vision_ids(api_key)
    free_known = [m for m in FREE_VISION_PRIORITY if m in live]
    extra_free = sorted(
        [
            m for m in live
            if m not in free_known
            and ("flash" in m.lower() or m.lower().startswith("gemma-4"))
        ],
        reverse=True,
    )
    free_models = free_known + extra_free
    return free_models if free_models else ["gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]


def get_tiered_dropdown_options(api_key: str) -> list[str]:
    """Builds dropdown list: Free models on top -> Divider -> Paid models below."""
    live = _discover_valid_vision_ids(api_key)
    free_list = get_free_vision_models(api_key)

    paid_known = [m for m in PAID_VISION_PRIORITY if m in live]
    categorized = set(free_list + paid_known)
    extra_paid = sorted([m for m in live if m not in categorized], reverse=True)
    paid_list = paid_known + extra_paid

    options = list(free_list)
    if paid_list:
        options.append(PAID_DIVIDER)
        options.extend(paid_list)
    return options


def extract_local_baseline(file_path: str) -> tuple[str, list[bytes]]:
    ext = os.path.splitext(file_path)[1].lower()
    page_images: list[bytes] = []
    text_chunks: list[str] = []

    if ext == ".pdf":
        doc = fitz.open(file_path)
        for idx, page in enumerate(doc):
            pix = page.get_pixmap(dpi=180)
            img_bytes = pix.tobytes("png")
            page_images.append(img_bytes)

            embedded_text = page.get_text("text").strip()
            if len(embedded_text) > 40:
                text_chunks.append(f"--- Sheet {idx + 1} (PDF Text) ---\n{embedded_text}")
            else:
                ocr_res, _ = ocr_engine(img_bytes)
                ocr_lines = [line[1] for line in ocr_res] if ocr_res else []
                text_chunks.append(f"--- Sheet {idx + 1} (RapidOCR) ---\n" + "\n".join(ocr_lines))
    else:
        with open(file_path, "rb") as f:
            img_bytes = f.read()
        page_images.append(img_bytes)
        ocr_res, _ = ocr_engine(img_bytes)
        ocr_lines = [line[1] for line in ocr_res] if ocr_res else []
        text_chunks.append("--- Sheet 1 (RapidOCR) ---\n" + "\n".join(ocr_lines))

    return "\n\n".join(text_chunks), page_images


def extract_paper(file_path: str, model_id: str | None = None) -> tuple[PaperExtraction, str]:
    load_dotenv(override=True)
    baseline_text, page_images = extract_local_baseline(file_path)
    api_key = os.getenv("GEMINI_API_KEY", "").strip()

    if not api_key:
        return _fallback_extraction(baseline_text), "FALLBACK: No GEMINI_API_KEY found in .env"

    client = genai.Client(api_key=api_key)

    prompt = (
        "You are extracting Previous Year Question (PYQ) papers into clean structured JSON.\n"
        "You are given BOTH the original page images AND a local PDF/OCR text baseline.\n"
        "2-UP BOOKLET LAYOUT RULE: Indian polytechnic/university PDFs often scan two exam pages side-by-side "
        "on one landscape sheet (e.g., Page 4 on the left half, Page 1 on the right half). "
        "Follow the printed exam page numbers (1) -> (2) -> (3) -> (4) and question order Q.1 -> Q.2 -> Q.3... "
        "rather than raw PDF text order.\n"
        "MERGING RULE: Merge wrapped lines belonging to the same question/sub-part into ONE complete sentence. "
        "Keep sub-parts separate (e.g., Q.1 a), Q.1 b), Q.7 (a), Q.7 (b)).\n"
        "MARKS RULE: Propagate section-level marks (e.g., '(15x2=30)' -> 2 marks per question; "
        "'(5x6=30)' -> 6 marks per question; '3x10=30' -> 10 marks per question) to every question in that section.\n"
        "Exclude headers, roll numbers, subject/paper codes (like 120852B), SECTION titles, 'Note:' lines, and page numbers.\n\n"
        f"FILENAME HINT: {os.path.basename(file_path)}\n"
        f"LOCAL BASELINE TEXT:\n{baseline_text}"
    )

    contents = [prompt]
    for img_bytes in page_images:
        contents.append(types.Part.from_bytes(data=img_bytes, mime_type="image/png"))

    free_fallbacks = get_free_vision_models(api_key)
    start_model = model_id if (model_id and model_id != PAID_DIVIDER) else free_fallbacks[0]
    models_to_try = [start_model] + [m for m in free_fallbacks if m != start_model]
    last_error = ""

    for current_model in models_to_try:
        try:
            response = client.models.generate_content(
                model=current_model,
                contents=contents,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=PaperExtraction,
                    temperature=0.1,
                ),
            )
            parsed = PaperExtraction.model_validate_json(response.text)
            return parsed, f"Dual-Pass Verified ({current_model})"
        except Exception as e:
            last_error = f"{current_model}: {e}"
            time.sleep(2)

    return _fallback_extraction(baseline_text), f"FALLBACK (Cloud API failed: {last_error})"


def _fallback_extraction(baseline_text: str) -> PaperExtraction:
    """Smart offline parser that strips inline headers/notes and keeps questions clean."""
    inline_noise = re.compile(
        r"(No\. of Printed Pages\s*:\s*\d+|Roll No\.[\s\.]*|Time\s*:\s*[^|\n]+|M\.M\.\s*:\s*\d+|"
        r"SECTION-[A-Z]|Note\s*:.*|\d+th Sem\.?\s*/\s*[^\n]+|Subject\s*:\s*[^\n]+|\b\d{5,}[A-Z]?\b|\(\d+\))",
        re.IGNORECASE,
    )
    section_marks_pattern = re.compile(r"\(?\s*\d+\s*[xX×]\s*(\d+)\s*=\s*\d+\s*\)?")
    subject_pattern = re.compile(r"Subject\s*:\s*([A-Za-z0-9 &\-]+)", re.IGNORECASE)

    solo_label_pattern = re.compile(r"^(Q\.?\s*\d+|[ivxIVX]+[\.\)]|[a-zA-Z][\.\)]|\([a-zA-Z0-9]+\))$")
    q_start_pattern = re.compile(
        r"^(Q\.?\s*\d+(\s*([ivxIVX]+|[a-zA-Z])[\.\)])?|\d+[\.\)]|[ivxIVX]+[\.\)]|[a-zA-Z][\.\)]|\([a-zA-Z0-9]+\))\s+(.+)"
    )

    raw_lines = [ln.strip() for ln in baseline_text.splitlines() if ln.strip() and not ln.startswith("---")]
    merged: list[tuple[str, str, int | None]] = []
    pending_label: str | None = None
    current_section_marks: int | None = None
    detected_subject = "Unknown Subject"

    for raw_line in raw_lines:
        subj_match = subject_pattern.search(raw_line)
        if subj_match:
            detected_subject = subj_match.group(1).strip()

        marks_match = section_marks_pattern.search(raw_line)
        if marks_match:
            current_section_marks = int(marks_match.group(1))

        line = inline_noise.sub("", raw_line).strip()
        if not line:
            continue

        if solo_label_pattern.match(line):
            pending_label = f"{pending_label} {line}".strip() if pending_label else line
            continue

        match = q_start_pattern.match(line)
        if match:
            q_no = match.group(1)
            if pending_label:
                q_no = f"{pending_label} {q_no}"
                pending_label = None
            merged.append((q_no, match.group(4), current_section_marks))
        elif pending_label:
            merged.append((pending_label, line, current_section_marks))
            pending_label = None
        elif merged:
            prev_no, prev_text, prev_marks = merged[-1]
            merged[-1] = (prev_no, f"{prev_text} {line}", prev_marks)

    questions = [
        ExtractedQuestion(
            question_no=q_no,
            unit_or_topic="Unclassified",
            question_text=text,
            marks=marks,
        )
        for q_no, text, marks in merged
    ]

    return PaperExtraction(
        subject=detected_subject,
        exam_year="Unknown",
        exam_session="Unknown",
        questions=questions,
    )