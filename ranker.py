import os
import re
import json
import time
from difflib import SequenceMatcher
from dotenv import load_dotenv
from google import genai
from google.genai import types
from schemas import SemanticClusterResult
from extractor import get_free_vision_models, PAID_DIVIDER
from storage import (
    load_bank,
    deduplicate_bank,
    ensure_data_dir,
    RANKED_JSON_PATH,
    STUDY_GUIDE_MD_PATH,
)

STOP_PREFIXES = re.compile(
    r"^(define|explain|what is|what are|write a short note on|short note on|describe|discuss|differentiate between|distinguish between|state|list|enlist|briefly explain)\s+",
    re.IGNORECASE,
)

CO_TAG_PATTERN = re.compile(r"^CO[-\s]*\d+$", re.IGNORECASE)

_DIFF_PAIR_RE = re.compile(
    r"(?:difference(?:s)?\s+between|differentiate\s+between|compare\s+and\s+contrast|compare|distinguish\s+between)\s+"
    r"([a-zA-Z0-9\s\-/()+]+?)\s+(?:and|vs\.?|versus)\s+([a-zA-Z0-9\s\-/()+]+?)(?:[?.!,;:]|\s+with|\s+in\b|$)",
    re.IGNORECASE,
)
_VS_PAIR_RE = re.compile(
    r"\b([a-zA-Z0-9\s\-/()+]{3,40}?)\s+(?:vs\.?|versus)\s+([a-zA-Z0-9\s\-/()+]{3,40}?)(?:[?.!,;:]|\s+in\b|$)",
    re.IGNORECASE,
)


def _normalize_stem(text: str) -> str:
    cleaned = STOP_PREFIXES.sub("", text.strip())
    cleaned = re.sub(r"[^a-zA-Z0-9\s]", " ", cleaned.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def _extract_comparison_pairs(texts: list[str], llm_pairs: list[str] | None = None) -> list[str]:
    """Combines LLM-detected comparison pairs with regex extraction from question wordings."""
    seen: set[str] = set()
    pairs: list[str] = []

    def _add_pair(raw_pair: str):
        cleaned = re.sub(r"\s+", " ", raw_pair).strip(" .,:;-")
        norm = cleaned.lower()
        if cleaned and norm not in seen:
            seen.add(norm)
            pairs.append(cleaned)

    for p in llm_pairs or []:
        if " vs " in p.lower() or " vs. " in p.lower():
            _add_pair(p)

    for t in texts:
        for rx in (_DIFF_PAIR_RE, _VS_PAIR_RE):
            for m in rx.finditer(t):
                left = re.sub(r"\s+", " ", m.group(1)).strip(" .,:;-")
                right = re.sub(r"\s+", " ", m.group(2)).strip(" .,:;-")
                if 2 <= len(left) <= 45 and 2 <= len(right) <= 45 and left.lower() != right.lower():
                    _add_pair(f"{left} vs. {right}")

    return pairs


def _local_fuzzy_cluster(flat_questions: list[dict]) -> list[dict]:
    """Zero-cost offline fallback clusterer using normalized stem similarity."""
    clusters: list[dict] = []
    for item in flat_questions:
        stem = _normalize_stem(item["question_text"])
        matched = None
        for cl in clusters:
            ratio = SequenceMatcher(None, stem, cl["_stem"]).ratio()
            if ratio >= 0.76:
                matched = cl
                break
        if matched:
            matched["question_ids"].append(item["id"])
        else:
            pairs = _extract_comparison_pairs([item["question_text"]])
            clusters.append(
                {
                    "canonical_question": item["question_text"],
                    "unit_or_topic": item["unit_or_topic"],
                    "short_answer": None,
                    "is_comparison": bool(pairs),
                    "comparison_pairs": pairs,
                    "question_ids": [item["id"]],
                    "_stem": stem,
                }
            )
    return clusters


def rank_pyq_bank(
    bank: list[dict] | None = None,
    model_id: str | None = None,
    save_outputs: bool = True,
) -> tuple[dict, str, str, str]:
    """
    Deduplicates papers, semantically clusters equivalent questions across years,
    normalizes CO tags, completes 1-mark objective answers, flags X vs. Y comparison pairs,
    and builds both a Full Audit Study Guide and a Clean NotebookLM Study Guide.
    Returns (ranked_payload, full_study_guide_md, clean_notebook_md, status_message).
    """
    load_dotenv(override=True)
    raw_bank = load_bank() if bank is None else bank
    clean_bank, removed_dupes = deduplicate_bank(raw_bank)

    if not clean_bank:
        return {}, "", "", "No approved papers found in the bank."

    flat_questions: list[dict] = []
    for p_idx, paper in enumerate(clean_bank):
        paper_label = f"{paper.get('exam_session', '')} {paper.get('exam_year', '')}".strip()
        if not paper_label or paper_label == "Unknown Unknown":
            paper_label = paper.get("source_file", f"Paper {p_idx + 1}")
        else:
            paper_label = f"{paper_label} ({paper.get('source_file', '')})"

        for q in paper.get("questions", []):
            txt = q.get("question_text", "").strip()
            if not txt:
                continue
            flat_questions.append(
                {
                    "id": len(flat_questions),
                    "paper_idx": p_idx,
                    "paper_label": paper_label,
                    "subject": paper.get("subject", "Unknown Subject"),
                    "question_no": q.get("question_no", ""),
                    "unit_or_topic": q.get("unit_or_topic", "General"),
                    "question_text": txt,
                    "marks": q.get("marks"),
                    "is_or_choice": q.get("is_or_choice", False),
                    "has_diagram": q.get("has_diagram", False),
                }
            )

    if not flat_questions:
        return {}, "", "", "Bank contains papers, but zero valid questions were found."

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    raw_clusters: list[dict] | None = None
    status_msg = ""

    if api_key:
        client = genai.Client(api_key=api_key)
        compact_items = [
            {
                "id": item["id"],
                "unit": item["unit_or_topic"],
                "marks": item["marks"],
                "text": item["question_text"],
            }
            for item in flat_questions
        ]

        prompt = (
            "You are an academic exam analyst organizing Previous Year Questions (PYQs) by topic frequency.\n"
            "Group semantically equivalent or closely overlapping exam questions into clusters so repeated questions "
            "across different years are counted together.\n"
            "CRITICAL RULES:\n"
            "1. Every integer ID from 0 to "
            f"{len(flat_questions) - 1} MUST appear in EXACTLY ONE cluster.\n"
            "2. Aggressively merge questions testing the SAME core concept even if worded slightly differently or asked "
            "with a minor extension (e.g., 'Describe scheduling problem' and 'Outline scheduling problem with example' "
            "MUST be merged into one cluster; 'Define virtualization and its types' and 'Discuss types of virtualization' MUST be merged).\n"
            "3. Keep genuinely distinct subtopics separate (e.g., keep Public vs Private Cloud separate from Hybrid Cloud).\n"
            "4. COMPLETE 1-MARKERS & ANSWER KEY: For 1-mark questions (MCQs, Fill-in-the-Blanks, True/False, abbreviations), "
            "NEVER leave raw underscores like '_____' in 'canonical_question' — rewrite it as a clean complete question or statement "
            "(e.g., 'VM stands for _____.' -> 'What does VM stand for?'), AND populate 'short_answer' with the exact concise answer "
            "(e.g., 'Virtual Machine', 'False', 'Service Level Agreement (SLA)'). Leave 'short_answer' null for multi-mark subjective questions.\n"
            "5. TOPIC NORMALIZATION: NEVER output course outcome codes like 'CO1', 'CO2', 'CO-3', 'CO7', or 'Unknown' as "
            "'unit_or_topic'. Always replace them with a clean, descriptive syllabus topic name.\n"
            "6. COMPARISON & DIFFERENCE PAIRS: Whenever a multi-mark subjective cluster explicitly asks to compare/differentiate "
            "two concepts OR combines two contrasting sub-topics in the same cluster (e.g., 'Hardware Virtualization vs. Software Virtualization', "
            "'Public Cloud vs. Private Cloud', 'List vs. Tuple', 'TCP vs. UDP'), set 'is_comparison': true and populate 'comparison_pairs' "
            "with clean 'X vs. Y' strings. Otherwise set 'is_comparison': false and 'comparison_pairs': [].\n\n"
            f"QUESTIONS JSON:\n{json.dumps(compact_items, ensure_ascii=False)}"
        )

        free_fallbacks = get_free_vision_models(api_key)
        start_model = model_id if (model_id and model_id != PAID_DIVIDER) else free_fallbacks[0]
        models_to_try = [start_model] + [m for m in free_fallbacks if m != start_model]
        last_err = ""

        for current_model in models_to_try:
            try:
                response = client.models.generate_content(
                    model=current_model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=SemanticClusterResult,
                        temperature=0.1,
                    ),
                )
                parsed = SemanticClusterResult.model_validate_json(response.text)
                raw_clusters = [c.model_dump() for c in parsed.clusters]
                status_msg = f"AI Semantic Clustering Complete ({current_model})"
                break
            except Exception as e:
                last_err = f"{current_model}: {e}"
                time.sleep(1.5)

        if raw_clusters is None:
            raw_clusters = _local_fuzzy_cluster(flat_questions)
            status_msg = f"Offline Fuzzy Fallback Used (Cloud failed: {last_err})"
    else:
        raw_clusters = _local_fuzzy_cluster(flat_questions)
        status_msg = "Offline Fuzzy Clustering Used (No GEMINI_API_KEY)"

    if removed_dupes > 0:
        status_msg += f" | Filtered {removed_dupes} duplicate PDF(s)"

    # Safety net: guarantee 100% ID coverage and clean any leftover CO tags
    id_lookup = {item["id"]: item for item in flat_questions}
    seen_ids: set[int] = set()
    final_clusters: list[dict] = []

    for cl in raw_clusters:
        valid_ids = [qid for qid in cl.get("question_ids", []) if qid in id_lookup and qid not in seen_ids]
        if not valid_ids:
            continue
        seen_ids.update(valid_ids)
        topic = cl["unit_or_topic"].strip() or "General"
        if CO_TAG_PATTERN.match(topic) or topic.lower() == "unknown":
            topic = "General Syllabus Topic"
        ans = (cl.get("short_answer") or "").strip() or None
        member_texts = [id_lookup[qid]["question_text"] for qid in valid_ids] + [cl["canonical_question"]]
        pairs = _extract_comparison_pairs(member_texts, cl.get("comparison_pairs", []))
        is_comp = bool(cl.get("is_comparison")) or bool(pairs)

        final_clusters.append(
            {
                "canonical_question": cl["canonical_question"].strip(),
                "unit_or_topic": topic,
                "short_answer": ans,
                "is_comparison": is_comp,
                "comparison_pairs": pairs,
                "question_ids": valid_ids,
            }
        )

    for qid, item in id_lookup.items():
        if qid not in seen_ids:
            topic = item["unit_or_topic"].strip() or "General"
            if CO_TAG_PATTERN.match(topic) or topic.lower() == "unknown":
                topic = "General Syllabus Topic"
            pairs = _extract_comparison_pairs([item["question_text"]])
            final_clusters.append(
                {
                    "canonical_question": item["question_text"],
                    "unit_or_topic": topic,
                    "short_answer": None,
                    "is_comparison": bool(pairs),
                    "comparison_pairs": pairs,
                    "question_ids": [qid],
                }
            )

    ranked_items: list[dict] = []
    for cl in final_clusters:
        members = [id_lookup[qid] for qid in cl["question_ids"]]
        distinct_papers = sorted({m["paper_label"] for m in members})
        repeat_count = len(distinct_papers)
        marks_list = [m["marks"] for m in members if m.get("marks")]
        total_marks = sum(marks_list)
        max_marks = max(marks_list) if marks_list else 0
        has_diagram = any(m.get("has_diagram") for m in members)
        is_objective_only = bool(marks_list) and max_marks <= 1
        is_comparison = (not is_objective_only) and bool(cl.get("is_comparison") or cl.get("comparison_pairs"))

        ranked_items.append(
            {
                "canonical_question": cl["canonical_question"],
                "unit_or_topic": cl["unit_or_topic"],
                "short_answer": cl["short_answer"],
                "is_comparison": is_comparison,
                "comparison_pairs": cl.get("comparison_pairs", []) if not is_objective_only else [],
                "repeat_count": repeat_count,
                "total_appearances": len(members),
                "total_marks": total_marks,
                "max_marks": max_marks,
                "marks_variants": sorted(set(marks_list)),
                "is_objective_only": is_objective_only,
                "has_diagram": has_diagram,
                "papers": distinct_papers,
                "variants": [
                    {
                        "paper": m["paper_label"],
                        "question_no": m["question_no"],
                        "marks": m["marks"],
                        "text": m["question_text"],
                    }
                    for m in members
                ],
            }
        )

    ranked_items.sort(
        key=lambda x: (-x["repeat_count"], -x["max_marks"], -x["total_marks"], x["unit_or_topic"].lower())
    )

    subject_name = clean_bank[0].get("subject", "Subject")
    payload = {
        "subject": subject_name,
        "unique_papers_analyzed": len(clean_bank),
        "duplicate_papers_filtered": removed_dupes,
        "total_raw_questions": len(flat_questions),
        "unique_clustered_topics": len(ranked_items),
        "ranked_questions": ranked_items,
    }

    full_study_guide_md = build_study_guide_markdown(payload, clean_for_notebook=False)
    clean_notebook_md = build_study_guide_markdown(payload, clean_for_notebook=True)

    if save_outputs:
        ensure_data_dir()
        with open(RANKED_JSON_PATH, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        with open(STUDY_GUIDE_MD_PATH, "w", encoding="utf-8") as f:
            f.write(full_study_guide_md)

    return payload, full_study_guide_md, clean_notebook_md, status_msg


def build_study_guide_markdown(payload: dict, clean_for_notebook: bool = False) -> str:
    """
    Formats ranked clusters into a Markdown study guide.
    - clean_for_notebook=False: Full audit view including source PDF filenames & exact wording variants.
    - clean_for_notebook=True: Streamlined for NotebookLM (strips PDF filename noise & redundant 1-mark clutter).
    """
    title_suffix = "NotebookLM Study Guide" if clean_for_notebook else "Full Priority PYQ Audit Guide"
    lines = [
        f"# {payload['subject']} — {title_suffix}",
        f"- **Unique Papers Analyzed:** {payload['unique_papers_analyzed']} "
        f"(Duplicates Filtered: {payload['duplicate_papers_filtered']})",
        f"- **Raw Questions:** {payload['total_raw_questions']} → **Unique Clustered Topics:** {payload['unique_clustered_topics']}\n",
    ]

    all_q = payload["ranked_questions"]
    subj_q = [q for q in all_q if not q.get("is_objective_only")]
    comp_q = [q for q in subj_q if q.get("is_comparison")]
    obj_q = [q for q in all_q if q.get("is_objective_only")]

    def _render_group(heading: str, items: list[dict], compact: bool = False):
        if not items:
            return
        lines.append(f"## {heading}\n")
        for idx, item in enumerate(items, start=1):
            marks_tag = (
                f" | Marks: {'/'.join(str(m) + 'M' for m in item['marks_variants'])}"
                if item["marks_variants"]
                else ""
            )
            diag_tag = " | `[Diagram Required]`" if item["has_diagram"] else ""
            ans_tag = f" → **[Ans: {item['short_answer']}]**" if item.get("short_answer") else ""
            lines.append(
                f"### {idx}. {item['canonical_question']} "
                f"**({item['repeat_count']}x{marks_tag}{diag_tag})**{ans_tag}"
            )
            lines.append(f"- **Topic:** {item['unit_or_topic']}")

            if item.get("comparison_pairs"):
                pairs_str = " | ".join(f"**{p}**" for p in item["comparison_pairs"])
                lines.append(f"- **Comparison Pair(s):** {pairs_str}")

            if not clean_for_notebook:
                lines.append(f"- **Appeared In:** {', '.join(item['papers'])}")

            if not compact and len(item["variants"]) > 1:
                unique_wordings = []
                seen_norm = set()
                for v in item["variants"]:
                    norm = re.sub(r"\W+", "", v["text"].lower())
                    if norm not in seen_norm:
                        seen_norm.add(norm)
                        unique_wordings.append(v)

                if len(unique_wordings) > 1 or not clean_for_notebook:
                    lines.append("- **Exam Variations:**")
                    for v in unique_wordings:
                        m_str = f"[{v['marks']}M] " if v.get("marks") else ""
                        src_prefix = "" if clean_for_notebook else f"*{v['paper']} ({v['question_no']})* — "
                        lines.append(f"  - {src_prefix}{m_str}{v['text']}")
            lines.append("")

    _render_group(
        "Tier 1: High-Frequency Subjective Questions (Asked 3+ Times)",
        [q for q in subj_q if q["repeat_count"] >= 3],
    )
    _render_group(
        "Tier 2: Repeated Subjective Questions (Asked 2 Times)",
        [q for q in subj_q if q["repeat_count"] == 2],
    )
    _render_group(
        "Tier 3: Single-Appearance Subjective Questions (Asked 1 Time)",
        [q for q in subj_q if q["repeat_count"] == 1],
        compact=clean_for_notebook,
    )
    _render_group(
        "Comparison & Difference Pairs (X vs. Y — Ranked by Frequency)",
        comp_q,
        compact=False,
    )
    _render_group(
        "Quick-Fire 1-Mark Objective Bank (MCQs, Fill-in-the-Blanks & True/False)",
        obj_q,
        compact=clean_for_notebook,
    )

    return "\n".join(lines)


if __name__ == "__main__":
    data, full_md, clean_md, msg = rank_pyq_bank()
    print(msg)
    if data:
        print(f"Saved ranked JSON -> {RANKED_JSON_PATH}")
        print(f"Saved study guide -> {STUDY_GUIDE_MD_PATH}")
