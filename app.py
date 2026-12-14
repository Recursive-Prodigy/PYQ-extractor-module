import os
import json
import time
import base64
import tempfile
import pymupdf as fitz
import streamlit as st
from dotenv import load_dotenv
from schemas import PaperExtraction, ExtractedQuestion
from extractor import extract_paper, get_tiered_dropdown_options, PAID_DIVIDER
from ranker import rank_pyq_bank
from storage import (
    append_approved_paper,
    load_bank,
    deduplicate_bank,
    reset_bank,
    list_archives,
    restore_archive,
    get_archive_markdown,
    delete_archive,
    parse_markdown_bank,
    ARCHIVE_DIR,
    MD_EXPORT_PATH,
)

load_dotenv(override=True)

st.set_page_config(page_title="PYQ Extractor & Frequency Sorter", layout="wide")

st.markdown(
    """
    <style>
        .block-container { padding-top: 1.5rem; padding-bottom: 1rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("PYQ Extractor & Priority Study Guide Pipeline")


@st.cache_data(show_spinner=False)
def render_document_pages(file_path: str, mtime: float) -> list[bytes]:
    """Caches high-res page renders so zooming/switching pages is instant."""
    pages_bytes = []
    if file_path.lower().endswith(".pdf"):
        doc = fitz.open(file_path)
        for page in doc:
            pix = page.get_pixmap(dpi=220)
            pages_bytes.append(pix.tobytes("png"))
    else:
        with open(file_path, "rb") as f:
            pages_bytes.append(f.read())
    return pages_bytes


def _clear_question_widget_keys(count: int = 0):
    """Clears all cached question widget states so switching papers never leaks old text."""
    prefixes = ("qno_", "unit_", "marks_", "text_", "or_", "diag_", "keep_", "subj_", "year_", "sess_")
    for k in list(st.session_state.keys()):
        if k.startswith(prefixes):
            st.session_state.pop(k, None)


# Sidebar: Bank status, model selector, reset & archive browser
with st.sidebar:
    st.header("Pipeline Settings")
    dropdown_options = get_tiered_dropdown_options(os.getenv("GEMINI_API_KEY", "").strip())
    model_choice = st.selectbox(
        "Gemini Model (Free Top / Paid Bottom)",
        dropdown_options,
        index=0,
    )
    if model_choice == PAID_DIVIDER:
        st.caption(f"Divider selected — will default to `{dropdown_options[0]}` (Free).")
    elif "flash-lite" in model_choice.lower() or "gemma-4" in model_choice.lower():
        st.caption("Free Tier — High daily quota.")
    elif "flash" in model_choice.lower():
        st.caption("Free Tier — Best layout & clustering accuracy.")
    else:
        st.caption("Paid Tier — Requires active AI Studio billing.")

    pane_height = st.slider("Workspace Height (px)", min_value=500, max_value=1000, value=720, step=20)

    bank = load_bank()
    total_q = sum(len(p["questions"]) for p in bank)
    st.metric("Approved Papers", len(bank))
    st.metric("Total Approved Questions", total_q)

    if os.path.exists(MD_EXPORT_PATH):
        with open(MD_EXPORT_PATH, "rb") as f:
            st.download_button(
                "Download Raw Master .md",
                data=f,
                file_name="pyq_bank.md",
                mime="text/markdown",
                use_container_width=True,
            )

    if bank:
        st.divider()
        st.subheader("Switch Subject / Reset")
        archive_before_reset = st.checkbox("Archive current subject before clearing", value=True)

        if not st.session_state.get("confirm_reset", False):
            if st.button("Reset Bank for New Subject", use_container_width=True):
                st.session_state["confirm_reset"] = True
                st.rerun()
        else:
            st.warning(f"This will clear all {len(bank)} papers ({total_q} questions) from the active bank.")
            rc1, rc2 = st.columns(2)
            if rc1.button("Confirm Reset", type="primary", use_container_width=True):
                saved_to = reset_bank(archive_first=archive_before_reset)
                st.session_state["confirm_reset"] = False
                for key in (
                    "extracted_paper",
                    "extracted_cache",
                    "ranked_result",
                    "approved_in_batch",
                    "file_cache",
                    "current_file_name",
                    "merged_duplicates",
                ):
                    st.session_state.pop(key, None)
                _clear_question_widget_keys()
                if saved_to:
                    st.toast(f"Archived to {saved_to} & cleared bank!")
                else:
                    st.toast("Active bank cleared!")
                st.rerun()
            if rc2.button("Cancel", use_container_width=True):
                st.session_state["confirm_reset"] = False
                st.rerun()

    archives = list_archives()
    if archives:
        st.divider()
        st.subheader("Archived Subjects")
        selected_archive = st.selectbox(
            "Select Archive",
            archives,
            label_visibility="collapsed",
        )
        ac1, ac2, ac3 = st.columns([1.1, 1.1, 0.7])
        if ac1.button("Restore", use_container_width=True):
            if restore_archive(selected_archive, archive_current_first=True):
                for key in (
                    "extracted_paper",
                    "extracted_cache",
                    "ranked_result",
                    "approved_in_batch",
                    "file_cache",
                    "current_file_name",
                    "merged_duplicates",
                ):
                    st.session_state.pop(key, None)
                _clear_question_widget_keys()
                st.toast(f"Restored {selected_archive} to active bank!")
                st.rerun()

        md_content = get_archive_markdown(selected_archive)
        if md_content:
            ac2.download_button(
                "Get .md",
                data=md_content,
                file_name=selected_archive.replace(".json", ".md"),
                mime="text/markdown",
                use_container_width=True,
            )

        if ac3.button("🗑️", help="Delete this archive", use_container_width=True):
            st.session_state["confirm_del_archive"] = selected_archive
            st.rerun()

        if st.session_state.get("confirm_del_archive") == selected_archive:
            st.warning(f"Delete `{selected_archive}` permanently?")
            dc1, dc2 = st.columns(2)
            if dc1.button("Yes, Delete", type="primary", use_container_width=True):
                delete_archive(selected_archive)
                st.session_state.pop("confirm_del_archive", None)
                st.toast(f"Deleted {selected_archive}")
                st.rerun()
            if dc2.button("Cancel", key="cancel_del_arch", use_container_width=True):
                st.session_state.pop("confirm_del_archive", None)
                st.rerun()


tab_extract, tab_rank = st.tabs(["1. Extract & Verify Papers", "2. Frequency Sorter & Study Guide"])

# ==============================================================================
# TAB 1: EXTRACTION & HUMAN-IN-THE-LOOP WORKBENCH
# ==============================================================================
with tab_extract:
    uploaded_files = st.file_uploader(
        "Upload PYQ papers (PDF, PNG, JPG — select one or multiple)",
        type=["pdf", "png", "jpg", "jpeg"],
        accept_multiple_files=True,
    )

    if uploaded_files:
        if "file_cache" not in st.session_state:
            st.session_state["file_cache"] = {}
        if "approved_in_batch" not in st.session_state:
            st.session_state["approved_in_batch"] = set()
        if "extracted_cache" not in st.session_state:
            st.session_state["extracted_cache"] = {}
        if "merged_duplicates" not in st.session_state:
            st.session_state["merged_duplicates"] = {}

        for uf in uploaded_files:
            if uf.name not in st.session_state["file_cache"]:
                suffix = os.path.splitext(uf.name)[1]
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp.write(uf.getvalue())
                    st.session_state["file_cache"][uf.name] = tmp.name

        existing_bank_files = {p.get("source_file") for p in bank if p.get("source_file")}
        file_names = [uf.name for uf in uploaded_files]
        approved_count = sum(1 for fname in file_names if fname in st.session_state["approved_in_batch"])
        all_batch_done = approved_count == len(file_names)

        if not all_batch_done:
            st.session_state["review_completed_batch"] = False

        if all_batch_done and not st.session_state.get("review_completed_batch", False):
            unique_saved = len(load_bank())
            merged_map = st.session_state.get("merged_duplicates", {})
            batch_merges = {k: v for k, v in merged_map.items() if k in file_names}

            msg = f"Batch Complete! Processed {len(file_names)} uploaded file(s) → **{unique_saved} unique paper(s)** saved in Master Bank"
            if batch_merges:
                pairs_str = ", ".join(f"`{dup}` → `{orig}`" for dup, orig in batch_merges.items())
                msg += f" ({len(batch_merges)} duplicate(s) merged: {pairs_str})"
            st.success(msg + ".")

            with st.container(border=True):
                st.markdown("**Completed Batch Summary:**")
                for fname in file_names:
                    if fname in batch_merges:
                        st.markdown(f"- 🔁 `{fname}` *(merged as duplicate of `{batch_merges[fname]}`)*")
                    else:
                        st.markdown(f"- ✅ `{fname}`")

                b1, b2 = st.columns(2)
                if os.path.exists(MD_EXPORT_PATH):
                    with open(MD_EXPORT_PATH, "rb") as f:
                        b1.download_button(
                            "Download Raw Master .md",
                            data=f,
                            file_name="pyq_bank.md",
                            mime="text/markdown",
                            type="primary",
                            use_container_width=True,
                        )
                if b2.button("Re-open Workbench to Inspect Files", use_container_width=True):
                    st.session_state["review_completed_batch"] = True
                    st.rerun()
            st.info(
                "Switch to the **2. Frequency Sorter & Study Guide** tab above to cluster and rank repeated questions!"
            )
        else:
            unextracted_files = [
                f for f in file_names
                if f not in st.session_state["approved_in_batch"] and f not in st.session_state["extracted_cache"]
            ]

            if len(file_names) > 1:
                st.progress(
                    approved_count / len(file_names),
                    text=f"Batch Progress: {approved_count} of {len(file_names)} papers approved",
                )

                q_col1, q_col2 = st.columns([2.4, 1])

                def _fmt_queue_item(name: str) -> str:
                    if name in st.session_state["approved_in_batch"]:
                        if name in st.session_state.get("merged_duplicates", {}):
                            tag = f"🔁 Merged → {st.session_state['merged_duplicates'][name]}"
                        else:
                            tag = "✅ Approved"
                    elif name in st.session_state["extracted_cache"]:
                        tag = "📝 Ready to Review"
                    elif name in existing_bank_files:
                        tag = "💾 Already in Bank"
                    else:
                        tag = "⏳ Pending"
                    return f"[{tag}] {name}"

                default_idx = 0
                for i, fname in enumerate(file_names):
                    if fname not in st.session_state["approved_in_batch"]:
                        default_idx = i
                        break

                active_name = q_col1.selectbox(
                    "Batch Queue (Select paper to extract & verify)",
                    file_names,
                    index=default_idx,
                    format_func=_fmt_queue_item,
                )

                if unextracted_files:
                    if q_col2.button(
                        f"⚡ Extract All Pending ({len(unextracted_files)})",
                        use_container_width=True,
                        help="Runs dual-pass extraction sequentially across all unextracted files with rate-limit pacing",
                    ):
                        prog_bar = st.progress(0.0, text="Starting batch extraction...")
                        for idx_u, fname in enumerate(unextracted_files):
                            prog_bar.progress(
                                idx_u / len(unextracted_files),
                                text=f"Extracting ({idx_u + 1}/{len(unextracted_files)}): {fname}...",
                            )
                            fpath = st.session_state["file_cache"][fname]
                            ext_paper, ext_status = extract_paper(fpath, model_id=model_choice)
                            st.session_state["extracted_cache"][fname] = (ext_paper, ext_status)
                            if idx_u < len(unextracted_files) - 1:
                                time.sleep(2.0)
                        prog_bar.empty()
                        st.session_state.pop("current_file_name", None)
                        st.toast(f"Batch extracted {len(unextracted_files)} paper(s)! Ready for review.")
                        st.rerun()
            else:
                active_name = file_names[0]

            # Load cached extraction automatically when switching files in the queue
            if st.session_state.get("current_file_name") != active_name:
                _clear_question_widget_keys()
                st.session_state["current_file_name"] = active_name
                if active_name in st.session_state["extracted_cache"]:
                    cached_p, cached_s = st.session_state["extracted_cache"][active_name]
                    st.session_state["extracted_paper"] = cached_p
                    st.session_state["extract_status"] = cached_s
                else:
                    st.session_state.pop("extracted_paper", None)

            temp_path = st.session_state["file_cache"][active_name]
            pages_bytes = render_document_pages(temp_path, os.path.getmtime(temp_path))

            col_left, col_right = st.columns([1.05, 1.15], gap="medium")

            # LEFT PANE: Independent Scroll + Page Switcher + Zoom
            with col_left:
                hdr_l, ctrl_page, ctrl_zoom = st.columns([1.4, 1.2, 1.4])
                hdr_l.subheader("Original PYQ")

                page_options = ["All Pages"] + [f"Page {i + 1}" for i in range(len(pages_bytes))]
                selected_page = ctrl_page.selectbox(
                    "Page", page_options, index=0, label_visibility="collapsed"
                )
                zoom_pct = ctrl_zoom.slider(
                    "Zoom %", min_value=100, max_value=250, value=100, step=15, label_visibility="collapsed"
                )

                with st.container(height=pane_height, border=True):
                    indices = (
                        range(len(pages_bytes))
                        if selected_page == "All Pages"
                        else [int(selected_page.split(" ")[1]) - 1]
                    )
                    for idx in indices:
                        b64_img = base64.b64encode(pages_bytes[idx]).decode("utf-8")
                        st.markdown(
                            f"""
                            <div style="overflow-x: auto; margin-bottom: 12px; border-bottom: 1px solid #333; padding-bottom: 8px;">
                                <div style="font-size: 12px; color: #888; margin-bottom: 4px;">Page {idx + 1} of {len(pages_bytes)} ({zoom_pct}%)</div>
                                <img src="data:image/png;base64,{b64_img}" style="width: {zoom_pct}%; max-width: none; display: block;" />
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

            # RIGHT PANE: Independent Scrollable Verification & Editing
            with col_right:
                hdr_r, btn_r = st.columns([1.5, 1])
                hdr_r.subheader("Extracted Questions")
                if btn_r.button("Run Dual-Pass Extraction", type="primary", use_container_width=True):
                    with st.spinner("Running local baseline + Gemini Vision cross-check..."):
                        _clear_question_widget_keys()
                        paper, status_msg = extract_paper(temp_path, model_id=model_choice)
                        st.session_state["extracted_paper"] = paper
                        st.session_state["extract_status"] = status_msg
                        st.session_state["extracted_cache"][active_name] = (paper, status_msg)

                with st.container(height=pane_height, border=True):
                    if active_name in st.session_state["approved_in_batch"]:
                        if active_name in st.session_state.get("merged_duplicates", {}):
                            st.warning(
                                f"🔁 `{active_name}` was merged as an identical duplicate of `{st.session_state['merged_duplicates'][active_name]}`."
                            )
                        else:
                            st.info(f"✅ `{active_name}` has already been approved in this batch.")
                    elif active_name in existing_bank_files:
                        st.warning(
                            f"💾 `{active_name}` is already in your Master Bank. Re-approving will overwrite the existing entry (no duplicate will be created)."
                        )

                    if "extracted_paper" in st.session_state:
                        status_txt = st.session_state.get("extract_status", "")
                        if status_txt.startswith("FALLBACK"):
                            st.warning(status_txt)
                        else:
                            st.success(status_txt)

                        paper: PaperExtraction = st.session_state["extracted_paper"]

                        c1, c2, c3 = st.columns(3)
                        subject = c1.text_input("Subject", value=paper.subject, key=f"subj_{active_name}")
                        exam_year = c2.text_input("Year", value=paper.exam_year, key=f"year_{active_name}")
                        exam_session = c3.text_input("Session", value=paper.exam_session, key=f"sess_{active_name}")

                        edited_questions: list[ExtractedQuestion] = []
                        merge_target_idx: int | None = None

                        for idx, q in enumerate(paper.questions):
                            k_prefix = f"{active_name}_{idx}"
                            curr_no = st.session_state.get(f"qno_{k_prefix}", q.question_no)
                            curr_marks = int(st.session_state.get(f"marks_{k_prefix}", q.marks or 0))
                            curr_text = st.session_state.get(f"text_{k_prefix}", q.question_text)
                            curr_keep = st.session_state.get(f"keep_{k_prefix}", True)

                            prefix = "🚫 [SKIPPED] " if not curr_keep else ""
                            marks_suffix = f" [{curr_marks}M]" if curr_marks > 0 else ""
                            header_label = f"{prefix}{curr_no} — {curr_text}{marks_suffix}"

                            with st.expander(header_label, expanded=False):
                                q_text = st.text_area(
                                    "Edit Question Text",
                                    value=q.question_text,
                                    height=75,
                                    key=f"text_{k_prefix}",
                                )

                                qc1, qc2, qc3 = st.columns([1, 2, 1])
                                q_no = qc1.text_input("Q. No", value=q.question_no, key=f"qno_{k_prefix}")
                                q_unit = qc2.text_input("Unit / Topic", value=q.unit_or_topic, key=f"unit_{k_prefix}")
                                q_marks = qc3.number_input(
                                    "Marks",
                                    value=int(q.marks) if q.marks is not None else 0,
                                    min_value=0,
                                    step=1,
                                    key=f"marks_{k_prefix}",
                                )

                                chk1, chk2, chk3, chk4 = st.columns([1, 1, 1, 1.3])
                                is_or = chk1.checkbox("OR Choice", value=q.is_or_choice, key=f"or_{k_prefix}")
                                has_diag = chk2.checkbox("Has Diagram", value=q.has_diagram, key=f"diag_{k_prefix}")
                                keep = chk3.checkbox("Keep Question", value=True, key=f"keep_{k_prefix}")

                                if idx > 0:
                                    if chk4.button("⬆️ Merge with Above", key=f"merge_{k_prefix}", use_container_width=True):
                                        merge_target_idx = idx

                            q.question_no = q_no
                            q.unit_or_topic = q_unit
                            q.question_text = q_text.strip()
                            q.marks = int(q_marks) if q_marks > 0 else None
                            q.is_or_choice = is_or
                            q.has_diagram = has_diag

                            if keep and q.question_text:
                                edited_questions.append(q)

                        if merge_target_idx is not None:
                            prev_q = paper.questions[merge_target_idx - 1]
                            curr_q = paper.questions[merge_target_idx]
                            prev_q.question_text = f"{prev_q.question_text} {curr_q.question_text}".strip()
                            prev_q.has_diagram = prev_q.has_diagram or curr_q.has_diagram
                            if not prev_q.marks and curr_q.marks:
                                prev_q.marks = curr_q.marks
                            paper.questions.pop(merge_target_idx)
                            _clear_question_widget_keys()
                            st.rerun()

                        if st.button("Add Blank Question Row", key=f"add_row_{active_name}"):
                            paper.questions.append(
                                ExtractedQuestion(question_no="Q?", unit_or_topic="General", question_text="")
                            )
                            st.rerun()

                        st.divider()
                        if st.button(
                            "Approve & Append to Master Bank",
                            type="primary",
                            use_container_width=True,
                            key=f"approve_{active_name}",
                        ):
                            final_paper = PaperExtraction(
                                subject=subject,
                                exam_year=exam_year,
                                exam_session=exam_session,
                                questions=edited_questions,
                            )
                            res = append_approved_paper(final_paper, active_name)
                            save_action, matched_file = res if isinstance(res, tuple) else (res, None)

                            st.session_state["approved_in_batch"].add(active_name)
                            st.session_state["extracted_cache"].pop(active_name, None)

                            if save_action == "updated" and matched_file and matched_file != active_name:
                                st.session_state["merged_duplicates"][active_name] = matched_file
                            else:
                                st.session_state["merged_duplicates"].pop(active_name, None)

                            _clear_question_widget_keys()
                            if save_action == "updated" and matched_file and matched_file != active_name:
                                st.toast(f"Merged `{active_name}` into `{matched_file}` (identical questions)!")
                            else:
                                verb = "Updated" if save_action == "updated" else "Saved"
                                st.toast(f"{verb} {active_name} ({len(edited_questions)} questions)!")
                            st.session_state.pop("extracted_paper", None)
                            st.rerun()
                    else:
                        st.info("Click **Run Dual-Pass Extraction** above (or **Extract All Pending** in the queue bar) to extract questions.")

# ==============================================================================
# TAB 2: FREQUENCY SORTER & PRIORITY STUDY GUIDE
# ==============================================================================
with tab_rank:
    st.subheader("Semantic Frequency Sorter & Study Guide Generator")
    st.caption(
        "Deduplicates PDFs, merges differently worded versions of the same question across years, "
        "normalizes CO tags into topics, flags X vs. Y comparison pairs, and separates 4M–10M subjective questions from 1-mark objectives with answer keys."
    )

    source_choices = (
        ["Active Master Bank", "Upload .md / .json File(s)"]
        + [f"Archive: {a}" for a in list_archives()]
    )
    rc_top1, rc_top2, rc_top3 = st.columns([2, 1.3, 1])
    selected_source = rc_top1.selectbox("Question Bank Source", source_choices)

    uploaded_bank_files = None
    if selected_source == "Upload .md / .json File(s)":
        uploaded_bank_files = st.file_uploader(
            "Upload downloaded pyq_bank.md or archived .json file(s)",
            type=["md", "txt", "json"],
            accept_multiple_files=True,
            key="ranker_md_uploader",
        )

    if rc_top2.button("Run Frequency & Semantic Sorter", type="primary", use_container_width=True):
        target_bank: list[dict] = []
        is_active = False

        if selected_source == "Active Master Bank":
            target_bank = load_bank()
            is_active = True
        elif selected_source == "Upload .md / .json File(s)":
            if not uploaded_bank_files:
                st.warning("Upload at least one `.md` or `.json` question bank file first.")
            else:
                for uf in uploaded_bank_files:
                    raw_str = uf.getvalue().decode("utf-8", errors="ignore")
                    if uf.name.lower().endswith(".json"):
                        loaded = json.loads(raw_str)
                        if isinstance(loaded, list):
                            target_bank.extend(loaded)
                    else:
                        target_bank.extend(parse_markdown_bank(raw_str))
        else:
            arch_name = selected_source.replace("Archive: ", "", 1)
            with open(os.path.join(ARCHIVE_DIR, arch_name), "r", encoding="utf-8") as f:
                target_bank = json.load(f)

        if target_bank:
            with st.spinner("Deduplicating papers, normalizing topics & clustering repeated questions..."):
                payload, full_md, clean_md, rank_status = rank_pyq_bank(
                    bank=target_bank,
                    model_id=model_choice,
                    save_outputs=is_active,
                )
                st.session_state["ranked_result"] = {
                    "payload": payload,
                    "full_md": full_md,
                    "clean_md": clean_md,
                    "status": rank_status,
                }
        elif selected_source != "Upload .md / .json File(s)":
            st.warning("Selected source has no questions to rank.")

    if rc_top3.button("Clean Duplicate Papers", use_container_width=True, help="Removes duplicate PDFs from Active Master Bank"):
        _, removed = deduplicate_bank()
        if removed:
            st.toast(f"Removed {removed} duplicate paper(s) from Active Master Bank!")
            st.rerun()
        else:
            st.toast("No duplicate papers found in Active Master Bank.")

    if "ranked_result" in st.session_state and st.session_state["ranked_result"]["payload"]:
        res = st.session_state["ranked_result"]
        payload = res["payload"]
        full_md = res["full_md"]
        clean_md = res["clean_md"]

        st.success(res["status"])

        subj_count = sum(1 for x in payload["ranked_questions"] if not x.get("is_objective_only"))
        comp_count = sum(1 for x in payload["ranked_questions"] if x.get("is_comparison"))
        obj_count = sum(1 for x in payload["ranked_questions"] if x.get("is_objective_only"))

        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.metric("Unique Papers", payload["unique_papers_analyzed"])
        m2.metric("Dupes Filtered", payload["duplicate_papers_filtered"])
        m3.metric("Raw Questions", payload["total_raw_questions"])
        m4.metric("Subjective Topics", subj_count)
        m5.metric("Comparison Pairs", comp_count)
        m6.metric("1-Mark Objectives", obj_count)

        safe_subj = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in payload["subject"])
        dl1, dl2 = st.columns(2)
        dl1.download_button(
            "Download Clean NotebookLM Guide (.md)",
            data=clean_md,
            file_name=f"{safe_subj}_NotebookLM_Guide.md",
            mime="text/markdown",
            type="primary",
            use_container_width=True,
            help="Strips PDF filename noise and redundant MCQ option clutter for clean NotebookLM RAG answers",
        )
        dl2.download_button(
            "Download Full Audit Guide (.md)",
            data=full_md,
            file_name=f"{safe_subj}_Full_Audit_Guide.md",
            mime="text/markdown",
            use_container_width=True,
            help="Includes exact source PDF filenames and every verbatim paper wording",
        )

        with st.expander("Copy Ready-to-Use NotebookLM Prompts (Audio Podcast & Chat)", expanded=False):
            st.markdown("**1. Audio Overview (Podcast) — Paste into NotebookLM 'Customize' box:**")
            audio_prompt = (
                f"Create an engaging, exam-focused audio revision session for Eric covering the {payload['subject']} study guide. "
                "Address the listener directly as Eric throughout the episode.\n"
                "Structure & Pacing:\n"
                "1. Spend the bulk of the episode breaking down Tier 1 High-Frequency Subjective Questions first, followed by Tier 2, giving deeper architectural explanations and clear comparisons for 8M/10M topics.\n"
                "2. Whenever a topic has `[Diagram Required]`, walk Eric through the block diagram or architecture flow step-by-step verbally so he can visualize and draw it in the exam.\n"
                "3. Explicitly call out the twists and sub-questions listed under 'Exam Variations' so Eric doesn't miss any past-paper angle.\n"
                "4. Walk through the dedicated 'Comparison & Difference Pairs (X vs. Y)' section point-by-point so Eric can write clean side-by-side difference tables.\n"
                "5. Briefly summarize Tier 3 single-appearance topics, then close the episode by quizzing Eric with a fast-paced rapid-fire Q&A drill of the top 1-Mark Objectives (using the `[Ans: ...]` tags)."
            )
            st.code(audio_prompt, language="markdown")

            st.markdown("**2. Text Chat — Paste into NotebookLM Chat for Written Answers:**")
            chat_prompt = (
                f"Using the uploaded {payload['subject']} study guide, write complete, exam-ready answers for all "
                "Tier 1 High-Frequency Subjective Questions first, followed by Tier 2, and a dedicated section of side-by-side "
                "Markdown comparison tables for every item in 'Comparison & Difference Pairs (X vs. Y)'.\n"
                "Rules:\n"
                "1. Calibrate answer length and depth to the highest marks listed for each question (e.g., 4-5 clear bullet points for 4M/5M; structured headings, comparisons, and examples for 8M/10M).\n"
                "2. Whenever a question has `[Diagram Required]`, draw a clean ASCII block diagram or architecture flow alongside the explanation.\n"
                "3. Cover every sub-part mentioned in the 'Exam Variations' bullets so no twist from past papers is missed."
            )
            st.code(chat_prompt, language="markdown")

        tier_filter = st.radio(
            "Filter View",
            [
                "Tier 1: High-Frequency Subjective (3+)",
                "Tier 2: Repeated Subjective (2x)",
                "Tier 3: Single Subjective (1x)",
                "Comparison & Difference Pairs (X vs. Y)",
                "1-Mark Objective Bank",
                "All Topics",
            ],
            horizontal=True,
        )

        items = payload["ranked_questions"]
        if tier_filter.startswith("Tier 1"):
            items = [x for x in items if not x.get("is_objective_only") and x["repeat_count"] >= 3]
        elif tier_filter.startswith("Tier 2"):
            items = [x for x in items if not x.get("is_objective_only") and x["repeat_count"] == 2]
        elif tier_filter.startswith("Tier 3"):
            items = [x for x in items if not x.get("is_objective_only") and x["repeat_count"] == 1]
        elif tier_filter.startswith("Comparison"):
            items = [x for x in items if x.get("is_comparison")]
        elif tier_filter.startswith("1-Mark"):
            items = [x for x in items if x.get("is_objective_only")]

        st.markdown(f"**Showing {len(items)} ranked item(s):**")
        for idx, item in enumerate(items, start=1):
            marks_str = (
                f" | {'/'.join(str(m) + 'M' for m in item['marks_variants'])}"
                if item["marks_variants"]
                else ""
            )
            diag_str = " | 📊 Diagram" if item["has_diagram"] else ""
            comp_str = " | ⚖️ Compare" if item.get("is_comparison") else ""
            ans_str = f" → [Ans: {item['short_answer']}]" if item.get("short_answer") else ""
            badge = "🔥" if item["repeat_count"] >= 3 else ("⭐" if item["repeat_count"] == 2 else "•")
            title = f"{badge} #{idx} [{item['repeat_count']}x{marks_str}{diag_str}{comp_str}] {item['canonical_question']}{ans_str}"

            with st.expander(title, expanded=(item["repeat_count"] >= 3 and idx <= 5)):
                st.markdown(f"**Topic:** `{item['unit_or_topic']}`")
                if item.get("comparison_pairs"):
                    st.info("⚖️ **Comparison Pair(s):** " + " • ".join(item["comparison_pairs"]))
                if item.get("short_answer"):
                    st.markdown(f"**Quick Answer:** `{item['short_answer']}`")
                st.markdown(f"**Appeared In:** {', '.join(item['papers'])}")
                st.markdown("**Exact Exam Wordings:**")
                for v in item["variants"]:
                    vm = f" [{v['marks']}M]" if v.get("marks") else ""
                    st.markdown(f"- *{v['paper']} — {v['question_no']}{vm}:* {v['text']}")
    else:
        st.info(
            "Select a question bank above (Active Master Bank, Upload .md / .json File(s), or an Archived Subject) "
            "and click **Run Frequency & Semantic Sorter** to generate your priority-ranked study guide."
        )


if __name__ == "__main__":
    import sys
    from streamlit.web import cli as stcli

    if not st.runtime.exists():
        sys.argv = ["streamlit", "run", __file__]
        sys.exit(stcli.main())
