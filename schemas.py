from pydantic import BaseModel, Field
from typing import List, Optional


class ExtractedQuestion(BaseModel):
    question_no: str = Field(description="Question number and sub-part, e.g., 'Q.1 (a)' or 'Q.7 b)'")
    unit_or_topic: str = Field(description="Inferred syllabus unit or core topic name")
    question_text: str = Field(description="Clean, complete question text with wrapped lines merged")
    marks: int | None = Field(default=None, description="Marks allocated to this specific question/sub-part")
    is_or_choice: bool = Field(default=False, description="True if this is an internal 'OR' alternative")
    has_diagram: bool = Field(default=False, description="True if question references a diagram, figure, or circuit")


class PaperExtraction(BaseModel):
    subject: str = Field(description="Full subject name")
    exam_year: str = Field(description="Exam year, e.g., '2024', '2023'")
    exam_session: str = Field(description="Exam session, e.g., 'Nov/Dec', 'May/June', 'Odd', 'Even'")
    questions: list[ExtractedQuestion] = Field(description="All extracted questions in logical exam order")


# --- Ranker & Semantic Clustering Schemas ---

class QuestionClusterAssignment(BaseModel):
    canonical_question: str = Field(
        description="Clean, standardized exam-ready phrasing representing all merged variants (expand any '_____' blanks into full statements)"
    )
    unit_or_topic: str = Field(
        description="Clean syllabus unit or topic name (replace 'Unclassified' or CO codes with the real topic)"
    )
    short_answer: str | None = Field(
        default=None,
        description="For 1-mark objectives (MCQs, True/False, Fill-in-the-Blanks, abbreviations), provide the exact concise answer (e.g., 'False', 'Virtual Machine', 'Service Level Agreement'). Leave null for multi-mark subjective questions."
    )
    is_comparison: bool = Field(
        default=False,
        description="True if this subjective cluster asks to compare/differentiate two concepts OR groups two contrasting sub-topics together (e.g., Hardware vs. Software Virtualization, Public vs. Private Cloud, List vs. Tuple)."
    )
    comparison_pairs: list[str] = Field(
        default_factory=list,
        description="Explicit 'X vs. Y' pair labels whenever is_comparison is True (e.g., ['Hardware Virtualization vs. Software Virtualization']). Empty list otherwise."
    )
    question_ids: list[int] = Field(
        description="List of integer IDs from the input list that ask the exact same core concept"
    )


class SemanticClusterResult(BaseModel):
    clusters: list[QuestionClusterAssignment] = Field(
        description="Complete partition of every input question ID into semantic clusters"
    )
