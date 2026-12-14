import json
import time
from typing import Callable, TypeVar

from groq import Groq
from pydantic import BaseModel, Field

T = TypeVar("T", bound=BaseModel)


# ==========================================
# 1. STRUCTURED SCHEMAS (STAGE CONTRACTS)
# ==========================================

class LearnerProfile(BaseModel):
    level: str = Field(description="Beginner, Intermediate, or Advanced")
    goal: str = Field(description="Exam Prep, Deep Mastery, or Quick Revision")
    num_flashcards: int
    num_questions: int


class ConceptNode(BaseModel):
    concept: str
    importance: str = Field(description="Core, Supporting, or Advanced")
    misconception_to_avoid: str


class StudyPlan(BaseModel):
    topic_title: str
    estimated_study_minutes: int
    learning_objectives: list[str]
    concept_map: list[ConceptNode]
    pedagogical_strategy: str = Field(
        description="How explanations and questions should be tailored to the learner profile"
    )


class Flashcard(BaseModel):
    concept_tag: str
    question: str
    answer: str
    memory_hook: str = Field(description="Mnemonic, analogy, or quick recall cue")


class StudyContent(BaseModel):
    executive_summary: str
    structured_notes_markdown: str = Field(
        description="Well-organized Markdown notes with headings, bullet points, and examples"
    )
    flashcards: list[Flashcard]


class QuizQuestion(BaseModel):
    bloom_level: str = Field(description="Recall, Application, or Analysis")
    question: str
    options: list[str] = Field(description="Exactly 4 distinct answer choices")
    correct_answer: str
    explanation: str


class AssessmentSuite(BaseModel):
    quiz: list[QuizQuestion]
    open_ended_prompts: list[str] = Field(
        description="2-3 synthesis questions for self-explanation"
    )


class QualityReview(BaseModel):
    grounding_score: int = Field(description="1-10 score for factual accuracy against source text")
    calibration_score: int = Field(description="1-10 score for alignment with learner level/goal")
    issues_found: list[str]
    revision_instructions: str = Field(
        description="Concrete fixes for the refinement agent to execute"
    )


class FinalStudyPack(BaseModel):
    topic_title: str
    estimated_study_minutes: int
    learning_objectives: list[str]
    structured_notes_markdown: str
    flashcards: list[Flashcard]
    quiz: list[QuizQuestion]
    open_ended_prompts: list[str]
    refinement_changelog: list[str] = Field(
        description="Summary of improvements made during the refinement stage"
    )


class WorkflowContext(BaseModel):
    """Shared state object passed across all 5 pipeline stages."""
    source_text: str
    profile: LearnerProfile
    plan: StudyPlan | None = None
    content: StudyContent | None = None
    assessment: AssessmentSuite | None = None
    review: QualityReview | None = None
    final_pack: FinalStudyPack | None = None
    stage_logs: list[str] = Field(default_factory=list)
    errors: dict[str, str] = Field(default_factory=dict)


# ==========================================
# 2. RESILIENT GROQ EXECUTION ENGINE
# ==========================================

def call_structured_stage(
    client: Groq,
    model_name: str,
    system_instruction: str,
    prompt: str,
    response_schema: type[T],
    temperature: float = 0.25,
    max_retries: int = 3,
) -> T:
    """Executes a Groq chat completion with JSON mode, schema guidance, retries, and Pydantic validation."""
    last_error: Exception | None = None
    schema_json = json.dumps(response_schema.model_json_schema(), indent=2)
    full_system_prompt = (
        f"{system_instruction}\n\n"
        f"Return ONLY a single valid JSON object that strictly conforms to this JSON Schema:\n"
        f"{schema_json}"
    )

    for attempt in range(1, max_retries + 1):
        try:
            completion = client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": full_system_prompt},
                    {"role": "user", "content": prompt},
                ],
                response_format={"type": "json_object"},
                temperature=temperature,
            )
            raw_content = completion.choices[0].message.content if completion.choices else None
            if not raw_content:
                raise ValueError("Groq returned an empty response.")
            return response_schema.model_validate_json(raw_content)
        except Exception as exc:
            last_error = exc
            if attempt < max_retries:
                time.sleep(1.5 * attempt)

    raise RuntimeError(f"Stage failed after {max_retries} attempts: {last_error}")


# ==========================================
# 3. FIVE-STAGE WORKFLOW DEFINITIONS
# ==========================================

def stage_1_planning(client: Groq, model: str, ctx: WorkflowContext) -> StudyPlan:
    system_msg = (
        "You are an expert Curriculum Architect. Analyze the source text and design a "
        "personalized learning blueprint calibrated to the student's level and goal."
    )
    prompt = (
        f"LEARNER PROFILE:\n{ctx.profile.model_dump_json(indent=2)}\n\n"
        f"SOURCE MATERIAL:\n{ctx.source_text}"
    )
    return call_structured_stage(client, model, system_msg, prompt, StudyPlan, temperature=0.2)


def stage_2_content_generation(client: Groq, model: str, ctx: WorkflowContext) -> StudyContent:
    assert ctx.plan is not None
    system_msg = (
        "You are an Instructional Designer. Follow the Curriculum Plan strictly to write "
        "clear, structured study notes and active-recall flashcards grounded in the source text."
    )
    prompt = (
        f"LEARNER PROFILE:\n{ctx.profile.model_dump_json(indent=2)}\n\n"
        f"APPROVED STUDY PLAN:\n{ctx.plan.model_dump_json(indent=2)}\n\n"
        f"Generate exactly {ctx.profile.num_flashcards} flashcards.\n\n"
        f"SOURCE MATERIAL:\n{ctx.source_text}"
    )
    return call_structured_stage(client, model, system_msg, prompt, StudyContent, temperature=0.35)


def stage_3_assessment(client: Groq, model: str, ctx: WorkflowContext) -> AssessmentSuite:
    assert ctx.plan is not None and ctx.content is not None
    system_msg = (
        "You are an Assessment Specialist. Create diagnostic multiple-choice questions across "
        "Bloom's taxonomy levels (Recall, Application, Analysis) and open-ended synthesis prompts. "
        "Ensure correct_answer matches one of the 4 options verbatim."
    )
    prompt = (
        f"LEARNER PROFILE:\n{ctx.profile.model_dump_json(indent=2)}\n\n"
        f"STUDY PLAN:\n{ctx.plan.model_dump_json(indent=2)}\n\n"
        f"GENERATED NOTES:\n{ctx.content.structured_notes_markdown}\n\n"
        f"Generate exactly {ctx.profile.num_questions} multiple-choice questions."
    )
    return call_structured_stage(client, model, system_msg, prompt, AssessmentSuite, temperature=0.3)


def stage_4_review(client: Groq, model: str, ctx: WorkflowContext) -> QualityReview:
    assert ctx.plan is not None and ctx.content is not None and ctx.assessment is not None
    system_msg = (
        "You are a Strict Academic Quality Reviewer. Audit the generated notes, flashcards, and "
        "quiz against the original source material. Flag hallucinations, ambiguous quiz distractors, "
        "or difficulty mismatches."
    )
    prompt = (
        f"LEARNER PROFILE:\n{ctx.profile.model_dump_json(indent=2)}\n\n"
        f"SOURCE MATERIAL:\n{ctx.source_text}\n\n"
        f"DRAFT CONTENT:\n{ctx.content.model_dump_json(indent=2)}\n\n"
        f"DRAFT ASSESSMENT:\n{ctx.assessment.model_dump_json(indent=2)}"
    )
    return call_structured_stage(client, model, system_msg, prompt, QualityReview, temperature=0.1)


def stage_5_refinement(
    client: Groq,
    model: str,
    ctx: WorkflowContext,
    user_feedback: str | None = None,
) -> FinalStudyPack:
    assert ctx.plan is not None and ctx.content is not None and ctx.assessment is not None
    system_msg = (
        "You are a Senior Editor & Pedagogical Refiner. Produce the polished, final study pack by "
        "incorporating all quality review fixes and any explicit learner feedback while preserving "
        "strict factual fidelity to the source material."
    )
    review_block = (
        ctx.review.model_dump_json(indent=2)
        if ctx.review is not None
        else "No automated review available; polish clarity and formatting."
    )
    feedback_block = user_feedback.strip() if user_feedback else "None"

    prompt = (
        f"STUDY PLAN:\n{ctx.plan.model_dump_json(indent=2)}\n\n"
        f"DRAFT CONTENT:\n{ctx.content.model_dump_json(indent=2)}\n\n"
        f"DRAFT ASSESSMENT:\n{ctx.assessment.model_dump_json(indent=2)}\n\n"
        f"QUALITY REVIEW REPORT:\n{review_block}\n\n"
        f"ADDITIONAL USER REFINEMENT REQUEST:\n{feedback_block}"
    )
    return call_structured_stage(client, model, system_msg, prompt, FinalStudyPack, temperature=0.25)


def build_fallback_pack(ctx: WorkflowContext) -> FinalStudyPack:
    """Graceful degradation if Stage 5 fails after Stages 1-3 succeed."""
    assert ctx.plan is not None and ctx.content is not None and ctx.assessment is not None
    return FinalStudyPack(
        topic_title=ctx.plan.topic_title,
        estimated_study_minutes=ctx.plan.estimated_study_minutes,
        learning_objectives=ctx.plan.learning_objectives,
        structured_notes_markdown=ctx.content.structured_notes_markdown,
        flashcards=ctx.content.flashcards,
        quiz=ctx.assessment.quiz,
        open_ended_prompts=ctx.assessment.open_ended_prompts,
        refinement_changelog=["Fallback assembled directly from Stages 1–3 outputs."],
    )


# ==========================================
# 4. WORKFLOW ORCHESTRATOR & EXPORT HELPERS
# ==========================================

def run_study_pack_workflow(
    api_key: str,
    model_name: str,
    source_text: str,
    profile: LearnerProfile,
    on_progress: Callable[[str], None] | None = None,
) -> WorkflowContext:
    """Runs the 5-stage pipeline on Groq and emits progress strings via `on_progress`."""
    client = Groq(api_key=api_key)
    ctx = WorkflowContext(source_text=source_text, profile=profile)

    def notify(msg: str) -> None:
        if on_progress is not None:
            on_progress(msg)

    notify("🧭 **Stage 1/5 — Planning:** Analyzing concepts & learner calibration...")
    ctx.plan = stage_1_planning(client, model_name, ctx)
    ctx.stage_logs.append(f"Stage 1 Complete: Identified {len(ctx.plan.concept_map)} key concepts.")

    notify("📝 **Stage 2/5 — Content Generation:** Writing structured notes & flashcards...")
    ctx.content = stage_2_content_generation(client, model_name, ctx)
    ctx.stage_logs.append(f"Stage 2 Complete: Generated {len(ctx.content.flashcards)} flashcards.")

    notify("🎯 **Stage 3/5 — Assessment:** Designing Bloom-calibrated quiz & prompts...")
    ctx.assessment = stage_3_assessment(client, model_name, ctx)
    ctx.stage_logs.append(f"Stage 3 Complete: Generated {len(ctx.assessment.quiz)} quiz questions.")

    notify("🔍 **Stage 4/5 — Quality Review:** Auditing factual grounding & difficulty...")
    try:
        ctx.review = stage_4_review(client, model_name, ctx)
        ctx.stage_logs.append(
            f"Stage 4 Complete: Grounding {ctx.review.grounding_score}/10, "
            f"Calibration {ctx.review.calibration_score}/10."
        )
    except Exception as exc:
        ctx.errors["review"] = str(exc)
        ctx.stage_logs.append("Stage 4 Warning: Quality critic skipped due to error; proceeding with draft.")

    notify("✨ **Stage 5/5 — Refinement:** Polishing final study pack...")
    try:
        ctx.final_pack = stage_5_refinement(client, model_name, ctx)
        ctx.stage_logs.append("Stage 5 Complete: Final study pack refined.")
    except Exception as exc:
        ctx.errors["refinement"] = str(exc)
        ctx.final_pack = build_fallback_pack(ctx)
        ctx.stage_logs.append("Stage 5 Warning: Used fallback assembly from Stages 1–3.")

    return ctx


def refine_existing_context(
    api_key: str,
    model_name: str,
    ctx: WorkflowContext,
    user_feedback: str,
) -> WorkflowContext:
    """Re-runs Stage 5 on an existing WorkflowContext using explicit user instructions."""
    client = Groq(api_key=api_key)
    ctx.final_pack = stage_5_refinement(
        client=client,
        model=model_name,
        ctx=ctx,
        user_feedback=user_feedback,
    )
    ctx.stage_logs.append(f"Manual Refinement Applied: {user_feedback.strip()}")
    return ctx


def export_markdown(pack: FinalStudyPack) -> str:
    lines = [
        f"# {pack.topic_title}",
        f"*Estimated Study Time: {pack.estimated_study_minutes} mins*",
        "",
        "## Learning Objectives",
        *[f"- {obj}" for obj in pack.learning_objectives],
        "",
        "## Study Notes",
        pack.structured_notes_markdown,
        "",
        "## Flashcards",
    ]
    for i, c in enumerate(pack.flashcards, 1):
        lines.extend([
            f"### Card {i} [{c.concept_tag}]",
            f"- **Q:** {c.question}",
            f"- **A:** {c.answer}",
            f"- **Memory Hook:** {c.memory_hook}",
            "",
        ])
    lines.append("## Practice Quiz")
    for i, q in enumerate(pack.quiz, 1):
        lines.append(f"**{i}. [{q.bloom_level}] {q.question}**")
        lines.extend([f"- {opt}" for opt in q.options])
        lines.extend([f"- **Correct Answer:** {q.correct_answer}", f"- **Explanation:** {q.explanation}", ""])

    lines.append("## Synthesis Prompts")
    lines.extend([f"- {p}" for p in pack.open_ended_prompts])
    return "\n".join(lines)
