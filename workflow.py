import json
import time
from typing import Callable, TypeVar

from groq import Groq
from pydantic import BaseModel, Field

T = TypeVar("T", bound=BaseModel)

EXCLUDED_MODEL_PREFIXES = ("whisper", "meta-llama/llama-prompt-guard")


# ==========================================
# 1. LEARNER-FIRST & PEDAGOGICAL SCHEMAS
# ==========================================

class StudentProfile(BaseModel):
    student_name: str = Field(default="Student")
    background: str = Field(description="e.g., High School, CS Undergrad, Medical Student, Self-Learner")
    prior_knowledge: str = Field(description="Complete Beginner, Know the Basics, or Intermediate")
    teaching_style: str = Field(
        description="Everyday Analogies & Simple English, Step-by-Step Textbook Clarity, or Exam-Focused & Concise"
    )
    specific_struggle: str = Field(
        default="",
        description="Specific topic or angle the student finds confusing",
    )
    goal: str = Field(description="Understand from Scratch, Exam Prep, or Quick Revision")
    num_flashcards: int = 6
    num_questions: int = 5


class ConceptLesson(BaseModel):
    concept_name: str
    basic_definition: str = Field(
        description="Clear, jargon-free 1-2 sentence definition a beginner immediately understands"
    )
    everyday_analogy: str = Field(
        description="Relatable real-world analogy that makes the concept click"
    )
    step_by_step_explanation: list[str] = Field(
        description="3-5 logical, numbered steps building from intuition to deeper mechanics"
    )
    worked_example: str = Field(
        description="Concrete example showing the concept in action"
    )
    common_mistake: str = Field(
        description="Typical misconception students have and how to avoid it"
    )


class StudyPlan(BaseModel):
    topic_title: str
    welcome_note: str = Field(
        description="Warm 2-sentence note addressing the student by background and setting up the lesson"
    )
    big_picture_hook: str = Field(
        description="Why this topic matters in the real world before diving into definitions"
    )
    estimated_study_minutes: int
    learning_objectives: list[str]
    concept_sequence: list[str] = Field(
        description="Ordered list of concepts from foundational to advanced"
    )


class Flashcard(BaseModel):
    concept_tag: str
    question: str
    answer: str
    memory_hook: str


class StudyContent(BaseModel):
    concept_lessons: list[ConceptLesson] = Field(
        description="Progressive lessons following the exact concept_sequence"
    )
    quick_summary_table_markdown: str = Field(
        description="Compact Markdown cheat-sheet table summarizing all key concepts"
    )
    flashcards: list[Flashcard]


class QuizQuestion(BaseModel):
    bloom_level: str = Field(description="Recall, Application, or Analysis")
    question: str
    options: list[str] = Field(description="Exactly 4 distinct answer choices")
    correct_answer: str
    explanation: str = Field(description="Explains why the answer is right AND why distractors are wrong")


class AssessmentSuite(BaseModel):
    quiz: list[QuizQuestion]
    self_check_prompts: list[str] = Field(
        description="2-3 'teach it back in your own words' prompts"
    )


class QualityReview(BaseModel):
    clarity_score: int = Field(description="1-10 score for how easy and intuitive the explanations are")
    grounding_score: int = Field(description="1-10 score for accuracy against source material")
    issues_found: list[str]
    revision_instructions: str


class FinalStudyPack(BaseModel):
    topic_title: str
    welcome_note: str
    big_picture_hook: str
    estimated_study_minutes: int
    learning_objectives: list[str]
    concept_lessons: list[ConceptLesson]
    quick_summary_table_markdown: str
    flashcards: list[Flashcard]
    quiz: list[QuizQuestion]
    self_check_prompts: list[str]
    refinement_changelog: list[str]


class WorkflowContext(BaseModel):
    source_text: str
    profile: StudentProfile
    plan: StudyPlan | None = None
    content: StudyContent | None = None
    assessment: AssessmentSuite | None = None
    review: QualityReview | None = None
    final_pack: FinalStudyPack | None = None
    stage_logs: list[str] = Field(default_factory=list)
    errors: dict[str, str] = Field(default_factory=dict)


# ==========================================
# 2. GROQ MODEL DISCOVERY & RESILIENT CALLER
# ==========================================

def fetch_available_groq_models(api_key: str) -> list[str]:
    """Fetches active chat-capable models from Groq for the user's API key."""
    client = Groq(api_key=api_key)
    models_page = client.models.list()
    model_ids: list[str] = []

    for item in models_page.data:
        model_id = getattr(item, "id", "")
        if not model_id:
            continue
        lowered = model_id.lower()
        if any(lowered.startswith(prefix) for prefix in EXCLUDED_MODEL_PREFIXES):
            continue
        if "safeguard" in lowered or "orpheus" in lowered or "llama-3.3" in lowered:
            continue
        model_ids.append(model_id)

    preferred_order = [
        "openai/gpt-oss-120b",
        "openai/gpt-oss-20b",
        "qwen/qwen3.8-27b",
    ]
    ordered = [m for m in preferred_order if m in model_ids]
    remaining = sorted(m for m in model_ids if m not in ordered)
    return ordered + remaining


def call_structured_stage(
    client: Groq,
    model_name: str,
    system_instruction: str,
    prompt: str,
    response_schema: type[T],
    temperature: float = 0.3,
    max_retries: int = 3,
) -> T:
    last_error: Exception | None = None
    schema_json = json.dumps(response_schema.model_json_schema(), indent=2)
    full_system_prompt = (
        f"{system_instruction}\n\n"
        f"Return ONLY a single valid JSON object matching this exact JSON Schema:\n"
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
                raise ValueError("Empty response from Groq.")
            return response_schema.model_validate_json(raw_content)
        except Exception as exc:
            last_error = exc
            if attempt < max_retries:
                time.sleep(1.5 * attempt)

    raise RuntimeError(f"Stage failed after {max_retries} attempts: {last_error}")


# ==========================================
# 3. FIVE-STAGE MENTORSHIP PIPELINE
# ==========================================

def stage_1_planning(client: Groq, model: str, ctx: WorkflowContext) -> StudyPlan:
    system_msg = (
        "You are a warm, perceptive human teacher who gets to know the student BEFORE teaching. "
        "Design a learning roadmap that starts with the big picture, respects their prior knowledge, "
        "addresses their specific struggle, and orders concepts from simplest foundation to complex ideas."
    )
    prompt = (
        f"STUDENT PROFILE:\n{ctx.profile.model_dump_json(indent=2)}\n\n"
        f"STUDY MATERIAL:\n{ctx.source_text}"
    )
    return call_structured_stage(client, model, system_msg, prompt, StudyPlan, temperature=0.25)


def stage_2_content_generation(client: Groq, model: str, ctx: WorkflowContext) -> StudyContent:
    assert ctx.plan is not None
    system_msg = (
        "You are an extraordinary mentor and explainer. Never dump dry textbook walls of text. "
        "For EVERY concept in concept_sequence, teach in this exact progression:\n"
        "1. Basic Definition (simple, crystal-clear, zero unnecessary jargon)\n"
        "2. Everyday Analogy (connect to something familiar in real life)\n"
        "3. Step-by-Step Explanation (build intuition logically step by step)\n"
        "4. Worked Example (concrete walkthrough)\n"
        "5. Common Mistake (what traps learners)\n"
        "Match the student's background, prior knowledge, and preferred teaching style."
    )
    prompt = (
        f"STUDENT PROFILE:\n{ctx.profile.model_dump_json(indent=2)}\n\n"
        f"LESSON ROADMAP:\n{ctx.plan.model_dump_json(indent=2)}\n\n"
        f"Create {ctx.profile.num_flashcards} active-recall flashcards.\n\n"
        f"SOURCE MATERIAL:\n{ctx.source_text}"
    )
    return call_structured_stage(client, model, system_msg, prompt, StudyContent, temperature=0.35)


def stage_3_assessment(client: Groq, model: str, ctx: WorkflowContext) -> AssessmentSuite:
    assert ctx.plan is not None and ctx.content is not None
    system_msg = (
        "You are a supportive tutor creating diagnostic practice questions. "
        "Test real understanding (Recall, Application, Analysis), not rote memorization. "
        "Ensure correct_answer matches one of the 4 options verbatim, and explain clearly."
    )
    prompt = (
        f"STUDENT PROFILE:\n{ctx.profile.model_dump_json(indent=2)}\n\n"
        f"LESSONS TAUGHT:\n{ctx.content.model_dump_json(indent=2)}\n\n"
        f"Generate exactly {ctx.profile.num_questions} multiple-choice questions."
    )
    return call_structured_stage(client, model, system_msg, prompt, AssessmentSuite, temperature=0.3)


def stage_4_review(client: Groq, model: str, ctx: WorkflowContext) -> QualityReview:
    assert ctx.plan is not None and ctx.content is not None and ctx.assessment is not None
    system_msg = (
        "You are a Master Educator reviewing a lesson before giving it to a student. "
        "Check if any definition is too robotic or jargon-heavy, if analogies actually make sense, "
        "and if everything stays faithful to the source material."
    )
    prompt = (
        f"STUDENT PROFILE:\n{ctx.profile.model_dump_json(indent=2)}\n\n"
        f"SOURCE MATERIAL:\n{ctx.source_text}\n\n"
        f"DRAFT LESSONS:\n{ctx.content.model_dump_json(indent=2)}\n\n"
        f"DRAFT QUIZ:\n{ctx.assessment.model_dump_json(indent=2)}"
    )
    return call_structured_stage(client, model, system_msg, prompt, QualityReview, temperature=0.15)


def stage_5_refinement(
    client: Groq,
    model: str,
    ctx: WorkflowContext,
    user_feedback: str | None = None,
) -> FinalStudyPack:
    assert ctx.plan is not None and ctx.content is not None and ctx.assessment is not None
    system_msg = (
        "You are the Lead Mentor polishing the final personalized lesson. "
        "Apply all quality review improvements and any direct request from the student. "
        "Keep the tone human, clear, encouraging, and structured: Basic Definition -> Analogy -> "
        "Step-by-Step Explanation -> Worked Example -> Common Mistake."
    )
    review_block = (
        ctx.review.model_dump_json(indent=2)
        if ctx.review is not None
        else "Polish clarity, warmth, and step-by-step progression."
    )
    feedback_block = user_feedback.strip() if user_feedback else "None"

    prompt = (
        f"STUDENT PROFILE:\n{ctx.profile.model_dump_json(indent=2)}\n\n"
        f"PLAN:\n{ctx.plan.model_dump_json(indent=2)}\n\n"
        f"CONTENT:\n{ctx.content.model_dump_json(indent=2)}\n\n"
        f"ASSESSMENT:\n{ctx.assessment.model_dump_json(indent=2)}\n\n"
        f"REVIEW REPORT:\n{review_block}\n\n"
        f"STUDENT REQUEST:\n{feedback_block}"
    )
    return call_structured_stage(client, model, system_msg, prompt, FinalStudyPack, temperature=0.3)


def build_fallback_pack(ctx: WorkflowContext) -> FinalStudyPack:
    assert ctx.plan is not None and ctx.content is not None and ctx.assessment is not None
    return FinalStudyPack(
        topic_title=ctx.plan.topic_title,
        welcome_note=ctx.plan.welcome_note,
        big_picture_hook=ctx.plan.big_picture_hook,
        estimated_study_minutes=ctx.plan.estimated_study_minutes,
        learning_objectives=ctx.plan.learning_objectives,
        concept_lessons=ctx.content.concept_lessons,
        quick_summary_table_markdown=ctx.content.quick_summary_table_markdown,
        flashcards=ctx.content.flashcards,
        quiz=ctx.assessment.quiz,
        self_check_prompts=ctx.assessment.self_check_prompts,
        refinement_changelog=["Assembled directly from Stages 1–3."],
    )


def run_study_pack_workflow(
    api_key: str,
    model_name: str,
    source_text: str,
    profile: StudentProfile,
    on_progress: Callable[[str], None] | None = None,
) -> WorkflowContext:
    client = Groq(api_key=api_key)
    ctx = WorkflowContext(source_text=source_text, profile=profile)

    def notify(msg: str) -> None:
        if on_progress is not None:
            on_progress(msg)

    notify("🧭 **Stage 1/5 — Understanding You & Mapping Concepts...**")
    ctx.plan = stage_1_planning(client, model_name, ctx)
    ctx.stage_logs.append(f"Stage 1 Complete: Ordered {len(ctx.plan.concept_sequence)} concepts.")

    notify("📖 **Stage 2/5 — Crafting Definitions, Analogies & Step-by-Step Lessons...**")
    ctx.content = stage_2_content_generation(client, model_name, ctx)
    ctx.stage_logs.append(f"Stage 2 Complete: Built {len(ctx.content.concept_lessons)} progressive lessons.")

    notify("🎯 **Stage 3/5 — Designing Practice Quiz & Self-Check Prompts...**")
    ctx.assessment = stage_3_assessment(client, model_name, ctx)
    ctx.stage_logs.append(f"Stage 3 Complete: Generated {len(ctx.assessment.quiz)} quiz questions.")

    notify("🔍 **Stage 4/5 — Checking Clarity & Jargon Level...**")
    try:
        ctx.review = stage_4_review(client, model_name, ctx)
        ctx.stage_logs.append(
            f"Stage 4 Complete: Clarity {ctx.review.clarity_score}/10, Grounding {ctx.review.grounding_score}/10."
        )
    except Exception as exc:
        ctx.errors["review"] = str(exc)
        ctx.stage_logs.append("Stage 4 Warning: Skipped reviewer step due to transient error.")

    notify("✨ **Stage 5/5 — Polishing Your Personalized Study Guide...**")
    try:
        ctx.final_pack = stage_5_refinement(client, model_name, ctx)
        ctx.stage_logs.append("Stage 5 Complete: Final guide ready.")
    except Exception as exc:
        ctx.errors["refinement"] = str(exc)
        ctx.final_pack = build_fallback_pack(ctx)
        ctx.stage_logs.append("Stage 5 Warning: Used fallback assembly.")

    return ctx


def refine_existing_context(
    api_key: str,
    model_name: str,
    ctx: WorkflowContext,
    user_feedback: str,
) -> WorkflowContext:
    client = Groq(api_key=api_key)
    ctx.final_pack = stage_5_refinement(
        client=client,
        model=model_name,
        ctx=ctx,
        user_feedback=user_feedback,
    )
    ctx.stage_logs.append(f"Student Refinement Applied: {user_feedback.strip()}")
    return ctx


def ask_tutor_followup(
    api_key: str,
    model_name: str,
    ctx: WorkflowContext,
    chat_history: list[dict[str, str]],
    question: str,
) -> str:
    """Conversational tutor that remembers the student's profile and generated lesson."""
    assert ctx.final_pack is not None
    client = Groq(api_key=api_key)
    system_prompt = (
        f"You are {ctx.profile.student_name}'s personal tutor. "
        f"Background: {ctx.profile.background} | Level: {ctx.profile.prior_knowledge} | "
        f"Preferred Style: {ctx.profile.teaching_style}.\n"
        f"Always teach in a human, step-by-step way: start with a simple intuition or definition, "
        f"give a relatable example, and directly answer their follow-up question based on this lesson:\n\n"
        f"LESSON CONTEXT:\n{ctx.final_pack.model_dump_json()}"
    )
    messages = [{"role": "system", "content": system_prompt}]
    messages.extend(chat_history[-6:])
    messages.append({"role": "user", "content": question})

    completion = client.chat.completions.create(
        model=model_name,
        messages=messages,
        temperature=0.4,
    )
    return completion.choices[0].message.content or "Could not generate an answer."


def export_markdown(pack: FinalStudyPack) -> str:
    lines = [
        f"# {pack.topic_title}",
        f"*{pack.welcome_note}*",
        "",
        f"> **Why This Matters:** {pack.big_picture_hook}",
        "",
        "## Learning Objectives",
        *[f"- {obj}" for obj in pack.learning_objectives],
        "",
        "## Step-by-Step Concept Lessons",
    ]
    for idx, lesson in enumerate(pack.concept_lessons, 1):
        lines.extend([
            f"### {idx}. {lesson.concept_name}",
            f"- **Basic Definition:** {lesson.basic_definition}",
            f"- **Everyday Analogy:** {lesson.everyday_analogy}",
            "- **Step-by-Step Explanation:**",
            *[f"  {s_idx}. {step}" for s_idx, step in enumerate(lesson.step_by_step_explanation, 1)],
            f"- **Worked Example:** {lesson.worked_example}",
            f"- **Common Mistake to Avoid:** {lesson.common_mistake}",
            "",
        ])
    lines.extend(["## Quick Cheat-Sheet", pack.quick_summary_table_markdown, "", "## Flashcards"])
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

    return "\n".join(lines)
