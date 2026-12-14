import os
import streamlit as st

from workflow import (
    LearnerProfile,
    WorkflowContext,
    export_markdown,
    refine_existing_context,
    run_study_pack_workflow,
)


def get_api_key() -> str | None:
    if "GROQ_API_KEY" in st.secrets:
        return st.secrets["GROQ_API_KEY"]
    return os.environ.get("GROQ_API_KEY")


st.set_page_config(page_title="Agentic AI Study Pack Generator", page_icon="🧠", layout="wide")
st.title("🧠 Multi-Stage AI Study Pack Generator (Groq)")
st.caption("5-Stage Agentic Pipeline: Planning → Content Generation → Assessment → Quality Review → Refinement")

with st.sidebar:
    st.header("Pipeline Configuration")
    model_name = st.selectbox(
        "Groq Model",
        options=[
            "llama-3.3-70b-versatile",
            "llama-3.1-8b-instant",
            "openai/gpt-oss-120b",
        ],
        index=0,
    )
    level = st.selectbox("Learner Level", ["Beginner", "Intermediate", "Advanced"], index=1)
    goal = st.selectbox("Study Goal", ["Exam Prep", "Deep Mastery", "Quick Revision"], index=0)
    num_flashcards = st.slider("Flashcards", min_value=3, max_value=15, value=6)
    num_questions = st.slider("Quiz Questions", min_value=2, max_value=10, value=5)

    st.divider()
    manual_api_key = st.text_input("Groq API Key (if not in Secrets)", type="password")

api_key = manual_api_key.strip() or get_api_key()

source_notes = st.text_area(
    "Paste Lecture Notes, Article, or Textbook Chapter",
    height=220,
    placeholder="Paste your raw study material here...",
)

if st.button("Run 5-Stage Study Pack Workflow", type="primary"):
    if not api_key:
        st.error("Missing `GROQ_API_KEY`. Add it in Streamlit Secrets or the sidebar.")
    elif len(source_notes.strip()) < 40:
        st.warning("Please provide at least a short paragraph of study material.")
    else:
        profile = LearnerProfile(
            level=level,
            goal=goal,
            num_flashcards=num_flashcards,
            num_questions=num_questions,
        )
        with st.status("Executing 5-Stage AI Workflow on Groq...", expanded=True) as status:
            try:
                ctx = run_study_pack_workflow(
                    api_key=api_key,
                    model_name=model_name,
                    source_text=source_notes.strip(),
                    profile=profile,
                    on_progress=status.write,
                )
                st.session_state["workflow_ctx"] = ctx
                status.update(label="Workflow Complete! Study Pack Ready.", state="complete", expanded=False)
            except Exception as exc:
                status.update(label="Workflow Halted", state="error", expanded=True)
                st.error(f"Critical pipeline failure: {exc}")

if "workflow_ctx" in st.session_state:
    ctx: WorkflowContext = st.session_state["workflow_ctx"]
    pack = ctx.final_pack
    assert pack is not None

    st.divider()
    header_col, dl_col1, dl_col2 = st.columns([3, 1, 1])
    with header_col:
        st.subheader(f"{pack.topic_title} ({pack.estimated_study_minutes} min study session)")
    with dl_col1:
        st.download_button(
            "Download Markdown",
            data=export_markdown(pack),
            file_name="study_pack.md",
            mime="text/markdown",
            use_container_width=True,
        )
    with dl_col2:
        st.download_button(
            "Download Full State JSON",
            data=ctx.model_dump_json(indent=2),
            file_name="workflow_context.json",
            mime="application/json",
            use_container_width=True,
        )

    tab_notes, tab_cards, tab_quiz, tab_pipeline, tab_refine = st.tabs([
        "📝 Study Notes",
        "🃏 Flashcards",
        "✅ Practice Quiz",
        "🔍 Workflow Trace & Audit",
        "✨ Refine Output",
    ])

    with tab_notes:
        st.markdown("**Learning Objectives**")
        for obj in pack.learning_objectives:
            st.markdown(f"- {obj}")
        st.divider()
        st.markdown(pack.structured_notes_markdown)

    with tab_cards:
        for i, card in enumerate(pack.flashcards, 1):
            with st.expander(f"Card {i} • [{card.concept_tag}] {card.question}"):
                st.markdown(f"**Answer:** {card.answer}")
                st.info(f"💡 **Memory Hook:** {card.memory_hook}")

    with tab_quiz:
        for i, q in enumerate(pack.quiz, 1):
            st.markdown(f"**{i}. [{q.bloom_level}] {q.question}**")
            st.radio(
                f"Question {i}",
                options=q.options,
                key=f"q_choice_{i}",
                label_visibility="collapsed",
            )
            with st.expander("Reveal Answer & Explanation"):
                st.success(f"**Correct Answer:** {q.correct_answer}")
                st.write(q.explanation)
            st.divider()

        st.markdown("### Open-Ended Synthesis Prompts")
        for prompt_item in pack.open_ended_prompts:
            st.markdown(f"- {prompt_item}")

    with tab_pipeline:
        if ctx.review:
            m1, m2 = st.columns(2)
            m1.metric("Grounding Score", f"{ctx.review.grounding_score}/10")
            m2.metric("Calibration Score", f"{ctx.review.calibration_score}/10")
            if ctx.review.issues_found:
                st.markdown("**Issues Caught by Stage 4 Reviewer:**")
                for issue in ctx.review.issues_found:
                    st.markdown(f"- {issue}")
        if ctx.errors:
            st.warning(f"Non-fatal stage warnings: {ctx.errors}")

        st.markdown("**Stage 5 Refinement Changelog:**")
        for change in pack.refinement_changelog:
            st.markdown(f"- {change}")

        with st.expander("Inspect Stage 1 Curriculum Plan"):
            st.json(ctx.plan.model_dump() if ctx.plan else {})

        with st.expander("Execution Logs"):
            for log in ctx.stage_logs:
                st.text(log)

    with tab_refine:
        st.write("Run Stage 5 again with targeted instructions while preserving prior stage context:")
        custom_instruction = st.text_input(
            "Refinement Instruction",
            placeholder="e.g., Make the flashcards harder, add real-world code examples, or simplify the summary...",
        )
        if st.button("Apply Refinement"):
            if not api_key:
                st.error("Missing Groq API key.")
            elif not custom_instruction.strip():
                st.warning("Enter a refinement instruction first.")
            else:
                with st.spinner("Running Stage 5 Refinement with your feedback..."):
                    try:
                        st.session_state["workflow_ctx"] = refine_existing_context(
                            api_key=api_key,
                            model_name=model_name,
                            ctx=ctx,
                            user_feedback=custom_instruction,
                        )
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Refinement failed: {exc}")
