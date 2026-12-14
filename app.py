import os
import streamlit as st

from workflow import (
    StudentProfile,
    WorkflowContext,
    ask_tutor_followup,
    export_markdown,
    fetch_available_groq_models,
    refine_existing_context,
    run_study_pack_workflow,
)

DEFAULT_FALLBACK_MODELS = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
]


def get_api_key() -> str | None:
    if "GROQ_API_KEY" in st.secrets:
        return st.secrets["GROQ_API_KEY"]
    return os.environ.get("GROQ_API_KEY")


@st.cache_data(ttl=600, show_spinner=False)
def load_models_cached(api_key: str) -> list[str]:
    fetched = fetch_available_groq_models(api_key)
    return fetched or DEFAULT_FALLBACK_MODELS


st.set_page_config(page_title="Personal AI Study Mentor", page_icon="🎓", layout="wide")
st.title("🎓 Personal AI Study Mentor")
st.caption("First understands you → Gives plain-English definitions & analogies → Explains step by step → Quizzes & tutors you")

with st.sidebar:
    st.header("API & Model Setup")
    manual_api_key = st.text_input("Groq API Key (if not in Secrets)", type="password")
    api_key = manual_api_key.strip() or get_api_key()

    available_models = DEFAULT_FALLBACK_MODELS
    if api_key:
        try:
            available_models = load_models_cached(api_key)
        except Exception:
            available_models = DEFAULT_FALLBACK_MODELS

    model_name = st.selectbox("Active Groq Model", options=available_models, index=0)

    st.divider()
    st.header("Pack Size")
    num_flashcards = st.slider("Flashcards", min_value=3, max_value=15, value=6)
    num_questions = st.slider("Quiz Questions", min_value=2, max_value=10, value=5)

# ==========================================
# STEP 1: GET TO KNOW THE STUDENT FIRST
# ==========================================
st.subheader("Step 1: Tell Me About Yourself (So I Teach at Your Pace)")
col_u1, col_u2, col_u3 = st.columns(3)
with col_u1:
    student_name = st.text_input("Your Name", value="Student")
    background = st.selectbox(
        "Your Background",
        [
            "High School / College Student",
            "Computer Science / Engineering Undergrad",
            "Medical / Life Sciences Student",
            "Business / Non-Technical Learner",
            "Self-Learner / Curious Explorer",
        ],
    )
with col_u2:
    prior_knowledge = st.selectbox(
        "How much do you already know about this topic?",
        [
            "Complete Beginner (Start from zero)",
            "Know the Basics (Need clear intuition & examples)",
            "Intermediate (Ready for deeper details)",
        ],
    )
    goal = st.selectbox("Your Goal Right Now", ["Understand from Scratch", "Exam Prep", "Quick Revision"])
with col_u3:
    teaching_style = st.selectbox(
        "How should I explain things?",
        [
            "Everyday Analogies & Simple English",
            "Step-by-Step Textbook Clarity",
            "Exam-Focused & Concise",
        ],
    )
    specific_struggle = st.text_input(
        "Anything specific confusing you? (Optional)",
        placeholder="e.g., I don't get why backpropagation needs the chain rule",
    )

# ==========================================
# STEP 2: PASTE TOPIC OR NOTES
# ==========================================
st.subheader("Step 2: Paste Your Topic, Lecture Notes, or Chapter")
source_notes = st.text_area(
    "Study Material",
    height=180,
    placeholder="Paste your lecture notes, textbook excerpt, or write a topic + key points you want explained...",
    label_visibility="collapsed",
)

if st.button("Build My Personalized Study Lesson", type="primary"):
    if not api_key:
        st.error("Missing `GROQ_API_KEY`. Add it in Streamlit Secrets or the sidebar.")
    elif len(source_notes.strip()) < 25:
        st.warning("Please enter at least a topic description or paragraph of notes.")
    else:
        profile = StudentProfile(
            student_name=student_name.strip() or "Student",
            background=background,
            prior_knowledge=prior_knowledge,
            teaching_style=teaching_style,
            specific_struggle=specific_struggle.strip(),
            goal=goal,
            num_flashcards=num_flashcards,
            num_questions=num_questions,
        )
        with st.status("Preparing your personalized lesson...", expanded=True) as status:
            try:
                ctx = run_study_pack_workflow(
                    api_key=api_key,
                    model_name=model_name,
                    source_text=source_notes.strip(),
                    profile=profile,
                    on_progress=status.write,
                )
                st.session_state["workflow_ctx"] = ctx
                st.session_state["tutor_chat"] = []
                status.update(label="Your personalized study pack is ready!", state="complete", expanded=False)
            except Exception as exc:
                status.update(label="Could not complete lesson", state="error", expanded=True)
                st.error(f"Error: {exc}")

# ==========================================
# STEP 3: PROGRESSIVE LESSON & TUTOR CHAT
# ==========================================
if "workflow_ctx" in st.session_state:
    ctx: WorkflowContext = st.session_state["workflow_ctx"]
    pack = ctx.final_pack
    assert pack is not None

    st.divider()
    top_left, top_right = st.columns([4, 1])
    with top_left:
        st.header(pack.topic_title)
        st.write(pack.welcome_note)
        st.info(f"**Why This Matters:** {pack.big_picture_hook}")
    with top_right:
        st.download_button(
            "Download Lesson (.md)",
            data=export_markdown(pack),
            file_name="personalized_study_pack.md",
            mime="text/markdown",
            use_container_width=True,
        )

    tab_learn, tab_cheat, tab_cards, tab_quiz, tab_tutor = st.tabs([
        "📖 Step-by-Step Explanations",
        "📋 Quick Cheat-Sheet",
        "🃏 Flashcards",
        "✅ Practice Quiz",
        "💬 Ask Your Tutor",
    ])

    with tab_learn:
        st.markdown("**What You Will Master:**")
        for obj in pack.learning_objectives:
            st.markdown(f"- {obj}")
        st.divider()

        for idx, lesson in enumerate(pack.concept_lessons, 1):
            st.subheader(f"{idx}. {lesson.concept_name}")
            st.success(f"**Basic Definition:** {lesson.basic_definition}")
            st.info(f"**Everyday Analogy:** {lesson.everyday_analogy}")

            st.markdown("**Step-by-Step Explanation:**")
            for s_idx, step in enumerate(lesson.step_by_step_explanation, 1):
                st.markdown(f"{s_idx}. {step}")

            with st.expander("See Worked Example & Common Mistake"):
                st.markdown(f"**Worked Example:** {lesson.worked_example}")
                st.warning(f"**Common Mistake to Avoid:** {lesson.common_mistake}")
            st.divider()

    with tab_cheat:
        st.markdown(pack.quick_summary_table_markdown)

    with tab_cards:
        for i, card in enumerate(pack.flashcards, 1):
            with st.expander(f"Card {i} • [{card.concept_tag}] {card.question}"):
                st.markdown(f"**Answer:** {card.answer}")
                st.caption(f"Memory Hook: {card.memory_hook}")

    with tab_quiz:
        for i, q in enumerate(pack.quiz, 1):
            st.markdown(f"**{i}. [{q.bloom_level}] {q.question}**")
            st.radio(
                f"Question {i}",
                options=q.options,
                key=f"q_choice_{i}",
                label_visibility="collapsed",
            )
            with st.expander("Check Answer & Why"):
                st.success(f"**Correct Answer:** {q.correct_answer}")
                st.write(q.explanation)
            st.divider()

        st.markdown("### Teach It Back (Self-Check Prompts)")
        for prompt_item in pack.self_check_prompts:
            st.markdown(f"- {prompt_item}")

    with tab_tutor:
        st.write("Still confused about any part? Ask a follow-up question or reshape the whole lesson.")

        with st.expander("Reshape Entire Lesson (Stage 5 Refinement)"):
            restyle_input = st.text_input(
                "How should I adjust the lesson?",
                placeholder="e.g., Make every explanation simpler with cricket or cooking analogies",
            )
            if st.button("Update Full Lesson"):
                if api_key and restyle_input.strip():
                    with st.spinner("Updating your lesson..."):
                        st.session_state["workflow_ctx"] = refine_existing_context(
                            api_key=api_key,
                            model_name=model_name,
                            ctx=ctx,
                            user_feedback=restyle_input,
                        )
                        st.rerun()

        chat_history: list[dict[str, str]] = st.session_state.setdefault("tutor_chat", [])
        for msg in chat_history:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        user_q = st.chat_input("Ask a follow-up question (e.g., 'Explain concept 2 even more simply')...")
        if user_q:
            if not api_key:
                st.error("Missing Groq API key.")
            else:
                chat_history.append({"role": "user", "content": user_q})
                with st.chat_message("user"):
                    st.markdown(user_q)
                with st.chat_message("assistant"):
                    with st.spinner("Thinking..."):
                        reply = ask_tutor_followup(
                            api_key=api_key,
                            model_name=model_name,
                            ctx=ctx,
                            chat_history=chat_history[:-1],
                            question=user_q,
                        )
                        st.markdown(reply)
                        chat_history.append({"role": "assistant", "content": reply})
