"""
app.py
Streamlit UI for Leo: Multi-Agent AI Tutor.
Displays active agent badges, agent-to-agent handoff log, student memory,
human-in-the-loop steering, structured quizzes, grading feedback, and
the Evaluator -> Coordinator -> Explainer re-teach loop.
"""

from typing import Dict
import streamlit as st
from dotenv import load_dotenv

from agents.coordinator import (
    build_gemini_llm,
    route_after_evaluation,
    run_learning_cycle,
    triage_request,
)
from agents.evaluator import evaluate_answers
from agents.explainer import reteach_weak_subtopics, teach_concept
from agents.quiz_master import generate_quiz
from memory.session_memory import SessionMemory
from models.schemas import QuizBatch

load_dotenv()

st.set_page_config(
    page_title="Leo — Multi-Agent AI Tutor",
    page_icon="🎓",
    layout="wide",
)


def init_state() -> None:
    """Initialize Streamlit session state with SessionMemory and UI flags."""
    if "memory" not in st.session_state:
        st.session_state.memory = SessionMemory(
            student_name="Samira",
            student_level="Intermediate",
            max_reteach_loops=2,
        )
    if "active_agent" not in st.session_state:
        st.session_state.active_agent = "Coordinator"
    if "awaiting_clarification" not in st.session_state:
        st.session_state.awaiting_clarification = False
    if "clarification_prompt" not in st.session_state:
        st.session_state.clarification_prompt = ""
    if "last_evaluation_answers" not in st.session_state:
        st.session_state.last_evaluation_answers = {}
    if "session_complete" not in st.session_state:
        st.session_state.session_complete = False


def render_agent_badges(active_agent: str) -> None:
    """Render badges for the four required agents highlighting who is currently active."""
    agents = [
        ("Coordinator", "🧭 Coordinator"),
        ("Explainer", "📘 Explainer"),
        ("Quiz Master", "📝 Quiz Master"),
        ("Evaluator", "✅ Evaluator"),
    ]
    cols = st.columns(4)
    for idx, (key, label) in enumerate(agents):
        is_active = active_agent.lower() in key.lower()
        status_tag = "ACTIVE" if is_active else "Standby"
        with cols[idx]:
            if is_active:
                st.success(f"**{label}**\n\n`{status_tag}`")
            else:
                st.info(f"**{label}**\n\n`{status_tag}`")


def render_sidebar(memory: SessionMemory) -> None:
    """Render student profile, memory snapshot, human-in-the-loop box, and handoff log."""
    with st.sidebar:
        st.header("Student Profile & Memory")
        memory.student_name = st.text_input("Student Name", value=memory.student_name)
        memory.student_level = st.selectbox(
            "Level",
            options=["Beginner", "Intermediate", "Advanced"],
            index=["Beginner", "Intermediate", "Advanced"].index(memory.student_level)
            if memory.student_level in ["Beginner", "Intermediate", "Advanced"]
            else 1,
        )
        memory.max_reteach_loops = st.slider(
            "Max Re-teach Loops",
            min_value=1,
            max_value=4,
            value=memory.max_reteach_loops,
        )

        st.divider()
        st.subheader("Active Session State")
        st.write(f"**Topic:** {memory.current_topic or 'Not selected yet'}")
        st.write(
            f"**Re-teach Loops Used:** {memory.reteach_count} / {memory.max_reteach_loops}"
        )
        st.write(
            "**Weak Subtopics:** "
            + (", ".join(memory.weak_subtopics) if memory.weak_subtopics else "None yet")
        )

        if memory.score_history:
            st.write("**Quiz Score History:**")
            for item in memory.score_history:
                st.caption(
                    f"• {item['topic']} (Attempt {item['attempt']}): **{item['score']}%**"
                )

        st.divider()
        st.subheader("Human-in-the-Loop Intervention")
        hitl_input = st.text_area(
            "Steer Leo mid-run (focus area, simpler analogy, or skip subtopic):",
            value=memory.hitl_note,
            height=80,
            key="hitl_text_area",
        )
        if st.button("Apply Guidance to Next Step", use_container_width=True):
            memory.set_hitl_note(hitl_input)
            memory.log_handoff(
                from_agent="Student (HITL)",
                to_agent="Coordinator",
                summary="Added custom human-in-the-loop guidance for upcoming turn.",
                payload_preview=memory.hitl_note[:140],
            )
            st.success("Guidance saved for the next agent turn.")

        st.divider()
        st.subheader("Agent Handoff Log")
        if not memory.handoff_log:
            st.caption("No handoffs recorded yet. Enter a topic to start.")
        else:
            for h in reversed(memory.handoff_log[-8:]):
                st.markdown(f"**{h.from_agent}** → **{h.to_agent}**")
                st.caption(h.summary)


def render_quiz_form(quiz: QuizBatch, memory: SessionMemory) -> None:
    """Render structured questions from Quiz Master and submit answers to Evaluator."""
    st.subheader(f"📝 Practice Quiz — {quiz.topic}")
    student_answers: Dict[int, str] = {}

    with st.form(key=f"quiz_form_{quiz.topic}_{memory.reteach_count}"):
        for q in quiz.questions:
            st.markdown(f"**Q{q.id} [{q.subtopic}]** ({q.question_type.upper()})")
            st.write(q.question)
            if q.question_type == "mcq" and q.options:
                choice = st.radio(
                    "Select an option:",
                    options=q.options,
                    key=f"q_mcq_{memory.reteach_count}_{q.id}",
                )
                student_answers[q.id] = choice
            else:
                ans = st.text_area(
                    "Your answer:",
                    key=f"q_short_{memory.reteach_count}_{q.id}",
                    height=75,
                )
                student_answers[q.id] = ans
            st.markdown("---")

        submitted = st.form_submit_button("Submit Answers to Evaluator", type="primary")

    if submitted:
        st.session_state.active_agent = "Evaluator"
        memory.log_handoff(
            from_agent="Quiz Master / Student",
            to_agent="Evaluator",
            summary=f"Submitted {len(student_answers)} answers for grading on '{quiz.topic}'.",
        )
        with st.spinner("Evaluator is grading your answers..."):
            llm = build_gemini_llm(temperature=0.15)
            evaluation = evaluate_answers(quiz, student_answers, memory, llm=llm)

        next_action = route_after_evaluation(evaluation, memory)
        if next_action == "reteach":
            st.session_state.active_agent = "Explainer"
            st.session_state.session_complete = False
            with st.spinner(
                f"Score below 70%. Explainer is running targeted re-teach loop "
                f"{memory.reteach_count}/{memory.max_reteach_loops}..."
            ):
                cycle = run_learning_cycle(
                    memory=memory,
                    teach_fn=reteach_weak_subtopics,
                    quiz_fn=generate_quiz,
                    llm=llm,
                )
            if cycle["ok"]:
                st.session_state.active_agent = "Quiz Master"
        else:
            st.session_state.active_agent = "Coordinator"
            st.session_state.session_complete = True

        st.rerun()


def main() -> None:
    init_state()
    memory: SessionMemory = st.session_state.memory

    st.title("🎓 Leo — Multi-Agent AI Tutor")
    st.caption(
        "Sequential orchestration with Coordinator gatekeeping, Explainer, Quiz Master, "
        "Evaluator, re-teach loops, and human-in-the-loop steering."
    )

    render_agent_badges(st.session_state.active_agent)
    render_sidebar(memory)

    st.divider()

    # Step 1: Student selects or refines a topic
    st.subheader("1. Choose a Topic to Study")
    with st.form(key="topic_request_form"):
        topic_input = st.text_input(
            "What concept would you like Leo to teach and quiz you on?",
            placeholder="e.g., Hybrid Retrieval (BM25 + Dense Embeddings) in RAG",
        )
        start_clicked = st.form_submit_button("Start Study Session", type="primary")

    if start_clicked:
        st.session_state.active_agent = "Coordinator"
        st.session_state.session_complete = False
        llm = build_gemini_llm(temperature=0.25)

        with st.spinner("Coordinator is validating your request..."):
            decision = triage_request(topic_input, memory, llm=llm)

        if decision.status == "clarify":
            st.session_state.awaiting_clarification = True
            st.session_state.clarification_prompt = decision.clarifying_message
            st.session_state.active_agent = "Coordinator"
        else:
            st.session_state.awaiting_clarification = False
            st.session_state.clarification_prompt = ""
            st.session_state.active_agent = "Explainer"
            with st.spinner(f"Explainer is teaching '{memory.current_topic}' & Quiz Master is building questions..."):
                cycle = run_learning_cycle(
                    memory=memory,
                    teach_fn=teach_concept,
                    quiz_fn=generate_quiz,
                    llm=llm,
                )
            if cycle.get("recovery_note"):
                st.warning(cycle["recovery_note"])
            st.session_state.active_agent = "Quiz Master"

    if st.session_state.awaiting_clarification and st.session_state.clarification_prompt:
        st.warning(st.session_state.clarification_prompt)

    # Step 2: Display Lesson (Initial or Re-teach)
    if memory.lesson_content:
        st.divider()
        lesson_badge = (
            f"📘 Re-Teach Lesson (Loop {memory.reteach_count}/{memory.max_reteach_loops})"
            if memory.reteach_count > 0
            else "📘 Concept Explanation"
        )
        st.subheader(f"{lesson_badge} — {memory.current_topic}")
        st.markdown(memory.lesson_content)

    # Step 3: Display Latest Evaluation Feedback if available
    if memory.last_evaluation is not None:
        ev = memory.last_evaluation
        st.divider()
        st.subheader("✅ Evaluator Feedback")
        m1, m2, m3 = st.columns(3)
        m1.metric("Score", f"{ev.score_percentage:.0f}%")
        m2.metric("Status", "Passed" if ev.passed else "Needs Practice")
        m3.metric("Re-teach Loops", f"{memory.reteach_count}/{memory.max_reteach_loops}")
        st.write(ev.overall_feedback)

        for qr in ev.question_results:
            icon = "✔️" if qr.is_correct else "❌"
            with st.expander(f"{icon} Question {qr.question_id} ({qr.subtopic}) — Score: {qr.score}"):
                st.write(qr.feedback)

    # Step 4: Active Quiz Form
    if memory.current_quiz is not None and not st.session_state.session_complete:
        st.divider()
        render_quiz_form(memory.current_quiz, memory)
    elif st.session_state.session_complete:
        st.divider()
        st.success(
            f"Session complete for **{memory.current_topic}**! Enter a new topic above anytime to start another round."
        )


if __name__ == "__main__":
    main()