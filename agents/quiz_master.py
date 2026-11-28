"""
agents/quiz_master.py
Quiz Master agent for Leo: generates structured practice questions
(MCQ and short-answer) aligned with the lesson and weak subtopics.
"""

from typing import Optional
from crewai import Agent, Crew, LLM, Process, Task

from agents.coordinator import build_gemini_llm, parse_json_payload
from config.prompts import AGENT_ROLES, QUIZ_MASTER_PROMPT
from memory.session_memory import SessionMemory
from models.schemas import QuizBatch, QuizQuestion


def create_quiz_master_agent(llm: Optional[LLM] = None) -> Agent:
    """Instantiate the Quiz Master CrewAI Agent."""
    role_cfg = AGENT_ROLES["quiz_master"]
    return Agent(
        role=role_cfg["role"],
        goal=role_cfg["goal"],
        backstory=role_cfg["backstory"],
        llm=llm or build_gemini_llm(temperature=0.25),
        verbose=False,
        allow_delegation=False,
    )


def _fallback_quiz(memory: SessionMemory, num_questions: int) -> QuizBatch:
    """Deterministic fallback quiz if JSON parsing fails on a model response."""
    topic = memory.current_topic or "Study Topic"
    focus_subtopic = memory.weak_subtopics[0] if memory.weak_subtopics else topic
    questions = [
        QuizQuestion(
            id=1,
            question_type="mcq",
            subtopic=focus_subtopic,
            question=f"Which statement best describes a core principle of {focus_subtopic}?",
            options=[
                "A) It separates clear responsibilities and validates inputs/outputs",
                "B) It relies on random guessing without checking assumptions",
                "C) It ignores edge cases and error handling completely",
                "D) It requires deleting all prior context on every step",
            ],
            correct_answer="A) It separates clear responsibilities and validates inputs/outputs",
            explanation="Structured, verifiable steps make systems easier to reason about and debug.",
        ),
        QuizQuestion(
            id=2,
            question_type="short_answer",
            subtopic=topic,
            question=f"In 2-3 sentences, explain how {topic} works in practice and give one example.",
            options=[],
            correct_answer=f"A clear explanation of {topic} with one concrete, accurate example.",
            explanation="Connecting theory to a concrete example confirms practical understanding.",
        ),
    ]
    return QuizBatch(topic=topic, questions=questions[: max(1, min(num_questions, len(questions)))])


def generate_quiz(
    memory: SessionMemory,
    num_questions: int = 3,
    llm: Optional[LLM] = None,
) -> QuizBatch:
    """Generate a structured QuizBatch from the lesson content stored in SessionMemory."""
    active_llm = llm or build_gemini_llm(temperature=0.25)
    quiz_master = create_quiz_master_agent(active_llm)

    topic = memory.current_topic or "General Study Topic"
    weak_list = ", ".join(memory.weak_subtopics) if memory.weak_subtopics else "None"
    lesson_excerpt = (memory.lesson_content or "").strip()[:4500] or f"Topic overview for {topic}."

    prompt = QUIZ_MASTER_PROMPT.format(
        num_questions=num_questions,
        student_name=memory.student_name,
        student_level=memory.student_level,
        topic=topic,
        weak_subtopics=weak_list,
        lesson_content=lesson_excerpt,
    )

    task = Task(
        description=prompt,
        expected_output=(
            "Strict JSON matching QuizBatch with keys 'topic' (string) and 'questions' "
            "(list of QuizQuestion objects with id, question_type, subtopic, question, "
            "options, correct_answer, explanation)."
        ),
        agent=quiz_master,
    )

    crew = Crew(
        agents=[quiz_master],
        tasks=[task],
        process=Process.sequential,
        verbose=False,
    )

    try:
        raw_output = str(crew.kickoff())
        parsed = parse_json_payload(raw_output)
        batch = QuizBatch(**parsed)
        if not batch.topic:
            batch.topic = topic
        return batch
    except Exception:
        memory.log_handoff(
            from_agent="Quiz Master (Fallback)",
            to_agent="Evaluator / Student",
            summary="Used fallback structured quiz after output formatting hiccup.",
        )
        return _fallback_quiz(memory, num_questions)