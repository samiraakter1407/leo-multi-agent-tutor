"""
agents/explainer.py
Explainer agent for Leo: teaches core concepts clearly and delivers
targeted re-teach mini-lessons on weak subtopics identified by Evaluator.
"""

from typing import Optional
from crewai import Agent, Crew, LLM, Process, Task

from agents.coordinator import build_gemini_llm
from config.prompts import (
    AGENT_ROLES,
    EXPLAINER_RETEACH_PROMPT,
    EXPLAINER_TEACH_PROMPT,
)
from memory.session_memory import SessionMemory


def create_explainer_agent(llm: Optional[LLM] = None) -> Agent:
    """Instantiate the Explainer CrewAI Agent."""
    role_cfg = AGENT_ROLES["explainer"]
    return Agent(
        role=role_cfg["role"],
        goal=role_cfg["goal"],
        backstory=role_cfg["backstory"],
        llm=llm or build_gemini_llm(temperature=0.35),
        verbose=False,
        allow_delegation=False,
    )


def teach_concept(memory: SessionMemory, llm: Optional[LLM] = None) -> str:
    """Teach the active topic from scratch using student profile and Coordinator notes."""
    active_llm = llm or build_gemini_llm(temperature=0.35)
    explainer = create_explainer_agent(active_llm)

    prompt = EXPLAINER_TEACH_PROMPT.format(
        student_name=memory.student_name,
        student_level=memory.student_level,
        topic=memory.current_topic or "General Study Topic",
        coordinator_notes=memory.learning_scope or "Clear foundational coverage with a practical example.",
        hitl_note=memory.hitl_note or "None",
    )

    task = Task(
        description=prompt,
        expected_output=(
            "A well-structured lesson containing Big Picture Intuition, Core Concepts, "
            "a Worked Example, and a Quick Recap in clean Markdown."
        ),
        agent=explainer,
    )

    crew = Crew(
        agents=[explainer],
        tasks=[task],
        process=Process.sequential,
        verbose=False,
    )
    return str(crew.kickoff()).strip()


def reteach_weak_subtopics(memory: SessionMemory, llm: Optional[LLM] = None) -> str:
    """Deliver a focused re-teach lesson on weak subtopics flagged by the Evaluator."""
    active_llm = llm or build_gemini_llm(temperature=0.35)
    explainer = create_explainer_agent(active_llm)

    weak_list = ", ".join(memory.weak_subtopics) if memory.weak_subtopics else "Core concepts"
    eval_summary = (
        memory.last_evaluation.overall_feedback
        if memory.last_evaluation
        else "Needs clearer breakdown and step-by-step practice."
    )

    prompt = EXPLAINER_RETEACH_PROMPT.format(
        reteach_count=memory.reteach_count,
        max_reteach_loops=memory.max_reteach_loops,
        student_name=memory.student_name,
        student_level=memory.student_level,
        topic=memory.current_topic or "Current Topic",
        weak_subtopics=weak_list,
        evaluator_feedback=eval_summary,
        hitl_note=memory.hitl_note or "None",
    )

    task = Task(
        description=prompt,
        expected_output=(
            "A concise, encouraging re-teach mini-lesson focusing on weak subtopics with "
            "a fresh analogy, misconception vs. mental model comparison, and confidence check."
        ),
        agent=explainer,
    )

    crew = Crew(
        agents=[explainer],
        tasks=[task],
        process=Process.sequential,
        verbose=False,
    )
    return str(crew.kickoff()).strip()