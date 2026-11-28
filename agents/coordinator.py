"""
agents/coordinator.py
Coordinator agent & sequential orchestration controller for Leo.
Validates requests, handles ambiguity/stalls gracefully, and coordinates
handoffs across Explainer, Quiz Master, and Evaluator using CrewAI + Gemini.
"""

import json
import os
from typing import Any, Callable, Dict, Optional
from dotenv import load_dotenv
from crewai import Agent, Crew, LLM, Process, Task

from config.prompts import (
    AGENT_ROLES,
    COORDINATOR_TRIAGE_PROMPT,
    FALLBACK_RECOVERY_PROMPT,
)
from memory.session_memory import SessionMemory
from models.schemas import CoordinatorDecision, EvaluationResult, QuizBatch

load_dotenv()


def build_gemini_llm(model_name: Optional[str] = None, temperature: float = 0.2) -> LLM:
    """Create a CrewAI LLM instance configured for Google AI Studio Gemini."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    resolved_model = (
        model_name
        or os.getenv("MODEL_NAME", "gemini/gemini-flash-lite-latest").strip()
        or "gemini/gemini-flash-lite-latest"
    )
    if not resolved_model.startswith("gemini/"):
        resolved_model = f"gemini/{resolved_model}"
    return LLM(
        model=resolved_model,
        api_key=api_key,
        temperature=temperature,
    )


def create_coordinator_agent(llm: Optional[LLM] = None) -> Agent:
    """Instantiate the Coordinator CrewAI Agent."""
    role_cfg = AGENT_ROLES["coordinator"]
    return Agent(
        role=role_cfg["role"],
        goal=role_cfg["goal"],
        backstory=role_cfg["backstory"],
        llm=llm or build_gemini_llm(temperature=0.2),
        verbose=False,
        allow_delegation=False,
    )


def parse_json_payload(raw_text: str) -> Dict[str, Any]:
    """Extract and parse JSON even if wrapped in markdown code fences."""
    text = (raw_text or "").strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end >= start:
        text = text[start : end + 1]
    return json.loads(text)


def triage_request(
    user_input: str,
    memory: SessionMemory,
    llm: Optional[LLM] = None,
) -> CoordinatorDecision:
    """
    Validate student input and decide whether to clarify or proceed to teaching.
    Includes a safe fallback if the model output is malformed or stalls.
    """
    cleaned = (user_input or "").strip()
    vague_triggers = {"help", "help me", "teach me", "something", "idk", "?", "hi", "hello"}

    if not cleaned or cleaned.lower() in vague_triggers:
        decision = CoordinatorDecision(
            status="clarify",
            normalized_topic="",
            learning_scope="",
            clarifying_message=(
                f"Hi {memory.student_name}! What specific topic would you like to study today? "
                "For example: **RAG & Hybrid Search**, **Python Decorators**, or **SQL Indexing**."
            ),
        )
        memory.log_handoff(
            from_agent="Student",
            to_agent="Coordinator",
            summary="Ambiguous or empty input detected; requested topic clarification.",
        )
        return decision

    try:
        active_llm = llm or build_gemini_llm(temperature=0.2)
        coordinator = create_coordinator_agent(active_llm)
        prompt = COORDINATOR_TRIAGE_PROMPT.format(
            student_name=memory.student_name,
            student_level=memory.student_level,
            current_topic=memory.current_topic or "None",
            weak_subtopics=", ".join(memory.weak_subtopics) if memory.weak_subtopics else "None",
            reteach_count=memory.reteach_count,
            max_reteach_loops=memory.max_reteach_loops,
            hitl_note=memory.hitl_note or "None",
            user_input=cleaned,
        )
        task = Task(
            description=prompt,
            expected_output=(
                "Strict JSON object matching CoordinatorDecision with keys: "
                "status ('ready' or 'clarify'), normalized_topic, learning_scope, clarifying_message."
            ),
            agent=coordinator,
        )
        crew = Crew(
            agents=[coordinator],
            tasks=[task],
            process=Process.sequential,
            verbose=False,
        )
        raw_result = str(crew.kickoff())
        parsed = parse_json_payload(raw_result)
        decision = CoordinatorDecision(**parsed)
    except Exception as exc:
        # Graceful stall/error fallback: treat clear input as ready with safe defaults
        fallback_topic = cleaned if len(cleaned) <= 80 else cleaned[:80].strip()
        decision = CoordinatorDecision(
            status="ready",
            normalized_topic=fallback_topic,
            learning_scope=f"Core concepts and practical examples for {fallback_topic} ({memory.student_level} level).",
            clarifying_message="",
        )
        memory.log_handoff(
            from_agent="Coordinator (Fallback)",
            to_agent="Explainer",
            summary=f"Recovered gracefully after triage exception: {exc}",
        )
        return decision

    if decision.status == "ready":
        topic_to_use = decision.normalized_topic.strip() or cleaned
        memory.start_new_topic(topic=topic_to_use, scope=decision.learning_scope.strip())
        memory.log_handoff(
            from_agent="Coordinator",
            to_agent="Explainer",
            summary=f"Validated topic '{topic_to_use}' and handed off lesson scope.",
            payload_preview=decision.learning_scope[:160],
        )
    else:
        memory.log_handoff(
            from_agent="Coordinator",
            to_agent="Student",
            summary="Request needed clarification before starting lesson.",
            payload_preview=decision.clarifying_message[:160],
        )

    return decision


def run_learning_cycle(
    memory: SessionMemory,
    teach_fn: Callable[[SessionMemory, Optional[LLM]], str],
    quiz_fn: Callable[[SessionMemory, int, Optional[LLM]], QuizBatch],
    llm: Optional[LLM] = None,
) -> Dict[str, Any]:
    """
    Coordinate a sequential teach -> quiz handoff (or targeted re-teach -> quiz handoff)
    with fallback protection if an agent stalls.
    """
    active_llm = llm or build_gemini_llm(temperature=0.3)

    try:
        lesson_text = teach_fn(memory, active_llm)
        memory.lesson_content = lesson_text
        memory.log_handoff(
            from_agent="Explainer",
            to_agent="Quiz Master",
            summary=f"Handed off lesson on '{memory.current_topic}' to generate practice quiz.",
            payload_preview=lesson_text[:160],
        )

        quiz_batch = quiz_fn(memory, 3, active_llm)
        memory.current_quiz = quiz_batch
        memory.log_handoff(
            from_agent="Quiz Master",
            to_agent="Evaluator / Student",
            summary=f"Prepared {len(quiz_batch.questions)} structured questions for '{memory.current_topic}'.",
        )
        memory.clear_hitl_note()

        return {
            "ok": True,
            "lesson": lesson_text,
            "quiz": quiz_batch,
            "recovery_note": "",
        }
    except Exception as exc:
        recovery_msg = (
            f"Coordinator noticed a snag during the study cycle ({exc}). "
            f"Let's keep going on **{memory.current_topic or 'your topic'}**—try asking a specific question "
            "or adjusting your focus note in the sidebar."
        )
        memory.log_handoff(
            from_agent="Coordinator (Recovery)",
            to_agent="Student",
            summary=f"Handled agent stall cleanly: {exc}",
        )
        return {
            "ok": False,
            "lesson": memory.lesson_content or FALLBACK_RECOVERY_PROMPT.format(
                topic=memory.current_topic or "current topic",
                context=str(exc),
            ),
            "quiz": memory.current_quiz,
            "recovery_note": recovery_msg,
        }


def route_after_evaluation(
    evaluation: EvaluationResult,
    memory: SessionMemory,
) -> str:
    """
    Coordinator gatekeeping after Evaluator grades answers:
    returns 'reteach' if weak subtopics remain and loop limit isn't exceeded,
    or 'complete' if passed or max re-teach loops reached.
    """
    if evaluation.needs_reteach and memory.reteach_count <= memory.max_reteach_loops:
        memory.log_handoff(
            from_agent="Evaluator",
            to_agent="Coordinator -> Explainer",
            summary=(
                f"Score {evaluation.score_percentage:.0f}% below 70%; triggering re-teach loop "
                f"{memory.reteach_count}/{memory.max_reteach_loops} on: {', '.join(evaluation.weak_subtopics)}."
            ),
        )
        return "reteach"

    memory.log_handoff(
        from_agent="Evaluator",
        to_agent="Coordinator",
        summary=(
            f"Evaluation complete ({evaluation.score_percentage:.0f}%). "
            f"Passed={evaluation.passed}, Re-teach loops used={memory.reteach_count}/{memory.max_reteach_loops}."
        ),
    )
    return "complete"