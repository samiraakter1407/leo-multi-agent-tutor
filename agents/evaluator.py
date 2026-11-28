"""
agents/evaluator.py
Evaluator agent for Leo: grades student answers against the Quiz Master's
structured questions, provides constructive feedback, updates SessionMemory,
and flags weak subtopics for the Coordinator -> Explainer re-teach loop.
"""

import json
from typing import Dict, List, Optional
from crewai import Agent, Crew, LLM, Process, Task

from agents.coordinator import build_gemini_llm, parse_json_payload
from config.prompts import AGENT_ROLES, EVALUATOR_PROMPT
from memory.session_memory import SessionMemory
from models.schemas import EvaluationResult, QuestionFeedback, QuizBatch


def create_evaluator_agent(llm: Optional[LLM] = None) -> Agent:
    """Instantiate the Evaluator CrewAI Agent."""
    role_cfg = AGENT_ROLES["evaluator"]
    return Agent(
        role=role_cfg["role"],
        goal=role_cfg["goal"],
        backstory=role_cfg["backstory"],
        llm=llm or build_gemini_llm(temperature=0.15),
        verbose=False,
        allow_delegation=False,
    )


def _fallback_evaluate(
    quiz: QuizBatch,
    student_answers: Dict[int, str],
    memory: SessionMemory,
) -> EvaluationResult:
    """Deterministic fallback grader if LLM JSON output cannot be parsed."""
    question_results: List[QuestionFeedback] = []
    weak_subtopics: List[str] = []
    total_score = 0.0

    for q in quiz.questions:
        raw_ans = (student_answers.get(q.id) or "").strip()
        ref_ans = q.correct_answer.strip()

        if not raw_ans:
            is_correct = False
            score = 0.0
            fb = f"No answer submitted. Reference answer: {ref_ans}. ({q.explanation})"
        elif q.question_type == "mcq":
            is_correct = raw_ans.lower() == ref_ans.lower() or raw_ans[:2].lower() == ref_ans[:2].lower()
            score = 1.0 if is_correct else 0.0
            fb = (
                f"Correct! {q.explanation}"
                if is_correct
                else f"Not quite. The right choice is {ref_ans}. {q.explanation}"
            )
        else:
            # Simple keyword overlap fallback for short-answer responses
            ref_tokens = {w.lower().strip(".,!?()") for w in ref_ans.split() if len(w) > 3}
            ans_tokens = {w.lower().strip(".,!?()") for w in raw_ans.split() if len(w) > 3}
            overlap = len(ref_tokens & ans_tokens) / max(1, len(ref_tokens))
            is_correct = overlap >= 0.35 or len(raw_ans.split()) >= 6
            score = 1.0 if is_correct else 0.4
            fb = (
                f"Good explanation! Key takeaway: {q.explanation}"
                if is_correct
                else f"Partially there—make sure to cover: {ref_ans}. ({q.explanation})"
            )

        total_score += score
        if not is_correct:
            weak_subtopics.append(q.subtopic)

        question_results.append(
            QuestionFeedback(
                question_id=q.id,
                subtopic=q.subtopic,
                is_correct=is_correct,
                score=score,
                feedback=fb,
            )
        )

    count = max(1, len(quiz.questions))
    score_pct = round((total_score / count) * 100.0, 1)
    passed = score_pct >= 70.0
    needs_reteach = (not passed) and (memory.reteach_count < memory.max_reteach_loops)

    return EvaluationResult(
        topic=quiz.topic,
        score_percentage=score_pct,
        passed=passed,
        needs_reteach=needs_reteach,
        weak_subtopics=list(dict.fromkeys(weak_subtopics)),
        overall_feedback=(
            f"Great job scoring {score_pct:.0f}% on {quiz.topic}!"
            if passed
            else f"You scored {score_pct:.0f}% on {quiz.topic}. Let's review the missed subtopics together."
        ),
        question_results=question_results,
    )


def evaluate_answers(
    quiz: QuizBatch,
    student_answers: Dict[int, str],
    memory: SessionMemory,
    llm: Optional[LLM] = None,
) -> EvaluationResult:
    """
    Grade the student's quiz answers using the Evaluator agent, update SessionMemory,
    and return a validated EvaluationResult.
    """
    active_llm = llm or build_gemini_llm(temperature=0.15)
    evaluator = create_evaluator_agent(active_llm)

    quiz_payload = json.dumps(quiz.model_dump(), indent=2)
    answers_payload = json.dumps(
        {str(qid): ans for qid, ans in student_answers.items()}, indent=2
    )

    prompt = EVALUATOR_PROMPT.format(
        student_name=memory.student_name,
        topic=quiz.topic,
        reteach_count=memory.reteach_count,
        max_reteach_loops=memory.max_reteach_loops,
        quiz_json=quiz_payload,
        student_answers_json=answers_payload,
    )

    task = Task(
        description=prompt,
        expected_output=(
            "Strict JSON matching EvaluationResult with keys: topic, score_percentage, "
            "passed, needs_reteach, weak_subtopics, overall_feedback, and question_results."
        ),
        agent=evaluator,
    )

    crew = Crew(
        agents=[evaluator],
        tasks=[task],
        process=Process.sequential,
        verbose=False,
    )

    try:
        raw_output = str(crew.kickoff())
        parsed = parse_json_payload(raw_output)
        result = EvaluationResult(**parsed)
        # Enforce consistent threshold & loop cap rules
        result.passed = result.score_percentage >= 70.0
        result.needs_reteach = (
            (not result.passed)
            and (memory.reteach_count < memory.max_reteach_loops)
        )
        if not result.topic:
            result.topic = quiz.topic
    except Exception:
        memory.log_handoff(
            from_agent="Evaluator (Fallback)",
            to_agent="Coordinator",
            summary="Used deterministic fallback grader after output formatting hiccup.",
        )
        result = _fallback_evaluate(quiz, student_answers, memory)

    memory.record_evaluation(result)
    return result