"""
memory/session_memory.py
Session state & learning memory for the Leo Multi-Agent AI Tutor.
Tracks student profile, topic, lesson history, quiz scores, weak subtopics,
re-teach loop state, human-in-the-loop guidance, and agent handoffs.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional
from models.schemas import EvaluationResult, HandoffRecord, QuizBatch


@dataclass
class SessionMemory:
    """In-memory state container persisted across Streamlit turns."""

    student_name: str = "Student"
    student_level: str = "Beginner"
    current_topic: str = ""
    learning_scope: str = ""
    lesson_content: str = ""
    current_quiz: Optional[QuizBatch] = None
    last_evaluation: Optional[EvaluationResult] = None
    weak_subtopics: List[str] = field(default_factory=list)
    score_history: List[Dict[str, object]] = field(default_factory=list)
    reteach_count: int = 0
    max_reteach_loops: int = 2
    hitl_note: str = ""
    handoff_log: List[HandoffRecord] = field(default_factory=list)
    conversation_history: List[Dict[str, str]] = field(default_factory=list)

    def start_new_topic(self, topic: str, scope: str = "") -> None:
        """Reset topic-specific state while keeping student profile and score history."""
        self.current_topic = topic
        self.learning_scope = scope
        self.lesson_content = ""
        self.current_quiz = None
        self.last_evaluation = None
        self.weak_subtopics = []
        self.reteach_count = 0
        self.hitl_note = ""

    def log_handoff(
        self,
        from_agent: str,
        to_agent: str,
        summary: str,
        payload_preview: Optional[str] = None,
    ) -> None:
        """Record an agent-to-agent handoff for UI visibility."""
        self.handoff_log.append(
            HandoffRecord(
                from_agent=from_agent,
                to_agent=to_agent,
                summary=summary,
                payload_preview=payload_preview,
            )
        )

    def add_message(self, role: str, agent: str, content: str) -> None:
        """Append a turn to the session transcript."""
        self.conversation_history.append(
            {"role": role, "agent": agent, "content": content}
        )

    def record_evaluation(self, evaluation: EvaluationResult) -> None:
        """Update score history, weak subtopics, and re-teach loop counter."""
        self.last_evaluation = evaluation
        self.weak_subtopics = list(dict.fromkeys(evaluation.weak_subtopics))
        self.score_history.append(
            {
                "topic": evaluation.topic,
                "attempt": self.reteach_count + 1,
                "score": evaluation.score_percentage,
                "passed": evaluation.passed,
            }
        )
        if evaluation.needs_reteach:
            self.reteach_count += 1

    def set_hitl_note(self, note: str) -> None:
        """Store human-in-the-loop guidance entered by the student mid-run."""
        self.hitl_note = note.strip()

    def clear_hitl_note(self) -> None:
        """Clear one-time human-in-the-loop instruction after it has been applied."""
        self.hitl_note = ""

    def summary_dict(self) -> Dict[str, object]:
        """Return a clean snapshot of current memory for sidebar display and prompts."""
        return {
            "student_name": self.student_name,
            "student_level": self.student_level,
            "current_topic": self.current_topic or "Not selected yet",
            "weak_subtopics": ", ".join(self.weak_subtopics) if self.weak_subtopics else "None",
            "reteach_count": self.reteach_count,
            "max_reteach_loops": self.max_reteach_loops,
            "hitl_note": self.hitl_note if self.hitl_note else "None",
        }