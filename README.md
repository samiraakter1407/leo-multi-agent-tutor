# Leo — Multi-Agent AI Tutor

Leo is a multi-agent study assistant built with **CrewAI**, **Streamlit**, **Pydantic**, and **Google Gemini** (`gemini-flash-lite-latest` via Google AI Studio). Instead of acting as a single monolithic bot, Leo coordinates four distinct agents with real data handoffs, session memory, a re-teach loop for weak quiz areas, and human-in-the-loop steering.

## Agents and Roles

1. **Coordinator (`agents/coordinator.py`)**
   - Validates and normalizes the student's topic request.
   - Asks clarifying questions when a request is vague or ambiguous (`status: "clarify"`), and recovers gracefully if an agent stalls or returns malformed output.
   - Gates sequential progression across teaching, quizzing, grading, and re-teach loops.
2. **Explainer (`agents/explainer.py`)**
   - Teaches core concepts using intuition, structured breakdowns, a worked example, and a recap tailored to the student's level.
   - Delivers targeted re-teach mini-lessons focusing on weak subtopics flagged by the Evaluator.
3. **Quiz Master (`agents/quiz_master.py`)**
   - Generates structured practice questions (`QuizBatch` / `QuizQuestion` Pydantic models) grounded in the lesson and prioritizing weak subtopics during re-teach rounds.
4. **Evaluator (`agents/evaluator.py`)**
   - Grades student responses against the Quiz Master's structured questions, produces an `EvaluationResult` with scores and weak subtopics, and flags whether a re-teach loop is needed (`score_percentage < 70`).

## Orchestration Pattern & Architecture

Leo uses **sequential orchestration with Coordinator gatekeeping** and **Pydantic-validated handoffs** (`CoordinatorDecision`, `QuizBatch`, `EvaluationResult`, and `HandoffRecord`), backed by `SessionMemory` (`memory/session_memory.py`).

```text
Student (Topic / HITL Note)
        │
        ▼
┌───────────────┐   ambiguous/vague    ┌────────────────────────┐
│  Coordinator  │ ───────────────────► │ Clarifying Prompt to   │
└───────┬───────┘                      │ Student                │
        │ clear topic + scope          └────────────────────────┘
        ▼
┌───────────────┐   lesson_content
│   Explainer   │ ───────────────────┐
└───────▲───────┘                    │
        │                            ▼
        │ weak_subtopics       ┌───────────────┐   QuizBatch (JSON)
        │ (score < 70%)        │  Quiz Master  │ ───────────┐
        │                      └───────────────┘            │
┌───────┴───────┐  needs_reteach     ┌───────────────┐     │
│  Coordinator  │ ◄────────────────── │   Evaluator   │ ◄───┘
│  (Gatekeeper) │   EvaluationResult │ (Grades Quiz) │  student_answers
└───────┬───────┘                    └───────────────┘
        │ passed / loop cap reached
        ▼
  Session Complete & Score Logged in Memory

  ## Demo Walkthrough

Watch the walkthrough of **Leo — Multi-Agent AI Tutor** on YouTube:

[Leo — Multi-Agent AI Tutor Demo](https://youtu.be/r8tiKRChwwk)

- **Architecture & Codebase:** Overview of the `agents/`, `config/`, `memory/`, and `models/` structure and sequential orchestration with Coordinator gatekeeping.
- **Live Study Session:** Ambiguity handling, lesson generation via Explainer, and structured quiz generation via Quiz Master.
- **Adaptive Features:** Human-in-the-loop (HITL) steering and re-teach loops triggered when quiz scores fall below `70%`.