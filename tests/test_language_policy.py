"""Tests for language-following behavior in Deep Research prompts and agents."""

import os
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")
os.environ.setdefault("INTERNAL_SERVICE_KEY", "test-key")

from app.agents.fast_chat import FastChatAgent
from app.agents.reviewer import ReviewerAgent
from app.agents.writer import WriterAgent
from app.prompts.clarifier_prompt import CLARIFIER_PROMPT
from app.prompts.fast_chat_prompt import FAST_CHAT_SYSTEM_PROMPT
from app.prompts.planner_prompt import PLANNER_PROMPT
from app.prompts.reviewer_prompt import REVIEWER_PROMPT
from app.prompts.writer_prompt import WRITER_PROMPT
from app.schemas.chat_models import ContextWindow, ResearchReport
from app.workflows.states import AgentState


class CapturingLLM:
    def __init__(self, response: str = "Bản nháp tiếng Việt [1]."):
        self.response = response
        self.calls = []
        self.call_count = 0

    def invoke(self, messages):
        self.call_count += 1
        self.calls.append(messages)
        return SimpleNamespace(content=self.response)


def _writer_state() -> AgentState:
    return AgentState(
        question="Những tiến bộ mới nhất trong RAG là gì?",
        clarified_question="What are the latest advances in RAG?",
        external_context=[
            {
                "title": "RAG study",
                "url": "https://example.com/rag",
                "content": "RAG improves retrieval quality.",
                "source_type": "arxiv",
                "citation_count": 50,
            }
        ],
    )


def test_writer_prompt_declares_language_policy_and_english_headings():
    assert "LANGUAGE POLICY (STRICT)" in WRITER_PROMPT
    assert "dominant" in WRITER_PROMPT.lower()
    assert "Original user question (language reference)" in WRITER_PROMPT
    assert "Evidence not found in sources." in WRITER_PROMPT
    for heading in (
        "## Abstract",
        "## Introduction",
        "## Methodology",
        "## Results & Key Advances",
        "## Discussion",
        "## Conclusion",
        "## References",
    ):
        assert heading in WRITER_PROMPT


def test_writer_uses_original_question_as_language_reference():
    llm = CapturingLLM()
    state = _writer_state()

    result = WriterAgent(llm).run(state)

    system_prompt = llm.calls[0][0].content
    human_context = llm.calls[0][1].content
    assert "LANGUAGE POLICY (STRICT)" in system_prompt
    assert (
        "Original user question (language reference): "
        "Những tiến bộ mới nhất trong RAG là gì?"
    ) in human_context
    assert "Research Question: What are the latest advances in RAG?" in human_context
    assert result.draft_answer.startswith("Bản nháp tiếng Việt [1].")


def test_reviewer_prompt_declares_language_compliance_criterion():
    assert "LANGUAGE COMPLIANCE (CRITERION 10)" in REVIEWER_PROMPT
    assert "language compliance" in REVIEWER_PROMPT.lower()
    assert "Original user question (language reference)" in REVIEWER_PROMPT
    assert 'decision = "REWRITE"' in REVIEWER_PROMPT


def test_reviewer_language_failure_forces_rewrite():
    llm = MagicMock()
    llm.invoke.return_value.content = """{
        "score": 0.92,
        "decision": "accept",
        "failed_criteria": ["language compliance"],
        "feedback": "Rewrite in the original question's language."
    }"""
    state = AgentState(
        question="Những tiến bộ mới nhất trong RAG là gì?",
        clarified_question="What are the latest advances in RAG?",
        draft_answer=(
            "This draft is in the wrong language [1].\n\n"
            "## References\n[1] RAG study."
        ),
        need_external_search=True,
        external_context=[
            {
                "title": "RAG study",
                "source_type": "arxiv",
                "url": "https://example.com/rag",
                "citation_count": 50,
                "content": "RAG improves retrieval quality.",
            }
        ],
    )

    result = ReviewerAgent(llm).run(state)

    assert result.reviewed_answer is None
    assert result.review_decision == "rewrite"
    assert result.confidence_score == pytest.approx(0.68)
    reviewer_context = llm.invoke.call_args.args[0][1].content
    assert (
        "Original user question (language reference): Những tiến bộ"
    ) in reviewer_context
    assert (
        "Research Question (possibly clarified): What are the latest advances"
    ) in reviewer_context


def test_fast_chat_prompt_follows_follow_up_language():
    assert "LANGUAGE POLICY (STRICT)" in FAST_CHAT_SYSTEM_PROMPT
    assert "FOLLOW-UP QUESTION" in FAST_CHAT_SYSTEM_PROMPT
    assert "500" in FAST_CHAT_SYSTEM_PROMPT
    assert "800" in FAST_CHAT_SYSTEM_PROMPT

    llm = MagicMock()
    llm.invoke.return_value.content = "Câu trả lời tiếng Việt."
    context = ContextWindow(
        session_id="language-test",
        research_report=ResearchReport(
            answer="English research report.",
            review_status="accepted",
        ),
    )

    result = FastChatAgent(llm).run("Giải thích thêm về phương pháp.", context)

    system_prompt = llm.invoke.call_args.args[0][0].content
    user_content = llm.invoke.call_args.args[0][1].content
    assert "LANGUAGE POLICY (STRICT)" in system_prompt
    assert "FOLLOW-UP QUESTION: Giải thích thêm về phương pháp." in user_content
    assert llm.invoke.call_count == 1
    assert result["answer"] == "Câu trả lời tiếng Việt."
    assert result["is_fast_chat"] is True


def test_planner_prompt_requires_english_web_queries():
    assert "web_search_queries" in PLANNER_PROMPT
    assert "MUST always be in English" in PLANNER_PROMPT
    assert "db_search_queries" in PLANNER_PROMPT


def test_clarifier_prompt_preserves_original_language():
    assert "Preserve the original language of the question." in CLARIFIER_PROMPT
    assert "clarified_question" in CLARIFIER_PROMPT
