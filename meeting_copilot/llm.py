from __future__ import annotations

import json
import uuid
from collections.abc import AsyncGenerator
from typing import Literal

import httpx
from langchain_core.messages import AIMessageChunk, HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import RetryPolicy
from typing_extensions import TypedDict

from meeting_copilot.config import OLLAMA_BASE_URL, OLLAMA_MODEL


class AgentState(TypedDict):
    task: str           # "qa" | "suggestions" | "summarize" | "cleanup"
    question: str
    context: str
    goal: str
    window_text: str
    transcript: str
    commitments: list[dict]
    result: str          # output for qa and suggestions (raw)
    result_dict: dict    # output for summarize
    cleaned_transcript: str  # output for cleanup


_llm = ChatOllama(model=OLLAMA_MODEL, base_url=OLLAMA_BASE_URL)

# only retry on transient network errors, not LLM logic failures
_retry_policy = RetryPolicy(
    max_attempts=3,
    initial_interval=0.5,
    retry_on=lambda exc: isinstance(exc, (httpx.TimeoutException, httpx.ConnectError)),
)


def _extract_first_json_array(text: str) -> str:
    """Return the first balanced [...] substring, or text unchanged."""
    start = text.find("[")
    if start == -1:
        return text
    depth = 0
    for i, ch in enumerate(text[start:], start):
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return text[start:]  # unbalanced — return from first [ to end


def _extract_first_json_object(text: str) -> str:
    """Return the first balanced {...} substring, or text unchanged."""
    start = text.find("{")
    if start == -1:
        return text
    depth = 0
    for i, ch in enumerate(text[start:], start):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return text[start:]  # unbalanced — return from first { to end


def _qa_node(state: AgentState) -> dict:
    messages = [
        SystemMessage(content=(
            "You are a private meeting assistant. Answer concisely using only the context provided. "
            "If the context does not answer the question, say so clearly."
        )),
        HumanMessage(content=(
            f"Goal: {state['goal']}\n\n"
            f"Context:\n{state['context']}\n\n"
            f"Question: {state['question']}"
        )),
    ]
    response = _llm.invoke(messages)
    return {"result": response.content}


def _suggestions_node(state: AgentState) -> dict:
    messages = [
        SystemMessage(content=(
            "Given the last 5 minutes of this meeting, suggest exactly 3 smart follow-up questions "
            "to help achieve the goal. Return a JSON array of exactly 3 question strings. "
            "No markdown fences, no extra text — raw JSON only."
        )),
        HumanMessage(content=(
            f"Goal: {state['goal']}\n\n"
            f"Recent transcript:\n{state['window_text']}"
        )),
    ]
    response = _llm.invoke(messages)
    raw = _extract_first_json_array(response.content.strip())
    return {"result": raw}


def _summarize_node(state: AgentState) -> dict:
    commitment_lines = "\n".join(
        f"- {row.get('owner', 'Unknown')} will {row.get('action', '')} by {row.get('deadline', 'TBD')}"
        for row in state["commitments"]
    ) or "None captured"

    messages = [
        SystemMessage(content=(
            "You are a meeting assistant. Produce a structured meeting summary as valid JSON "
            "with exactly these keys: summary, mom, email, debrief. "
            "No markdown fences, no extra text — raw JSON only."
        )),
        HumanMessage(content=(
            f"Goal: {state['goal']}\n\n"
            f"Commitments:\n{commitment_lines}\n\n"
            f"Transcript:\n{state['transcript']}"
        )),
    ]

    def _to_str(value) -> str:
        if isinstance(value, list):
            return "\n".join(str(item) for item in value)
        return str(value) if value else ""

    response = _llm.invoke(messages)
    raw = _extract_first_json_object(response.content.strip())
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        parsed = {}

    fallback = raw or f"Meeting summary. Goal: {state['goal']}."
    result = {
        "summary": _to_str(parsed.get("summary")) or fallback,
        "mom": _to_str(parsed.get("mom")) or f"# Minutes of Meeting\n\n{fallback}",
        "email": _to_str(parsed.get("email")) or f"Subject: Meeting follow-up\n\n{fallback}",
        "debrief": _to_str(parsed.get("debrief")) or f"Goal: {state['goal']}. Commitments: {len(state['commitments'])}.",
    }
    return {"result_dict": result}


def _cleanup_node(state: AgentState) -> dict:
    messages = [
        SystemMessage(content=(
            "You are a transcript editor. Fix grammar, expand [unclear] tags where possible, "
            "and normalize punctuation. Preserve the exact [ts] Speaker: line format. "
            "Return only the corrected transcript text with no extra commentary."
        )),
        HumanMessage(content=state["transcript"]),
    ]
    response = _llm.invoke(messages)
    return {"cleaned_transcript": response.content}


def _router(state: AgentState) -> Literal["qa_node", "suggestions_node", "summarize_node", "cleanup_node"]:
    task = state.get("task", "qa")
    if task == "suggestions":
        return "suggestions_node"
    if task == "summarize":
        return "summarize_node"
    if task == "cleanup":
        return "cleanup_node"
    return "qa_node"


class MeetingAgentGraph:

    def __init__(self, session_id: str | None = None) -> None:
        checkpointer = InMemorySaver()
        self.graph = (
            StateGraph(AgentState)
            .add_node("qa_node", _qa_node, retry_policy=_retry_policy)
            .add_node("suggestions_node", _suggestions_node, retry_policy=_retry_policy)
            .add_node("summarize_node", _summarize_node, retry_policy=_retry_policy)
            .add_node("cleanup_node", _cleanup_node, retry_policy=_retry_policy)
            .add_conditional_edges(START, _router, ["qa_node", "suggestions_node", "summarize_node", "cleanup_node"])
            .add_edge("qa_node", END)
            .add_edge("suggestions_node", END)
            .add_edge("summarize_node", END)
            .add_edge("cleanup_node", END)
            .compile(checkpointer=checkpointer)
        )
        # Tie thread_id to session so state never bleeds across meetings.
        self._thread_id = session_id or str(uuid.uuid4())

    def _config(self) -> dict:
        return {"configurable": {"thread_id": self._thread_id}}

    async def answer_question(self, question: str, context: str, goal: str) -> str:
        state = {
            "task": "qa",
            "question": question,
            "context": context,
            "goal": goal,
            "window_text": "",
            "transcript": "",
            "commitments": [],
            "result": "",
            "result_dict": {},
            "cleaned_transcript": "",
        }
        try:
            result = await self.graph.ainvoke(state, self._config())
            return result["result"]
        except Exception as exc:
            return f"[LLM unavailable: {exc}]"

    async def generate_suggestions(self, window_text: str, goal: str) -> list[str]:
        state = {
            "task": "suggestions",
            "question": "",
            "context": "",
            "goal": goal,
            "window_text": window_text,
            "transcript": "",
            "commitments": [],
            "result": "",
            "result_dict": {},
            "cleaned_transcript": "",
        }
        try:
            result = await self.graph.ainvoke(state, self._config())
            raw = result["result"]
            try:
                suggestions = json.loads(raw)
                if isinstance(suggestions, list):
                    return [str(s) for s in suggestions[:3]]
            except (json.JSONDecodeError, TypeError):
                pass
            # Fallback: split by newlines and strip list markers
            lines = [line.strip().lstrip("-•123456789.) ") for line in raw.splitlines() if line.strip()]
            return lines[:3] if lines else ["Could not generate suggestions."]
        except Exception as exc:
            return [f"[LLM unavailable: {exc}]"]

    async def summarize(self, transcript: str, commitments: list[dict], goal: str) -> dict[str, str]:
        state = {
            "task": "summarize",
            "question": "",
            "context": "",
            "goal": goal,
            "window_text": "",
            "transcript": transcript,
            "commitments": commitments,
            "result": "",
            "result_dict": {},
            "cleaned_transcript": "",
        }
        try:
            result = await self.graph.ainvoke(state, self._config())
            return result["result_dict"]
        except Exception as exc:
            fallback = f"[LLM unavailable: {exc}]"
            return {
                "summary": fallback,
                "mom": f"# Minutes of Meeting\n\n{fallback}",
                "email": f"Subject: Meeting follow-up\n\n{fallback}",
                "debrief": fallback,
            }

    async def cleanup_transcript(self, raw_transcript: str) -> str:
        state = {
            "task": "cleanup",
            "question": "",
            "context": "",
            "goal": "",
            "window_text": "",
            "transcript": raw_transcript,
            "commitments": [],
            "result": "",
            "result_dict": {},
            "cleaned_transcript": "",
        }
        try:
            result = await self.graph.ainvoke(state, self._config())
            return result.get("cleaned_transcript") or raw_transcript
        except Exception:
            return raw_transcript

    async def stream_answer_question(
        self, question: str, context: str, goal: str
    ) -> AsyncGenerator[str, None]:
        state = {
            "task": "qa",
            "question": question,
            "context": context,
            "goal": goal,
            "window_text": "",
            "transcript": "",
            "commitments": [],
            "result": "",
            "result_dict": {},
            "cleaned_transcript": "",
        }
        async for chunk in self.graph.astream(state, self._config(), stream_mode="messages"):
            token, _metadata = chunk
            if isinstance(token, AIMessageChunk) and token.content:
                yield token.content
