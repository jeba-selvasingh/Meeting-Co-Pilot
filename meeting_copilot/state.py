from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Utterance:
    timestamp: float
    speaker: str
    text: str
    confidence: float
    source: str = "live"


@dataclass
class MeetingState:
    # Pre-meeting
    meeting_goal: str = ""
    meeting_brief: str = ""
    injected_docs: list[str] = field(default_factory=list)
    preloaded_questions: list[str] = field(default_factory=list)
    attendees: dict[str, str] = field(default_factory=dict)
    hot_words: list[str] = field(default_factory=list)

    # Live transcription
    transcript_buffer: list[Utterance] = field(default_factory=list)
    full_transcript: str = ""
    is_recording: bool = False

    # Q&A track
    user_question: str = ""
    qa_response: str = ""
    qa_history: list[dict[str, str]] = field(default_factory=list)

    # Suggestion track
    suggested_questions: list[str] = field(default_factory=list)
    last_suggestion_time: float = 0.0
    last_transcript_embedding: list[float] = field(default_factory=list)

    # Commitment track
    commitments: list[dict[str, str]] = field(default_factory=list)

    # Decision track
    decisions: list[dict[str, str]] = field(default_factory=list)

    # Sentiment + participation
    sentiment_alerts: list[str] = field(default_factory=list)
    speaker_sentiment_trend: dict[str, list[float]] = field(default_factory=dict)
    participation_stats: dict[str, float] = field(default_factory=dict)
    nudge_message: str = ""

    # Contradiction track
    contradictions: list[dict[str, str]] = field(default_factory=list)

    # Extra live tracks
    jargon_definitions: dict[str, str] = field(default_factory=dict)
    hot_word_alerts: list[str] = field(default_factory=list)
    # Deduplication log: "word|speaker|minute_bucket" strings
    hot_word_seen: list[str] = field(default_factory=list)

    # Post-meeting
    meeting_summary: str = ""
    mom_document: str = ""
    followup_email_draft: str = ""
    personal_debrief: str = ""
    meeting_score: dict[str, Any] = field(default_factory=dict)


KNOWN_JARGON = {
    "EBITDA": "Earnings Before Interest, Taxes, Depreciation & Amortization",
    "PRD": "Product Requirements Document",
    "SLA": "Service Level Agreement",
    "KPI": "Key Performance Indicator",
    "ROI": "Return on Investment",
}
