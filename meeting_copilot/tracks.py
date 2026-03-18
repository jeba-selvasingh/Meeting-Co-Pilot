from __future__ import annotations

import re
from collections import defaultdict

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer as _SIA

from meeting_copilot.retrieval import cosine_similarity, embed_text
from meeting_copilot.state import KNOWN_JARGON, MeetingState, Utterance

_COMMITMENT_REGEX = re.compile(
    r"(?i)(?P<owner>[A-Z][a-z]+)?\s*(?:will|to)\s+(?P<action>.+?)(?:\s+by\s+(?P<deadline>[A-Za-z0-9 ,\-/]+))?[\.!]?$"
)
_MONTHS = {
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
}
_DECISION_PHRASES = re.compile(
    r"(?i)(?:we(?:'?ve)?\s+decided|agreed\s+to|approved|going\s+with|"
    r"confirmed|decision\s+is|settled\s+on)"
)

_sia = _SIA()


def detect_commitments(utterance: Utterance) -> list[dict[str, str]]:
    results: list[dict[str, str]] = []
    chunks = re.split(r"\band\b|,", utterance.text)
    for chunk in chunks:
        match = _COMMITMENT_REGEX.search(chunk.strip())
        if not match:
            continue
        action = match.group("action").strip()
        if len(action.split()) < 2:
            continue
        owner = match.group("owner") or utterance.speaker
        deadline = (match.group("deadline") or "TBD").strip()
        results.append(
            {
                "owner": owner,
                "action": action,
                "deadline": deadline,
                "timestamp": str(utterance.timestamp),
            }
        )
    return results


def detect_decisions(utterance: Utterance) -> list[dict[str, str]]:
    if _DECISION_PHRASES.search(utterance.text):
        return [{"decision": utterance.text.strip(),
                 "made_by": utterance.speaker,
                 "ts": str(utterance.timestamp)}]
    return []


def detect_sentiment_alert(utterance: Utterance) -> str | None:
    compound = _sia.polarity_scores(utterance.text)["compound"]
    if compound <= -0.5:
        return f"⚠️ Very negative from {utterance.speaker} ({compound:.2f})"
    if compound <= -0.1:
        return f"⚠️ Negative from {utterance.speaker} ({compound:.2f})"
    return None


def get_sentiment_score(text: str) -> dict[str, float]:
    return _sia.polarity_scores(text)


def update_participation(state: MeetingState, utterance: Utterance, user_speaker_id: str) -> None:
    speaking_seconds = max(len(utterance.text.split()) / 2.5, 1.0)
    state.participation_stats[utterance.speaker] = state.participation_stats.get(utterance.speaker, 0.0) + speaking_seconds
    total = sum(state.participation_stats.values())
    if total < 60:
        return
    user_share = state.participation_stats.get(user_speaker_id, 0.0) / max(total, 1.0)
    if user_share < 0.12:
        state.nudge_message = "Good moment to bring up your key objective."


def detect_jargon(state: MeetingState, utterance: Utterance) -> None:
    for token in re.findall(r"\b[A-Z]{2,}\b", utterance.text):
        definition = KNOWN_JARGON.get(token, "Domain acronym detected. Ask for a quick definition.")
        state.jargon_definitions[token] = definition


def detect_hot_words(state: MeetingState, utterance: Utterance) -> None:
    text = utterance.text.lower()
    minute_bucket = int(utterance.timestamp // 60)
    for hot_word in state.hot_words:
        if hot_word.lower() in text:
            dedup_key = f"{hot_word.lower()}|{utterance.speaker}|{minute_bucket}"
            if dedup_key not in state.hot_word_seen:
                state.hot_word_seen.append(dedup_key)
                state.hot_word_alerts.append(
                    f"Hot word '{hot_word}' detected at {utterance.timestamp:.0f}s by {utterance.speaker}."
                )


def _extract_subject_month(text: str) -> tuple[str, str] | None:
    sentence = text.lower()
    subject_match = re.search(r"([a-z0-9 ]+?)\s+(?:is|will be|lands|ships)", sentence)
    if not subject_match:
        return None
    subject = _normalize_subject(subject_match.group(1))
    month = next((month for month in _MONTHS if month in sentence), "")
    if not month:
        return None
    return subject, month


def _normalize_subject(raw_subject: str) -> str:
    tokens = [token for token in re.findall(r"[a-z0-9]+", raw_subject) if token]
    if not tokens:
        return raw_subject.strip()
    if "launch" in tokens:
        return "launch"
    stop = {"the", "a", "an", "our", "their", "this", "that", "project", "roadmap"}
    filtered = [token for token in tokens if token not in stop]
    if not filtered:
        filtered = tokens
    return " ".join(filtered[-2:])


def detect_contradictions(state: MeetingState, utterance: Utterance) -> list[dict[str, str]]:
    results: list[dict[str, str]] = []
    current = _extract_subject_month(utterance.text)
    if not current:
        return results

    subject, month = current

    for previous in state.transcript_buffer[:-1]:
        earlier = _extract_subject_month(previous.text)
        if not earlier:
            continue
        prior_subject, prior_month = earlier
        if prior_subject == subject and prior_month != month:
            results.append(
                {
                    "statement": utterance.text,
                    "conflicting_source": previous.text,
                    "timestamp": str(utterance.timestamp),
                }
            )
            return results

    for doc in state.injected_docs:
        doc_fact = _extract_subject_month(doc)
        if doc_fact and doc_fact[0] == subject and doc_fact[1] != month:
            results.append(
                {
                    "statement": utterance.text,
                    "conflicting_source": "pre-meeting document",
                    "timestamp": str(utterance.timestamp),
                }
            )
            return results

    return results


def should_refresh_suggestions(state: MeetingState, current_embedding: list[float], now_ts: float, interval_seconds: int) -> bool:
    if now_ts - state.last_suggestion_time < interval_seconds:
        return False
    if not state.last_transcript_embedding:
        return True
    similarity = cosine_similarity(state.last_transcript_embedding, current_embedding)
    return similarity < 0.95


def transcript_window_text(state: MeetingState, now_ts: float, window_seconds: int = 300) -> str:
    entries = [row.text for row in state.transcript_buffer if now_ts - row.timestamp <= window_seconds]
    return "\n".join(entries)


def build_meeting_brief(invite_text: str, agenda: str, attendees: dict[str, str], goal: str) -> str:
    attendee_lines = [f"- {speaker_id}: {name_role}" for speaker_id, name_role in attendees.items()]
    key_topics = _extract_topics(agenda or invite_text)
    topic_lines = [f"- {topic}" for topic in key_topics]
    question_bank = [
        "What decision must be made today?",
        "What is the timeline risk?",
        "Who owns next steps?",
    ]
    return "\n".join(
        [
            "# Meeting Brief",
            "## Goal",
            goal or "No goal set",
            "## Attendees",
            "\n".join(attendee_lines) if attendee_lines else "- Not provided",
            "## Likely Topics",
            "\n".join(topic_lines) if topic_lines else "- Not enough context",
            "## Pre-loaded Questions",
            "\n".join(f"- {question}" for question in question_bank),
        ]
    )


def generate_preloaded_questions(goal: str, agenda: str) -> list[str]:
    topics = _extract_topics(agenda)
    goal_focus = goal.strip() or "our main objective"
    seed = topics[0] if topics else "current roadmap"
    return [
        f"What evidence supports {seed}?",
        f"What blocks progress toward {goal_focus}?",
        "Can we commit owners and deadlines before we close?",
    ]


def _extract_topics(text: str) -> list[str]:
    tokens = [token.lower() for token in re.findall(r"[A-Za-z]{4,}", text)]
    stop = {
        "about",
        "meeting",
        "today",
        "agenda",
        "there",
        "their",
        "would",
        "could",
        "should",
        "after",
        "before",
        "where",
    }
    counts: dict[str, int] = defaultdict(int)
    for token in tokens:
        if token in stop:
            continue
        counts[token] += 1
    ranked = sorted(counts.items(), key=lambda row: row[1], reverse=True)
    return [token for token, _ in ranked[:5]]


def normalized_embedding(text: str) -> list[float]:
    return embed_text(text)
