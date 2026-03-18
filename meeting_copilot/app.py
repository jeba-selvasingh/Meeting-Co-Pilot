from __future__ import annotations

import time
import uuid
from collections.abc import AsyncGenerator
from dataclasses import asdict
from pathlib import Path

from meeting_copilot.config import DB_PATH, EXPORT_DIR, PII_REDACTION
from meeting_copilot.llm import MeetingAgentGraph
from meeting_copilot.privacy import redact
from meeting_copilot.retrieval import HybridRetriever
from meeting_copilot.state import MeetingState, Utterance
from meeting_copilot.store import SessionStore
from meeting_copilot.tracks import (
    build_meeting_brief,
    detect_commitments,
    detect_contradictions,
    detect_decisions,
    detect_hot_words,
    detect_jargon,
    detect_sentiment_alert,
    generate_preloaded_questions,
    get_sentiment_score,
    normalized_embedding,
    should_refresh_suggestions,
    transcript_window_text,
    update_participation,
)


class MeetingCopilotApp:
    def __init__(self, db_path: str = DB_PATH, user_speaker_id: str = "You") -> None:
        self.state = MeetingState()
        self.user_speaker_id = user_speaker_id
        self.session_id = str(uuid.uuid4())
        self.retriever = HybridRetriever()
        self.store = SessionStore(db_path)
        self.llm = MeetingAgentGraph(session_id=self.session_id)

    async def start(self) -> None:
        pass

    async def close(self) -> None:
        self.store.close()

    def pre_meeting_setup(
        self,
        invite_text: str,
        agenda: str,
        documents: list[str],
        meeting_goal: str,
        attendees: dict[str, str],
        hot_words: list[str],
    ) -> MeetingState:
        self.state.meeting_goal = meeting_goal
        self.state.attendees = dict(attendees)
        self.state.hot_words = list(hot_words)
        self.state.injected_docs = list(documents)
        self.state.meeting_brief = build_meeting_brief(invite_text, agenda, attendees, meeting_goal)
        self.state.preloaded_questions = generate_preloaded_questions(meeting_goal, agenda)

        if invite_text.strip():
            self.retriever.add_document("invite", invite_text, {"type": "invite"})
        if agenda.strip():
            self.retriever.add_document("agenda", agenda, {"type": "agenda"})
        for idx, doc in enumerate(documents):
            if doc.strip():
                self.retriever.add_document(f"doc-{idx}", doc, {"type": "injected_doc"})
        return self.state

    def start_recording(self) -> None:
        self.state.is_recording = True

    async def ingest_transcript_line(
        self,
        timestamp: float,
        speaker: str,
        text: str,
        confidence: float = 0.9,
        source: str = "live",
    ) -> Utterance:
        if not self.state.is_recording:
            raise RuntimeError("Recording has not started.")

        normalized_text = text
        if confidence < 0.45:
            normalized_text = "[unclear] " + text

        if PII_REDACTION:
            normalized_text, _ = redact(normalized_text)

        utterance = Utterance(
            timestamp=timestamp,
            speaker=speaker,
            text=normalized_text,
            confidence=confidence,
            source=source,
        )
        self.state.transcript_buffer.append(utterance)
        self.state.full_transcript += f"[{timestamp:.0f}] {speaker}: {normalized_text}\n"

        self.store.save_utterance(self.session_id, utterance)
        self.retriever.add_document(
            f"utt-{len(self.state.transcript_buffer)}",
            normalized_text,
            {"type": "transcript", "speaker": speaker, "ts": timestamp},
        )

        commitments = detect_commitments(utterance)
        self.state.commitments.extend(commitments)

        self.state.decisions.extend(detect_decisions(utterance))

        sentiment = detect_sentiment_alert(utterance)
        if sentiment:
            self.state.sentiment_alerts.append(sentiment)

        scores = get_sentiment_score(normalized_text)
        compound = scores["compound"]
        trend = self.state.speaker_sentiment_trend.setdefault(speaker, [])
        trend.append(compound)

        detect_jargon(self.state, utterance)
        detect_hot_words(self.state, utterance)
        update_participation(self.state, utterance, self.user_speaker_id)

        contradictions = detect_contradictions(self.state, utterance)
        self.state.contradictions.extend(contradictions)

        return utterance

    async def ask_question(self, question: str, top_k: int = 5) -> str:
        self.state.user_question = question
        context_docs = self.retriever.query(question, top_k=top_k, now_ts=time.time())
        context = "\n".join(doc.text for doc in context_docs)

        answer = await self.llm.answer_question(question, context, self.state.meeting_goal)
        self.state.qa_response = answer
        self.state.qa_history.append({"question": question, "answer": answer})
        self.store.save_qa(self.session_id, question, answer, time.time())
        return answer

    async def stream_question(self, question: str, top_k: int = 5) -> AsyncGenerator[str, None]:
        context_docs = self.retriever.query(question, top_k=top_k, now_ts=time.time())
        context = "\n".join(doc.text for doc in context_docs)
        full = ""
        async for token in self.llm.stream_answer_question(question, context, self.state.meeting_goal):
            full += token
            yield token
        self.state.qa_response = full
        self.state.qa_history.append({"question": question, "answer": full})
        self.store.save_qa(self.session_id, question, full, time.time())

    async def refresh_suggestions(self, now_ts: float | None = None, interval_seconds: int = 60) -> list[str]:
        now_ts = now_ts or time.time()
        window_text = transcript_window_text(self.state, now_ts=now_ts, window_seconds=300)
        if not window_text.strip():
            return self.state.suggested_questions

        embedding = normalized_embedding(window_text)
        if not should_refresh_suggestions(self.state, embedding, now_ts=now_ts, interval_seconds=interval_seconds):
            return self.state.suggested_questions

        suggestions = await self.llm.generate_suggestions(window_text, self.state.meeting_goal)
        self.state.suggested_questions = suggestions
        self.state.last_suggestion_time = now_ts
        self.state.last_transcript_embedding = embedding
        return suggestions

    async def stop_and_finalize(self, output_dir: str = EXPORT_DIR) -> dict[str, str]:
        self.state.is_recording = False

        corrected_transcript = await self._reprocess_transcript(self.state.transcript_buffer)

        generated = await self.llm.summarize(corrected_transcript, self.state.commitments, self.state.meeting_goal)
        self.state.meeting_summary = generated["summary"]
        self.state.mom_document = generated["mom"]
        self.state.followup_email_draft = generated["email"]
        self.state.personal_debrief = generated["debrief"]
        self.state.meeting_score = self._score_meeting(corrected_transcript)

        self.store.save_meeting(
            self.session_id,
            self.state.meeting_goal,
            self.state.attendees,
            self.state.meeting_score,
            self.state.meeting_summary,
            time.time(),
        )
        self.store.save_commitments(self.session_id, self.state.commitments)
        self.store.save_decisions(self.session_id, self.state.decisions)

        exports = self._export_bundle(output_dir=output_dir, corrected_transcript=corrected_transcript)
        return exports

    def snapshot(self) -> dict:
        payload = asdict(self.state)
        payload["transcript_buffer"] = [asdict(row) for row in self.state.transcript_buffer]
        return payload

    async def _reprocess_transcript(self, rows: list[Utterance]) -> str:
        corrected_lines: list[str] = []
        for row in rows:
            text = row.text.strip()
            if text and text[-1] not in {".", "!", "?"}:
                text += "."
            corrected_lines.append(f"[{row.timestamp:.0f}] {row.speaker}: {text}")
        raw_transcript = "\n".join(corrected_lines)
        return await self.llm.cleanup_transcript(raw_transcript)

    def _score_meeting(self, transcript: str) -> dict[str, float]:
        lines = [line for line in transcript.splitlines() if line.strip()]
        commitment_count = len(self.state.commitments)
        participants = len(self.state.participation_stats)
        clarity = min(10.0, 4.0 + commitment_count * 1.5)
        balance = min(10.0, 3.0 + participants * 1.2)
        quality = min(10.0, 4.0 + (0.7 * commitment_count) + (0.3 * participants))
        efficiency = min(10.0, 5.0 + (len(lines) / 25.0))
        overall = round((clarity + balance + quality + efficiency) / 4.0, 2)
        return {
            "clarity_of_outcomes": round(clarity, 2),
            "participation_balance": round(balance, 2),
            "decision_quality": round(quality, 2),
            "time_efficiency": round(efficiency, 2),
            "overall": overall,
        }

    def _export_bundle(self, output_dir: str, corrected_transcript: str) -> dict[str, str]:
        path = Path(output_dir)
        path.mkdir(parents=True, exist_ok=True)

        transcript_path = path / f"{self.session_id}_transcript.md"
        mom_path = path / f"{self.session_id}_mom.md"
        qa_path = path / f"{self.session_id}_qa.md"
        summary_path = path / f"{self.session_id}_summary.md"

        transcript_path.write_text("# Final Transcript\n\n" + corrected_transcript + "\n", encoding="utf-8")

        mom_content = self.state.mom_document
        if self.state.decisions:
            decision_lines = "\n".join(
                f"- [{row['ts']}] {row['made_by']}: {row['decision']}"
                for row in self.state.decisions
            )
            mom_content += f"\n\n## Decisions Made\n\n{decision_lines}\n"
        mom_path.write_text(mom_content + "\n", encoding="utf-8")

        qa_lines = ["# Q&A Log", ""]
        for idx, row in enumerate(self.state.qa_history, start=1):
            qa_lines.append(f"## Q{idx}")
            qa_lines.append(row["question"])
            qa_lines.append("")
            qa_lines.append(f"A{idx}: {row['answer']}")
            qa_lines.append("")
        qa_path.write_text("\n".join(qa_lines), encoding="utf-8")

        summary_lines = [
            "# Meeting Intelligence Summary",
            "",
            "## Brief",
            self.state.meeting_brief,
            "",
            "## Summary",
            self.state.meeting_summary,
            "",
            "## Personal Debrief",
            self.state.personal_debrief,
            "",
            "## Meeting Score",
            str(self.state.meeting_score),
            "",
            "## Follow-up Email Draft",
            self.state.followup_email_draft,
        ]
        summary_path.write_text("\n".join(summary_lines), encoding="utf-8")

        return {
            "transcript": str(transcript_path),
            "mom": str(mom_path),
            "qa": str(qa_path),
            "summary": str(summary_path),
        }
