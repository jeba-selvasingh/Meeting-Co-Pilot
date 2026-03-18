from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import streamlit as st

from meeting_copilot import MeetingCopilotApp
from meeting_copilot.async_runtime import AsyncRuntime
from meeting_copilot.live_transcriber import LiveTranscriber, LiveTranscriberConfig


DEFAULT_INVITE = "Q2 planning with budget discussion and delivery timeline."
DEFAULT_AGENDA = "Budget approval, delivery owner, timeline risks, PRD alignment."
DEFAULT_GOAL = "Secure budget approval for Q2 rollout."
DEFAULT_ATTENDEES = "You: You - PM\nA: Alice - Product\nB: Bob - Finance"
DEFAULT_DOCS = "The PRD states launch is in July."
DEFAULT_HOT_WORDS = "budget,delay,risk,cancel"


def parse_attendees(raw: str) -> dict[str, str]:
    rows: dict[str, str] = {}
    for line in raw.splitlines():
        line = line.strip()
        if not line or ":" not in line:
            continue
        speaker_id, label = line.split(":", 1)
        rows[speaker_id.strip()] = label.strip()
    return rows


def parse_documents(raw: str) -> list[str]:
    if not raw.strip():
        return []
    docs = [chunk.strip() for chunk in raw.split("\n---\n")]
    return [doc for doc in docs if doc]


def parse_hot_words(raw: str) -> list[str]:
    return [token.strip() for token in raw.split(",") if token.strip()]


def ensure_runtime() -> AsyncRuntime:
    if "async_runtime" not in st.session_state:
        st.session_state.async_runtime = AsyncRuntime()
    return st.session_state.async_runtime


def ensure_app(runtime: AsyncRuntime) -> MeetingCopilotApp:
    if "copilot_app" not in st.session_state:
        app = MeetingCopilotApp()
        runtime.run(app.start())
        st.session_state.copilot_app = app
        st.session_state.pre_meeting_done = False
        st.session_state.recording = False
        st.session_state.exports = {}
    return st.session_state.copilot_app


def teardown_session() -> None:
    engine: LiveTranscriber | None = st.session_state.get("live_engine")
    if engine is not None:
        engine.stop()

    runtime: AsyncRuntime | None = st.session_state.get("async_runtime")
    app: MeetingCopilotApp | None = st.session_state.get("copilot_app")

    if runtime is not None and app is not None:
        try:
            runtime.run(app.close())
        except Exception:
            pass

    if runtime is not None:
        runtime.stop()

    st.session_state.clear()


def transcript_lines(state: Any) -> list[str]:
    return [f"[{row.timestamp:.0f}] {row.speaker}: {row.text}" for row in state.transcript_buffer]


def render_mic_controls(runtime: AsyncRuntime, app: MeetingCopilotApp) -> None:
    st.markdown("**Live Microphone Transcription / Translation**")

    mic_speaker = st.text_input("Mic speaker label", value="You", key="mic_speaker")
    mic_mode = st.selectbox(
        "Mic task",
        options=["transcribe", "translate"],
        format_func=lambda value: "Transcribe (original language)" if value == "transcribe" else "Translate to English",
        key="mic_mode",
    )
    mic_language = st.text_input("Language code (optional, e.g. en, es)", value="", key="mic_language")
    mic_chunk_seconds = st.slider("Chunk size (seconds)", min_value=3, max_value=10, value=5, step=1, key="mic_chunk")
    mic_energy = st.slider(
        "Speech sensitivity (lower = more sensitive)",
        min_value=0.001,
        max_value=0.02,
        value=0.004,
        step=0.001,
        key="mic_energy",
    )

    engine: LiveTranscriber | None = st.session_state.get("live_engine")
    is_running = bool(engine and engine.is_running)

    col_start, col_stop, col_refresh = st.columns([1, 1, 1])

    with col_start:
        start_mic = st.button("Start Live Mic", disabled=(not app.state.is_recording) or is_running)
    with col_stop:
        stop_mic = st.button("Stop Live Mic", disabled=not is_running)
    with col_refresh:
        refresh = st.button("Refresh View")

    if start_mic:
        if engine is not None and engine.is_running:
            engine.stop()

        config = LiveTranscriberConfig(
            speaker=mic_speaker.strip() or "You",
            task=mic_mode,
            language=(mic_language.strip() or None),
            chunk_seconds=mic_chunk_seconds,
            energy_threshold=mic_energy,
        )

        new_engine = LiveTranscriber(app=app, runtime=runtime, config=config)
        try:
            new_engine.start()
            st.session_state.live_engine = new_engine
            st.success("Live microphone started.")
        except Exception as exc:
            st.error(f"Could not start live microphone: {exc}")

    if stop_mic and engine is not None:
        engine.stop()
        st.success("Live microphone stopped.")

    if refresh:
        st.rerun()

    engine = st.session_state.get("live_engine")
    snapshot = engine.snapshot() if engine is not None else {
        "running": False,
        "status": "idle",
        "last_error": "",
        "last_transcript": "",
        "recent_transcripts": [],
    }

    st.write(f"Mic status: `{snapshot['status']}`")
    if snapshot["last_error"]:
        st.error(snapshot["last_error"])
    if snapshot["last_transcript"]:
        st.write(f"Last transcript: {snapshot['last_transcript']}")
    if snapshot["recent_transcripts"]:
        st.text_area(
            "Recent mic transcripts",
            value="\n".join(snapshot["recent_transcripts"]),
            height=120,
            disabled=True,
        )


def main() -> None:
    st.set_page_config(page_title="Meeting Co-Pilot", layout="wide")
    st.title("Meeting Co-Pilot v2")

    runtime = ensure_runtime()
    app = ensure_app(runtime)

    with st.sidebar:
        st.header("Session")
        if st.button("Reset Session"):
            teardown_session()
            st.rerun()

        st.write(f"Session ID: `{app.session_id}`")
        st.write(f"Recording: {'Yes' if app.state.is_recording else 'No'}")
        st.write(f"Goal: {app.state.meeting_goal or 'Not set'}")

    st.subheader("Phase 0: Pre-Meeting Setup")
    with st.form("pre_meeting_form"):
        col_a, col_b = st.columns(2)
        with col_a:
            invite_text = st.text_area("Calendar Invite", value=DEFAULT_INVITE, height=90)
            agenda = st.text_area("Agenda", value=DEFAULT_AGENDA, height=90)
            goal = st.text_input("Meeting Goal", value=DEFAULT_GOAL)
        with col_b:
            attendees_raw = st.text_area("Attendees (speaker_id: name - role)", value=DEFAULT_ATTENDEES, height=90)
            docs_raw = st.text_area(
                "Injected Documents (separate docs with \n---\n)",
                value=DEFAULT_DOCS,
                height=90,
            )
            hot_words_raw = st.text_input("Hot Words (comma-separated)", value=DEFAULT_HOT_WORDS)

        setup_clicked = st.form_submit_button("Initialize Meeting")

    if setup_clicked:
        errors = []
        if not goal.strip():
            errors.append("Meeting Goal is required.")
        parsed_attendees = parse_attendees(attendees_raw)
        if not parsed_attendees:
            errors.append("At least one attendee is required (format: speaker_id: Name - Role).")
        if errors:
            for msg in errors:
                st.error(msg)
        else:
            state = app.pre_meeting_setup(
                invite_text=invite_text,
                agenda=agenda,
                documents=parse_documents(docs_raw),
                meeting_goal=goal,
                attendees=parsed_attendees,
                hot_words=parse_hot_words(hot_words_raw),
            )
            st.session_state.pre_meeting_done = True
            st.success("Pre-meeting context initialized.")
            st.markdown(state.meeting_brief)

    st.divider()

    col_left, col_mid, col_right = st.columns([1.3, 1.1, 1.2])

    with col_left:
        st.subheader("Transcript")
        if st.button("Start Recording", disabled=app.state.is_recording):
            app.start_recording()
            st.session_state.recording = True

        with st.form("ingest_form"):
            speaker = st.text_input("Speaker", value="Alice")
            text = st.text_area("Utterance", value="")
            confidence = st.slider("Confidence", min_value=0.0, max_value=1.0, value=0.9, step=0.05)
            add_line = st.form_submit_button("Add Transcript Line", disabled=not app.state.is_recording)
        if add_line and text.strip():
            runtime.run(
                app.ingest_transcript_line(
                    timestamp=time.time(),
                    speaker=speaker,
                    text=text,
                    confidence=confidence,
                )
            )
            st.success("Transcript line added.")

        render_mic_controls(runtime, app)

        st.text_area(
            "Live Transcript",
            value="\n".join(transcript_lines(app.state)),
            height=280,
            disabled=True,
        )

    with col_mid:
        st.subheader("Private Q&A")
        with st.form("qa_form"):
            question = st.text_area("Ask the agent", value="", height=120)
            ask_clicked = st.form_submit_button("Ask", disabled=not app.state.is_recording)
        if ask_clicked and question.strip():
            st.markdown("**Answer**:")
            def _factory(q=question.strip()):
                return app.stream_question(q)
            st.write_stream(runtime.run_stream(_factory))

        st.subheader("Suggested Questions")
        if st.button("Refresh Suggestions", disabled=not app.state.is_recording):
            runtime.run(app.refresh_suggestions(now_ts=time.time(), interval_seconds=0))
        if app.state.suggested_questions:
            for suggestion in app.state.suggested_questions:
                st.write(f"- {suggestion}")

    with col_right:
        st.subheader("Commitments")
        if app.state.commitments:
            for row in app.state.commitments:
                st.write(f"- {row['owner']} will {row['action']} by {row['deadline']}")
        else:
            st.write("No commitments detected yet.")

        st.subheader("Decisions")
        if app.state.decisions:
            for row in app.state.decisions:
                st.write(f"- [{row['ts']}] **{row['made_by']}**: {row['decision']}")
        else:
            st.write("No decisions detected yet.")

        st.subheader("Alerts")
        for alert in app.state.sentiment_alerts[-5:]:
            st.warning(alert)
        for alert in app.state.hot_word_alerts[-5:]:
            st.info(alert)
        if app.state.contradictions:
            for row in app.state.contradictions[-5:]:
                st.error(f"Possible contradiction: {row['statement']}")
        if app.state.nudge_message:
            st.info(app.state.nudge_message)

        if app.state.speaker_sentiment_trend:
            with st.expander("Sentiment Trend"):
                for spk, scores in app.state.speaker_sentiment_trend.items():
                    if scores:
                        avg = sum(scores) / len(scores)
                        st.write(f"**{spk}**: avg {avg:.2f} over {len(scores)} utterance(s)")

        st.subheader("Jargon")
        if app.state.jargon_definitions:
            for term, definition in app.state.jargon_definitions.items():
                st.write(f"- **{term}**: {definition}")

    st.divider()
    st.subheader("Phase 3: Finalize")
    if st.button("Stop Recording and Generate Outputs", disabled=not app.state.is_recording):
        engine: LiveTranscriber | None = st.session_state.get("live_engine")
        if engine is not None and engine.is_running:
            engine.stop()

        exports = runtime.run(app.stop_and_finalize())
        st.session_state.exports = exports
        st.success("Post-meeting outputs generated.")

    if st.session_state.get("exports"):
        exports = st.session_state["exports"]
        st.write("Download exported files:")
        dl_cols = st.columns(len(exports))
        for col, (name, path) in zip(dl_cols, exports.items()):
            file_path = Path(path)
            if file_path.exists():
                with col:
                    st.download_button(
                        label=f"{name}.md",
                        data=file_path.read_bytes(),
                        file_name=file_path.name,
                        mime="text/markdown",
                        key=f"dl_{name}",
                    )
        if app.state.meeting_summary:
            st.markdown("**Meeting Summary**")
            st.write(app.state.meeting_summary)
        if app.state.followup_email_draft:
            st.markdown("**Follow-up Email Draft**")
            st.text_area("Email", value=app.state.followup_email_draft, height=180)


if __name__ == "__main__":
    main()
