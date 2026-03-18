from __future__ import annotations

import asyncio
import time

from meeting_copilot import MeetingCopilotApp


async def run_demo() -> None:
    app = MeetingCopilotApp()
    await app.start()

    app.pre_meeting_setup(
        invite_text="Q2 planning with budget discussion and delivery timeline.",
        agenda="Budget approval, delivery owner, timeline risks, PRD alignment.",
        documents=["The PRD states launch is in July."],
        meeting_goal="Secure budget approval for Q2 rollout.",
        attendees={"A": "Alice - Product", "B": "Bob - Finance", "You": "You - PM"},
        hot_words=["budget", "delay", "risk"],
    )

    app.start_recording()
    now = time.time()
    await app.ingest_transcript_line(now, "Alice", "We need budget confirmation for the Q2 rollout")
    await app.ingest_transcript_line(now + 12, "Bob", "I will share final numbers by Friday")
    await app.ingest_transcript_line(now + 28, "You", "Can we confirm if launch is in June")

    answer = await app.ask_question("What budget commitment was made?")
    print("Private answer:", answer)

    suggestions = await app.refresh_suggestions(now_ts=now + 120, interval_seconds=30)
    print("Suggested questions:")
    for question in suggestions:
        print("-", question)

    exports = await app.stop_and_finalize()
    print("Exported files:", exports)
    await app.close()


if __name__ == "__main__":
    asyncio.run(run_demo())
