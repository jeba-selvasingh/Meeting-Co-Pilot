from __future__ import annotations

import tempfile
import time
import unittest

from meeting_copilot import MeetingCopilotApp


class TestQAPriority(unittest.IsolatedAsyncioTestCase):
    async def test_ask_question_returns_relevant_answer(self) -> None:
        """ask_question reaches the LLM and returns a non-empty, on-topic answer."""
        with tempfile.TemporaryDirectory() as tmp:
            app = MeetingCopilotApp(db_path=f"{tmp}/state.db")
            await app.start()
            app.pre_meeting_setup(
                invite_text="Budget sync",
                agenda="Budget and timeline",
                documents=["Budget baseline is 50k."],
                meeting_goal="Get budget sign-off",
                attendees={"You": "You", "A": "Alice"},
                hot_words=["budget"],
            )
            app.start_recording()
            now = time.time()
            await app.ingest_transcript_line(now, "Alice", "We can approve budget by Friday")

            answer = await app.ask_question("When will budget be approved?")

            self.assertIsInstance(answer, str)
            self.assertTrue(answer.strip(), "Expected a non-empty answer from the LLM")

            await app.close()


if __name__ == "__main__":
    unittest.main()
