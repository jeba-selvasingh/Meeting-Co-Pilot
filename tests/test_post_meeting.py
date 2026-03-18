from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path

from meeting_copilot import MeetingCopilotApp


class TestPostMeeting(unittest.IsolatedAsyncioTestCase):
    async def test_stop_and_finalize_exports_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app = MeetingCopilotApp(db_path=f"{tmp}/state.db")
            await app.start()
            app.pre_meeting_setup(
                invite_text="Project planning",
                agenda="Discuss launch and ownership",
                documents=[],
                meeting_goal="Confirm launch owner",
                attendees={"You": "You", "A": "Alice"},
                hot_words=[],
            )
            app.start_recording()
            ts = time.time()
            await app.ingest_transcript_line(ts, "Alice", "Alice will finalize launch checklist by Monday")
            await app.ask_question("What action item is assigned?")

            exports = await app.stop_and_finalize(output_dir=f"{tmp}/exports")

            for key in ["transcript", "mom", "qa", "summary"]:
                path = Path(exports[key])
                self.assertTrue(path.exists(), f"Missing export: {key}")
                self.assertGreater(path.stat().st_size, 0)

            self.assertTrue(app.state.meeting_summary)
            self.assertTrue(app.state.followup_email_draft)
            self.assertIn("overall", app.state.meeting_score)

            await app.close()


if __name__ == "__main__":
    unittest.main()
