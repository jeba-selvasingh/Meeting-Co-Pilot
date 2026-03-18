from __future__ import annotations

import tempfile
import time
import unittest

from meeting_copilot import MeetingCopilotApp


class TestLiveTracks(unittest.IsolatedAsyncioTestCase):
    async def test_tracks_update_during_transcript_ingest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app = MeetingCopilotApp(db_path=f"{tmp}/state.db", user_speaker_id="You")
            await app.start()
            app.pre_meeting_setup(
                invite_text="Roadmap sync",
                agenda="Timeline and budget",
                documents=["The roadmap launch is in July."],
                meeting_goal="Secure final timeline and budget",
                attendees={"A": "Alice", "You": "You"},
                hot_words=["budget", "risk"],
            )
            app.start_recording()

            base = time.time()
            await app.ingest_transcript_line(base, "Alice", "The launch is in June and budget has risk")
            await app.ingest_transcript_line(base + 10, "Alice", "Bob will send the report by Friday")
            await app.ingest_transcript_line(base + 20, "Alice", "The PRD covers EBITDA metrics and we are blocked")

            suggestions = await app.refresh_suggestions(now_ts=base + 120, interval_seconds=30)

            self.assertTrue(app.state.commitments)
            self.assertTrue(app.state.sentiment_alerts)
            self.assertTrue(app.state.hot_word_alerts)
            self.assertIn("EBITDA", app.state.jargon_definitions)
            self.assertTrue(app.state.contradictions)
            self.assertEqual(len(suggestions), 3)

            await app.close()


if __name__ == "__main__":
    unittest.main()
