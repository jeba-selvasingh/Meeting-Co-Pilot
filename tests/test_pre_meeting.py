from __future__ import annotations

import tempfile
import unittest

from meeting_copilot import MeetingCopilotApp


class TestPreMeetingSetup(unittest.IsolatedAsyncioTestCase):
    async def test_pre_meeting_setup_builds_brief_and_index(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app = MeetingCopilotApp(db_path=f"{tmp}/state.db")
            await app.start()

            state = app.pre_meeting_setup(
                invite_text="Weekly planning with product and finance",
                agenda="Review Q2 budget and launch timeline",
                documents=["PRD: launch in July", "Last MoM: finance requested cost controls"],
                meeting_goal="Get budget approval",
                attendees={"A": "Alice - Product", "B": "Bob - Finance"},
                hot_words=["budget", "delay"],
            )

            self.assertIn("# Meeting Brief", state.meeting_brief)
            self.assertGreaterEqual(len(state.preloaded_questions), 3)
            self.assertEqual(state.meeting_goal, "Get budget approval")
            self.assertEqual(len(app.retriever.documents), 4)  # invite + agenda + 2 docs

            await app.close()


if __name__ == "__main__":
    unittest.main()
