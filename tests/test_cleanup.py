"""Tests for LLM transcript cleanup (Step 5)."""
import asyncio
import inspect
import time
import unittest
from unittest.mock import MagicMock, patch


class TestCleanupTranscript(unittest.TestCase):
    def test_cleanup_returns_string(self):
        from meeting_copilot.llm import MeetingAgentGraph
        agent = MeetingAgentGraph()

        async def _run():
            with patch("meeting_copilot.llm._llm") as mock_llm:
                mock_response = MagicMock()
                mock_response.content = "[0] Alice: Fixed text."
                mock_llm.invoke.return_value = mock_response
                return await agent.cleanup_transcript("[0] Alice: Fixed text")

        result = asyncio.run(_run())
        self.assertIsInstance(result, str)

    def test_cleanup_llm_down_returns_original(self):
        from meeting_copilot.llm import MeetingAgentGraph
        agent = MeetingAgentGraph()

        async def _run():
            with patch("meeting_copilot.llm._llm") as mock_llm:
                mock_llm.invoke.side_effect = ConnectionError("LLM down")
                return await agent.cleanup_transcript("[0] Alice: Original text.")

        result = asyncio.run(_run())
        self.assertEqual(result, "[0] Alice: Original text.")

    def test_reprocess_is_coroutine(self):
        from meeting_copilot.app import MeetingCopilotApp
        app = MeetingCopilotApp(db_path=":memory:")
        self.assertTrue(inspect.iscoroutinefunction(app._reprocess_transcript))


class TestStopAndFinalizeProducesExports(unittest.TestCase):
    def test_stop_and_finalize_produces_exports(self):
        import tempfile
        from pathlib import Path
        from meeting_copilot.app import MeetingCopilotApp

        with tempfile.TemporaryDirectory() as tmp:
            app = MeetingCopilotApp(db_path=str(Path(tmp) / "test.db"))
            app.pre_meeting_setup(
                invite_text="Q2 planning",
                agenda="budget, timeline",
                documents=[],
                meeting_goal="Approve budget",
                attendees={"You": "PM"},
                hot_words=[],
            )
            app.start_recording()
            asyncio.run(
                app.ingest_transcript_line(time.time(), "You", "We need to finalize the budget.")
            )

            with patch("meeting_copilot.llm._llm") as mock_llm:
                mock_response = MagicMock()
                mock_response.content = '{"summary": "Done.", "mom": "# MoM", "email": "Subject: Done", "debrief": "Good meeting."}'
                mock_llm.invoke.return_value = mock_response
                exports = asyncio.run(app.stop_and_finalize(output_dir=str(Path(tmp) / "exports")))

            self.assertIn("transcript", exports)
            self.assertIn("mom", exports)
            self.assertIn("qa", exports)
            self.assertIn("summary", exports)
            for path in exports.values():
                self.assertTrue(Path(path).exists())


if __name__ == "__main__":
    unittest.main()
