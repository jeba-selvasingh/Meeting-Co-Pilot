"""Tests for decision detection in tracks.py."""
import asyncio
import time
import unittest

from meeting_copilot.state import Utterance
from meeting_copilot.tracks import detect_decisions


def _utt(text: str, speaker: str = "Alice") -> Utterance:
    return Utterance(timestamp=time.time(), speaker=speaker, text=text, confidence=0.9)


class TestDecisionDetection(unittest.TestCase):
    def test_weve_decided(self):
        result = detect_decisions(_utt("We've decided to go with option A."))
        self.assertEqual(len(result), 1)

    def test_we_decided(self):
        result = detect_decisions(_utt("We decided to postpone the launch."))
        self.assertEqual(len(result), 1)

    def test_agreed_to(self):
        result = detect_decisions(_utt("The team agreed to increase the budget."))
        self.assertEqual(len(result), 1)

    def test_approved(self):
        result = detect_decisions(_utt("The board approved the proposal."))
        self.assertEqual(len(result), 1)

    def test_going_with(self):
        result = detect_decisions(_utt("We are going with the new vendor."))
        self.assertEqual(len(result), 1)

    def test_confirmed(self):
        result = detect_decisions(_utt("Alice confirmed the delivery date."))
        self.assertEqual(len(result), 1)

    def test_decision_is(self):
        result = detect_decisions(_utt("The decision is to expand to Europe."))
        self.assertEqual(len(result), 1)

    def test_settled_on(self):
        result = detect_decisions(_utt("We settled on version 2."))
        self.assertEqual(len(result), 1)

    def test_case_insensitive(self):
        result = detect_decisions(_utt("WE'VE DECIDED to ship early."))
        self.assertEqual(len(result), 1)

    def test_normal_utterance_returns_empty(self):
        result = detect_decisions(_utt("The weather looks good today."))
        self.assertEqual(result, [])

    def test_decision_dict_keys(self):
        result = detect_decisions(_utt("We've decided to refactor.", speaker="Bob"))
        self.assertIn("decision", result[0])
        self.assertIn("made_by", result[0])
        self.assertIn("ts", result[0])
        self.assertEqual(result[0]["made_by"], "Bob")


class TestDecisionIngestion(unittest.TestCase):
    def test_ingest_populates_state(self):
        from meeting_copilot.app import MeetingCopilotApp
        app = MeetingCopilotApp(db_path=":memory:")
        app.state.is_recording = True
        asyncio.run(
            app.ingest_transcript_line(
                timestamp=time.time(),
                speaker="Alice",
                text="We've decided to use the new framework.",
            )
        )
        self.assertEqual(len(app.state.decisions), 1)
        self.assertEqual(app.state.decisions[0]["made_by"], "Alice")


if __name__ == "__main__":
    unittest.main()
