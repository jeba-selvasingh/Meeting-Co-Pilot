"""Tests for VADER-based sentiment analysis (Step 3)."""
import asyncio
import time
import unittest

from meeting_copilot.state import Utterance
from meeting_copilot.tracks import detect_sentiment_alert, get_sentiment_score


def _utt(text: str, speaker: str = "Alice") -> Utterance:
    return Utterance(timestamp=time.time(), speaker=speaker, text=text, confidence=0.9)


class TestDetectSentimentAlert(unittest.TestCase):
    def test_very_negative_returns_alert(self):
        result = detect_sentiment_alert(_utt("This is absolutely terrible, awful, and catastrophic!"))
        self.assertIsNotNone(result)
        self.assertIn("Very negative", result)

    def test_positive_returns_none(self):
        result = detect_sentiment_alert(_utt("Great job, everything looks excellent and wonderful!"))
        self.assertIsNone(result)

    def test_neutral_returns_none(self):
        result = detect_sentiment_alert(_utt("The meeting will start at 3pm."))
        self.assertIsNone(result)

    def test_alert_contains_speaker_and_score(self):
        result = detect_sentiment_alert(_utt("This is an utter disaster and failure.", speaker="Bob"))
        self.assertIsNotNone(result)
        self.assertIn("Bob", result)
        # Should contain a numeric score
        import re
        self.assertRegex(result, r"-?\d+\.\d+")

    def test_mildly_negative_triggers_alert(self):
        # "we are blocked" should have compound around -0.4 and trigger <= -0.1
        result = detect_sentiment_alert(_utt("we are blocked"))
        self.assertIsNotNone(result)


class TestGetSentimentScore(unittest.TestCase):
    def test_has_compound_key(self):
        scores = get_sentiment_score("This is fine.")
        self.assertIn("compound", scores)

    def test_compound_is_float(self):
        scores = get_sentiment_score("Terrible outcome.")
        self.assertIsInstance(scores["compound"], float)

    def test_positive_compound_for_positive_text(self):
        scores = get_sentiment_score("I love this, it's amazing and wonderful!")
        self.assertGreater(scores["compound"], 0)

    def test_negative_compound_for_negative_text(self):
        scores = get_sentiment_score("This is a disaster and a total failure.")
        self.assertLess(scores["compound"], 0)


class TestSentimentTrend(unittest.TestCase):
    def test_speaker_trend_populated_after_ingest(self):
        from meeting_copilot.app import MeetingCopilotApp
        app = MeetingCopilotApp(db_path=":memory:")
        app.state.is_recording = True
        asyncio.run(app.ingest_transcript_line(time.time(), "Alice", "This is a great outcome."))
        self.assertIn("Alice", app.state.speaker_sentiment_trend)
        self.assertEqual(len(app.state.speaker_sentiment_trend["Alice"]), 1)

    def test_multiple_utterances_accumulate(self):
        from meeting_copilot.app import MeetingCopilotApp
        app = MeetingCopilotApp(db_path=":memory:")
        app.state.is_recording = True
        asyncio.run(app.ingest_transcript_line(time.time(), "Alice", "Things look good."))
        asyncio.run(app.ingest_transcript_line(time.time(), "Alice", "I am concerned about this."))
        self.assertEqual(len(app.state.speaker_sentiment_trend["Alice"]), 2)


if __name__ == "__main__":
    unittest.main()
