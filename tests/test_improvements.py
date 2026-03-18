"""Tests for the six targeted improvements.

1. Thread ID isolation across MeetingAgentGraph instances.
2. LLM error handling — graceful fallback when Ollama is unreachable.
3. JSON extraction robustness — bracket-counting handles trailing text.
4. Hot word deduplication — same (word, speaker, minute) generates only 1 alert.
5. Empty-doc guard — blank invite/agenda/docs are not indexed.
6. Form parsing helpers — attendee validation, document splitting.
"""
from __future__ import annotations

import tempfile
import time
import unittest
from unittest.mock import MagicMock, patch

from meeting_copilot.llm import (
    MeetingAgentGraph,
    _extract_first_json_array,
    _extract_first_json_object,
)
from meeting_copilot.state import MeetingState, Utterance
from meeting_copilot.tracks import detect_hot_words
from meeting_copilot import MeetingCopilotApp


# ---------------------------------------------------------------------------
# 1. Thread ID isolation
# ---------------------------------------------------------------------------

class TestThreadIsolation(unittest.TestCase):
    def test_session_id_is_used_as_thread_id(self):
        g = MeetingAgentGraph(session_id="my-session-42")
        self.assertEqual(g._thread_id, "my-session-42")

    def test_two_instances_with_different_session_ids_are_isolated(self):
        g1 = MeetingAgentGraph(session_id="session-A")
        g2 = MeetingAgentGraph(session_id="session-B")
        self.assertNotEqual(g1._thread_id, g2._thread_id)

    def test_no_session_id_generates_unique_thread_ids(self):
        g1 = MeetingAgentGraph()
        g2 = MeetingAgentGraph()
        # Without an explicit session_id, each instance gets a UUID.
        self.assertNotEqual(g1._thread_id, g2._thread_id)

    def test_app_passes_session_id_to_graph(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = MeetingCopilotApp(db_path=f"{tmp}/state.db")
            self.assertEqual(app.llm._thread_id, app.session_id)


# ---------------------------------------------------------------------------
# 2. LLM error handling
# ---------------------------------------------------------------------------

class TestLLMErrorHandling(unittest.IsolatedAsyncioTestCase):
    async def test_answer_question_returns_graceful_string_when_ollama_down(self):
        graph = MeetingAgentGraph(session_id="err-test-qa")
        with patch("meeting_copilot.llm._llm") as mock_llm:
            mock_llm.invoke.side_effect = ConnectionError("Ollama not running")
            answer = await graph.answer_question("What is the status?", "ctx", "goal")
        self.assertIsInstance(answer, str)
        self.assertIn("[LLM unavailable", answer)

    async def test_generate_suggestions_returns_list_when_ollama_down(self):
        graph = MeetingAgentGraph(session_id="err-test-sug")
        with patch("meeting_copilot.llm._llm") as mock_llm:
            mock_llm.invoke.side_effect = ConnectionError("Ollama not running")
            suggestions = await graph.generate_suggestions("some transcript text", "goal")
        self.assertIsInstance(suggestions, list)
        self.assertGreater(len(suggestions), 0)
        self.assertTrue(suggestions[0])  # non-empty string

    async def test_summarize_returns_all_keys_when_ollama_down(self):
        graph = MeetingAgentGraph(session_id="err-test-sum")
        with patch("meeting_copilot.llm._llm") as mock_llm:
            mock_llm.invoke.side_effect = ConnectionError("Ollama not running")
            result = await graph.summarize("transcript text", [], "goal")
        for key in ("summary", "mom", "email", "debrief"):
            self.assertIn(key, result)
            self.assertTrue(result[key], f"Field '{key}' must not be empty")


# ---------------------------------------------------------------------------
# 3. JSON extraction robustness
# ---------------------------------------------------------------------------

class TestJsonExtraction(unittest.TestCase):
    # --- array extractor ---

    def test_clean_array_extracted_correctly(self):
        text = '["Q1?", "Q2?", "Q3?"]'
        self.assertEqual(_extract_first_json_array(text), text)

    def test_trailing_text_after_array_is_excluded(self):
        text = '["Q1?", "Q2?", "Q3?"] Here are some follow-up thoughts.'
        result = _extract_first_json_array(text)
        self.assertEqual(result, '["Q1?", "Q2?", "Q3?"]')

    def test_trailing_bracket_in_explanation_is_not_grabbed(self):
        text = '["Q1?", "Q2?"] See also [Appendix A]'
        result = _extract_first_json_array(text)
        self.assertEqual(result, '["Q1?", "Q2?"]')

    def test_preamble_before_array_is_stripped(self):
        text = 'Here are your questions: ["Q1?", "Q2?", "Q3?"]'
        result = _extract_first_json_array(text)
        self.assertEqual(result, '["Q1?", "Q2?", "Q3?"]')

    def test_no_array_returns_input_unchanged(self):
        text = "No array here at all."
        self.assertEqual(_extract_first_json_array(text), text)

    # --- object extractor ---

    def test_clean_object_extracted_correctly(self):
        text = '{"summary": "ok", "mom": "ok", "email": "ok", "debrief": "ok"}'
        self.assertEqual(_extract_first_json_object(text), text)

    def test_trailing_text_after_object_is_excluded(self):
        text = '{"summary": "ok"} Additional notes here.'
        result = _extract_first_json_object(text)
        self.assertEqual(result, '{"summary": "ok"}')

    def test_trailing_brace_in_url_not_grabbed(self):
        text = '{"summary": "ok", "debrief": "done"} See {link} for more.'
        result = _extract_first_json_object(text)
        self.assertEqual(result, '{"summary": "ok", "debrief": "done"}')

    def test_nested_object_extracted_as_whole(self):
        text = '{"outer": {"inner": "value"}, "key": "v"}'
        result = _extract_first_json_object(text)
        self.assertEqual(result, text)

    def test_no_object_returns_input_unchanged(self):
        text = "No object here at all."
        self.assertEqual(_extract_first_json_object(text), text)


# ---------------------------------------------------------------------------
# 4. Hot word deduplication
# ---------------------------------------------------------------------------

class TestHotWordDeduplication(unittest.TestCase):
    def _make_utterance(self, ts: float, speaker: str, text: str) -> Utterance:
        return Utterance(timestamp=ts, speaker=speaker, text=text, confidence=0.9)

    def test_same_word_same_speaker_same_minute_generates_one_alert(self):
        state = MeetingState(hot_words=["budget"])
        # All three timestamps within minute bucket 16 (960.0–1019.99)
        u1 = self._make_utterance(960.0, "Alice", "We need more budget")
        u2 = self._make_utterance(975.0, "Alice", "The budget is tight")
        u3 = self._make_utterance(990.0, "Alice", "Please review the budget")
        detect_hot_words(state, u1)
        detect_hot_words(state, u2)
        detect_hot_words(state, u3)
        self.assertEqual(len(state.hot_word_alerts), 1)

    def test_different_speakers_each_get_one_alert_per_minute(self):
        state = MeetingState(hot_words=["risk"])
        base = 2000.0
        u_alice = self._make_utterance(base, "Alice", "This is a risk")
        u_bob = self._make_utterance(base + 5, "Bob", "Yes, the risk is real")
        detect_hot_words(state, u_alice)
        detect_hot_words(state, u_bob)
        self.assertEqual(len(state.hot_word_alerts), 2)

    def test_same_word_same_speaker_different_minutes_each_generate_alert(self):
        state = MeetingState(hot_words=["delay"])
        u1 = self._make_utterance(60.0, "Alice", "There will be a delay")   # minute 1
        u2 = self._make_utterance(120.0, "Alice", "The delay continues")    # minute 2
        detect_hot_words(state, u1)
        detect_hot_words(state, u2)
        self.assertEqual(len(state.hot_word_alerts), 2)

    def test_multiple_hot_words_in_one_utterance_each_fire_once(self):
        state = MeetingState(hot_words=["budget", "risk"])
        u = self._make_utterance(500.0, "Alice", "The budget carries risk")
        detect_hot_words(state, u)
        self.assertEqual(len(state.hot_word_alerts), 2)


# ---------------------------------------------------------------------------
# 5. Empty-doc guard
# ---------------------------------------------------------------------------

class TestEmptyDocGuard(unittest.IsolatedAsyncioTestCase):
    async def test_empty_invite_and_agenda_not_indexed(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = MeetingCopilotApp(db_path=f"{tmp}/state.db")
            await app.start()
            app.pre_meeting_setup(
                invite_text="",       # empty — should NOT be indexed
                agenda="   ",        # whitespace only — should NOT be indexed
                documents=["Valid doc", ""],  # second doc is empty — should NOT be indexed
                meeting_goal="Test goal",
                attendees={"You": "You"},
                hot_words=[],
            )
            # Only "Valid doc" should be in the retriever
            self.assertEqual(len(app.retriever.documents), 1)
            await app.close()

    async def test_non_empty_invite_and_agenda_are_indexed(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = MeetingCopilotApp(db_path=f"{tmp}/state.db")
            await app.start()
            app.pre_meeting_setup(
                invite_text="Q2 sync",
                agenda="Budget and timeline",
                documents=["Doc A", "Doc B"],
                meeting_goal="Get sign-off",
                attendees={"You": "You"},
                hot_words=[],
            )
            # invite + agenda + 2 docs = 4
            self.assertEqual(len(app.retriever.documents), 4)
            await app.close()


# ---------------------------------------------------------------------------
# 6. Form parsing helpers
# ---------------------------------------------------------------------------

class TestFormParsingHelpers(unittest.TestCase):
    def _parse_attendees(self, raw: str) -> dict:
        # Inline the helper to avoid Streamlit import side-effects in test runner.
        rows: dict[str, str] = {}
        for line in raw.splitlines():
            line = line.strip()
            if not line or ":" not in line:
                continue
            speaker_id, label = line.split(":", 1)
            rows[speaker_id.strip()] = label.strip()
        return rows

    def _parse_documents(self, raw: str) -> list:
        if not raw.strip():
            return []
        docs = [chunk.strip() for chunk in raw.split("\n---\n")]
        return [doc for doc in docs if doc]

    def test_attendees_parsed_correctly(self):
        raw = "You: You - PM\nA: Alice - Product\nB: Bob - Finance"
        result = self._parse_attendees(raw)
        self.assertEqual(result["You"], "You - PM")
        self.assertEqual(result["A"], "Alice - Product")
        self.assertEqual(result["B"], "Bob - Finance")

    def test_attendees_bad_format_returns_empty_dict(self):
        raw = "Alice Product\nBob Finance"  # missing colons
        result = self._parse_attendees(raw)
        self.assertEqual(result, {})

    def test_attendees_partial_valid_lines_parsed(self):
        raw = "You: You - PM\nbad line no colon\nA: Alice"
        result = self._parse_attendees(raw)
        self.assertIn("You", result)
        self.assertIn("A", result)
        self.assertEqual(len(result), 2)

    def test_documents_split_by_separator(self):
        raw = "Doc A content\n---\nDoc B content"
        result = self._parse_documents(raw)
        self.assertEqual(len(result), 2)

    def test_documents_empty_string_returns_empty_list(self):
        self.assertEqual(self._parse_documents(""), [])
        self.assertEqual(self._parse_documents("   "), [])

    def test_documents_single_doc_no_separator(self):
        result = self._parse_documents("Just one document here.")
        self.assertEqual(result, ["Just one document here."])


if __name__ == "__main__":
    unittest.main()
