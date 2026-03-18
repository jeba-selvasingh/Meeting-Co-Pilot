"""Tests for SessionStore persistence methods (Step 8)."""
import sqlite3
import tempfile
import time
import unittest
from pathlib import Path


class TestSaveMeeting(unittest.TestCase):
    def _make_store(self, tmp_dir: str):
        from meeting_copilot.store import SessionStore
        db_path = str(Path(tmp_dir) / "test.db")
        return SessionStore(db_path=db_path), db_path

    def test_save_meeting_writes_row(self):
        with tempfile.TemporaryDirectory() as tmp:
            store, db_path = self._make_store(tmp)
            store.save_meeting("sess1", "Test goal", {"A": "Alice"}, {"overall": 7.5}, "summary text", time.time())
            store.close()
            conn = sqlite3.connect(db_path)
            row = conn.execute("SELECT * FROM meetings WHERE session_id = 'sess1'").fetchone()
            conn.close()
            self.assertIsNotNone(row)
            self.assertEqual(row[1], "sess1")  # session_id
            self.assertEqual(row[2], "Test goal")

    def test_save_meeting_upserts_on_duplicate(self):
        with tempfile.TemporaryDirectory() as tmp:
            store, db_path = self._make_store(tmp)
            store.save_meeting("sess1", "Goal A", {}, {}, "summary A", 1000.0)
            store.save_meeting("sess1", "Goal B", {}, {}, "summary B", 2000.0)
            store.close()
            conn = sqlite3.connect(db_path)
            rows = conn.execute("SELECT * FROM meetings WHERE session_id = 'sess1'").fetchall()
            conn.close()
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0][2], "Goal B")

    def test_save_commitments_writes_all_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            store, db_path = self._make_store(tmp)
            commitments = [
                {"owner": "Alice", "action": "write the report", "deadline": "Friday", "timestamp": "1000"},
                {"owner": "Bob", "action": "review the PRD", "deadline": "Monday", "timestamp": "2000"},
            ]
            store.save_commitments("sess2", commitments)
            store.close()
            conn = sqlite3.connect(db_path)
            rows = conn.execute("SELECT * FROM commitments WHERE session_id = 'sess2'").fetchall()
            conn.close()
            self.assertEqual(len(rows), 2)

    def test_save_decisions_empty_is_noop(self):
        with tempfile.TemporaryDirectory() as tmp:
            store, db_path = self._make_store(tmp)
            store.save_decisions("sess3", [])
            store.close()
            conn = sqlite3.connect(db_path)
            rows = conn.execute("SELECT * FROM decisions WHERE session_id = 'sess3'").fetchall()
            conn.close()
            self.assertEqual(len(rows), 0)

    def test_stop_and_finalize_persists_meeting_row(self):
        import asyncio
        from meeting_copilot.app import MeetingCopilotApp
        with tempfile.TemporaryDirectory() as tmp:
            db_path = str(Path(tmp) / "test.db")
            app = MeetingCopilotApp(db_path=db_path)
            app.pre_meeting_setup(
                invite_text="Q2 planning",
                agenda="budget, timeline",
                documents=[],
                meeting_goal="Approve budget",
                attendees={"You": "PM"},
                hot_words=[],
            )
            app.start_recording()
            asyncio.run(app.ingest_transcript_line(time.time(), "You", "We should finalize the plan."))
            asyncio.run(app.stop_and_finalize(output_dir=str(Path(tmp) / "exports")))
            app.store.close()

            conn = sqlite3.connect(db_path)
            row = conn.execute("SELECT session_id FROM meetings WHERE session_id = ?", (app.session_id,)).fetchone()
            conn.close()
            self.assertIsNotNone(row)


if __name__ == "__main__":
    unittest.main()
