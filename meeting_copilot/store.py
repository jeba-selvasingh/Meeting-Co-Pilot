from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any

from meeting_copilot.state import Utterance


class SessionStore:
    def __init__(self, db_path: str = "meeting_copilot.db") -> None:
        self.db_path = db_path
        self._lock = threading.Lock()
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        # Shared by Streamlit/UI thread and async runtime worker thread.
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS transcripts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    ts REAL NOT NULL,
                    speaker TEXT NOT NULL,
                    text TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    source TEXT NOT NULL
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS qa_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    question TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    ts REAL NOT NULL
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS meetings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT UNIQUE NOT NULL,
                    goal TEXT,
                    attendees_json TEXT,
                    score_json TEXT,
                    summary TEXT,
                    end_ts REAL
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS commitments (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    owner TEXT,
                    action TEXT,
                    deadline TEXT,
                    ts TEXT
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS decisions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    decision TEXT,
                    made_by TEXT,
                    ts TEXT
                )
                """
            )
            self._conn.commit()

    def save_utterance(self, session_id: str, utterance: Utterance) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                "INSERT INTO transcripts(session_id, ts, speaker, text, confidence, source) VALUES(?, ?, ?, ?, ?, ?)",
                (session_id, utterance.timestamp, utterance.speaker, utterance.text, utterance.confidence, utterance.source),
            )
            self._conn.commit()

    def save_qa(self, session_id: str, question: str, answer: str, ts: float) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                "INSERT INTO qa_log(session_id, question, answer, ts) VALUES(?, ?, ?, ?)",
                (session_id, question, answer, ts),
            )
            self._conn.commit()

    def save_meeting(
        self,
        session_id: str,
        goal: str,
        attendees: dict[str, Any],
        score: dict[str, Any],
        summary: str,
        end_ts: float,
    ) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """
                INSERT OR REPLACE INTO meetings(session_id, goal, attendees_json, score_json, summary, end_ts)
                VALUES(?, ?, ?, ?, ?, ?)
                """,
                (session_id, goal, json.dumps(attendees), json.dumps(score), summary, end_ts),
            )
            self._conn.commit()

    def save_commitments(self, session_id: str, commitments: list[dict]) -> None:
        if not commitments:
            return
        with self._lock:
            cur = self._conn.cursor()
            cur.executemany(
                "INSERT INTO commitments(session_id, owner, action, deadline, ts) VALUES(?, ?, ?, ?, ?)",
                [
                    (session_id, row.get("owner"), row.get("action"), row.get("deadline"), row.get("timestamp"))
                    for row in commitments
                ],
            )
            self._conn.commit()

    def save_decisions(self, session_id: str, decisions: list[dict]) -> None:
        if not decisions:
            return
        with self._lock:
            cur = self._conn.cursor()
            cur.executemany(
                "INSERT INTO decisions(session_id, decision, made_by, ts) VALUES(?, ?, ?, ?)",
                [
                    (session_id, row.get("decision"), row.get("made_by"), row.get("ts"))
                    for row in decisions
                ],
            )
            self._conn.commit()

    def load_transcript(self, session_id: str) -> list[Utterance]:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                "SELECT ts, speaker, text, confidence, source FROM transcripts WHERE session_id = ? ORDER BY ts",
                (session_id,),
            )
            rows = cur.fetchall()
        return [
            Utterance(
                timestamp=float(row["ts"]),
                speaker=str(row["speaker"]),
                text=str(row["text"]),
                confidence=float(row["confidence"]),
                source=str(row["source"]),
            )
            for row in rows
        ]

    def close(self) -> None:
        with self._lock:
            self._conn.close()
