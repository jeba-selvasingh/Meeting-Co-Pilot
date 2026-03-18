from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(dotenv_path=Path(__file__).parent.parent / ".env", override=False)

OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
WHISPER_MODEL_SIZE = os.getenv("WHISPER_MODEL_SIZE", "tiny")
DB_PATH = os.getenv("DB_PATH", "runtime/meeting_copilot.db")
EXPORT_DIR = os.getenv("EXPORT_DIR", "runtime/exports")
PII_REDACTION = os.getenv("PII_REDACTION", "false").lower() in ("1", "true", "yes")
