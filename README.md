# Meeting Co-Pilot Agent

A fully local, privacy-first meeting assistant built on LangGraph. Runs entirely on your machine — no cloud APIs, no data leaving your network.

## Features

| Category | Capability |
|---|---|
| **Pre-meeting** | Context injection (invite, agenda, documents), meeting brief generation |
| **Live transcription** | Manual entry or live microphone via Whisper (transcribe or translate) |
| **Private Q&A** | Hybrid retrieval (vector + lexical + recency) fed to local LLM, streamed token-by-token |
| **Smart suggestions** | Auto-refreshed follow-up questions based on recent transcript |
| **Live tracking** | Commitments, decisions, sentiment (VADER), jargon, hot words, contradictions, participation |
| **PII redaction** | Optional pre-storage scrubbing of emails, phone numbers, SSNs, credit cards |
| **Post-meeting** | LLM-cleaned transcript, meeting summary, MoM, follow-up email draft, personal debrief |
| **Persistence** | SQLite store for transcripts, Q&A log, meetings, commitments, decisions |
| **Export** | Markdown bundle: transcript, MoM (with decisions), Q&A log, intelligence summary |

---

## Architecture

```
meeting_copilot/
├── config.py           — env-var configuration (.env / defaults)
├── app.py              — MeetingCopilotApp orchestrator
├── llm.py              — LangGraph agent (StateGraph, RetryPolicy, streaming)
├── state.py            — MeetingState dataclass + Utterance
├── tracks.py           — Live analysis: commitments, decisions, sentiment (VADER),
│                         jargon, hot words, contradictions, participation
├── retrieval.py        — HybridRetriever (vector + BM25 + recency decay)
├── store.py            — SessionStore (SQLite: transcripts, qa_log, meetings,
│                         commitments, decisions)
├── privacy.py          — PII detection and redaction (regex-based)
├── async_runtime.py    — AsyncRuntime: background event loop + run_stream()
├── live_transcriber.py — LiveTranscriber (faster-whisper + sounddevice)
└── __init__.py

ui_streamlit.py         — Streamlit web UI (phases 0 → 3)
main.py                 — Terminal demo script
```

### LangGraph agent (`llm.py`)

The LLM layer is a compiled `StateGraph` with four task nodes, built with the fluent chained API and `RetryPolicy` for transient network errors:

```
START → _router → qa_node         → END   (private Q&A)
                → suggestions_node → END   (follow-up questions)
                → summarize_node   → END   (post-meeting summary)
                → cleanup_node     → END   (transcript cleanup)
```

- **Streaming**: `graph.astream(stream_mode="messages")` yields `AIMessageChunk` tokens
- **Retry**: `RetryPolicy(max_attempts=3)` on each node, targeting `httpx` connection/timeout errors
- **Checkpointing**: `InMemorySaver` with per-session `thread_id` isolation
- **Fallbacks**: public methods catch permanent LLM failures and return graceful degraded responses

---

## Prerequisites

- Python 3.10+
- [Ollama](https://ollama.com) running locally with a model pulled (default: `llama3.2`)
- macOS microphone permission for Terminal/Python (live mic only)

---

## Install

```bash
python -m pip install -r requirements.txt
```

### Pull the default Ollama model

```bash
ollama pull llama3.2
```

---

## Configuration

Copy `.env.example` to `.env` and adjust as needed — all values have defaults:

```bash
cp .env.example .env
```

| Variable | Default | Description |
|---|---|---|
| `OLLAMA_MODEL` | `llama3.2` | Ollama model name |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL |
| `WHISPER_MODEL_SIZE` | `tiny` | Whisper model size (`tiny`, `base`, `small`, `medium`) |
| `DB_PATH` | `runtime/meeting_copilot.db` | SQLite database path |
| `EXPORT_DIR` | `runtime/exports` | Output directory for export bundles |
| `PII_REDACTION` | `false` | Set `true` to scrub PII before storage and LLM calls |

---

## Run

### Streamlit UI (primary)

```bash
streamlit run ui_streamlit.py --server.address 127.0.0.1 --server.port 8501
```

Open `http://127.0.0.1:8501`

#### UI Workflow

1. **Phase 0** — Fill in invite, agenda, goal, attendees, documents, hot words → `Initialize Meeting`
2. **Phase 1** — `Start Recording`, then type utterances manually or click `Start Live Mic`
3. **Phase 2** — Use `Ask` for private Q&A (streams token-by-token), `Refresh Suggestions` for smart prompts; monitor Commitments, Decisions, Alerts, Sentiment Trend, Jargon panels
4. **Phase 3** — `Stop Recording and Generate Outputs` → download transcript, MoM, Q&A log, summary

### Terminal demo

```bash
python main.py
```

### Stop / restart UI

```bash
pkill -f "streamlit run ui_streamlit.py" || true
streamlit run ui_streamlit.py --server.address 127.0.0.1 --server.port 8501
```

---

## Output Files

Written to `runtime/exports/` (or `EXPORT_DIR`):

| File | Contents |
|---|---|
| `<session>_transcript.md` | LLM-cleaned, punctuation-corrected transcript |
| `<session>_mom.md` | Minutes of Meeting + Decisions Made section |
| `<session>_qa.md` | Full Q&A log |
| `<session>_summary.md` | Brief, summary, debrief, score, follow-up email |

All sessions are also persisted to SQLite (`meetings`, `commitments`, `decisions`, `transcripts`, `qa_log` tables).

---

## Tests

```bash
python -m unittest discover -s tests -v
```

91 tests across 11 suites:

| Suite | Coverage |
|---|---|
| `test_config` | Env-var defaults and overrides, PII flag parsing |
| `test_privacy` | PII pattern matching and redaction |
| `test_decisions` | Decision phrase detection, state ingestion |
| `test_sentiment` | VADER scoring, speaker trend accumulation |
| `test_retrieval` | Recency decay scoring, freshness ranking |
| `test_cleanup` | LLM transcript cleanup, fallback on LLM failure |
| `test_streaming` | `run_stream`, token filtering, `AIMessageChunk` guard |
| `test_store` | SQLite persistence: meetings, commitments, decisions |
| `test_improvements` | Thread isolation, error handling, JSON extraction, hot word dedup |
| `test_live_tracks` | End-to-end ingest: commitments, sentiment, jargon, contradictions, suggestions |
| `test_pre_meeting` / `test_post_meeting` / `test_qa_priority` | Pre/post flow, Q&A retrieval |

> **Note:** `test_live_tracks` is an integration test that requires Ollama to be running. It may occasionally be slow when Ollama is under load from concurrent test LLM calls.

---

## Live Mic Modes

| Mode | Behaviour |
|---|---|
| `transcribe` | Keeps source language |
| `translate` | Translates speech to English |

---

## Troubleshooting

**UI does not load**
- Ensure port `8501` is free. Run the stop/start commands above.

**Live mic not transcribing**
- Grant macOS microphone permission to Terminal/Python.
- Click `Start Recording` before `Start Live Mic`.
- Check `Mic status` and error text in the panel.

**LLM answers are slow or `[LLM unavailable]`**
- Confirm Ollama is running: `ollama list`
- Check the model is pulled: `ollama pull llama3.2`
- The agent retries transient connection errors up to 3 times automatically.

**PII appearing in exports**
- Set `PII_REDACTION=true` in `.env` and restart. Redaction runs before SQLite storage and LLM calls.
