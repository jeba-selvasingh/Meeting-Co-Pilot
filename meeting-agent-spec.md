# Meeting Co-Pilot Agent — Full System Specification (v2)

## Overview
A real-time meeting co-pilot that silently attends your meetings, transcribes conversation live, answers your private questions on-the-fly, proactively suggests smart questions you can ask aloud, tracks commitments, detects sentiment shifts, and generates intelligent pre/post-meeting intelligence — all running in parallel without interrupting your flow.

---

## 🔵 Phase 0 — Pre-Meeting Intelligence

### What it does
Before the meeting starts, the agent builds a **personalized cheat sheet** so you walk in prepared.

### Features
- **Meeting Brief Generator** — Feed it the calendar invite + agenda. Agent generates: key attendees, likely discussion topics, background context, and a set of pre-loaded questions.
- **Document Injection (RAG)** — Upload relevant docs (PRD, previous MoM, reports, contracts). Agent indexes them and uses them as grounded context throughout the meeting.
- **Goal Setting** — You define your personal meeting objective (e.g., *"I want to get budget approval"*). Agent tracks whether conversation is progressing toward that goal.
- **Attendee Profiling** — Optionally input attendee roles/backgrounds. Agent uses this to contextualize who is saying what.

### Inputs
```
- Calendar invite text / agenda
- Uploaded documents (PDF, DOCX, TXT)
- User-defined meeting goal
- Attendee names + roles
```

### Outputs
```
- Meeting Brief (markdown cheat sheet)
- Pre-loaded question bank
- Initialized vector store (docs + agenda)
- Goal state saved to MeetingState
```

---

## 🟢 Phase 1 — Core: Recording & Transcription Pipeline

### Smarter Transcription (Technical Improvement #4)

#### Audio Capture
- **Multi-source capture** — Record microphone (your voice) and system audio (remote participants) on separate channels using `sounddevice`. Prevents echo, improves per-speaker accuracy.
- **Voice Activity Detection (VAD)** — Use `silero-vad` to detect speech segments before sending to Whisper. No more hallucinated text during silence — critical for transcript quality.

#### Whisper Transcription
- **Batched inference** — Accumulate 5-second audio chunks per VAD-confirmed speech segment before calling Whisper. Better accuracy vs. per-word streaming.
- **Model tiering** — Use `whisper-tiny` for live display speed; reprocess with `whisper-medium` post-meeting for the final accurate transcript.
- **Confidence filtering** — Low-confidence words flagged as `[unclear]` instead of hallucinated guesses.

#### Speaker Diarization
- `pyannote.audio` assigns Speaker IDs to each utterance (*Speaker A, Speaker B...*).
- User assigns real names to speaker IDs at meeting start (or agent infers from context).

#### Transcript Buffer
- Rolling buffer of `{timestamp, speaker, text, confidence}` dicts.
- Chunked into 2-minute windows for downstream RAG.
- Both live and corrected versions stored (Whisper sometimes corrects earlier segments).

---

## 🟡 Phase 2 — During-Meeting Intelligence (Parallel Tracks)

All tracks run concurrently via asyncio task pools and an event-driven architecture.

### Track A — Private Q&A (You → Agent)
- You type a question in the sidebar panel.
- Agent retrieves relevant transcript chunks via hybrid search (vector + BM25).
- Calls Ollama with transcript context + injected docs + your question.
- Returns private answer streamed token-by-token via SSE.
- **HIGH priority** in LLM task queue — never blocked by background jobs.

### Track B — Smart Question Suggestions (Agent → You)
- Runs every 60 seconds (configurable) via periodic trigger.
- Analyzes last 5-minute transcript window (recency bias, keeps context tight).
- Only fires if transcript has changed significantly since last run (cosine similarity check — avoids redundant LLM calls).
- Generates 2–3 suggested questions tailored to conversation gaps, vague points, or your meeting goal.
- **LOW priority** in LLM task queue — deferred if Q&A is in progress.

### Track C — Commitment Tracker
- Continuously scans transcript for action items, promises, deadlines.
- Pattern prompt: *"Extract any commitments, action items, or deadlines mentioned. Format as: [Owner] will [Action] by [Deadline]."*
- Detected commitments appear in a live Commitments panel.
- e.g., *"🔴 Bob: Send the Q2 report → by Friday"*

### Track D — Sentiment & Tension Monitor
- Runs every 90 seconds on recent transcript chunk.
- Detects: disagreement, frustration, hesitation, confusion signals in language.
- Privately alerts you: *"⚠️ Tension detected — consider pausing for alignment."*
- Also detects dead air / stalls and suggests re-energizing pivot questions.

### Track E — Contradiction Detector
- Cross-checks new transcript statements against:
  - Earlier statements in the same meeting
  - Injected pre-meeting documents
- Flags privately: *"⚠️ Alice's timeline differs from what was agreed in the PRD (Section 3.2)."*

### Track F — Participation & Nudge Monitor
- Tracks speaking time per participant.
- Detects: who's dominating, who's being interrupted, whose points go unacknowledged.
- If you've been silent too long relative to your goal → nudges: *"Good moment to bring up X."*

### Track G — Jargon Explainer
- Detects unfamiliar acronyms or domain terms in transcript.
- Silently defines them in a mini tooltip panel.
- e.g., *"EBITDA → Earnings Before Interest, Taxes, Depreciation & Amortization"*

### Track H — Hot Word Alerts
- User pre-defines trigger words before meeting (*"budget", "delay", "risk", "cancel"*).
- Agent alerts instantly when any trigger word is spoken.

---

## 🔴 Phase 3 — Post-Meeting Intelligence

Triggered when user clicks **[■ Stop Recording]**.

### Features
- **Smart Minutes of Meeting (MoM)** — Auto-generates structured MoM: attendees, decisions made, action items with owners and deadlines, unresolved questions, key discussion points.
- **Follow-up Email Drafter** — One-click draft email based on commitments and decisions from the transcript. Ready to send or edit.
- **Personal Debrief** — Agent evaluates your meeting goal vs. outcome: *"You aimed for budget approval. It was discussed but deferred — here's what to do before next week."*
- **Missed Opportunity Highlighter** — Moments where you could have pushed harder, asked a clarifying question, or challenged a claim.
- **Meeting Score** — Rates the meeting on: clarity of outcomes, participation balance, decision quality, time efficiency.
- **Final Transcript** — Re-processes audio with `whisper-medium` for accurate archival transcript.
- **Session Export** — Full bundle: transcript + MoM + Q&A log + commitments + suggestions shown → saved as Markdown/PDF.

---

## Architecture (Updated)

```
┌──────────────────────────────────────────────────────────────────┐
│                        Meeting Co-Pilot UI                        │
│  ┌────────────┐ ┌──────────────┐ ┌────────────┐ ┌─────────────┐  │
│  │ 📝          │ │ 💬 Private   │ │ 💡 Suggest  │ │ 🔴 Commits  │  │
│  │ Transcript  │ │ Q&A Chat    │ │ Questions  │ │ Tracker     │  │
│  └─────┬──────┘ └──────┬───────┘ └─────┬──────┘ └──────┬──────┘  │
│        │               │               │               │          │
│  ┌─────┴───────────────────────────────────────────────┴──────┐   │
│  │                    SSE / WebSocket Stream Layer             │   │
│  └──────────────────────────┬──────────────────────────────────┘  │
└─────────────────────────────┼────────────────────────────────────┘
                              │
┌─────────────────────────────▼────────────────────────────────────┐
│                    LangGraph Orchestrator                         │
│                                                                  │
│  ┌───────────────┐   ┌───────────────┐   ┌────────────────────┐  │
│  │ TranscribeNode│   │  VAD Filter   │   │  DiarizationNode   │  │
│  │ (Whisper STT) │◀──│ (silero-vad)  │   │  (pyannote)        │  │
│  └───────┬───────┘   └───────────────┘   └────────────────────┘  │
│          │                                                        │
│          ▼                                                        │
│  ┌───────────────────────────────────┐                           │
│  │   TranscriptStore (SQLite)         │                           │
│  │   + Vector Index (nomic-embed)     │                           │
│  │   + Pre-Meeting Doc Index          │                           │
│  └──┬──────┬──────┬──────┬──────┬────┘                           │
│     │      │      │      │      │                                 │
│     ▼      ▼      ▼      ▼      ▼                                 │
│  [QnA] [Suggest] [Commit] [Sentiment] [Contradict]               │
│     ↑ HIGH     ↑ LOW    (all async parallel subgraphs)           │
│   priority   priority                                             │
└──────────────────────────────┬───────────────────────────────────┘
                               │
                    ┌──────────▼──────────┐
                    │  Ollama (qwen2.5)   │
                    │  Priority Task Queue│
                    └─────────────────────┘
```

---

## LangGraph State (Updated)

```python
class MeetingState(TypedDict):
    # Pre-Meeting
    meeting_goal: str
    meeting_brief: str
    injected_docs: list[str]
    preloaded_questions: list[str]
    attendees: dict[str, str]           # {speaker_id: name/role}
    hot_words: list[str]

    # Live Transcription
    transcript_buffer: list[dict]       # [{time, speaker, text, confidence}]
    full_transcript: str
    is_recording: bool

    # Q&A Track
    user_question: str
    qa_response: str
    qa_history: list[dict]

    # Suggestion Track
    suggested_questions: list[str]
    last_suggestion_time: float
    last_transcript_embedding: list     # For similarity check

    # Commitment Track
    commitments: list[dict]             # [{owner, action, deadline, timestamp}]

    # Sentiment Track
    sentiment_alerts: list[str]
    participation_stats: dict           # {speaker_id: speaking_seconds}
    nudge_message: str

    # Contradiction Track
    contradictions: list[dict]          # [{statement, conflicting_source, timestamp}]

    # Post-Meeting
    meeting_summary: str
    mom_document: str
    followup_email_draft: str
    personal_debrief: str
    meeting_score: dict
```

---

## Tech Stack (Updated)

| Component | Technology |
|-----------|------------|
| Audio Capture | `sounddevice` (multi-channel) |
| Voice Activity Detection | `silero-vad` |
| Transcription (live) | `faster-whisper` tiny |
| Transcription (final) | `faster-whisper` medium |
| Speaker Diarization | `pyannote.audio` |
| Orchestration | LangGraph (parallel subgraphs) |
| LLM | Ollama `qwen2.5:32b` (priority queue) |
| Embeddings | `nomic-embed-text` via Ollama |
| Vector Store | ChromaDB (transcript + docs) |
| Keyword Search | BM25 (`rank-bm25`) |
| Real-time Streaming | SSE (transcription, Q&A, suggestions) |
| WebSocket | Q&A bidirectional channel |
| Persistence | SQLite (sessions, transcripts, Q&A log) |
| UI | Gradio or Streamlit |
| Tracing | LangFuse (node-level observability) |

---

## UI Layout (Updated)

```
┌─────────────────────────────────────────────────────────────────┐
│  🎙️ Meeting Co-Pilot v2     Goal: Budget Approval   [● REC] [■]  │
├──────────────────┬──────────────────┬───────────────────────────┤
│  📝 TRANSCRIPT   │  💬 ASK AGENT    │  💡 SUGGESTED QUESTIONS    │
│                  │                  │                            │
│  [10:32] Alice:  │  Q: What budget  │  → Ask about Q2 rollout   │
│  "Q2 roadmap..." │  did they agree? │    timeline               │
│  [10:33] Bob:    │                  │  → Clarify design owner   │
│  "Budget ~$50k"  │  A: Alice said   │  → Ask if June is fixed   │
│  [10:34] Carol:  │  $50k for infra  │                           │
│  "Timeline?"...  │  upgrades in Q2  │  [Refresh] [Copy All]     │
│                  │                  │                            │
│                  │  ____________    ├───────────────────────────┤
│                  │  [Send ↵]        │  🔴 COMMITMENTS            │
│                  │                  │  Bob → Send report → Fri  │
│                  │                  │  Carol → Review PRD → Mon │
├──────────────────┴──────────────────┴───────────────────────────┤
│  ⚠️  Tension detected — consider pausing for alignment            │
│  📋  Summary: Q2 roadmap discussion, $50k budget, June target    │
└─────────────────────────────────────────────────────────────────┘
```

---

## Implementation Phases

### Phase 0 — Pre-Meeting Setup
- [ ] Calendar invite / agenda ingestion
- [ ] Document upload + ChromaDB indexing
- [ ] Goal setting UI
- [ ] Meeting brief + pre-loaded question generation

### Phase 1 — Core Transcription Pipeline
- [ ] Multi-channel audio capture (`sounddevice`)
- [ ] VAD filter (`silero-vad`)
- [ ] Whisper tiny live transcription
- [ ] Speaker diarization (`pyannote`)
- [ ] Rolling transcript buffer → SQLite

### Phase 2 — Parallel During-Meeting Tracks
- [ ] LangGraph parallel subgraphs setup
- [ ] Q&A node (HIGH priority, SSE streaming)
- [ ] Suggestion node (LOW priority, similarity gating)
- [ ] Commitment Tracker node
- [ ] Sentiment & Tension Monitor node
- [ ] Contradiction Detector node
- [ ] Participation + Nudge Monitor node
- [ ] Hot Word Alert node
- [ ] Jargon Explainer node

### Phase 3 — Post-Meeting Intelligence
- [ ] Whisper medium final transcript reprocessing
- [ ] Smart MoM generator
- [ ] Follow-up email drafter
- [ ] Personal debrief vs. goal
- [ ] Missed opportunity highlighter
- [ ] Meeting score card
- [ ] Session export (Markdown + PDF)
