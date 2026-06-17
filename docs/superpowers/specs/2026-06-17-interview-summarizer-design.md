# Interview Summarizer — Design Spec
**Date:** 2026-06-17  
**Status:** Approved

## Problem

The user conducts MS Teams interviews and wants automatic capture of both sides of the conversation (their microphone + candidate audio via system speakers), a live rolling transcript visible in the browser during the call, and a structured candidate summary generated at the end without any manual note-taking.

## Constraints

- Windows 11, Python 3.14, Anthropic SDK installed, Flask installed
- Free to run (no per-minute API costs for transcription)
- Audio never leaves the machine during transcription
- No Node.js; no external audio routing software required
- Must work with MS Teams running on the same machine

## Architecture

```
[Mic input] ──────────────┐
                           ├──► Audio Mixer (16kHz mono PCM)
[WASAPI loopback] ─────────┘         │
                                      ▼
                               5-second chunks
                                      │
                                      ▼
                            faster-whisper (tiny.en)
                                      │
                                      ▼
                            In-memory transcript list
                                      │
                            ┌─────────┴──────────┐
                            ▼                    ▼
                     Flask SSE /stream     POST /stop
                            │                    │
                            ▼                    ▼
                      Browser live          Claude API
                       transcript           (summarize)
                                                 │
                                                 ▼
                                        Structured summary
                                        rendered in browser
                                        + saved to .txt file
```

## Components

### audio.py
Captures two audio streams simultaneously using `sounddevice`:
- Default microphone (input device)
- WASAPI loopback of the default output device (system audio — captures Teams candidate audio)

Both streams resampled to 16kHz mono, mixed by averaging, accumulated into 5-second PCM chunks. Chunks pushed to a `queue.Queue` for the transcription thread to consume.

### transcriber.py
Background thread. Pulls chunks from the audio queue. Passes each chunk to `faster-whisper` (`tiny.en` model). Appends each transcribed segment to a shared `transcript_lines` list with an ISO timestamp prefix. Signals the SSE stream that new content is available.

### summarizer.py
Called once when the user clicks Stop. Joins `transcript_lines` into a single string and sends it to `claude-sonnet-4-6` via the Anthropic SDK. The prompt instructs Claude to extract and return JSON with these fields:
- `professional_experience` — roles, companies, years, key achievements
- `education` — degrees, institutions, graduation years
- `motivation` — why interested in this role
- `reason_for_leaving` — current/last job departure reason
- `notice_period` — when they can start
- `salary_expectation` — stated range or figure
- `key_strengths` — top 3-5 strengths observed
- `red_flags` — any concerns or gaps noted
- `overall_impression` — 2-3 sentence summary

### app.py
Flask application:
- `GET /` — serves `index.html`
- `POST /start` — begins audio capture and transcription threads
- `GET /stream` — SSE endpoint; streams new transcript lines to the browser
- `POST /stop` — stops capture, triggers summarization, returns summary JSON
- `GET /health` — simple ping

### templates/index.html
Single-page UI with no JS framework:
- **Left panel:** Live transcript with auto-scroll. New lines appear as SSE events arrive.
- **Right panel:** Structured summary rendered as a formatted card after Stop. Each field has its own labeled section.
- **Controls:** Start button, Stop button (disabled until started), status indicator.
- **EventSource** connects to `/stream` for live updates.

## Data Flow (end-to-end)

1. User navigates to `http://localhost:5000`
2. User clicks **Start** → `POST /start` → audio + transcription threads launch
3. Every ~5s: audio chunk → Whisper → new line appended → SSE push → browser renders line
4. Interview ends; user clicks **Stop** → `POST /stop`
5. Threads stop; full transcript sent to Claude API
6. Claude returns structured JSON → rendered in right panel
7. Transcript + summary written to `~/interview_<YYYYMMDD_HHMMSS>.txt`

## Error Handling

- If WASAPI loopback device not found: fall back to mic-only capture, show warning banner in UI
- If Whisper chunk transcription fails: skip chunk, log error, continue
- If Claude API call fails: show error in summary panel with raw transcript available for manual review
- `ANTHROPIC_API_KEY` missing at startup: refuse to start, print clear error message

## File Layout

```
~/Documents/interview-summarizer/
├── app.py
├── audio.py
├── transcriber.py
├── summarizer.py
├── templates/
│   └── index.html
├── static/
│   └── style.css
├── requirements.txt
└── docs/superpowers/specs/
    └── 2026-06-17-interview-summarizer-design.md
```

## Dependencies

```
faster-whisper
sounddevice
numpy
anthropic          # already installed
flask              # already installed
```

No ffmpeg required — faster-whisper accepts raw numpy PCM arrays directly.

## Running

```bash
cd ~/Documents/interview-summarizer
pip install -r requirements.txt
# On first run: downloads tiny.en Whisper model (~75MB) automatically
set ANTHROPIC_API_KEY=<your-key>
python app.py
# Open http://localhost:5000
```

## Decisions & Rationale

| Decision | Reason |
|---|---|
| faster-whisper tiny.en | ~75MB, runs real-time on CPU, English-only interviews, free |
| WASAPI loopback | Windows-native, no VB-Cable or other virtual audio driver needed |
| SSE not WebSockets | One-way push; simpler server code, no upgrade handshake |
| 5s audio chunks | Balance between transcript latency and Whisper accuracy (too short = poor context) |
| claude-sonnet-4-6 | Best structured extraction quality; Anthropic SDK already installed |
| In-memory transcript | No DB overhead for a single-session tool; saved to file at end |
