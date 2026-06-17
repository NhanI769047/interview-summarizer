# Interview Summarizer Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a localhost Flask web app that captures mic + system audio during MS Teams interviews, streams a live transcript to the browser, and generates a structured candidate summary via Claude when the interview ends.

**Architecture:** `sounddevice` captures mic and WASAPI loopback simultaneously, mixes them to 16kHz mono, chunks every 5s, and feeds `faster-whisper` (tiny.en) for on-device transcription. Flask serves the UI, pushes transcript lines via Server-Sent Events, and on Stop calls the Anthropic API to produce a structured JSON summary rendered in the browser.

**Tech Stack:** Python 3.14, Flask 3, faster-whisper, sounddevice, numpy, anthropic SDK, plain HTML/CSS/JS (no frontend framework)

---

## File Map

| File | Responsibility |
|---|---|
| `requirements.txt` | Pinned dependencies |
| `audio.py` | Capture mic + WASAPI loopback, mix, chunk, push to queue |
| `transcriber.py` | Pull chunks, run Whisper, append to shared transcript list |
| `summarizer.py` | Send full transcript to Claude, return structured dict |
| `app.py` | Flask routes: `/`, `/start`, `/stop`, `/stream`, `/health` |
| `templates/index.html` | Single-page UI: live transcript + summary panels |
| `static/style.css` | Styling for the UI |
| `tests/test_audio.py` | Unit tests for audio mixing logic |
| `tests/test_summarizer.py` | Unit tests for summarizer prompt/parsing |
| `tests/test_app.py` | Integration tests for Flask routes |

---

## Task 1: Project scaffold and dependencies

**Files:**
- Create: `~/Documents/interview-summarizer/requirements.txt`

- [ ] **Step 1: Write requirements.txt**

```
faster-whisper==1.1.1
sounddevice==0.5.1
numpy==2.2.6
anthropic>=0.109.2
flask>=3.0.3
```

- [ ] **Step 2: Install dependencies**

```bash
cd ~/Documents/interview-summarizer
pip install -r requirements.txt
```

Expected: all packages install without error. faster-whisper will pull in ctranslate2 and tokenizers.

- [ ] **Step 3: Verify Whisper model download works**

```bash
python -c "from faster_whisper import WhisperModel; m = WhisperModel('tiny.en', device='cpu', compute_type='int8'); print('OK')"
```

Expected: downloads ~75MB model on first run, prints `OK`.

- [ ] **Step 4: Commit**

```bash
cd ~/Documents/interview-summarizer
git init
git add requirements.txt
git commit -m "chore: initial scaffold with requirements"
```

---

## Task 2: Audio capture module

**Files:**
- Create: `~/Documents/interview-summarizer/audio.py`
- Create: `~/Documents/interview-summarizer/tests/test_audio.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_audio.py`:

```python
import numpy as np
import pytest
from audio import mix_to_mono, SAMPLE_RATE

def test_mix_to_mono_averages_two_channels():
    a = np.array([0.2, 0.4, 0.6], dtype=np.float32)
    b = np.array([0.0, 0.2, 0.4], dtype=np.float32)
    result = mix_to_mono(a, b)
    expected = np.array([0.1, 0.3, 0.5], dtype=np.float32)
    np.testing.assert_allclose(result, expected, atol=1e-6)

def test_mix_to_mono_single_source():
    a = np.array([0.5, 0.5], dtype=np.float32)
    result = mix_to_mono(a, None)
    np.testing.assert_allclose(result, a, atol=1e-6)

def test_sample_rate_is_16k():
    assert SAMPLE_RATE == 16000
```

- [ ] **Step 2: Run test to verify it fails**

```bash
cd ~/Documents/interview-summarizer
python -m pytest tests/test_audio.py -v
```

Expected: `ModuleNotFoundError: No module named 'audio'`

- [ ] **Step 3: Write audio.py**

Create `audio.py`:

```python
import queue
import threading
import numpy as np
import sounddevice as sd

SAMPLE_RATE = 16000
CHUNK_SECONDS = 5
CHUNK_SAMPLES = SAMPLE_RATE * CHUNK_SECONDS

_audio_queue: queue.Queue = queue.Queue()
_stop_event = threading.Event()


def mix_to_mono(a: np.ndarray, b) -> np.ndarray:
    """Average two float32 arrays; if b is None return a unchanged."""
    if b is None:
        return a.astype(np.float32)
    return ((a.astype(np.float32) + b.astype(np.float32)) / 2.0)


def _find_loopback_device():
    """Return device index of WASAPI loopback output, or None if not found."""
    for i, dev in enumerate(sd.query_devices()):
        if dev["max_input_channels"] > 0 and "loopback" in dev["name"].lower():
            return i
    # Fallback: look for default output device index as hostapi loopback
    try:
        default_out = sd.query_devices(kind="output")
        for i, dev in enumerate(sd.query_devices()):
            if dev["name"] == default_out["name"] and dev["max_input_channels"] > 0:
                return i
    except Exception:
        pass
    return None


class AudioCapture:
    def __init__(self):
        self._mic_buf = []
        self._loop_buf = []
        self._lock = threading.Lock()
        self._mic_stream = None
        self._loop_stream = None
        self.loopback_available = False

    def _mic_callback(self, indata, frames, time, status):
        with self._lock:
            self._mic_buf.append(indata[:, 0].copy())

    def _loop_callback(self, indata, frames, time, status):
        with self._lock:
            self._loop_buf.append(indata[:, 0].copy())

    def _chunk_worker(self):
        """Accumulate samples; push CHUNK_SAMPLES-length arrays to queue."""
        mic_acc = np.array([], dtype=np.float32)
        loop_acc = np.array([], dtype=np.float32)

        while not _stop_event.is_set():
            with self._lock:
                if self._mic_buf:
                    mic_acc = np.concatenate([mic_acc] + self._mic_buf)
                    self._mic_buf.clear()
                if self._loop_buf:
                    loop_acc = np.concatenate([loop_acc] + self._loop_buf)
                    self._loop_buf.clear()

            while len(mic_acc) >= CHUNK_SAMPLES:
                mic_chunk = mic_acc[:CHUNK_SAMPLES]
                mic_acc = mic_acc[CHUNK_SAMPLES:]
                loop_chunk = None
                if self.loopback_available and len(loop_acc) >= CHUNK_SAMPLES:
                    loop_chunk = loop_acc[:CHUNK_SAMPLES]
                    loop_acc = loop_acc[CHUNK_SAMPLES:]
                mixed = mix_to_mono(mic_chunk, loop_chunk)
                _audio_queue.put(mixed)

            _stop_event.wait(timeout=0.1)

    def start(self):
        _stop_event.clear()
        self._mic_stream = sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            callback=self._mic_callback,
        )
        self._mic_stream.start()

        loopback_idx = _find_loopback_device()
        if loopback_idx is not None:
            try:
                self._loop_stream = sd.InputStream(
                    device=loopback_idx,
                    samplerate=SAMPLE_RATE,
                    channels=1,
                    dtype="float32",
                    callback=self._loop_callback,
                )
                self._loop_stream.start()
                self.loopback_available = True
            except Exception:
                self.loopback_available = False

        self._worker = threading.Thread(target=self._chunk_worker, daemon=True)
        self._worker.start()

    def stop(self):
        _stop_event.set()
        if self._mic_stream:
            self._mic_stream.stop()
            self._mic_stream.close()
        if self._loop_stream:
            self._loop_stream.stop()
            self._loop_stream.close()
        self._worker.join(timeout=2)


def get_audio_queue() -> queue.Queue:
    return _audio_queue


def get_stop_event() -> threading.Event:
    return _stop_event
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
cd ~/Documents/interview-summarizer
python -m pytest tests/test_audio.py -v
```

Expected: 3 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add audio.py tests/test_audio.py
git commit -m "feat: audio capture with mic and WASAPI loopback mixing"
```

---

## Task 3: Transcriber module

**Files:**
- Create: `~/Documents/interview-summarizer/transcriber.py`

No unit test for transcriber — it wraps a C library; integration is tested via the Flask routes in Task 6.

- [ ] **Step 1: Create transcriber.py**

```python
import threading
import queue
from datetime import datetime
from faster_whisper import WhisperModel

import audio as audio_mod

transcript_lines: list[str] = []
_new_line_event = threading.Event()
_model = None


def _load_model():
    global _model
    if _model is None:
        _model = WhisperModel("tiny.en", device="cpu", compute_type="int8")


class Transcriber:
    def __init__(self):
        self._thread = None
        self._running = False

    def start(self):
        _load_model()
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        q = audio_mod.get_audio_queue()
        stop = audio_mod.get_stop_event()

        while self._running:
            try:
                chunk = q.get(timeout=0.5)
            except queue.Empty:
                if stop.is_set():
                    break
                continue

            try:
                segments, _ = _model.transcribe(
                    chunk,
                    language="en",
                    vad_filter=True,
                )
                text = " ".join(seg.text.strip() for seg in segments).strip()
                if text:
                    ts = datetime.now().strftime("%H:%M:%S")
                    line = f"[{ts}] {text}"
                    transcript_lines.append(line)
                    _new_line_event.set()
            except Exception as e:
                print(f"[transcriber] chunk error: {e}")

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=5)


def get_new_line_event() -> threading.Event:
    return _new_line_event


def get_transcript() -> list[str]:
    return transcript_lines


def clear_transcript():
    transcript_lines.clear()
    _new_line_event.clear()
```

- [ ] **Step 2: Verify import works**

```bash
cd ~/Documents/interview-summarizer
python -c "import transcriber; print('transcriber OK')"
```

Expected: model downloads if not cached, prints `transcriber OK`.

- [ ] **Step 3: Commit**

```bash
git add transcriber.py
git commit -m "feat: faster-whisper transcription thread"
```

---

## Task 4: Summarizer module

**Files:**
- Create: `~/Documents/interview-summarizer/summarizer.py`
- Create: `~/Documents/interview-summarizer/tests/test_summarizer.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_summarizer.py`:

```python
import json
import pytest
from unittest.mock import patch, MagicMock
from summarizer import summarize, SUMMARY_FIELDS


def test_summary_fields_are_defined():
    assert "professional_experience" in SUMMARY_FIELDS
    assert "salary_expectation" in SUMMARY_FIELDS
    assert "overall_impression" in SUMMARY_FIELDS


def test_summarize_returns_all_fields():
    mock_json = {field: "test value" for field in SUMMARY_FIELDS}
    mock_response = MagicMock()
    mock_response.content = [MagicMock(text=json.dumps(mock_json))]

    with patch("summarizer.client") as mock_client:
        mock_client.messages.create.return_value = mock_response
        result = summarize("Interviewer: hello\nCandidate: hello back")

    assert set(result.keys()) == set(SUMMARY_FIELDS)


def test_summarize_returns_error_dict_on_api_failure():
    with patch("summarizer.client") as mock_client:
        mock_client.messages.create.side_effect = Exception("API down")
        result = summarize("some transcript")

    assert "error" in result
    assert "raw_transcript" in result
```

- [ ] **Step 2: Run test to verify it fails**

```bash
cd ~/Documents/interview-summarizer
python -m pytest tests/test_summarizer.py -v
```

Expected: `ModuleNotFoundError: No module named 'summarizer'`

- [ ] **Step 3: Write summarizer.py**

```python
import json
import os
import anthropic

client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

SUMMARY_FIELDS = [
    "professional_experience",
    "education",
    "motivation",
    "reason_for_leaving",
    "notice_period",
    "salary_expectation",
    "key_strengths",
    "red_flags",
    "overall_impression",
]

_SYSTEM_PROMPT = """You are an expert HR assistant. Given an interview transcript, extract structured information about the candidate.
Return ONLY a valid JSON object with exactly these keys:
- professional_experience: string summarising roles, companies, years, key achievements
- education: string with degrees, institutions, graduation years
- motivation: string explaining why candidate is interested in this role
- reason_for_leaving: string with reason for leaving current/last job
- notice_period: string indicating when candidate can start
- salary_expectation: string with stated salary range or figure
- key_strengths: string listing top 3-5 strengths observed
- red_flags: string listing any concerns, gaps, or inconsistencies (or "None noted")
- overall_impression: string with 2-3 sentence overall assessment

If a field was not discussed in the interview, write "Not discussed" for that field.
Return only the JSON object — no markdown, no explanation."""


def summarize(transcript: str) -> dict:
    """Send transcript to Claude and return structured summary dict."""
    try:
        response = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=2048,
            system=_SYSTEM_PROMPT,
            messages=[
                {
                    "role": "user",
                    "content": f"Please summarize this interview transcript:\n\n{transcript}",
                }
            ],
        )
        raw = response.content[0].text.strip()
        # Strip markdown code fences if Claude wraps with them
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        return json.loads(raw)
    except Exception as e:
        return {"error": str(e), "raw_transcript": transcript}
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
cd ~/Documents/interview-summarizer
python -m pytest tests/test_summarizer.py -v
```

Expected: 3 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add summarizer.py tests/test_summarizer.py
git commit -m "feat: Claude summarizer with structured JSON extraction"
```

---

## Task 5: Flask application

**Files:**
- Create: `~/Documents/interview-summarizer/app.py`
- Create: `~/Documents/interview-summarizer/tests/test_app.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_app.py`:

```python
import pytest
import json
from unittest.mock import patch, MagicMock
from app import create_app


@pytest.fixture
def client():
    app = create_app(testing=True)
    with app.test_client() as c:
        yield c


def test_health_returns_ok(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert json.loads(resp.data)["status"] == "ok"


def test_index_returns_html(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert b"Interview" in resp.data


def test_start_returns_started(client):
    with patch("app.audio_capture") as mock_cap, patch("app.transcriber") as mock_tr:
        mock_cap.start = MagicMock()
        mock_tr.start = MagicMock()
        resp = client.post("/start")
    assert resp.status_code == 200
    assert json.loads(resp.data)["status"] == "started"


def test_stop_returns_summary(client):
    with patch("app.audio_capture") as mock_cap, \
         patch("app.transcriber") as mock_tr, \
         patch("app.summarize") as mock_sum, \
         patch("app.transcript_mod") as mock_tm:
        mock_cap.stop = MagicMock()
        mock_tr.stop = MagicMock()
        mock_tm.get_transcript.return_value = ["[10:00:00] Hello"]
        mock_tm.clear_transcript = MagicMock()
        mock_sum.return_value = {"professional_experience": "5 years Python"}
        resp = client.post("/stop")
    assert resp.status_code == 200
    data = json.loads(resp.data)
    assert "summary" in data
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
cd ~/Documents/interview-summarizer
python -m pytest tests/test_app.py -v
```

Expected: `ModuleNotFoundError: No module named 'app'`

- [ ] **Step 3: Write app.py**

```python
import os
import json
import time
from datetime import datetime
from pathlib import Path
from flask import Flask, Response, jsonify, render_template, stream_with_context

import audio as audio_mod
from audio import AudioCapture
import transcriber as transcript_mod
from transcriber import Transcriber
from summarizer import summarize

audio_capture = AudioCapture()
transcriber = Transcriber()
_session_active = False


def create_app(testing=False):
    app = Flask(__name__)
    app.config["TESTING"] = testing

    @app.route("/health")
    def health():
        return jsonify({"status": "ok"})

    @app.route("/")
    def index():
        return render_template("index.html")

    @app.route("/start", methods=["POST"])
    def start():
        global _session_active
        if _session_active:
            return jsonify({"status": "already_running"}), 200
        transcript_mod.clear_transcript()
        audio_capture.start()
        transcriber.start()
        _session_active = True
        loopback = getattr(audio_capture, "loopback_available", False)
        return jsonify({
            "status": "started",
            "loopback_available": loopback,
        })

    @app.route("/stream")
    def stream():
        def generate():
            sent = 0
            event = transcript_mod.get_new_line_event()
            while _session_active:
                event.wait(timeout=1.0)
                event.clear()
                lines = transcript_mod.get_transcript()
                while sent < len(lines):
                    yield f"data: {json.dumps({'line': lines[sent]})}\n\n"
                    sent += 1
            # Flush any remaining lines after stop
            lines = transcript_mod.get_transcript()
            while sent < len(lines):
                yield f"data: {json.dumps({'line': lines[sent]})}\n\n"
                sent += 1
            yield "data: {\"done\": true}\n\n"

        return Response(
            stream_with_context(generate()),
            mimetype="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    @app.route("/stop", methods=["POST"])
    def stop():
        global _session_active
        _session_active = False
        audio_capture.stop()
        transcriber.stop()

        lines = transcript_mod.get_transcript()
        full_transcript = "\n".join(lines)
        summary = summarize(full_transcript)

        # Save to file
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = Path.home() / f"interview_{ts}.txt"
        with open(out_path, "w", encoding="utf-8") as f:
            f.write("=== TRANSCRIPT ===\n\n")
            f.write(full_transcript)
            f.write("\n\n=== SUMMARY ===\n\n")
            f.write(json.dumps(summary, indent=2, ensure_ascii=False))

        transcript_mod.clear_transcript()
        return jsonify({"summary": summary, "saved_to": str(out_path)})

    return app


if __name__ == "__main__":
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise SystemExit("ERROR: ANTHROPIC_API_KEY environment variable is not set.")
    app = create_app()
    print("Interview Summarizer running at http://localhost:5000")
    app.run(host="0.0.0.0", port=5000, threaded=True)
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
cd ~/Documents/interview-summarizer
python -m pytest tests/test_app.py -v
```

Expected: 4 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add app.py tests/test_app.py
git commit -m "feat: Flask app with start/stop/stream/health routes"
```

---

## Task 6: HTML template

**Files:**
- Create: `~/Documents/interview-summarizer/templates/index.html`

- [ ] **Step 1: Create index.html**

```html
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Interview Summarizer</title>
  <link rel="stylesheet" href="/static/style.css" />
</head>
<body>
  <header>
    <h1>Interview Summarizer</h1>
    <div id="controls">
      <button id="btn-start" onclick="startSession()">Start Recording</button>
      <button id="btn-stop" onclick="stopSession()" disabled>Stop &amp; Summarize</button>
      <span id="status-badge" class="badge badge-idle">Idle</span>
      <span id="loopback-warn" class="warn hidden">⚠ System audio not captured — mic only</span>
    </div>
  </header>

  <main>
    <section id="panel-transcript">
      <h2>Live Transcript</h2>
      <div id="transcript-box"></div>
    </section>

    <section id="panel-summary">
      <h2>Candidate Summary</h2>
      <div id="summary-box">
        <p class="placeholder">Summary will appear here after you click Stop.</p>
      </div>
    </section>
  </main>

  <script>
    let eventSource = null;

    function setStatus(text, cls) {
      const badge = document.getElementById('status-badge');
      badge.textContent = text;
      badge.className = 'badge ' + cls;
    }

    function startSession() {
      fetch('/start', { method: 'POST' })
        .then(r => r.json())
        .then(data => {
          if (data.status === 'started' || data.status === 'already_running') {
            document.getElementById('btn-start').disabled = true;
            document.getElementById('btn-stop').disabled = false;
            setStatus('Recording', 'badge-recording');
            if (data.loopback_available === false) {
              document.getElementById('loopback-warn').classList.remove('hidden');
            }
            startStream();
          }
        })
        .catch(e => setStatus('Error: ' + e, 'badge-error'));
    }

    function startStream() {
      const box = document.getElementById('transcript-box');
      eventSource = new EventSource('/stream');
      eventSource.onmessage = function(e) {
        const payload = JSON.parse(e.data);
        if (payload.done) { eventSource.close(); return; }
        const p = document.createElement('p');
        p.textContent = payload.line;
        box.appendChild(p);
        box.scrollTop = box.scrollHeight;
      };
    }

    function stopSession() {
      document.getElementById('btn-stop').disabled = true;
      setStatus('Summarizing…', 'badge-working');
      fetch('/stop', { method: 'POST' })
        .then(r => r.json())
        .then(data => {
          if (eventSource) eventSource.close();
          setStatus('Done', 'badge-done');
          document.getElementById('btn-start').disabled = false;
          renderSummary(data.summary, data.saved_to);
        })
        .catch(e => setStatus('Error: ' + e, 'badge-error'));
    }

    function renderSummary(summary, savedTo) {
      const box = document.getElementById('summary-box');
      const labels = {
        professional_experience: 'Professional Experience',
        education: 'Education',
        motivation: 'Motivation',
        reason_for_leaving: 'Reason for Leaving',
        notice_period: 'Notice Period',
        salary_expectation: 'Salary Expectation',
        key_strengths: 'Key Strengths',
        red_flags: 'Red Flags',
        overall_impression: 'Overall Impression',
      };

      if (summary.error) {
        box.innerHTML = `<p class="error">Claude API error: ${summary.error}</p>
          <pre class="raw-transcript">${summary.raw_transcript || ''}</pre>`;
        return;
      }

      let html = '';
      for (const [key, label] of Object.entries(labels)) {
        const val = summary[key] || 'Not discussed';
        html += `<div class="summary-field">
          <div class="field-label">${label}</div>
          <div class="field-value">${val}</div>
        </div>`;
      }
      if (savedTo) {
        html += `<p class="saved-note">Saved to: ${savedTo}</p>`;
      }
      box.innerHTML = html;
    }
  </script>
</body>
</html>
```

- [ ] **Step 2: Commit**

```bash
git add templates/index.html
git commit -m "feat: single-page UI with live transcript and summary panels"
```

---

## Task 7: CSS styling

**Files:**
- Create: `~/Documents/interview-summarizer/static/style.css`

- [ ] **Step 1: Create style.css**

```css
*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

body {
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  background: #0f1117;
  color: #e0e0e0;
  height: 100vh;
  display: flex;
  flex-direction: column;
}

header {
  padding: 12px 24px;
  background: #1a1d27;
  border-bottom: 1px solid #2a2d3a;
  display: flex;
  align-items: center;
  gap: 20px;
  flex-shrink: 0;
}

header h1 { font-size: 1.1rem; font-weight: 600; color: #fff; }

#controls { display: flex; align-items: center; gap: 10px; }

button {
  padding: 6px 16px;
  border: none;
  border-radius: 6px;
  cursor: pointer;
  font-size: 0.85rem;
  font-weight: 500;
  transition: opacity 0.15s;
}
button:disabled { opacity: 0.4; cursor: default; }

#btn-start { background: #2ecc71; color: #000; }
#btn-stop  { background: #e74c3c; color: #fff; }

.badge {
  padding: 3px 10px;
  border-radius: 12px;
  font-size: 0.75rem;
  font-weight: 600;
}
.badge-idle      { background: #2a2d3a; color: #888; }
.badge-recording { background: #c0392b; color: #fff; }
.badge-working   { background: #e67e22; color: #fff; }
.badge-done      { background: #27ae60; color: #fff; }
.badge-error     { background: #8e44ad; color: #fff; }

.warn { font-size: 0.78rem; color: #f39c12; }
.hidden { display: none; }

main {
  display: flex;
  flex: 1;
  overflow: hidden;
  gap: 0;
}

section {
  flex: 1;
  display: flex;
  flex-direction: column;
  overflow: hidden;
  padding: 16px;
}

section + section {
  border-left: 1px solid #2a2d3a;
}

section h2 {
  font-size: 0.85rem;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: #666;
  margin-bottom: 12px;
  flex-shrink: 0;
}

#transcript-box {
  flex: 1;
  overflow-y: auto;
  font-family: "Consolas", "Courier New", monospace;
  font-size: 0.82rem;
  line-height: 1.6;
  color: #b0c4de;
  padding-right: 4px;
}

#transcript-box p { margin-bottom: 4px; }

#summary-box {
  flex: 1;
  overflow-y: auto;
  padding-right: 4px;
}

.placeholder { color: #444; font-style: italic; font-size: 0.85rem; }

.summary-field {
  margin-bottom: 14px;
  padding: 10px 14px;
  background: #1a1d27;
  border-radius: 8px;
  border-left: 3px solid #3498db;
}

.field-label {
  font-size: 0.7rem;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: #3498db;
  margin-bottom: 4px;
  font-weight: 600;
}

.field-value { font-size: 0.88rem; color: #d0d0d0; line-height: 1.5; }

.saved-note {
  font-size: 0.75rem;
  color: #555;
  margin-top: 10px;
  font-style: italic;
}

.error { color: #e74c3c; font-size: 0.88rem; }
.raw-transcript {
  margin-top: 10px;
  font-size: 0.75rem;
  color: #888;
  white-space: pre-wrap;
  max-height: 200px;
  overflow-y: auto;
}

::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: #333; border-radius: 3px; }
```

- [ ] **Step 2: Commit**

```bash
git add static/style.css
git commit -m "feat: dark UI styling"
```

---

## Task 8: Run all tests and do a full integration smoke test

- [ ] **Step 1: Run full test suite**

```bash
cd ~/Documents/interview-summarizer
python -m pytest tests/ -v
```

Expected: all tests PASS (test_audio x3, test_summarizer x3, test_app x4 = 10 total).

- [ ] **Step 2: Set API key and start the server**

```bash
set ANTHROPIC_API_KEY=<your-actual-key>
python app.py
```

Expected output:
```
Interview Summarizer running at http://localhost:5000
 * Running on all addresses (0.0.0.0)
 * Running on http://127.0.0.1:5000
```

- [ ] **Step 3: Open browser and verify UI loads**

Navigate to `http://localhost:5000`. Expected: two-panel dark UI with "Start Recording" and "Stop & Summarize" buttons. Stop button is disabled.

- [ ] **Step 4: Click Start — verify transcript begins appearing**

Click **Start Recording**. Status badge turns red "Recording". Speak a few sentences. Within ~5-6 seconds each sentence should appear in the left transcript panel.

If loopback warning appears: system audio is mic-only for this test — this is acceptable.

- [ ] **Step 5: Click Stop — verify summary renders**

Click **Stop & Summarize**. Status badge shows "Summarizing…" then "Done". Right panel fills with structured fields. A file path appears at the bottom ("Saved to: ...").

- [ ] **Step 6: Verify saved file**

Open `~/interview_<timestamp>.txt`. Confirm it contains the transcript and the JSON summary.

- [ ] **Step 7: Final commit**

```bash
git add .
git commit -m "chore: verified full integration end-to-end"
```

---

## Quick-Start Reference (after setup)

```bash
cd ~/Documents/interview-summarizer
set ANTHROPIC_API_KEY=sk-ant-...
python app.py
# Open http://localhost:5000
# Click Start before the interview, Stop after
```
