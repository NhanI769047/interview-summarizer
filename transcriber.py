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
