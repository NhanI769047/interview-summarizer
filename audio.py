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
