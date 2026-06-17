import queue
import threading
import numpy as np

SAMPLE_RATE = 16000

_audio_queue: queue.Queue = queue.Queue()
_stop_event = threading.Event()


def receive_chunk(pcm_bytes: bytes) -> None:
    """Accept raw float32 PCM bytes from the browser and enqueue for transcription."""
    arr = np.frombuffer(pcm_bytes, dtype=np.float32).copy()
    if arr.size > 0:
        _audio_queue.put(arr)


class AudioCapture:
    """No-op stub — audio capture is handled by the browser."""
    loopback_available = False

    def start(self):
        _stop_event.clear()

    def stop(self):
        _stop_event.set()


def get_audio_queue() -> queue.Queue:
    return _audio_queue


def get_stop_event() -> threading.Event:
    return _stop_event
