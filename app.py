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
        loopback = bool(getattr(audio_capture, "loopback_available", False))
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
