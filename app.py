import os
import json
from datetime import datetime
from flask import Flask, Response, jsonify, render_template, request, stream_with_context

import audio as audio_mod
from audio import AudioCapture
import transcriber as transcript_mod
from transcriber import Transcriber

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
        return jsonify({"status": "started"})

    @app.route("/upload-chunk", methods=["POST"])
    def upload_chunk():
        if not _session_active:
            return jsonify({"status": "not_recording"}), 400
        audio_mod.receive_chunk(request.data)
        return jsonify({"status": "ok"})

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
        from summarizer import summarize
        summary = summarize(full_transcript)

        transcript_mod.clear_transcript()
        return jsonify({"summary": summary})

    return app


if __name__ == "__main__":
    app = create_app()
    print("Interview Summarizer running at http://localhost:5000")
    app.run(host="0.0.0.0", port=5000, threaded=True)
