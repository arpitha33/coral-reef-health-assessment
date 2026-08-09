"""
app.py

Thin Flask routes only -- all inference logic lives in pipeline.py.
"""

import logging
import os
import tempfile
from pathlib import Path

import cv2
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

from pipeline import run_pipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger(__name__)

app = Flask(__name__, static_folder="static", static_url_path="/static")

# CORS is only relevant when the frontend is hosted on a different origin than
# this API (e.g. a separately-deployed static site). Same-origin deployments
# (python app.py serving both static/ and /predict) work fine without it.
# CORAL_ALLOWED_ORIGINS: comma-separated origins, e.g.
#   "https://coral-frontend.onrender.com,https://coral-reef.example.com"
# Defaults to "*" (open) so local/dev setups work out of the box; set an
# explicit origin list before going to production.
_allowed_origins = os.environ.get("CORAL_ALLOWED_ORIGINS", "*").strip()
_origins = [o.strip() for o in _allowed_origins.split(",")] if _allowed_origins != "*" else "*"
CORS(app, resources={
    r"/predict": {"origins": _origins},
    r"/health": {"origins": _origins},
})

ALLOWED_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
MAX_UPLOAD_BYTES = int(os.environ.get("CORAL_MAX_UPLOAD_MB", "100")) * 1024 * 1024
MIN_VIDEO_DIMENSION = 64
MIN_DECODED_FRAMES = 1


def _validate_video_file(path):
    """Lightweight decode check before running the full pipeline."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError(
            "The uploaded file could not be opened as a video. "
            "Please upload a valid underwater coral video (MP4, MOV, AVI, MKV, or WebM)."
        )

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    ok, frame = cap.read()
    frame_count = 0
    while ok and frame_count < MIN_DECODED_FRAMES:
        frame_count += 1
        ok, frame = cap.read()
    cap.release()

    if frame_count < MIN_DECODED_FRAMES:
        raise ValueError("The video contains no decodable frames.")

    if width < MIN_VIDEO_DIMENSION or height < MIN_VIDEO_DIMENSION:
        raise ValueError(
            f"Video resolution ({width}x{height}) is too small. "
            f"Minimum dimension is {MIN_VIDEO_DIMENSION}px."
        )

    if fps and fps < 1:
        logger.warning("Video reports very low FPS (%.2f) — results may be unstable.", fps)


@app.route("/health")
def health():
    """Lightweight readiness check (no model inference)."""
    repo_root = Path(__file__).resolve().parents[1]
    models_ok = (
        (repo_root / "models" / "model" / "best.pt").is_file()
        and (repo_root / "models" / "lstm_attention_final.pt").is_file()
    )
    return jsonify({
        "status": "ok",
        "models_present": models_ok,
    })


@app.route("/")
def landing():
    return send_from_directory(app.static_folder, "landing.html")


@app.route("/dashboard")
def dashboard():
    return send_from_directory(app.static_folder, "dashboard.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "video" not in request.files:
        return jsonify({
            "error": "No video file provided.",
            "detail": "Expected multipart form field 'video'.",
        }), 400

    file = request.files["video"]
    if file.filename == "":
        return jsonify({"error": "No video file selected."}), 400

    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        return jsonify({
            "error": f"Unsupported file format '{ext}'.",
            "detail": f"Supported formats: {sorted(ALLOWED_EXTENSIONS)}",
        }), 400

    # Content-Length guard when the client sends it.
    content_length = request.content_length
    if content_length is not None and content_length > MAX_UPLOAD_BYTES:
        return jsonify({
            "error": "Uploaded file is too large.",
            "detail": f"Maximum size is {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.",
        }), 413

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
            file.save(tmp.name)
            tmp_path = tmp.name

        size = os.path.getsize(tmp_path)
        if size > MAX_UPLOAD_BYTES:
            return jsonify({
                "error": "Uploaded file is too large.",
                "detail": f"Maximum size is {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.",
            }), 413
        if size == 0:
            return jsonify({"error": "Uploaded file is empty."}), 400

        logger.info("Processing upload '%s' (%d bytes)", file.filename, size)
        _validate_video_file(tmp_path)

        result = run_pipeline(tmp_path)
        response = {
            "predicted_class": result["predicted_class"],
            "confidence": result["confidence"],
            "confidence_margin": result["confidence_margin"],
            "class_probabilities": result["class_probabilities"],
            "low_confidence": result["low_confidence"],
            "warning": result["warning"],
            "tracks_analyzed": result["tracks_analyzed"],
            "representative_track": result["representative_track"],
            "frames_processed": result.get("frames_processed"),
            "sequence_length": result.get("sequence_length"),
            "inference_config": result.get("inference_config"),
            "track_summaries": result.get("track_summaries"),
            "frame_metrics": result.get("frame_metrics"),
            "eigencam_heatmap": result["eigencam_heatmap_base64"],
            "attention_weights": result["attention_weights"],
            "status": "ok",
        }
        logger.info(
            "Prediction: %s (confidence=%.3f, margin=%.3f, tracks=%d)",
            result["predicted_class"],
            result["confidence"],
            result["confidence_margin"],
            result["tracks_analyzed"],
        )
        return jsonify(response)

    except FileNotFoundError as e:
        logger.error("Model or resource missing: %s", e)
        return jsonify({
            "error": "Inference models are not available on this server.",
            "detail": str(e),
        }), 503
    except ValueError as e:
        logger.warning("Validation/pipeline rejection: %s", e)
        return jsonify({"error": str(e)}), 422
    except Exception:
        logger.exception("Pipeline failed for '%s'", file.filename)
        return jsonify({
            "error": "Internal error while processing the video.",
            "detail": "Check server logs for details. Try a shorter, well-lit clip.",
        }), 500
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                logger.warning("Could not remove temp upload %s", tmp_path, exc_info=True)


if __name__ == "__main__":
    debug = os.environ.get("FLASK_DEBUG", "0").strip().lower() in ("1", "true", "yes")
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=debug)
