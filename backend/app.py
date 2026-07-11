"""
app.py

Thin Flask routes only -- all inference logic lives in pipeline.py.
"""

import os
import tempfile

from flask import Flask, jsonify, request, send_from_directory

from pipeline import run_pipeline

app = Flask(__name__, static_folder="static", static_url_path="/static")

ALLOWED_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


@app.route("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "video" not in request.files:
        return jsonify({"error": "No video file provided. Expected form field 'video'."}), 400

    file = request.files["video"]
    if file.filename == "":
        return jsonify({"error": "No video file selected."}), 400

    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        return jsonify({
            "error": f"Unsupported file format '{ext}'. Supported: {sorted(ALLOWED_EXTENSIONS)}"
        }), 400

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
            file.save(tmp.name)
            tmp_path = tmp.name

        result = run_pipeline(tmp_path)
        return jsonify({
            "predicted_class": result["predicted_class"],
            "confidence": result["confidence"],
            "eigencam_heatmap": result["eigencam_heatmap_base64"],
            "attention_weights": result["attention_weights"],
        })
    except ValueError as e:
        return jsonify({"error": str(e)}), 422
    except Exception:
        app.logger.exception("Pipeline failed")
        return jsonify({"error": "Internal error while processing the video."}), 500
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
