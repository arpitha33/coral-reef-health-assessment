# Coral Health Classification — Backend

## Project
IEEE paper project: classify coral health (Healthy/Bleached/Dead) from underwater video.

## Pipeline (in order)
CLAHE preprocessing → YOLOv8s detection → ByteTrack tracking → Bi-LSTM with soft additive attention (classification) → EigenCAM + attention visualization (XAI)

## Key files (do not rewrite these — import and reuse)
- YOLOv8s weights: ~/coral_project/model/best.pt
- Bi-LSTM weights: ~/coral_project/tracking/lstm_attention_final.pt (only .pt weight files live in tracking/)
- Tracking script: ~/coral_project/run_tracking_new3.py — use this version specifically. run_tracking_new.py/1/2 have a label-leakage bug where label_override leaks into the per-frame feature (not just the sequence label); new3 fixes it and matches how lstm_attention_final.pt was actually trained.
- EigenCAM script: ~/coral_project/gradcam_fixed_dead.py
- Attention viz script: ~/coral_project/tracking/attention.viz.py (note: filename has a dot, not underscore)

## Frontend
- Background: static/coral-bg.mp4 (real underwater video loop, autoplay/muted/loop, dark overlay for readability)
- Static HTML, no framework — clean modern layout for a demo tool, not a marketing site

## Task
Build a Flask app in this folder:
- app.py — thin routes only
- pipeline.py — wraps the full inference pipeline (video in → class + confidence + EigenCAM heatmap + attention weights out), importing logic from the tracking/ scripts above rather than duplicating it
- static/index.html — frontend
- requirements.txt

### Endpoints
- POST /predict — accepts a video file, runs the full pipeline, returns JSON: {predicted_class, confidence, eigencam_heatmap (base64 image), attention_weights (array)}
- GET / — serves static/index.html

## Conventions
- Python, Flask
- Keep app.py and pipeline.py separate
- No login/database — single-user demo tool only
