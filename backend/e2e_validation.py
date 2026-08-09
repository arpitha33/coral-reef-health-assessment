#!/usr/bin/env python3
"""End-to-end validation: direct pipeline + /predict API."""
from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from pipeline import run_pipeline

REPO = Path(__file__).resolve().parents[1]
API_BASE = "http://127.0.0.1:5000"

VIDEOS: list[tuple[str, Path, str | None]] = [
    ("demo_healthy_video29", REPO / "data/raw/VIDEO/demo_clips/demo_healthy_video29.mp4", "Healthy"),
    ("demo_healthy_video75", REPO / "data/raw/VIDEO/demo_clips/demo_healthy_video75.mp4", "Healthy"),
    ("demo_bleached_video107", REPO / "data/raw/VIDEO/demo_clips/demo_bleached_video107.mp4", "Bleached"),
    ("demo_dead_video88", REPO / "data/raw/VIDEO/demo_clips/demo_dead_video88.mp4", "Dead"),
    ("test_healthy", REPO / "backend/test_healthy.mp4", None),
    ("test_bleached", REPO / "backend/test_bleached.mp4", None),
    ("test_healthy_correct", REPO / "backend/test_healthy_correct.mp4", None),
    ("test_clip", REPO / "backend/test_clip.mp4", None),
    ("test_realworld", REPO / "backend/test_realworld.mp4", None),
    ("test_healthy_video8", REPO / "backend/test_healthy_video8.mp4", None),
]


def _present_eigen(d: dict) -> bool:
    v = d.get("eigencam_heatmap_base64") or d.get("eigencam_heatmap")
    return bool(v)


def _present_attn(d: dict) -> bool:
    w = d.get("attention_weights")
    return w is not None and (not hasattr(w, "__len__") or len(w) > 0)


def run_direct(path: Path) -> dict:
    t0 = time.perf_counter()
    try:
        out = run_pipeline(str(path))
        runtime = time.perf_counter() - t0
        return {
            "ok": True,
            "predicted_class": out.get("predicted_class"),
            "confidence": out.get("confidence"),
            "tracks_analyzed": out.get("tracks_analyzed"),
            "runtime_s": round(runtime, 3),
            "warning": out.get("warning"),
            "eigencam_present": _present_eigen(out),
            "attention_present": _present_attn(out),
            "error": None,
        }
    except Exception as e:
        return {
            "ok": False,
            "predicted_class": None,
            "confidence": None,
            "tracks_analyzed": None,
            "runtime_s": round(time.perf_counter() - t0, 3),
            "warning": None,
            "eigencam_present": False,
            "attention_present": False,
            "error": str(e),
        }


def run_api(path: Path) -> dict:
    import mimetypes

    boundary = "----CoralE2E" + str(int(time.time()))
    body_start = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="video"; filename="{path.name}"\r\n'
        f"Content-Type: {mimetypes.guess_type(path.name)[0] or 'application/octet-stream'}\r\n\r\n"
    ).encode()
    body_end = f"\r\n--{boundary}--\r\n".encode()
    data = body_start + path.read_bytes() + body_end

    req = urllib.request.Request(
        f"{API_BASE}/predict",
        data=data,
        method="POST",
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
            payload = json.loads(resp.read().decode())
        runtime = time.perf_counter() - t0
        if payload.get("error"):
            return {
                "ok": False,
                "predicted_class": None,
                "confidence": None,
                "tracks_analyzed": None,
                "runtime_s": round(runtime, 3),
                "warning": None,
                "eigencam_present": False,
                "attention_present": False,
                "error": payload.get("error"),
            }
        return {
            "ok": True,
            "predicted_class": payload.get("predicted_class"),
            "confidence": payload.get("confidence"),
            "tracks_analyzed": payload.get("tracks_analyzed"),
            "runtime_s": round(runtime, 3),
            "warning": payload.get("warning"),
            "eigencam_present": _present_eigen(payload),
            "attention_present": _present_attn(payload),
            "error": None,
        }
    except urllib.error.HTTPError as e:
        body = e.read().decode(errors="replace")
        try:
            err = json.loads(body).get("error", body)
        except json.JSONDecodeError:
            err = body
        return {
            "ok": False,
            "predicted_class": None,
            "confidence": None,
            "tracks_analyzed": None,
            "runtime_s": round(time.perf_counter() - t0, 3),
            "warning": None,
            "eigencam_present": False,
            "attention_present": False,
            "error": f"HTTP {e.code}: {err}",
        }
    except Exception as e:
        return {
            "ok": False,
            "predicted_class": None,
            "confidence": None,
            "tracks_analyzed": None,
            "runtime_s": round(time.perf_counter() - t0, 3),
            "warning": None,
            "eigencam_present": False,
            "attention_present": False,
            "error": str(e),
        }


def check_health() -> dict:
    with urllib.request.urlopen(f"{API_BASE}/health", timeout=10) as resp:
        return json.loads(resp.read().decode())


def main() -> int:
    rows = []
    try:
        health = check_health()
    except Exception as e:
        print(json.dumps({"health_error": str(e)}, indent=2))
        return 1

    for name, path, expected in VIDEOS:
        if not path.is_file():
            rows.append({
                "video": name,
                "path": str(path),
                "expected": expected,
                "missing_file": True,
            })
            continue
        direct = run_direct(path)
        api = run_api(path)
        match_d = expected is None or direct.get("predicted_class") == expected
        match_a = expected is None or api.get("predicted_class") == expected
        rows.append({
            "video": name,
            "path": str(path),
            "expected": expected,
            "direct": {**direct, "matches_expected": match_d if expected else None},
            "api": {**api, "matches_expected": match_a if expected else None},
        })

    report = {"health": health, "results": rows}
    out_path = Path(__file__).with_name("e2e_validation_report.json")
    out_path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
