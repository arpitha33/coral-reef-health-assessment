#!/usr/bin/env bash
# Vercel build step for the coral-health FRONTEND-ONLY showcase.
#
# Copies an explicit allowlist of files out of backend/static/ into
# vercel_output/static/ (Vercel's outputDirectory). Nothing outside this
# list is ever published -- no backend Python, no models, no test/raw
# videos, no scratch/output dirs. Source files under backend/static are
# untouched; this only copies them.
set -euo pipefail

SRC="backend/static"
OUT="vercel_output/static"

rm -rf vercel_output
mkdir -p "$OUT/demo-results"

# Pages
cp "$SRC/landing.html" "$OUT/landing.html"
cp "$SRC/dashboard.html" "$OUT/dashboard.html"
cp "$SRC/index.html" "$OUT/index.html"

# Background videos (required by landing.html / dashboard.html)
cp "$SRC/coral-bg.mp4" "$OUT/coral-bg.mp4"
cp "$SRC/landing-hero.mp4" "$OUT/landing-hero.mp4"

# Pre-generated demo results (real pipeline output, captured locally)
cp "$SRC/demo-results/healthy.json" "$OUT/demo-results/healthy.json"
cp "$SRC/demo-results/bleached.json" "$OUT/demo-results/bleached.json"
cp "$SRC/demo-results/dead.json" "$OUT/demo-results/dead.json"

# config.js is REGENERATED here, not copied: the checked-in
# backend/static/config.js is the same-origin default used by local
# `python app.py` (CORAL_DEMO_MODE unset). This public showcase build has
# no backend to call, so it force-enables demo mode instead.
cat > "$OUT/config.js" <<'EOF'
// Generated at Vercel build time (see /vercel-build.sh). Do not edit the
// deployed copy directly -- edit backend/static/config.js's same-origin
// default for local dev, or vercel-build.sh for what ships to Vercel.
window.CORAL_API_BASE = "";
window.CORAL_DEMO_MODE = true;
EOF

echo "vercel-build: published $(du -sh "$OUT" | cut -f1) to $OUT"
