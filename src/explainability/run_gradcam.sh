#!/bin/bash
# Run this in WSL from any directory

pip install grad-cam --break-system-packages

python3 ~/coral_project/gradcam.py

echo ""
echo "Output images saved to ~/coral_project/gradcam_output/"
ls ~/coral_project/gradcam_output/
