# 🌊 Coral Reef Health Assessment
### A Spatio-Temporal Deep Learning Framework for Automated Coral Health Monitoring

A deep learning framework for automated coral reef health assessment from underwater videos by combining **object detection**, **multi-object tracking**, **temporal sequence modeling**, and **explainable AI**.

Developed as part of a research project at the **Department of Computer Science and Engineering**, Sahyadri College of Engineering and Management, Mangaluru.

---

# 📌 Project Overview

Coral reefs are among the world's most valuable marine ecosystems, yet traditional monitoring methods rely heavily on manual inspection, making large-scale assessment slow, expensive, and difficult.

This project introduces an end-to-end deep learning framework that automatically analyzes underwater videos to assess coral health over time.

Instead of treating each frame independently, the framework tracks individual coral colonies across consecutive frames and learns their temporal evolution to classify them into:

- 🟢 Healthy
- ⚪ Bleached
- ⚫ Dead

To improve interpretability, every prediction is accompanied by **EigenCAM visualizations** and **temporal attention scores**, highlighting the spatial regions and video frames that influenced the model's decision.

---

# 🏗 System Pipeline

```
Underwater Video
        │
        ▼
CLAHE Image Enhancement
        │
        ▼
YOLOv8s Coral Detection
        │
        ▼
ByteTrack Multi-Object Tracking
        │
        ▼
Bi-LSTM + Soft Attention
        │
        ▼
Coral Health Prediction
        │
        ▼
EigenCAM + Attention Visualization
        │
        ▼
Flask Web Dashboard
```

---

# 🚀 Features

- Automated coral health assessment
- Underwater image enhancement using CLAHE
- YOLOv8s-based coral detection
- ByteTrack-based coral tracking
- Temporal learning using Bi-LSTM with Attention
- Explainable AI using EigenCAM
- Interactive Flask web application
- Sequence-based classification rather than single-image prediction

---

# 📂 Repository Structure

```
coral_project/
│
├── backend/                 # Flask web application
│
├── src/
│   ├── detection/
│   ├── tracking/
│   ├── temporal_model/
│   ├── explainability/
│   ├── evaluation/
│   ├── baseline/
│   ├── dataset_correction/
│   └── utils/
│
├── data/                    # Ignored (datasets)
├── models/                  # Ignored (trained weights)
├── results/                 # Evaluation outputs
├── legacy/                  # Archived scripts
└── .gitignore
```

---

## Temporal Classification

| Model | Accuracy | Macro F1 |
|---------|----------|----------|
| Random Forest | 62.70% | — |
| SVM | 66.80% | — |
| Plain LSTM | 76.25% | 0.728 |
| **Bi-LSTM + Attention** | **82.50%** | **0.793** |

### Per-Class F1

| Class | F1 Score |
|---------|---------|
| Healthy | **0.947** |
| Bleached | **0.811** |
| Dead | **0.621** |

---

# 📦 Dataset

The project uses two datasets.

### Detection Dataset

- 18,672 annotated coral images
- Three classes:
  - Healthy
  - Bleached
  - Dead
- Aggregated from:
  - CoralVOS
  - NOAA
  - Roboflow
  - Kaggle
  - Pramukha

---

### Temporal Dataset

Generated from **19 underwater videos** using:

- YOLOv8s
- ByteTrack

Final dataset:

- 361 temporal sequences
- Sequence length: 50 frames
- Stride: 10
---

# ⚙ Installation

Clone the repository

```bash
git clone https://github.com/<your-username>/coral-reef-health-assessment.git
cd coral-reef-health-assessment
```

Install dependencies

```bash
pip install -r backend/requirements.txt
```

Additional libraries

- PyTorch
- Ultralytics YOLOv8
- OpenCV
- pytorch-grad-cam

---

# ▶ Running the Application

```bash
cd backend

python app.py
```

Open

```
http://localhost:5000
```

Upload an underwater video to receive:

- Coral detection
- Coral tracking
- Health classification
- EigenCAM visualization
- Temporal attention visualization

---

# 📜 License

This repository is intended for **academic and research purposes**.

Original datasets (CoralVOS, NOAA, Roboflow, Kaggle, and Pramukha) remain subject to their respective licenses.

---

