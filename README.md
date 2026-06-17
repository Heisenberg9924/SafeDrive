# SafeDrive: Real-Time Driver Drowsiness Detection System

## Overview

SafeDrive is a computer vision and deep learning based driver monitoring system designed to detect signs of drowsiness from facial behavior. The system combines eye-state analysis, yawn detection, facial landmark tracking, head-pose estimation, and temporal sequence modeling to identify potentially unsafe driving conditions in real time.

The project follows a modular pipeline where facial features are extracted from video frames, processed through specialized models, and aggregated into behavioral signals that can be analyzed over time.

---

## Motivation

Driver fatigue and drowsiness are major contributors to road accidents worldwide. Traditional approaches often rely on a single cue such as eye closure or head movement. SafeDrive aims to combine multiple behavioral indicators to create a more robust and reliable driver monitoring system.

---

## Features

* Real-time video processing
* Eye-state detection (Open / Closed)
* Yawn detection
* Facial landmark tracking
* Head pose estimation
* Temporal feature sequence generation
* LSTM-based temporal modeling architecture
* Modular and extensible pipeline design

---

## System Architecture

```text
Video Stream
      │
      ▼
Frame Extraction
      │
      ▼
Face Landmark Detection
      │
      ├────────► Eye Analysis
      │              │
      │              ▼
      │       Eye-State Features
      │
      ├────────► Mouth Analysis
      │              │
      │              ▼
      │        Yawn Features
      │
      └────────► Head Pose Estimation
                     │
                     ▼
              Pose Features
                     │
                     ▼
         Temporal Feature Sequences
                     │
                     ▼
            LSTM Temporal Model
                     │
                     ▼
          Driver State Prediction
```

---
```text
## Project Structure


SafeDrive/
│
├── archive/
│
├── data/
│   ├── ignored_videos/
│   ├── mouth_crops/
│   ├── mrl_eye/
│   ├── video_frames/
│   ├── yawn_dataset/
│   └── yawn_split/
│
├── feature_extraction/
│   ├── eye_utils.py
│   ├── geometry_features.py
│   ├── head_pose.py
│   ├── landmarks.py
│   └── mouth_utils.py
│
├── models/
│   ├── eye_encoder.py
│   ├── yawn_encoder.py
│   ├── temporal_model.py
│   └── face_landmarker.task
│
├── notebooks/
│   ├── eye_encoder_exp.ipynb
│   └── yawn_encoder_exp.ipynb
│
├── raw_videos/
│
├── saved_encoders/
│   ├── eye_encoder.keras
│   └── yawn_encoder.keras
│
├── saved_models/
│   ├── eye_classifier.keras
│   └── yawn_classifier.keras
│
├── scripts/
│   ├── build_sequence.py
│   ├── create_yawn_dataset.py
│   ├── extract_features.py
│   ├── extract_frames.py
│   ├── split_yawn_dataset.py
│   └── train_temporal.py
│
├── test_landmarks.py
├── main.py
├── README.md
├── requirements.txt
├── pyproject.toml
├── uv.lock
└── .gitignore

```

---

## Dataset Preparation

### Frame Extraction

Videos are converted into individual frames using OpenCV.

``bash
python scripts/extract_frames.py
``

Frames are sampled at a configurable interval to reduce redundancy and storage requirements.

---

### Eye Dataset Creation

Eye regions are extracted using facial landmarks and stored as normalized grayscale images.

Output:

```text
data/eye_dataset/
├── open/
└── closed/
```

---

### Yawn Dataset Creation

Mouth regions are extracted from facial landmarks and saved for training the yawn detection model.

Output:

```text
data/yawn_dataset/
├── yawn/
└── non_yawn/
```

---

## Models

### Eye-State Classifier

Purpose:

* Detect open vs closed eyes

Architecture:

* Convolutional Neural Network (CNN)
* Binary classification

Performance:

* Validation Accuracy: 96%

---

### Yawn Detection Model

Purpose:

* Detect yawning behavior from mouth images

Architecture:

* Convolutional Neural Network (CNN)

Output:

* Yawn
* Non-Yawn

---

### Head Pose Estimation

Head orientation is estimated using:

* Nose tip
* Chin
* Eye corners
* Mouth corners

The system computes:

* Pitch
* Yaw
* Roll

using Perspective-n-Point (PnP) geometry.

---

## Facial Landmark Detection

Facial landmarks are extracted using:

* Face Alignment

The detector provides 68 facial landmark points used for:

* Eye localization
* Mouth localization
* Head pose estimation

---

## Feature Engineering

For every frame, the following behavioral features are extracted:

### Eye Features

* Left Eye Aspect Ratio (EAR)
* Right Eye Aspect Ratio (EAR)
* Average EAR

### Mouth Features

* Mouth Aspect Ratio (MAR)

### Head Pose Features

* Pitch
* Yaw
* Roll

Example feature vector:

```text
[
    avg_ear,
    mar,
    pitch,
    yaw,
    roll
]
```

---

## Temporal Modeling

Driver drowsiness is inherently a temporal problem.

Instead of analyzing individual frames independently, SafeDrive aggregates behavioral signals across multiple frames.

Sequence representation:

```text
30 consecutive frames
      │
      ▼
[30 × Feature_Dimension]
      │
      ▼
LSTM Network
      │
      ▼
Driver State Prediction
```

### Temporal Model Architecture

```text
Input Sequence
      │
      ▼
LSTM (64 Units)
      │
      ▼
Dropout (0.3)
      │
      ▼
Dense (32)
      │
      ▼
Softmax Output
```

---

## Technologies Used

* Python
* TensorFlow / Keras
* OpenCV
* NumPy
* Pandas
* Face Alignment
* Scikit-Learn
* Matplotlib

---

## Current Status

### Completed

* Frame extraction pipeline
* Eye dataset generation
* Yawn dataset generation
* Eye-state classifier training
* Yawn classifier training
* Facial landmark detection
* Head pose estimation
* Feature extraction pipeline
* Temporal sequence generation pipeline
* LSTM architecture implementation

### In Progress

* Temporal model training
* Sequence-level evaluation
* End-to-end drowsiness prediction benchmarking

---

## Future Work

* Train and evaluate temporal model on large-scale datasets
* Multi-modal feature fusion
* Driver alert generation
* Mobile deployment
* Edge-device optimization
* Transformer-based temporal modeling

---

## Results

| Component                | Status      |
| ------------------------ | ----------- |
| Eye-State Classification | Completed   |
| Yawn Detection           | Completed   |
| Landmark Tracking        | Completed   |
| Head Pose Estimation     | Completed   |
| Temporal Pipeline        | Implemented |
| LSTM Training            | In Progress |

---


