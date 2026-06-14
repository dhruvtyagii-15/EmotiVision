# Real-Time Face Emotion Recognition System

## Overview

The Real-Time Face Emotion Recognition System is a computer vision and deep learning-based application that detects human emotions from facial expressions in real time through a webcam. The system captures live video frames, identifies faces, analyzes facial features, and predicts the emotional state of the user using pre-trained deep learning models.

The project demonstrates the integration of OpenCV, DeepFace, TensorFlow, and Haar Cascade Classifiers to build an intelligent and responsive emotion recognition solution.

---

## Features

- Real-time face detection using webcam
- Emotion classification from facial expressions
- Supports multiple emotions:
  - Happy
  - Sad
  - Angry
  - Neutral
  - Calm
- Live emotion display with bounding boxes
- Fast and lightweight implementation
- User-friendly interface
- High detection accuracy using pre-trained deep learning models

---

## Technologies Used

### Programming Language
- Python

### Libraries and Frameworks
- OpenCV
- DeepFace
- TensorFlow
- NumPy
- MediaPipe
- Haar Cascade Classifier

### Machine Learning
- Convolutional Neural Networks (CNN)

### Computer Vision
- Face Detection
- Facial Feature Extraction
- Emotion Classification

---

## System Architecture

### 1. Video Acquisition
- Captures real-time video from webcam using OpenCV.

### 2. Face Detection
- Detects facial regions using Haar Cascade Classifier.

### 3. Image Preprocessing
- Face cropping
- Resizing
- Grayscale conversion
- Normalization

### 4. Emotion Prediction
- DeepFace analyzes facial features.
- CNN model predicts emotion category.

### 5. Result Visualization
- Displays emotion labels and bounding boxes on detected faces.

---

## Workflow

1. Start webcam feed.
2. Capture video frame.
3. Detect face from frame.
4. Preprocess detected face.
5. Pass image to DeepFace model.
6. Predict emotion.
7. Display result on screen.
8. Repeat continuously for real-time recognition.

---

## Installation

### Clone Repository

```bash
git clone https://github.com/yourusername/face-emotion-recognition.git
cd face-emotion-recognition
```

### Install Dependencies

```bash
pip install opencv-python
pip install tensorflow
pip install deepface
pip install mediapipe
pip install numpy
```

---

## Run the Project

```bash
python main.py
```

After execution, the webcam will open and start detecting emotions in real time.

---

## Project Structure

```text
Face-Emotion-Recognition/
│
├── models/
│   └── pretrained_model
│
├── haarcascade/
│   └── haarcascade_frontalface_default.xml
│
├── images/
│   └── screenshots
│
├── main.py
├── requirements.txt
├── README.md
└── LICENSE
```

---

## Applications

### Healthcare
- Mental health monitoring
- Stress analysis

### Education
- Student engagement tracking
- Smart learning systems

### Human-Computer Interaction
- Adaptive user interfaces
- Interactive applications

### Security and Surveillance
- Behavioral monitoring
- Smart surveillance systems

### Entertainment
- Gaming applications
- Interactive media experiences

---

## Results

The system successfully performs real-time emotion detection and classification from live video streams. Testing demonstrated reliable emotion recognition under normal lighting conditions and varying facial expressions.

---

## Future Enhancements

- Multi-face emotion recognition
- Emotion analytics dashboard
- Voice sentiment analysis integration
- Mobile application deployment
- Web-based implementation
- Emotion trend tracking
- Improved performance under low-light conditions

---

## Learning Outcomes

- Computer Vision Fundamentals
- Real-Time Video Processing
- Face Detection Techniques
- Deep Learning Applications
- CNN-Based Emotion Recognition
- OpenCV Integration
- Model Deployment

---

## References

- OpenCV Documentation
- DeepFace GitHub Repository
- TensorFlow Documentation
- MediaPipe Documentation
- Haar Cascade Classifier Documentation

---

## Author

Dhruv Tyagi

B.Tech Computer Science & Engineering

Graphic Era (Deemed to be University), Dehradun
