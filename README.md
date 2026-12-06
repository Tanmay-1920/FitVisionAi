
# FitVision AI

An AI-powered desktop fitness tracking application that uses
computer vision and machine learning to recognize exercises,
count repetitions, provide movement feedback, and analyze
workout performance in real time.

## Features

- Real-time human pose estimation using MediaPipe
- Automatic exercise recognition using a trained SVM classifier
- Bicep curl, squat, and shoulder press tracking
- Independent left and right arm repetition counting
- Rule-based movement validation and feedback
- Automatic and manual exercise selection
- Live webcam integration
- Workout history using SQLite
- Interactive workout analytics
- Modern desktop interface using CustomTkinter
- Local processing and workout storage

## Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.12 | Core programming language |
| OpenCV | Real-time computer vision |
| MediaPipe | Human pose estimation |
| NumPy | Mathematical calculations |
| Pandas | Dataset processing |
| Scikit-learn | Machine learning |
| CustomTkinter | Desktop interface |
| SQLite | Workout database |
| Matplotlib | Data visualization |
| Joblib | Model serialization |
| Pillow | Camera image rendering |

## Machine Learning Pipeline

1. Webcam-based body landmark collection
2. Custom dataset creation and labeling
3. Joint angle calculation
4. Coordinate normalization
5. Temporal feature engineering
6. Recording-based dataset splitting
7. Model training and comparison
8. Five-fold grouped cross-validation
9. Real-time model integration

## Dataset

The custom dataset was collected using webcam-based
human pose estimation.

| Dataset Metric | Value |
|---|---:|
| Original frames | 3,946 |
| Recording sessions | 20 |
| Exercise categories | 4 |
| Initial engineered features | 56 |
| Temporal movement windows | 871 |
| Temporal features | 48 |
| Movement window duration | 2 seconds |

Exercise categories:

- CURL
- SQUAT
- PRESS
- OTHER

## Model Performance

Multiple machine learning configurations were evaluated
using grouped five-fold cross-validation.

| Model | Mean Accuracy | Macro F1 |
|---|---:|---:|
| Original Decision Tree | 71.74% | 0.6991 |
| Original Random Forest | 78.92% | 0.7555 |
| Temporal Decision Tree | 78.28% | 0.7306 |
| Temporal Random Forest | 82.42% | 0.7845 |
| Tuned Random Forest | 82.30% | 0.7849 |
| Temporal SVM | 84.89% | 0.7978 |

The Support Vector Machine was selected for the
initial application release based on its mean
cross-validation performance.

Frame-level and movement-window results are not
directly equivalent, but provide useful experimental
comparisons.

## Application Architecture

Live Webcam
    |
    v
MediaPipe Pose Estimation
    |
    v
Joint Angle Extraction
    |
    v
Temporal Feature Engineering
    |
    v
SVM Exercise Classification
    |
    v
Repetition Counting and Movement Feedback
    |
    v
SQLite Database
    |
    v
Workout Analytics Dashboard

## Installation

Python 3.12 is recommended.

Open a terminal inside the project directory.

Create a virtual environment:

```powershell
python -m venv .venv
```

Install dependencies:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Run the application:

```powershell
.\.venv\Scripts\python.exe app.py
```

Ensure that the required MediaPipe pose model and
trained temporal classifier are available in their
expected locations.

## How to Use

1. Launch the application.
2. Navigate to Live Workout.
3. Select automatic or manual exercise recognition.
4. Click Start Workout.
5. Perform exercises in front of the webcam.
6. Click Stop Workout.
7. Save the completed session.
8. View workout history and analytics.

## Current Limitations

- Model training data was collected from one person.
- Recognition performance depends on camera positioning,
  lighting, and landmark visibility.
- Some valid repetitions may occasionally be missed.
- Automatic recognition introduces a short initial delay.
- Reported accuracy is an experimental cross-validation
  result, not independently verified real-world accuracy.
- The application is an educational fitness tracking
  prototype, not a medical or professional coaching tool.

## Future Improvements

- Improved repetition counting accuracy
- Better camera visibility guidance
- Personalized exercise calibration
- Additional exercise categories
- More diverse training datasets
- Improved real-time performance
- Advanced workout analytics

## Author

Tanmay Arora

B.Tech Computer Science and Engineering

Interests: Artificial Intelligence, Machine Learning,
Computer Vision, and Software Development.

## Project Status

Initial prototype release — V1.0

Developed as a personal AI/ML learning and portfolio project.
