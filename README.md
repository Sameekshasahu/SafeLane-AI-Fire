# SafeLane-AI: AI-Based Emergency Detection System

SafeLane-AI is an AI-powered real-time fire detection and emergency alert system that uses a trained YOLO11s object-detection model and OpenCV to identify visible fire in CCTV footage and video streams.

The project is being developed by four B.Tech CSE students at United College of Engineering and Research (UCER), Naini, Prayagraj.

> **Project status:** The current working prototype focuses on fire detection. Other emergency categories and remote-response features listed under Future Scope are planned extensions, not claims about the current implementation.

## Current Features

- Fire detection from a live video feed using a trained YOLO model.
- Bounding boxes and confidence scores for detected fire.
- Detection confirmation logic to reduce alerts from isolated detections.
- Alarm activation after the configured detection condition is met.
- Timestamped incident logging.
- Saving a representative detection image as evidence.

## System Workflow

```text
CCTV / Video Feed
       |
       v
gCMOB live view (where applicable)
       |
       v
OBS Virtual Camera
       |
       v
OpenCV video capture
       |
       v
YOLO fire detection
       |
       v
Detection confirmation logic
       |
       +------> Alarm
       |
       +------> Timestamped incident log
       |
       +------> Saved evidence image
```

The OBS Virtual Camera route is used when the CCTV feed is viewed through the gCMOB desktop application. Adjust the video source in the code to match your setup.

## Technology Stack

- Python
- Jupyter Notebook
- OpenCV
- Ultralytics YOLO
- PyTorch
- NumPy

## Repository Structure

The exact filenames may differ depending on the files added by the team.

```text
SafeLane-AI/
├── Notebooks/             # Jupyter notebooks for detection and testing
├── model/                 # Trained YOLO model weights (best.pt)
├── results/               # Sample output images and screenshots
├── safelane_app.py        # FastAPI localhost web app for live fire detection
├── requirements.txt       # Python package dependencies
├── README.md
└── .gitignore
```

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
cd YOUR-REPOSITORY
```

Replace the URL with the actual repository URL.

### 2. Create and activate a Python environment

```bash
conda create -n safelane python=3.10 -y
conda activate safelane
```

### 3. Install dependencies

If the repository contains `requirements.txt`:

```bash
pip install -r requirements.txt
```

Otherwise, install the main packages:

```bash
pip install ultralytics opencv-python numpy jupyter
```

Install a PyTorch build compatible with your system and CUDA configuration using the official selector: https://pytorch.org/get-started/locally/

### 4. Add the trained model

Place the trained YOLO weights in the model directory expected by the notebook/script (for example, `models/best.pt`) and update the model path in the code if needed.

If the model file is too large for a normal GitHub upload, use Git LFS or provide a trusted download link here. Do not upload private CCTV recordings or restricted datasets.

### 5. Run the project

#### Option A: Localhost Web App (Recommended)

Run the FastAPI server from the repository root:

```bash
python safelane_app.py
```

Then open `http://127.0.0.1:8000` in your browser to stream your webcam / OBS Virtual Camera, test the sample image, or upload images for fire detection.

#### Option B: Jupyter Notebook

Open the notebook from the `Notebooks/` directory in Jupyter Notebook or JupyterLab and run its cells in order.

For a live CCTV demonstration through gCMOB and OBS, make sure the gCMOB feed is visible and OBS Virtual Camera is running before starting the detection notebook/script. Select the correct video capture source in the code.

> Actual execution may require the trained weights, a compatible Python/PyTorch setup, and access to a video source.

## Future Scope

The following are planned extensions and should be treated as future work until implemented and tested:

- Smoke detection.
- Road-accident and other emergency-event detection.
- Human detection and localization.
- GPS-based incident location.
- Remote notifications to designated responders.
- Short video-clip evidence around an incident.
- Integration of multiple emergency categories into a unified response workflow 
## Team

**United College of Engineering and Research (UCER), Naini, Prayagraj**

- Sameeksha Sahu
- Prakher Singh
- Lokendra Dubey
- Pratha Yadav 

**Project Supervisor:** Dr. Snehlata, Assistant Professor

## Responsible Use

This is an academic prototype, not a certified life-safety system. It may produce false positives or miss real incidents. Do not rely on it as the sole means of emergency detection or response. Real-world deployment requires extensive validation, human oversight, privacy safeguards, and integration with approved emergency procedures.

## Contributions

Team members can contribute through feature branches and pull requests. Describe each change and include relevant test evidence when submitting a pull request.
