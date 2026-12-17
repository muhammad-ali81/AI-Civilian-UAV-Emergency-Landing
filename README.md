# AI-Driven Civilian UAV Emergency Landing Assessment

An AI-powered computer vision system for **UAV emergency landing-zone perception and risk-aware assessment**. The application analyzes aerial images to identify objects, detect potential obstacles, and classify surrounding terrain to support safer emergency landing decisions.

**[Live Demo]([ADD_YOUR_STREAMLIT_APP_URL_HERE](https://ai-civilian-uav-emergency-landing-6nazekvwfknzquzvhk9zvo.streamlit.app/))** | **[GitHub Repository](https://github.com/muhammad-ali81/AI-Civilian-UAV-Emergency-Landing)**

## Project Overview

This project explores the use of deep learning and computer vision for civilian UAV emergency landing scenarios. It combines object detection, instance segmentation, and semantic terrain segmentation in an interactive Streamlit application.

## Key Features

- **Object Detection:** Uses YOLOv8n to detect objects and potential obstacles in uploaded aerial images.
- **Instance Segmentation:** Uses YOLOv8n-seg to identify individual objects and generate segmentation masks.
- **Semantic Terrain Segmentation:** Uses YOLO26 semantic segmentation to classify terrain categories such as roads, vegetation, buildings, and other scene elements.
- **Interactive Interface:** Provides an image-upload and visualization interface using Streamlit.
- **Landing-Zone Assessment:** Ongoing development of terrain suitability analysis and risk-scoring capabilities.

## Technologies Used

- Python
- PyTorch
- Ultralytics YOLO
- YOLOv8
- YOLO26
- OpenCV
- NumPy
- Streamlit
- Computer Vision
- Deep Learning

## System Workflow

1. Upload an aerial or UAV image.
2. Perform object detection to identify objects and potential obstacles.
3. Generate instance segmentation masks for detected objects.
4. Perform semantic segmentation to classify terrain.
5. Use perception outputs as inputs for future landing-zone suitability and risk assessment.

## Project Structure

```text
AI-Civilian-UAV-Emergency-Landing/
│
├── semantic_model/
├── test_images/
├── app.py
├── app_backup.py
├── train_semantic.py
├── yolo26n-sem.pt
├── yolov8n.pt
├── yolov8n-seg.pt
├── requirements.txt
├── packages.txt
└── .gitignore
```

## Installation and Setup

Clone the repository:

```bash
git clone https://github.com/muhammad-ali81/AI-Civilian-UAV-Emergency-Landing.git
```

Navigate to the project directory:

```bash
cd AI-Civilian-UAV-Emergency-Landing
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the Streamlit application:

```bash
streamlit run app.py
```

## Current Development Status

The project currently includes object detection, instance segmentation, and semantic terrain segmentation modules. Landing-zone suitability evaluation and risk-scoring mechanisms are under development.

## Research Direction

This project explores the intersection of:

- Artificial Intelligence and Deep Learning
- Computer Vision and Semantic Segmentation
- UAV Perception and Autonomous Systems
- Emergency Landing-Zone Assessment
- Risk-Aware Decision Support

## Author

**Muhammad Ali**

AI/ML Researcher | Computer Vision | Deep Learning | Electrical Engineer

- GitHub: https://github.com/muhammad-ali81
- LinkedIn: https://www.linkedin.com/in/engr-muhammad-ali-engineer/
- Live Link: https://ai-civilian-uav-emergency-landing-6nazekvwfknzquzvhk9zvo.streamlit.app/
