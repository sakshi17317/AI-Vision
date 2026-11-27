# AI Vision – Construction Safety Detection and Annotation Platform

## Overview

AI Vision is an AI-assisted image annotation platform designed to support construction safety monitoring. It uses computer vision to detect construction workers, personal protective equipment (PPE), and PPE violations.

The platform combines automated AI predictions with manual annotation and correction tools, helping users create labelled datasets more efficiently.

## Features

- Upload construction site images.
- Generate AI-assisted bounding-box annotations.
- Detect construction safety equipment and PPE violations.
- Manually draw and review annotations.
- Accept or delete AI-generated annotations.
- Export annotations in YOLO format.
- Compare manual and AI-assisted annotation time.

## Technology Stack

- Python
- PyTorch
- Hugging Face Transformers
- DETR (DEtection TRansformer)
- FastAPI
- Streamlit
- OpenCV
- NumPy
- Pandas

## Project Structure

```text
AI Vision/
│
├── backend/
│   ├── app/
│   ├── uploads/
│   └── main.py
│
├── frontend/
│   ├── app.py
│   ├── saved_annotations/
│   └── experiment_results/
│
├── model-training/
│   ├── preprocess.py
│   ├── dataset.py
│   ├── train.py
│   └── evaluate.py
│
├── dataset/
│   └── construction-ppe/
│       ├── images/
│       │   ├── train/
│       │   └── val/
│       ├── labels/
│       │   ├── train/
│       │   └── val/
│       └── data.yaml
│
├── models/
│
├── run.py
├── requirements.txt
└── README.md

```

## Setup and Installation

### 1. Clone the repository

```bash
git clone https://github.com/sakshi17317/AI-Vision.git
cd AI-Vision
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the virtual environment

**Windows (CMD):**

```cmd
venv\Scripts\activate
```

**Linux/macOS:**

```bash
source venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Download the required model and dataset

The trained model checkpoints and construction safety dataset are hosted separately because of their large file sizes.

Download the required files from the links in the Model and Dataset sections below.

Place the downloaded files in the following locations:

- Dataset: `dataset/`
- Trained model: `models/`

Ensure that the directory structure matches the paths expected by the application and training scripts.

## Running the Application

After completing the setup and placing the required model files, launch the application from the project root:

```bash
python run.py
```

The launcher starts the application services. Open the local URL displayed in the terminal to access the platform.

## Model Training and Evaluation

The `model-training/` directory contains scripts for:

- Dataset preprocessing
- Dataset loading
- Model training and fine-tuning
- Model evaluation

Run the scripts from the project root:

```bash
python model-training/preprocess.py
python model-training/train.py
python model-training/evaluate.py
```

Ensure that the dataset and required model configuration are available before running these scripts. Refer to the individual scripts for any additional arguments or configuration requirements.

## Dataset

The project uses a construction safety dataset containing 1,000 images:

- 800 training images
- 200 validation images
- 12 object classes
- YOLO-format annotations

**Dataset download:** https://github.com/ultralytics/assets/releases/download/v0.0.0/construction-ppe.zip?utm_source=chatgpt.com

## Model

The project uses the pretrained DETR ResNet-50 architecture, fine-tuned for construction safety detection using the construction PPE dataset.

**Trained model checkpoint**

The pretrained architecture is based on the `facebook/detr-resnet-50` model.

## Evaluation

The project includes evaluation scripts for measuring object detection performance.

The evaluation metrics include:

- **mAP@0.5:** Mean Average Precision at an IoU threshold of 0.5.
- **mAP@0.5:0.95:** Mean Average Precision averaged across IoU thresholds from 0.5 to 0.95.
- **Precision:** Proportion of predicted detections that are correct.
- **Recall:** Proportion of ground-truth objects successfully detected.

The evaluation scripts are available in the `model-training/` directory. Experimental results and manual-versus-AI annotation comparisons are documented in the project report.

## References

- DETR: https://github.com/facebookresearch/detr
- Hugging Face Transformers: https://huggingface.co/docs/transformers
- PyTorch: https://pytorch.org/
- FastAPI: https://fastapi.tiangolo.com/
- Streamlit: https://streamlit.io/

