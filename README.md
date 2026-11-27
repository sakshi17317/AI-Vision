\# AI Vision – Construction Safety Detection and Annotation Platform



\## Overview

AI Vision is an AI-assisted image annotation platform designed to support construction safety monitoring. It uses computer vision to detect construction workers, personal protective equipment (PPE), and PPE violations.



The platform combines automated AI predictions with manual annotation and correction tools, helping users create labelled datasets more efficiently.



\## Features

\- Upload construction site images.

\- Generate AI-assisted bounding-box annotations.

\- Detect construction safety equipment and violations.

\- Manually draw and review annotations.

\- Accept or delete AI-generated annotations.

\- Export annotations in YOLO format.

\- Compare manual and AI-assisted annotation time.



\## Technology Stack

\- Python

\- PyTorch

\- Hugging Face Transformers

\- DETR (DEtection TRansformer)

\- FastAPI

\- Streamlit

\- OpenCV

\- NumPy

\- Pandas



\## Project Structure

```text

AI-Vision/

├── backend/

├── frontend/

├── model-training/

├── run.py

├── requirements.txt

└── README.md

```



\## Setup



\### 1. Clone the repository

```bash

git clone YOUR\_GITHUB\_REPOSITORY\_URL

cd AI-Vision

```



\### 2. Create a virtual environment

```bash

python -m venv venv

```



\### 3. Activate it



Windows:

```bash

venv\\Scripts\\activate

```



\### 4. Install dependencies

```bash

pip install -r requirements.txt

```



\### 5. Download required model and dataset files



The trained model checkpoints and construction safety dataset are hosted separately because of their large size.



Download the required files using the links provided in the Model and Dataset section below.



Place them in the following locations:

\- Dataset: `dataset/`

\- Trained model: `models/`



The model directory structure must match the paths configured in the backend.



\## Run the Application



After installation and model setup, launch the application with:



```bash

python run.py

```



\## Model Training and Evaluation



The `model-training/` directory contains the scripts for:

\- Dataset preprocessing

\- Dataset loading

\- Model training and fine-tuning

\- Model evaluation



Run the scripts from the project root using:



```bash

python model-training/preprocess.py

python model-training/train.py

python model-training/evaluate.py

```



Check the individual scripts for any additional dataset or checkpoint arguments.



\## Dataset



The project uses a construction safety dataset containing 1,000 images:

\- 800 training images

\- 200 validation images

\- 12 object classes

\- YOLO-format annotations



Dataset download: \*\*\[Add dataset link]\*\*



\## Model



The project uses the pretrained DETR ResNet-50 architecture, fine-tuned for construction safety detection.



Model checkpoint download: \*\*\[Add model link]\*\*



\## Evaluation



The evaluation scripts calculate object detection metrics including:

\- mAP@0.5

\- mAP@0.5:0.95

\- Precision

\- Recall



Evaluation results and experimental comparisons are documented in the project report.



\## References

\- DETR: https://github.com/facebookresearch/detr

\- Hugging Face Transformers: https://huggingface.co/docs/transformers

\- PyTorch: https://pytorch.org/

\- FastAPI: https://fastapi.tiangolo.com/

\- Streamlit: https://streamlit.io/





