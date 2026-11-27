
from fastapi import FastAPI, UploadFile, File, HTTPException
from pathlib import Path
from PIL import Image
from io import BytesIO
from uuid import uuid4
import torch
import torchvision
import json

from transformers import AutoImageProcessor, DetrForObjectDetection

app = FastAPI(
    title="AI Vision",
    description="AI-Assisted Construction Safety Annotation Platform",
    version="2.0"
)

BASE_DIR = Path(__file__).resolve().parent.parent
UPLOAD_DIR = BASE_DIR / "backend" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

DETR_MODEL_DIR = BASE_DIR / "models" / "construction-detr-512-balanced" / "best_model"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLASSES = [
    "helmet",
    "gloves",
    "vest",
    "boots",
    "goggles",
    "Person",
    "no_helmet",
    "no_goggle",
    "no_gloves",
    "no_boots",
    "forklift",
    "no_vest"
]

# COCO class IDs and names for Mask R-CNN.
# COCO IDs use the original category numbering.
COCO_CLASSES = {
    1: "person",
    2: "bicycle",
    3: "car",
    4: "motorcycle",
    5: "airplane",
    6: "bus",
    7: "train",
    8: "truck",
    9: "boat",
    10: "traffic light",
    11: "fire hydrant",
    13: "stop sign",
    14: "parking meter",
    15: "bench",
    16: "bird",
    17: "cat",
    18: "dog",
    19: "horse",
    20: "sheep",
    21: "cow",
    22: "elephant",
    23: "bear",
    24: "zebra",
    25: "giraffe",
    27: "backpack",
    28: "umbrella",
    31: "handbag",
    32: "tie",
    33: "suitcase",
    34: "frisbee",
    35: "skis",
    36: "snowboard",
    37: "sports ball",
    38: "kite",
    39: "baseball bat",
    40: "baseball glove",
    41: "skateboard",
    42: "surfboard",
    43: "tennis racket",
    44: "bottle",
    46: "wine glass",
    47: "cup",
    48: "fork",
    49: "knife",
    50: "spoon",
    51: "bowl",
    52: "banana",
    53: "apple",
    54: "sandwich",
    55: "orange",
    56: "broccoli",
    57: "carrot",
    58: "hot dog",
    59: "pizza",
    60: "donut",
    61: "cake",
    62: "chair",
    63: "couch",
    64: "potted plant",
    65: "bed",
    67: "dining table",
    70: "toilet",
    72: "tv",
    73: "laptop",
    74: "mouse",
    75: "remote",
    76: "keyboard",
    77: "cell phone",
    78: "microwave",
    79: "oven",
    80: "toaster",
    81: "sink",
    82: "refrigerator",
    84: "book",
    85: "clock",
    86: "vase",
    87: "scissors",
    88: "teddy bear",
    89: "hair drier",
    90: "toothbrush"
}

# Model references
detr_processor = None
detr_model = None
mask_model = None

def load_detr():
    global detr_processor, detr_model

    if detr_model is None:
        if not DETR_MODEL_DIR.exists():
            raise RuntimeError(
                f"DETR checkpoint not found: {DETR_MODEL_DIR}"
            )

        detr_processor = AutoImageProcessor.from_pretrained(
            str(DETR_MODEL_DIR),
            local_files_only=True
        )

        detr_model = DetrForObjectDetection.from_pretrained(
            str(DETR_MODEL_DIR),
            local_files_only=True
        ).to(DEVICE)

        detr_model.eval()

    return detr_processor, detr_model


def load_mask_model():
    global mask_model

    if mask_model is None:
        weights = torchvision.models.detection.MaskRCNN_ResNet50_FPN_Weights.DEFAULT

        mask_model = torchvision.models.detection.maskrcnn_resnet50_fpn(
            weights=weights
        )

        mask_model.to(DEVICE)
        mask_model.eval()

    return mask_model


@app.get("/")
def root():
    return {
        "message": "AI Vision API running",
        "device": str(DEVICE),
        "available_modes": [
            "bounding_boxes",
            "instance_segmentation"
        ]
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "device": str(DEVICE),
        "detr_loaded": detr_model is not None,
        "segmentation_loaded": mask_model is not None
    }


@app.post("/upload")
async def upload_image(file: UploadFile = File(...)):
    allowed_types = [
        "image/jpeg",
        "image/png",
        "image/webp"
    ]

    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail="Only JPG, PNG and WEBP images are allowed."
        )

    contents = await file.read()

    if len(contents) > 10 * 1024 * 1024:
        raise HTTPException(
            status_code=400,
            detail="Maximum image size is 10 MB."
        )

    try:
        image = Image.open(BytesIO(contents)).convert("RGB")
    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Invalid image file."
        )

    filename = f"{uuid4().hex}.jpg"
    image.save(UPLOAD_DIR / filename, quality=95)

    return {
        "filename": filename,
        "width": image.width,
        "height": image.height
    }


def get_image(filename):
    path = UPLOAD_DIR / filename

    if not path.exists() or path.parent != UPLOAD_DIR:
        raise HTTPException(
            status_code=404,
            detail="Image not found."
        )

    try:
        return Image.open(path).convert("RGB")
    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Could not read uploaded image."
        )


@app.post("/predict/{filename}")
def predict(
    filename: str,
    confidence: float = 0.5
):
    if not 0 <= confidence <= 1:
        raise HTTPException(
            status_code=400,
            detail="Confidence must be between 0 and 1."
        )

    image = get_image(filename)

    try:
        processor, model = load_detr()

        inputs = processor(
            images=image,
            return_tensors="pt"
        )

        inputs = {
            key: value.to(DEVICE)
            for key, value in inputs.items()
        }

        with torch.no_grad():
            outputs = model(**inputs)

        target_sizes = torch.tensor(
            [[image.height, image.width]],
            device=DEVICE
        )

        results = processor.post_process_object_detection(
            outputs,
            target_sizes=target_sizes,
            threshold=confidence
        )[0]

        detections = []

        for score, label, box in zip(
            results["scores"],
            results["labels"],
            results["boxes"]
        ):
            class_id = int(label.item())

            if class_id >= len(CLASSES):
                continue

            x1, y1, x2, y2 = box.tolist()

            detections.append({
                "class_id": class_id,
                "class_name": CLASSES[class_id],
                "confidence": round(float(score.item()), 4),
                "box": {
                    "x_min": round(x1, 2),
                    "y_min": round(y1, 2),
                    "x_max": round(x2, 2),
                    "y_max": round(y2, 2)
                }
            })

        return {
            "mode": "bounding_boxes",
            "filename": filename,
            "image_width": image.width,
            "image_height": image.height,
            "count": len(detections),
            "detections": detections
        }

    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"DETR prediction failed: {str(error)}"
        )


@app.post("/segment/{filename}")
def segment(
    filename: str,
    confidence: float = 0.7,
    mask_threshold: float = 0.5
):
    if not 0 <= confidence <= 1:
        raise HTTPException(
            status_code=400,
            detail="Confidence must be between 0 and 1."
        )

    if not 0 <= mask_threshold <= 1:
        raise HTTPException(
            status_code=400,
            detail="Mask threshold must be between 0 and 1."
        )

    image = get_image(filename)

    try:
        model = load_mask_model()

        import torchvision.transforms.functional as TF

        tensor_image = TF.to_tensor(image).to(DEVICE)

        with torch.no_grad():
            outputs = model([tensor_image])[0]

        detections = []

        for i in range(len(outputs["scores"])):
            score = float(outputs["scores"][i].item())

            if score < confidence:
                continue

            class_id = int(outputs["labels"][i].item())

            mask = outputs["masks"][i, 0].detach().cpu()

            binary_mask = (mask >= mask_threshold).to(torch.uint8)

            ys, xs = torch.where(binary_mask > 0)

            if len(xs) == 0 or len(ys) == 0:
                continue

            x_min = int(xs.min().item())
            x_max = int(xs.max().item())
            y_min = int(ys.min().item())
            y_max = int(ys.max().item())

            coco_name = COCO_CLASSES.get(
                class_id,
                f"coco_class_{class_id}"
            )

            # Mask R-CNN COCO labels do not map to the
            # 12-class construction PPE dataset.
            if coco_name == "person":
                class_name = "Person"
                project_class_id = 5
            else:
                class_name = coco_name
                project_class_id = None

            # Encode the mask as a compact row-wise list
            # of polygon coordinates.
            contours = []

            import cv2
            import numpy as np

            mask_array = binary_mask.numpy()

            found_contours, _ = cv2.findContours(
                mask_array,
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE
            )

            for contour in found_contours:
                if len(contour) < 3:
                    continue

                polygon = contour.reshape(-1, 2).tolist()

                if len(polygon) >= 3:
                    contours.append(polygon)

            detections.append({
                "class_id": project_class_id,
                "class_name": class_name,
                "coco_class_id": class_id,
                "confidence": round(score, 4),
                "box": {
                    "x_min": x_min,
                    "y_min": y_min,
                    "x_max": x_max,
                    "y_max": y_max
                },
                "mask": {
                    "width": image.width,
                    "height": image.height,
                    "polygons": contours
                }
            })

        return {
            "mode": "instance_segmentation",
            "filename": filename,
            "image_width": image.width,
            "image_height": image.height,
            "count": len(detections),
            "detections": detections,
            "model": "Mask R-CNN ResNet50 FPN COCO"
        }

    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Segmentation failed: {str(error)}"
        )
