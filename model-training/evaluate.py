
import csv
import json
from pathlib import Path

import numpy as np
import torch

from PIL import Image, ImageDraw, ImageFont
from transformers import AutoImageProcessor, DetrForObjectDetection


# ============================================================
# CONFIGURATION
# ============================================================

ROOT_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = ROOT_DIR / "dataset" / "construction-ppe"

IMAGE_DIR = DATASET_DIR / "images" / "val"
LABEL_DIR = DATASET_DIR / "labels" / "val"

MODEL_DIR = (
    ROOT_DIR
    / "models"
    / "construction-detr-512-balanced"
    / "best_model"
)

OUTPUT_DIR = ROOT_DIR / "model-training" / "evaluation_results"
PREDICTION_DIR = OUTPUT_DIR / "predictions"

CONFIDENCE_THRESHOLD = 0.50
NUMBER_OF_VISUALIZATIONS = 30

IOU_THRESHOLDS = np.arange(0.50, 0.96, 0.05)

CLASS_NAMES = {
    0: "helmet",
    1: "gloves",
    2: "vest",
    3: "boots",
    4: "goggles",
    5: "Person",
    6: "no_helmet",
    7: "no_goggle",
    8: "no_gloves",
    9: "no_boots",
    10: "forklift",
    11: "no_vest"
}

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

SUPPORTED_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".webp"
}


# ============================================================
# CHECK DATASET AND MODEL PATHS
# ============================================================

def check_paths():

    if not MODEL_DIR.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {MODEL_DIR}"
        )

    if not IMAGE_DIR.exists():
        raise FileNotFoundError(
            f"Validation image directory not found: {IMAGE_DIR}"
        )

    if not LABEL_DIR.exists():
        raise FileNotFoundError(
            f"Validation label directory not found: {LABEL_DIR}"
        )

    image_paths = sorted(
        path for path in IMAGE_DIR.iterdir()
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    if not image_paths:
        raise RuntimeError("No validation images found.")

    missing_labels = [
        path.name
        for path in image_paths
        if not (LABEL_DIR / f"{path.stem}.txt").exists()
    ]

    if missing_labels:
        raise RuntimeError(
            f"Missing labels for {len(missing_labels)} images. "
            f"First missing image: {missing_labels[0]}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PREDICTION_DIR.mkdir(parents=True, exist_ok=True)

    return image_paths


# ============================================================
# LOAD TRAINED MODEL
# ============================================================

def load_model():

    print("\nLoading trained DETR model...")

    processor = AutoImageProcessor.from_pretrained(
        str(MODEL_DIR),
        local_files_only=True
    )

    model = DetrForObjectDetection.from_pretrained(
        str(MODEL_DIR),
        local_files_only=True
    )

    model.to(DEVICE)
    model.eval()

    print(f"Model loaded successfully on {DEVICE}")

    return processor, model


# ============================================================
# LOAD GROUND TRUTH LABELS
# YOLO FORMAT: class x_center y_center width height
# ============================================================

def load_ground_truth(label_path, image_width, image_height):

    boxes_by_class = {
        class_id: []
        for class_id in CLASS_NAMES
    }

    with open(label_path, "r", encoding="utf-8") as file:

        for line_number, line in enumerate(file, start=1):

            line = line.strip()

            if not line:
                continue

            values = line.split()

            if len(values) != 5:
                raise ValueError(
                    f"Invalid annotation in {label_path}, "
                    f"line {line_number}"
                )

            class_id = int(float(values[0]))

            if class_id not in CLASS_NAMES:
                raise ValueError(
                    f"Unknown class ID {class_id} in {label_path}"
                )

            x_center, y_center, width, height = map(
                float, values[1:]
            )

            x_center *= image_width
            y_center *= image_height
            width *= image_width
            height *= image_height

            x1 = max(0.0, x_center - width / 2)
            y1 = max(0.0, y_center - height / 2)

            x2 = min(float(image_width), x_center + width / 2)
            y2 = min(float(image_height), y_center + height / 2)

            if x2 <= x1 or y2 <= y1:
                continue

            boxes_by_class[class_id].append(
                [x1, y1, x2, y2]
            )

    return boxes_by_class


# ============================================================
# INTERSECTION OVER UNION
# ============================================================

def calculate_iou(box1, box2):

    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])

    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = (
        max(0.0, x2 - x1)
        * max(0.0, y2 - y1)
    )

    area1 = (
        max(0.0, box1[2] - box1[0])
        * max(0.0, box1[3] - box1[1])
    )

    area2 = (
        max(0.0, box2[2] - box2[0])
        * max(0.0, box2[3] - box2[1])
    )

    union = area1 + area2 - intersection

    if union <= 0:
        return 0.0

    return intersection / union


# ============================================================
# MATCH PREDICTIONS TO GROUND TRUTH
# CLASS-SPECIFIC MATCHING
# ============================================================

def match_detections(
    detections,
    ground_truth_by_image,
    confidence_threshold=0.0,
    iou_threshold=0.50
):

    total_ground_truth = sum(
        len(boxes)
        for boxes in ground_truth_by_image.values()
    )

    matched = {
        image_id: set()
        for image_id in ground_truth_by_image
    }

    sorted_detections = sorted(
        [
            detection for detection in detections
            if detection["score"] >= confidence_threshold
        ],
        key=lambda item: item["score"],
        reverse=True
    )

    true_positives = 0
    false_positives = 0

    for detection in sorted_detections:

        image_id = detection["image_id"]
        predicted_box = detection["box"]

        gt_boxes = ground_truth_by_image.get(
            image_id, []
        )

        best_iou = 0.0
        best_index = -1

        for index, gt_box in enumerate(gt_boxes):

            if index in matched[image_id]:
                continue

            iou = calculate_iou(
                predicted_box,
                gt_box
            )

            if iou > best_iou:
                best_iou = iou
                best_index = index

        if (
            best_index >= 0
            and best_iou >= iou_threshold
        ):

            true_positives += 1
            matched[image_id].add(best_index)

        else:

            false_positives += 1

    false_negatives = total_ground_truth - true_positives

    precision = (
        true_positives / (true_positives + false_positives)
        if true_positives + false_positives > 0
        else 0.0
    )

    recall = (
        true_positives / total_ground_truth
        if total_ground_truth > 0
        else 0.0
    )

    return {
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "precision": precision,
        "recall": recall,
        "total_detections": len(sorted_detections)
    }


# ============================================================
# AVERAGE PRECISION - 101 POINT INTERPOLATION
# ============================================================

def calculate_average_precision(
    detections,
    ground_truth_by_image,
    iou_threshold
):

    total_ground_truth = sum(
        len(boxes)
        for boxes in ground_truth_by_image.values()
    )

    if total_ground_truth == 0:
        return None

    if not detections:
        return 0.0

    sorted_detections = sorted(
        detections,
        key=lambda item: item["score"],
        reverse=True
    )

    matched = {
        image_id: set()
        for image_id in ground_truth_by_image
    }

    tp_list = []
    fp_list = []

    for detection in sorted_detections:

        image_id = detection["image_id"]
        predicted_box = detection["box"]

        gt_boxes = ground_truth_by_image.get(
            image_id, []
        )

        best_iou = 0.0
        best_index = -1

        for index, gt_box in enumerate(gt_boxes):

            if index in matched[image_id]:
                continue

            iou = calculate_iou(
                predicted_box,
                gt_box
            )

            if iou > best_iou:
                best_iou = iou
                best_index = index

        if (
            best_index >= 0
            and best_iou >= iou_threshold
        ):

            tp_list.append(1)
            fp_list.append(0)

            matched[image_id].add(best_index)

        else:

            tp_list.append(0)
            fp_list.append(1)

    tp = np.cumsum(tp_list)
    fp = np.cumsum(fp_list)

    recalls = tp / total_ground_truth

    precisions = tp / np.maximum(
        tp + fp, 1e-10
    )

    recall_points = np.linspace(0.0, 1.0, 101)

    interpolated_precisions = []

    for recall_point in recall_points:

        valid = precisions[recalls >= recall_point]

        interpolated_precisions.append(
            float(np.max(valid)) if len(valid) else 0.0
        )

    return float(np.mean(interpolated_precisions))


# ============================================================
# PRECISION AND RECALL
# ============================================================

def calculate_precision_recall(
    detections,
    ground_truth_by_image,
    confidence_threshold
):

    return match_detections(
        detections,
        ground_truth_by_image,
        confidence_threshold=confidence_threshold,
        iou_threshold=0.50
    )


# ============================================================
# SAVE VISUAL PREDICTIONS
# ============================================================

def save_visualization(
    image,
    detections,
    output_path
):

    image = image.copy()
    draw = ImageDraw.Draw(image)

    try:
        font = ImageFont.truetype("arial.ttf", 16)
    except OSError:
        font = ImageFont.load_default()

    for detection in detections:

        if detection["score"] < CONFIDENCE_THRESHOLD:
            continue

        x1, y1, x2, y2 = detection["box"]

        class_id = detection["class_id"]
        class_name = CLASS_NAMES[class_id]

        score = detection["score"]

        color = (
            (255, 60, 60)
            if class_id >= 6
            else (40, 220, 80)
        )

        draw.rectangle(
            [x1, y1, x2, y2],
            outline=color,
            width=3
        )

        text = f"{class_name}: {score:.2f}"

        text_y = max(0, y1 - 22)

        text_box = draw.textbbox(
            (x1, text_y),
            text,
            font=font
        )

        draw.rectangle(
            text_box,
            fill=color
        )

        draw.text(
            (x1, text_y),
            text,
            fill="black",
            font=font
        )

    image.save(output_path, quality=95)


# ============================================================
# MAIN EVALUATION
# ============================================================

def evaluate():

    print("\n" + "=" * 70)
    print("AI VISION - MODEL EVALUATION")
    print("=" * 70)

    print(f"Device: {DEVICE}")
    print(f"Confidence threshold: {CONFIDENCE_THRESHOLD}")
    print(f"Checkpoint: {MODEL_DIR}")

    image_paths = check_paths()

    print(f"\nValidation images: {len(image_paths)}")

    processor, model = load_model()

    ground_truth = {
        class_id: {}
        for class_id in CLASS_NAMES
    }

    predictions = {
        class_id: []
        for class_id in CLASS_NAMES
    }

    total_gt = 0
    total_predictions = 0

    print("\nStarting inference...\n")

    # --------------------------------------------------------
    # INFERENCE
    # --------------------------------------------------------

    for image_index, image_path in enumerate(image_paths):

        image_id = image_index

        image = Image.open(
            image_path
        ).convert("RGB")

        image_width, image_height = image.size

        label_path = LABEL_DIR / f"{image_path.stem}.txt"

        gt_by_class = load_ground_truth(
            label_path,
            image_width,
            image_height
        )

        for class_id in CLASS_NAMES:

            boxes = gt_by_class[class_id]

            ground_truth[class_id][image_id] = boxes

            total_gt += len(boxes)

        inputs = processor(
            images=image,
            return_tensors="pt"
        )

        inputs = {
            key: value.to(DEVICE)
            for key, value in inputs.items()
        }

        with torch.inference_mode():

            outputs = model(**inputs)

        target_sizes = torch.tensor(
            [[image_height, image_width]]
        )

        results = processor.post_process_object_detection(
            outputs,
            threshold=0.001,
            target_sizes=target_sizes
        )[0]

        current_image_predictions = []

        for score, label, box in zip(
            results["scores"],
            results["labels"],
            results["boxes"]
        ):

            class_id = int(label.item())

            if class_id not in CLASS_NAMES:
                continue

            confidence = float(score.item())

            x1, y1, x2, y2 = [
                float(value)
                for value in box.tolist()
            ]

            x1 = max(0.0, min(x1, image_width))
            y1 = max(0.0, min(y1, image_height))

            x2 = max(0.0, min(x2, image_width))
            y2 = max(0.0, min(y2, image_height))

            if x2 <= x1 or y2 <= y1:
                continue

            prediction = {
                "image_id": image_id,
                "class_id": class_id,
                "score": confidence,
                "box": [x1, y1, x2, y2]
            }

            predictions[class_id].append(prediction)
            current_image_predictions.append(prediction)

            total_predictions += 1

        # Save selected visual examples
        if image_index < NUMBER_OF_VISUALIZATIONS:

            output_path = (
                PREDICTION_DIR
                / f"prediction_{image_index + 1:03d}_{image_path.stem}.jpg"
            )

            save_visualization(
                image,
                current_image_predictions,
                output_path
            )

        if (
            (image_index + 1) % 10 == 0
            or image_index + 1 == len(image_paths)
        ):

            print(
                f"Processed {image_index + 1}/"
                f"{len(image_paths)} images"
            )

    # --------------------------------------------------------
    # PER-CLASS METRICS
    # --------------------------------------------------------

    print("\nCalculating metrics...")

    class_results = []

    total_tp = 0
    total_fp = 0
    total_fn = 0

    for class_id, class_name in CLASS_NAMES.items():

        class_detections = predictions[class_id]
        class_gt = ground_truth[class_id]

        gt_count = sum(
            len(boxes)
            for boxes in class_gt.values()
        )

        ap50 = calculate_average_precision(
            class_detections,
            class_gt,
            0.50
        )

        ap_values = []

        for threshold in IOU_THRESHOLDS:

            ap = calculate_average_precision(
                class_detections,
                class_gt,
                float(threshold)
            )

            if ap is not None:
                ap_values.append(ap)

        ap5095 = (
            float(np.mean(ap_values))
            if ap_values
            else None
        )

        pr = calculate_precision_recall(
            class_detections,
            class_gt,
            CONFIDENCE_THRESHOLD
        )

        total_tp += pr["true_positives"]
        total_fp += pr["false_positives"]
        total_fn += pr["false_negatives"]

        class_results.append({
            "class_id": class_id,
            "class_name": class_name,
            "ground_truth_objects": gt_count,
            "predictions": len(class_detections),
            "AP50": ap50,
            "AP50_95": ap5095,
            "precision": pr["precision"],
            "recall": pr["recall"],
            "true_positives": pr["true_positives"],
            "false_positives": pr["false_positives"],
            "false_negatives": pr["false_negatives"]
        })

    # --------------------------------------------------------
    # OVERALL METRICS
    # --------------------------------------------------------

    valid_ap50 = [
        result["AP50"]
        for result in class_results
        if result["AP50"] is not None
    ]

    valid_ap5095 = [
        result["AP50_95"]
        for result in class_results
        if result["AP50_95"] is not None
    ]

    map50 = (
        float(np.mean(valid_ap50))
        if valid_ap50
        else 0.0
    )

    map5095 = (
        float(np.mean(valid_ap5095))
        if valid_ap5095
        else 0.0
    )

    # Correct micro-averaged precision and recall.
    # TP, FP and FN have already been matched class by class.

    overall_precision = (
        total_tp / (total_tp + total_fp)
        if total_tp + total_fp > 0
        else 0.0
    )

    overall_recall = (
        total_tp / (total_tp + total_fn)
        if total_tp + total_fn > 0
        else 0.0
    )

    # --------------------------------------------------------
    # PRINT RESULTS
    # --------------------------------------------------------

    print("\n" + "=" * 85)
    print("PER-CLASS EVALUATION RESULTS")
    print("=" * 85)

    print(
        f"{'Class':<15}"
        f"{'GT':>7}"
        f"{'Pred':>7}"
        f"{'AP50':>10}"
        f"{'AP50:95':>11}"
        f"{'Precision':>12}"
        f"{'Recall':>10}"
    )

    print("-" * 85)

    for result in class_results:

        ap50_text = (
            f"{result['AP50'] * 100:.2f}%"
            if result["AP50"] is not None
            else "N/A"
        )

        ap5095_text = (
            f"{result['AP50_95'] * 100:.2f}%"
            if result["AP50_95"] is not None
            else "N/A"
        )

        print(
            f"{result['class_name']:<15}"
            f"{result['ground_truth_objects']:>7}"
            f"{result['predictions']:>7}"
            f"{ap50_text:>10}"
            f"{ap5095_text:>11}"
            f"{result['precision'] * 100:>11.2f}%"
            f"{result['recall'] * 100:>9.2f}%"
        )

    print("\n" + "=" * 70)
    print("OVERALL EVALUATION RESULTS")
    print("=" * 70)

    print(f"Validation images: {len(image_paths)}")
    print(f"Ground truth objects: {total_gt}")
    print(f"Raw model predictions: {total_predictions}")

    print(f"\nmAP@0.5:       {map50 * 100:.2f}%")
    print(f"mAP@0.5:0.95:  {map5095 * 100:.2f}%")

    print(f"\nPrecision:     {overall_precision * 100:.2f}%")
    print(f"Recall:        {overall_recall * 100:.2f}%")

    print(f"\nTrue positives:  {total_tp}")
    print(f"False positives: {total_fp}")
    print(f"False negatives: {total_fn}")

    # --------------------------------------------------------
    # SAVE CSV
    # --------------------------------------------------------

    csv_path = OUTPUT_DIR / "evaluation_metrics.csv"

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(class_results[0].keys())
        )

        writer.writeheader()
        writer.writerows(class_results)

    # --------------------------------------------------------
    # SAVE JSON
    # --------------------------------------------------------

    json_path = OUTPUT_DIR / "evaluation_summary.json"

    summary = {
        "evaluation_type": "Validation-set evaluation",
        "model_checkpoint": str(MODEL_DIR),
        "validation_image_count": len(image_paths),
        "class_count": len(CLASS_NAMES),
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "ground_truth_objects": total_gt,
        "raw_predictions": total_predictions,
        "mAP50": map50,
        "mAP50_95": map5095,
        "precision": overall_precision,
        "recall": overall_recall,
        "true_positives": total_tp,
        "false_positives": total_fp,
        "false_negatives": total_fn,
        "per_class_results": class_results
    }

    with open(
        json_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(summary, file, indent=4)

    # --------------------------------------------------------
    # COMPLETION
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("EVALUATION COMPLETED")
    print("=" * 70)

    print(f"CSV report: {csv_path}")
    print(f"JSON report: {json_path}")
    print(f"Prediction images: {PREDICTION_DIR}")

    print("\nNo model training was performed.")
    print("The saved checkpoint was not modified.")
    print("No separate test dataset was loaded.")


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    try:
        evaluate()

    except Exception as error:

        print("\nEVALUATION FAILED")
        print("-" * 70)
        print(error)

        raise
