
import os
import csv
import json
import math
import random
import time
from pathlib import Path
from collections import Counter, defaultdict
from contextlib import nullcontext

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from PIL import Image, ImageEnhance, ImageOps

from transformers import (
    AutoImageProcessor,
    DetrForObjectDetection
)


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

DATASET = ROOT / "dataset" / "construction-ppe"

TRAIN_IMAGES = DATASET / "images" / "train"
TRAIN_LABELS = DATASET / "labels" / "train"

# IMPORTANT:
# The separate 200-image test folder is NEVER accessed.

SOURCE_MODEL = (
    ROOT / "models" /
    "construction-detr-balanced" /
    "best_model"
)

OUTPUT = ROOT / "models" / "construction-detr-512-balanced"
BEST_MODEL = OUTPUT / "best_model"

IMAGE_SIZE = 512
BATCH_SIZE = 1
NUM_WORKERS = 0

EPOCHS = 20
VALIDATION_RATIO = 0.10
SEED = 42

HEAD_LR = 3e-6
BACKBONE_LR = 3e-7

WEIGHT_DECAY = 1e-4
MAX_GRAD_NORM = 0.1

IOU_THRESHOLD = 0.50
CONFIDENCE_THRESHOLD = 0.001

EARLY_STOPPING_PATIENCE = 6

USE_AMP = True
HORIZONTAL_FLIP_PROBABILITY = 0.5

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

CLASS_NAMES = [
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

NUM_CLASSES = len(CLASS_NAMES)

ID_TO_LABEL = {
    i: name for i, name in enumerate(CLASS_NAMES)
}

LABEL_TO_ID = {
    name: i for i, name in enumerate(CLASS_NAMES)
}


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = True


set_seed(SEED)


# ============================================================
# DIRECTORIES AND GPU
# ============================================================

OUTPUT.mkdir(parents=True, exist_ok=True)

if not SOURCE_MODEL.exists():
    raise FileNotFoundError(
        f"Starting checkpoint not found:\n{SOURCE_MODEL}"
    )

if not TRAIN_IMAGES.exists():
    raise FileNotFoundError(TRAIN_IMAGES)

if not TRAIN_LABELS.exists():
    raise FileNotFoundError(TRAIN_LABELS)

print("=" * 70)
print("CONSTRUCTION PPE DETR - 512PX BALANCED FINE-TUNING")
print("=" * 70)

print("Device:", DEVICE)

if torch.cuda.is_available():

    print("GPU:", torch.cuda.get_device_name(0))

    torch.cuda.empty_cache()

print("Source checkpoint:", SOURCE_MODEL)
print("Output directory:", OUTPUT)
print("Image resolution:", IMAGE_SIZE)
print("Batch size:", BATCH_SIZE)
print("Epochs:", EPOCHS)
print("Mixed precision:", USE_AMP)

print("\nTest dataset will NOT be loaded or accessed.")


# ============================================================
# IMAGE PROCESSOR
# ============================================================

processor = AutoImageProcessor.from_pretrained(
    str(SOURCE_MODEL),
    local_files_only=True
)

processor.size = {
    "shortest_edge": IMAGE_SIZE,
    "longest_edge": IMAGE_SIZE
}

processor.do_resize = True
processor.do_pad = False


# ============================================================
# DATASET UTILITIES
# ============================================================

def get_image_files():

    extensions = ["*.jpg", "*.jpeg", "*.png", "*.bmp"]

    files = []

    for extension in extensions:
        files.extend(TRAIN_IMAGES.glob(extension))

    return sorted(files)


def read_annotations(label_path):

    annotations = []

    if not label_path.exists():
        raise FileNotFoundError(label_path)

    with open(label_path, "r", encoding="utf-8") as file:

        for line_number, line in enumerate(file, start=1):

            parts = line.strip().split()

            if not parts:
                continue

            if len(parts) != 5:
                raise ValueError(
                    f"Invalid annotation format: "
                    f"{label_path}, line {line_number}"
                )

            class_id = int(float(parts[0]))

            cx, cy, width, height = map(
                float, parts[1:]
            )

            if not 0 <= class_id < NUM_CLASSES:
                raise ValueError(
                    f"Invalid class ID in {label_path}"
                )

            values = [cx, cy, width, height]

            if not all(math.isfinite(v) for v in values):
                raise ValueError(
                    f"Non-finite box in {label_path}"
                )

            if width <= 0 or height <= 0:
                raise ValueError(
                    f"Invalid box dimensions in {label_path}"
                )

            # Convert to corner coordinates and clip.
            x1 = max(0.0, cx - width / 2)
            y1 = max(0.0, cy - height / 2)

            x2 = min(1.0, cx + width / 2)
            y2 = min(1.0, cy + height / 2)

            # Remove boxes that become degenerate.
            if x2 <= x1 or y2 <= y1:
                continue

            new_cx = (x1 + x2) / 2
            new_cy = (y1 + y2) / 2

            new_width = x2 - x1
            new_height = y2 - y1

            annotations.append({
                "class_id": class_id,
                "cx": new_cx,
                "cy": new_cy,
                "width": new_width,
                "height": new_height
            })

    return annotations


# ============================================================
# DATASET
# ============================================================

class ConstructionDataset(Dataset):

    def __init__(
        self,
        image_paths,
        processor,
        augment=False
    ):

        self.image_paths = list(image_paths)
        self.processor = processor
        self.augment = augment

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):

        image_path = self.image_paths[index]

        label_path = (
            TRAIN_LABELS /
            (image_path.stem + ".txt")
        )

        image = Image.open(image_path).convert("RGB")

        image_width, image_height = image.size

        annotations = read_annotations(label_path)

        # Horizontal flip augmentation.
        if (
            self.augment
            and random.random() < HORIZONTAL_FLIP_PROBABILITY
        ):

            image = ImageOps.mirror(image)

            for annotation in annotations:

                annotation["cx"] = (
                    1.0 - annotation["cx"]
                )

        # Build COCO-style annotations for DETR processor.
        coco_annotations = []

        for annotation_index, annotation in enumerate(annotations):

            x = annotation["cx"] - annotation["width"] / 2
            y = annotation["cy"] - annotation["height"] / 2

            width = annotation["width"]
            height = annotation["height"]

            coco_annotations.append({

                "id": annotation_index,

                "image_id": index,

                "category_id": annotation["class_id"],

                "iscrowd": 0,

                "area": (
                    width * image_width *
                    height * image_height
                ),

                "bbox": [
                    x * image_width,
                    y * image_height,
                    width * image_width,
                    height * image_height
                ]
            })

        coco_target = {
            "image_id": index,
            "annotations": coco_annotations
        }

        encoded = self.processor(
            images=image,
            annotations=coco_target,
            return_tensors="pt"
        )

        pixel_values = encoded["pixel_values"].squeeze(0)

        pixel_mask = encoded.get("pixel_mask")

        if pixel_mask is not None:
            pixel_mask = pixel_mask.squeeze(0)

        target = encoded["labels"][0]

        return {
            "pixel_values": pixel_values,
            "pixel_mask": pixel_mask,
            "labels": target
        }


def collate_fn(batch):

    pixel_values = torch.stack([
        item["pixel_values"] for item in batch
    ])

    pixel_masks = [
        item["pixel_mask"] for item in batch
    ]

    if all(mask is not None for mask in pixel_masks):
        pixel_mask = torch.stack(pixel_masks)
    else:
        pixel_mask = None

    labels = [
        item["labels"] for item in batch
    ]

    return {
        "pixel_values": pixel_values,
        "pixel_mask": pixel_mask,
        "labels": labels
    }


# ============================================================
# LOAD AND SPLIT DATA
# ============================================================

image_files = get_image_files()

if len(image_files) < 20:
    raise RuntimeError("Not enough training images.")

print("\nTotal training-folder images:", len(image_files))

generator = torch.Generator().manual_seed(SEED)

indices = torch.randperm(
    len(image_files),
    generator=generator
).tolist()

validation_count = max(
    1,
    int(len(image_files) * VALIDATION_RATIO)
)

validation_indices = indices[:validation_count]
training_indices = indices[validation_count:]

train_paths = [
    image_files[i] for i in training_indices
]

validation_paths = [
    image_files[i] for i in validation_indices
]

print("Training images:", len(train_paths))
print("Validation images:", len(validation_paths))
print("Separate test images: NOT ACCESSED")


# ============================================================
# CLASS-AWARE IMAGE SAMPLING
# ============================================================

print("\nCalculating image-level class frequencies...")

class_image_counts = Counter()
image_classes = []

for image_path in train_paths:

    label_path = (
        TRAIN_LABELS /
        (image_path.stem + ".txt")
    )

    annotations = read_annotations(label_path)

    classes_present = set(
        annotation["class_id"]
        for annotation in annotations
    )

    image_classes.append(classes_present)

    for class_id in classes_present:
        class_image_counts[class_id] += 1


print("\nTraining image frequency:")

for class_id, class_name in enumerate(CLASS_NAMES):

    print(
        f"{class_name:<15}: "
        f"{class_image_counts[class_id]} images"
    )


# Give images containing rarer classes higher probability.
# The inverse square root prevents excessive oversampling.

sample_weights = []

for classes_present in image_classes:

    if not classes_present:
        sample_weights.append(1.0)
        continue

    weights = [
        1.0 / math.sqrt(
            max(1, class_image_counts[class_id])
        )
        for class_id in classes_present
    ]

    sample_weights.append(
        sum(weights) / len(weights)
    )


sample_weights = torch.DoubleTensor(sample_weights)

sampler_generator = torch.Generator().manual_seed(SEED)

sampler = WeightedRandomSampler(
    weights=sample_weights,
    num_samples=len(train_paths),
    replacement=True,
    generator=sampler_generator
)


# ============================================================
# DATA LOADERS
# ============================================================

train_dataset = ConstructionDataset(
    train_paths,
    processor,
    augment=True
)

validation_dataset = ConstructionDataset(
    validation_paths,
    processor,
    augment=False
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    sampler=sampler,
    num_workers=NUM_WORKERS,
    collate_fn=collate_fn,
    pin_memory=torch.cuda.is_available()
)

validation_loader = DataLoader(
    validation_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    collate_fn=collate_fn,
    pin_memory=torch.cuda.is_available()
)


# ============================================================
# LOAD DETR
# ============================================================

print("\nLoading existing DETR checkpoint...")

model = DetrForObjectDetection.from_pretrained(
    str(SOURCE_MODEL),
    local_files_only=True
)

model.config.id2label = ID_TO_LABEL
model.config.label2id = LABEL_TO_ID
model.config.num_labels = NUM_CLASSES

model.to(DEVICE)


# ============================================================
# FREEZE / UNFREEZE
# ============================================================

for parameter in model.parameters():
    parameter.requires_grad = False


# Train the detection transformer and prediction heads.
for name, parameter in model.named_parameters():

    if "backbone" not in name:
        parameter.requires_grad = True

    elif ".layer3." in name or ".layer4." in name:
        parameter.requires_grad = True


trainable_parameters = [
    parameter
    for parameter in model.parameters()
    if parameter.requires_grad
]

total_parameters = sum(
    parameter.numel()
    for parameter in model.parameters()
)

trainable_count = sum(
    parameter.numel()
    for parameter in trainable_parameters
)

print("\nModel parameters:")
print(f"Total: {total_parameters:,}")
print(f"Trainable: {trainable_count:,}")
print(
    f"Frozen: {total_parameters - trainable_count:,}"
)


# ============================================================
# OPTIMIZER
# ============================================================

backbone_parameters = []
head_parameters = []

for name, parameter in model.named_parameters():

    if not parameter.requires_grad:
        continue

    if "backbone" in name:
        backbone_parameters.append(parameter)
    else:
        head_parameters.append(parameter)


optimizer = torch.optim.AdamW(
    [
        {
            "params": head_parameters,
            "lr": HEAD_LR
        },
        {
            "params": backbone_parameters,
            "lr": BACKBONE_LR
        }
    ],
    weight_decay=WEIGHT_DECAY
)


scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=2,
    min_lr=1e-8
)


amp_enabled = (
    USE_AMP and DEVICE.type == "cuda"
)

scaler = torch.amp.GradScaler(
    "cuda",
    enabled=amp_enabled
)


def autocast_context():

    if amp_enabled:
        return torch.autocast(
            device_type="cuda",
            dtype=torch.float16
        )

    return nullcontext()


# ============================================================
# BOX UTILITIES
# ============================================================

def cxcywh_to_xyxy(boxes):

    cx = boxes[:, 0]
    cy = boxes[:, 1]

    width = boxes[:, 2]
    height = boxes[:, 3]

    x1 = cx - width / 2
    y1 = cy - height / 2

    x2 = cx + width / 2
    y2 = cy + height / 2

    return torch.stack(
        [x1, y1, x2, y2],
        dim=1
    )


def calculate_iou(box1, box2):

    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])

    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)

    area1 = (
        max(0, box1[2] - box1[0]) *
        max(0, box1[3] - box1[1])
    )

    area2 = (
        max(0, box2[2] - box2[0]) *
        max(0, box2[3] - box2[1])
    )

    union = area1 + area2 - intersection

    if union <= 0:
        return 0.0

    return intersection / union


# ============================================================
# AP CALCULATION
# ============================================================

def calculate_ap(predictions, ground_truth_count):

    if ground_truth_count == 0:
        return None

    if not predictions:
        return 0.0

    predictions = sorted(
        predictions,
        key=lambda x: x["score"],
        reverse=True
    )

    true_positives = []
    false_positives = []

    matched = defaultdict(set)

    for prediction in predictions:

        image_id = prediction["image_id"]
        predicted_box = prediction["box"]

        gt_boxes = prediction["ground_truth"]

        best_iou = 0.0
        best_index = -1

        for gt_index, gt_box in enumerate(gt_boxes):

            if gt_index in matched[image_id]:
                continue

            iou = calculate_iou(
                predicted_box,
                gt_box
            )

            if iou > best_iou:
                best_iou = iou
                best_index = gt_index

        if (
            best_index >= 0
            and best_iou >= IOU_THRESHOLD
        ):

            true_positives.append(1)
            false_positives.append(0)

            matched[image_id].add(best_index)

        else:

            true_positives.append(0)
            false_positives.append(1)

    tp = np.cumsum(true_positives)
    fp = np.cumsum(false_positives)

    recalls = tp / max(ground_truth_count, 1)

    precisions = tp / np.maximum(tp + fp, 1e-10)

    interpolated_precisions = []

    for recall_level in np.linspace(0, 1, 101):

        valid = precisions[recalls >= recall_level]

        if len(valid):
            interpolated_precisions.append(
                np.max(valid)
            )
        else:
            interpolated_precisions.append(0.0)

    return float(np.mean(interpolated_precisions))


# ============================================================
# VALIDATION
# ============================================================

@torch.inference_mode()
def evaluate(loader, description="Validation"):

    model.eval()

    total_loss = 0.0
    total_batches = 0

    predictions = {
        class_id: []
        for class_id in range(NUM_CLASSES)
    }

    ground_truth_counts = Counter()

    for batch_index, batch in enumerate(loader):

        pixel_values = batch["pixel_values"].to(
            DEVICE,
            non_blocking=True
        )

        pixel_mask = batch["pixel_mask"]

        if pixel_mask is not None:
            pixel_mask = pixel_mask.to(
                DEVICE,
                non_blocking=True
            )

        labels = []

        for target in batch["labels"]:

            labels.append({
                key: value.to(DEVICE)
                if isinstance(value, torch.Tensor)
                else value
                for key, value in target.items()
            })

        with autocast_context():

            outputs = model(
                pixel_values=pixel_values,
                pixel_mask=pixel_mask,
                labels=labels
            )

        loss = outputs.loss

        if torch.isfinite(loss):
            total_loss += loss.item()
            total_batches += 1

        probabilities = outputs.logits.softmax(dim=-1)[0]

        predicted_boxes = (
            outputs.pred_boxes[0].float().cpu()
        )

        probabilities = probabilities.float().cpu()

        target = batch["labels"][0]

        gt_classes = target["class_labels"].cpu()

        gt_boxes = cxcywh_to_xyxy(
            target["boxes"].float().cpu()
        )

        for class_id in range(NUM_CLASSES):

            gt_indices = torch.where(
                gt_classes == class_id
            )[0]

            class_gt_boxes = [
                box.tolist()
                for box in gt_boxes[gt_indices]
            ]

            ground_truth_counts[class_id] += len(
                class_gt_boxes
            )

            class_scores = probabilities[:, class_id]

            query_indices = torch.where(
                class_scores >= CONFIDENCE_THRESHOLD
            )[0]

            class_predictions = cxcywh_to_xyxy(
                predicted_boxes[query_indices]
            )

            for query_position, query_index in enumerate(query_indices):

                predictions[class_id].append({

                    "score": float(
                        class_scores[query_index]
                    ),

                    "image_id": batch_index,

                    "box": class_predictions[
                        query_position
                    ].tolist(),

                    "ground_truth": class_gt_boxes
                })

        if (batch_index + 1) % 20 == 0:

            print(
                f"{description}: "
                f"{batch_index + 1}/{len(loader)}"
            )

    class_aps = {}

    for class_id in range(NUM_CLASSES):

        ap = calculate_ap(
            predictions[class_id],
            ground_truth_counts[class_id]
        )

        class_aps[class_id] = ap

    valid_aps = [
        ap for ap in class_aps.values()
        if ap is not None
    ]

    mean_ap = (
        float(np.mean(valid_aps))
        if valid_aps else 0.0
    )

    average_loss = (
        total_loss / total_batches
        if total_batches else float("inf")
    )

    return average_loss, mean_ap, class_aps


# ============================================================
# SAVE CHECKPOINT
# ============================================================

def save_best_checkpoint(epoch, val_loss, val_map):

    BEST_MODEL.mkdir(parents=True, exist_ok=True)

    model.save_pretrained(BEST_MODEL)

    processor.save_pretrained(BEST_MODEL)

    metadata = {

        "epoch": epoch,

        "validation_loss": val_loss,

        "validation_map50": val_map,

        "image_size": IMAGE_SIZE,

        "classes": CLASS_NAMES,

        "source_checkpoint": str(SOURCE_MODEL)
    }

    with open(
        OUTPUT / "best_checkpoint_info.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4
        )

    print("\nBest checkpoint saved:", BEST_MODEL)


# ============================================================
# INITIAL BASELINE
# ============================================================

print("\n" + "=" * 70)
print("EVALUATING STARTING CHECKPOINT")
print("=" * 70)

baseline_loss, baseline_map, baseline_aps = evaluate(
    validation_loader,
    "Baseline validation"
)

print("\nBASELINE RESULTS")
print("-" * 50)

for class_id, class_name in enumerate(CLASS_NAMES):

    ap = baseline_aps[class_id]

    if ap is None:
        print(f"{class_name:<15}: No validation examples")
    else:
        print(
            f"{class_name:<15}: {ap * 100:.2f}%"
        )

print(f"\nBaseline validation loss: {baseline_loss:.4f}")
print(f"Baseline validation mAP:  {baseline_map * 100:.2f}%")


best_map = baseline_map
best_loss = baseline_loss
best_epoch = 0

save_best_checkpoint(
    epoch=0,
    val_loss=baseline_loss,
    val_map=baseline_map
)


# ============================================================
# TRAINING
# ============================================================

history = []

epochs_without_improvement = 0

for epoch in range(1, EPOCHS + 1):

    print("\n" + "=" * 70)
    print(f"EPOCH {epoch}/{EPOCHS}")
    print("=" * 70)

    start_time = time.time()

    model.train()

    # Keep backbone BatchNorm running statistics frozen.
    # This is important with batch size 1.
    model.model.backbone.eval()

    running_loss = 0.0
    successful_batches = 0

    for batch_index, batch in enumerate(train_loader):

        pixel_values = batch["pixel_values"].to(
            DEVICE,
            non_blocking=True
        )

        pixel_mask = batch["pixel_mask"]

        if pixel_mask is not None:
            pixel_mask = pixel_mask.to(
                DEVICE,
                non_blocking=True
            )

        labels = []

        for target in batch["labels"]:

            labels.append({
                key: value.to(DEVICE)
                if isinstance(value, torch.Tensor)
                else value
                for key, value in target.items()
            })

        optimizer.zero_grad(set_to_none=True)

        with autocast_context():

            outputs = model(
                pixel_values=pixel_values,
                pixel_mask=pixel_mask,
                labels=labels
            )

            loss = outputs.loss

        if not torch.isfinite(loss):

            print(
                f"Skipping non-finite loss at "
                f"batch {batch_index + 1}"
            )

            continue

        scaler.scale(loss).backward()

        scaler.unscale_(optimizer)

        torch.nn.utils.clip_grad_norm_(
            trainable_parameters,
            MAX_GRAD_NORM
        )

        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item()
        successful_batches += 1

        if (batch_index + 1) % 100 == 0:

            print(
                f"Batch {batch_index + 1}/{len(train_loader)} "
                f"| Loss: {loss.item():.4f}"
            )

    if successful_batches == 0:
        raise RuntimeError(
            "No successful training batches. "
            "Training stopped."
        )

    train_loss = running_loss / successful_batches

    # Evaluate on the same fixed validation subset.
    val_loss, val_map, class_aps = evaluate(
        validation_loader,
        "Validation"
    )

    scheduler.step(val_map)

    elapsed = time.time() - start_time

    head_lr = optimizer.param_groups[0]["lr"]
    backbone_lr = optimizer.param_groups[1]["lr"]

    print("\nEPOCH RESULTS")
    print("-" * 55)

    print(f"Training loss:       {train_loss:.4f}")
    print(f"Validation loss:     {val_loss:.4f}")

    print(
        f"Validation mAP@0.5:  {val_map * 100:.2f}%"
    )

    print(f"Training time:       {elapsed / 60:.2f} minutes")

    print(f"Head learning rate:  {head_lr:.2e}")
    print(f"Backbone learning rate: {backbone_lr:.2e}")

    print("\nValidation per-class AP:")

    for class_id, class_name in enumerate(CLASS_NAMES):

        ap = class_aps[class_id]

        if ap is None:
            print(f"{class_name:<15}: No examples")
        else:
            print(
                f"{class_name:<15}: {ap * 100:.2f}%"
            )

    improved = val_map > best_map + 0.0001

    if improved:

        best_map = val_map
        best_loss = val_loss
        best_epoch = epoch

        epochs_without_improvement = 0

        save_best_checkpoint(
            epoch=epoch,
            val_loss=val_loss,
            val_map=val_map
        )

        print("\nNew best validation mAP!")

    else:

        epochs_without_improvement += 1

        print(
            f"\nNo improvement: "
            f"{epochs_without_improvement}/"
            f"{EARLY_STOPPING_PATIENCE}"
        )

    history.append({

        "epoch": epoch,

        "training_loss": train_loss,

        "validation_loss": val_loss,

        "validation_map50": val_map,

        "head_lr": head_lr,

        "backbone_lr": backbone_lr,

        "training_time_seconds": elapsed
    })

    # Save history after every epoch.
    with open(
        OUTPUT / "training_history.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            history,
            file,
            indent=4
        )

    with open(
        OUTPUT / "training_metrics.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(history[0].keys())
        )

        writer.writeheader()
        writer.writerows(history)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:

        print("\nEarly stopping triggered.")
        break


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("TRAINING COMPLETED")
print("=" * 70)

print("Best epoch:", best_epoch)

print(
    f"Best validation mAP@0.5: "
    f"{best_map * 100:.2f}%"
)

print(f"Best validation loss: {best_loss:.4f}")

print("Best checkpoint:", BEST_MODEL)

print(
    "Training metrics:",
    OUTPUT / "training_metrics.csv"
)

print(
    "Training history:",
    OUTPUT / "training_history.json"
)

print("\nSeparate test dataset was NOT loaded.")
print("No final test evaluation was performed.")

print("=" * 70)
