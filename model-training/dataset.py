
from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoImageProcessor

# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_ROOT = PROJECT_ROOT / "dataset" / "construction-ppe"

MODEL_NAME = "facebook/detr-resnet-50"

IMAGE_SIZE = 480
BATCH_SIZE = 1

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ============================================================
# LOAD CLASS NAMES
# ============================================================

def load_class_names():
    import yaml

    yaml_path = DATASET_ROOT / "data.yaml"

    with open(yaml_path, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    names = config["names"]

    if isinstance(names, list):
        return {i: name for i, name in enumerate(names)}

    return {int(i): name for i, name in names.items()}


# ============================================================
# CUSTOM PYTORCH DATASET
# ============================================================

class ConstructionPPEDataset(Dataset):

    def __init__(self, split="train"):

        self.image_dir = DATASET_ROOT / "images" / split
        self.label_dir = DATASET_ROOT / "labels" / split

        self.images = sorted(
            path for path in self.image_dir.iterdir()
            if path.suffix.lower() in IMAGE_EXTENSIONS
        )

        self.class_names = load_class_names()

        if not self.images:
            raise RuntimeError(f"No images found in {self.image_dir}")

        print(f"{split.upper()} dataset loaded: {len(self.images)} images")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):

        image_path = self.images[index]

        label_path = self.label_dir / f"{image_path.stem}.txt"

        # Load image
        image = Image.open(image_path).convert("RGB")

        image_width, image_height = image.size

        annotations = []

        # Read YOLO annotation file
        if label_path.exists():

            with open(label_path, "r", encoding="utf-8") as file:

                for line in file:

                    if not line.strip():
                        continue

                    class_id, xc, yc, box_width, box_height = map(
                        float, line.split()
                    )

                    class_id = int(class_id)

                    # Convert normalized YOLO coordinates
                    # to COCO pixel coordinates: x_min, y_min, width, height.

                    box_width_pixels = box_width * image_width
                    box_height_pixels = box_height * image_height

                    x_min = (xc * image_width) - (box_width_pixels / 2)
                    y_min = (yc * image_height) - (box_height_pixels / 2)

                    # Clip tiny rounding differences at image boundaries.
                    x_min = max(0.0, x_min)
                    y_min = max(0.0, y_min)

                    box_width_pixels = min(
                        box_width_pixels,
                        image_width - x_min
                    )

                    box_height_pixels = min(
                        box_height_pixels,
                        image_height - y_min
                    )

                    if box_width_pixels <= 0 or box_height_pixels <= 0:
                        continue

                    annotations.append({
                        "image_id": index,
                        "category_id": class_id,
                        "bbox": [
                            x_min,
                            y_min,
                            box_width_pixels,
                            box_height_pixels
                        ],
                        "area": box_width_pixels * box_height_pixels,
                        "iscrowd": 0
                    })

        target = {
            "image_id": index,
            "annotations": annotations
        }

        return image, target


# ============================================================
# DETR IMAGE PROCESSOR
# ============================================================

def create_image_processor():

    processor = AutoImageProcessor.from_pretrained(
        MODEL_NAME,
        cache_dir=str(PROJECT_ROOT / "models" / "huggingface"),
        size={
            "shortest_edge": IMAGE_SIZE,
            "longest_edge": IMAGE_SIZE
        },
        do_resize=True,
        do_pad=True
    )

    return processor


# ============================================================
# CUSTOM BATCH COLLATOR
# ============================================================

class DETRCollator:

    def __init__(self, processor):
        self.processor = processor

    def __call__(self, batch):

        images = [item[0] for item in batch]
        annotations = [item[1] for item in batch]

        encoded = self.processor(
            images=images,
            annotations=annotations,
            return_tensors="pt"
        )

        return {
            "pixel_values": encoded["pixel_values"],
            "pixel_mask": encoded.get("pixel_mask"),
            "labels": encoded["labels"]
        }


# ============================================================
# CREATE DATA LOADERS
# ============================================================

def create_data_loaders():

    print("\nLoading DETR image processor...")

    processor = create_image_processor()

    print("Image processor ready.")

    train_dataset = ConstructionPPEDataset("train")
    val_dataset = ConstructionPPEDataset("val")

    collator = DETRCollator(processor)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        collate_fn=collator,
        pin_memory=torch.cuda.is_available()
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        collate_fn=collator,
        pin_memory=torch.cuda.is_available()
    )

    return train_loader, val_loader, processor


# ============================================================
# TEST DATA PIPELINE
# ============================================================

def main():

    print("=" * 60)
    print("CONSTRUCTION PPE - DETR DATA PIPELINE")
    print("=" * 60)

    print(f"Device: {DEVICE}")
    print(f"Image size limit: {IMAGE_SIZE}")
    print(f"Batch size: {BATCH_SIZE}")

    train_loader, val_loader, processor = create_data_loaders()

    print("\nTesting training batch...")

    batch = next(iter(train_loader))

    print("\nBATCH TEST RESULTS")
    print("-" * 60)

    print("Pixel values shape:", batch["pixel_values"].shape)

    if batch["pixel_mask"] is not None:
        print("Pixel mask shape:", batch["pixel_mask"].shape)

    print("Number of images:", len(batch["labels"]))

    for i, target in enumerate(batch["labels"]):

        print(f"\nImage {i + 1}")
        print("Number of bounding boxes:", len(target["class_labels"]))
        print("Class labels:", target["class_labels"].tolist())
        print("Bounding boxes shape:", target["boxes"].shape)

    print("\nTesting validation batch...")

    val_batch = next(iter(val_loader))

    print("Validation pixel values:", val_batch["pixel_values"].shape)
    print("Validation boxes:", len(val_batch["labels"][0]["boxes"]))

    print("\n" + "=" * 60)
    print("DATA PIPELINE TEST COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
