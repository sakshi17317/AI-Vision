
from pathlib import Path
from collections import Counter
from PIL import Image
import yaml

# ============================================================
# PROJECT PATHS AND SETTINGS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_ROOT = PROJECT_ROOT / "dataset" / "construction-ppe"

IMAGE_DIRS = {
    "TRAIN": DATASET_ROOT / "images" / "train",
    "VAL": DATASET_ROOT / "images" / "val"
}

LABEL_DIRS = {
    "TRAIN": DATASET_ROOT / "labels" / "train",
    "VAL": DATASET_ROOT / "labels" / "val"
}

YAML_FILE = DATASET_ROOT / "data.yaml"
REPORT_FILE = Path(__file__).resolve().parent / "preprocessing_report.txt"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Allow tiny floating-point rounding differences.
TOLERANCE = 0.0001


# ============================================================
# LOAD DATASET CLASS NAMES
# ============================================================

def load_class_names():
    if not YAML_FILE.exists():
        raise FileNotFoundError(
            f"Dataset configuration not found: {YAML_FILE}"
        )

    with open(YAML_FILE, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    names = config.get("names")

    if isinstance(names, list):
        return {index: name for index, name in enumerate(names)}

    if isinstance(names, dict):
        return {int(index): name for index, name in names.items()}

    raise ValueError("Invalid or missing class names in data.yaml")


# ============================================================
# VALIDATE YOLO ANNOTATION
# ============================================================

def validate_annotation(line, class_names):
    values = line.strip().split()

    if len(values) != 5:
        raise ValueError("Expected 5 values: class_id x_center y_center width height")

    try:
        class_id = int(values[0])
        x, y, w, h = map(float, values[1:])
    except ValueError:
        raise ValueError("Annotation contains non-numeric values")

    if class_id not in class_names:
        raise ValueError(f"Unknown class ID: {class_id}")

    if not all(map(lambda value: __import__("math").isfinite(value), [x, y, w, h])):
        raise ValueError("Annotation contains non-finite coordinates")

    if w <= 0 or h <= 0:
        raise ValueError("Bounding box width and height must be positive")

    if not (0 <= x <= 1 and 0 <= y <= 1):
        raise ValueError("Bounding box center is outside normalized coordinates")

    # Allow tiny rounding differences at image boundaries.
    if x - w / 2 < -TOLERANCE or x + w / 2 > 1 + TOLERANCE:
        raise ValueError("Bounding box exceeds image width")

    if y - h / 2 < -TOLERANCE or y + h / 2 > 1 + TOLERANCE:
        raise ValueError("Bounding box exceeds image height")

    return class_id


# ============================================================
# CHECK IMAGE FILES
# ============================================================

def check_image(image_path):
    try:
        with Image.open(image_path) as image:
            image.verify()

        with Image.open(image_path) as image:
            return image.size

    except Exception:
        return None


# ============================================================
# PROCESS ONE DATASET SPLIT
# ============================================================

def process_split(split_name, class_names, report_lines):
    image_dir = IMAGE_DIRS[split_name]
    label_dir = LABEL_DIRS[split_name]

    print(f"\nChecking {split_name} dataset")

    if not image_dir.exists():
        raise FileNotFoundError(f"Image directory missing: {image_dir}")

    if not label_dir.exists():
        raise FileNotFoundError(f"Label directory missing: {label_dir}")

    images = sorted(
        path for path in image_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )

    labels = sorted(label_dir.glob("*.txt"))

    image_stems = {image.stem for image in images}
    label_stems = {label.stem for label in labels}

    missing_labels = image_stems - label_stems
    orphan_labels = label_stems - image_stems

    corrupted_images = []
    invalid_annotations = []

    class_counts = Counter()
    image_dimensions = Counter()

    total_valid_annotations = 0
    total_annotation_rows = 0

    for image_path in images:
        dimensions = check_image(image_path)

        if dimensions is None:
            corrupted_images.append(str(image_path))
        else:
            image_dimensions[dimensions] += 1

    for label_path in labels:
        with open(label_path, "r", encoding="utf-8") as file:
            lines = file.readlines()

        for line_number, line in enumerate(lines, start=1):
            if not line.strip():
                continue

            total_annotation_rows += 1

            try:
                class_id = validate_annotation(line, class_names)

                class_counts[class_id] += 1
                total_valid_annotations += 1

            except ValueError as error:
                invalid_annotations.append(
                    f"{label_path} | Line {line_number} | "
                    f"{error} | {line.strip()}"
                )

    print(f"Images: {len(images)}")
    print(f"Label files: {len(labels)}")
    print(f"Valid annotations: {total_valid_annotations}")
    print(f"Invalid annotations: {len(invalid_annotations)}")

    report_lines.append(f"\n{'=' * 60}")
    report_lines.append(f"{split_name} DATASET")
    report_lines.append(f"{'=' * 60}")

    report_lines.append(f"Images: {len(images)}")
    report_lines.append(f"Label files: {len(labels)}")
    report_lines.append(f"Missing label files: {len(missing_labels)}")
    report_lines.append(f"Orphan label files: {len(orphan_labels)}")
    report_lines.append(f"Corrupted images: {len(corrupted_images)}")
    report_lines.append(f"Total annotation rows: {total_annotation_rows}")
    report_lines.append(f"Valid annotations: {total_valid_annotations}")
    report_lines.append(f"Invalid annotations: {len(invalid_annotations)}")

    report_lines.append("\nCLASS DISTRIBUTION")

    for class_id, class_name in class_names.items():
        report_lines.append(
            f"{class_id}: {class_name}: {class_counts[class_id]}"
        )

    report_lines.append("\nIMAGE DIMENSIONS")

    for dimensions, count in image_dimensions.most_common():
        report_lines.append(f"{dimensions}: {count} images")

    if missing_labels:
        report_lines.append("\nIMAGES WITHOUT LABEL FILES")
        report_lines.extend(sorted(missing_labels))

    if orphan_labels:
        report_lines.append("\nLABEL FILES WITHOUT IMAGES")
        report_lines.extend(sorted(orphan_labels))

    if corrupted_images:
        report_lines.append("\nCORRUPTED IMAGES")
        report_lines.extend(corrupted_images)

    if invalid_annotations:
        report_lines.append("\nINVALID ANNOTATIONS")
        report_lines.extend(invalid_annotations)

    return {
        "images": len(images),
        "labels": len(labels),
        "valid_annotations": total_valid_annotations,
        "invalid_annotations": len(invalid_annotations),
        "corrupted_images": len(corrupted_images),
        "missing_labels": len(missing_labels),
        "orphan_labels": len(orphan_labels),
        "class_counts": class_counts,
        "image_dimensions": image_dimensions
    }


# ============================================================
# MAIN PREPROCESSING FUNCTION
# ============================================================

def main():
    print("=" * 60)
    print("CONSTRUCTION PPE DATASET PREPROCESSING")
    print("=" * 60)

    class_names = load_class_names()

    report_lines = []

    results = {}

    for split_name in ["TRAIN", "VAL"]:
        results[split_name] = process_split(
            split_name,
            class_names,
            report_lines
        )

    total_images = sum(
        result["images"] for result in results.values()
    )

    total_valid = sum(
        result["valid_annotations"] for result in results.values()
    )

    total_invalid = sum(
        result["invalid_annotations"] for result in results.values()
    )

    total_corrupted = sum(
        result["corrupted_images"] for result in results.values()
    )

    total_missing = sum(
        result["missing_labels"] for result in results.values()
    )

    total_orphan = sum(
        result["orphan_labels"] for result in results.values()
    )

    print("\n" + "=" * 60)
    print("DATASET SUMMARY")
    print("=" * 60)

    print(f"Total images: {total_images}")
    print(f"Total valid annotations: {total_valid}")
    print(f"Invalid annotations: {total_invalid}")
    print(f"Corrupted images: {total_corrupted}")
    print(f"Images without label files: {total_missing}")
    print(f"Labels without images: {total_orphan}")

    print("\nCLASS DISTRIBUTION")

    for class_id, class_name in class_names.items():
        count = sum(
            result["class_counts"][class_id]
            for result in results.values()
        )

        print(f"{class_id}: {class_name}: {count}")

    report_lines.append("\n" + "=" * 60)
    report_lines.append("OVERALL DATASET SUMMARY")
    report_lines.append("=" * 60)

    report_lines.append(f"Total images: {total_images}")
    report_lines.append(f"Total valid annotations: {total_valid}")
    report_lines.append(f"Invalid annotations: {total_invalid}")
    report_lines.append(f"Corrupted images: {total_corrupted}")
    report_lines.append(f"Missing label files: {total_missing}")
    report_lines.append(f"Orphan label files: {total_orphan}")

    REPORT_FILE.write_text(
        "\n".join(report_lines),
        encoding="utf-8"
    )

    print(f"\nReport saved: {REPORT_FILE}")
    print("Original dataset was not modified.")
    print("\nPreprocessing validation completed.")


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()

