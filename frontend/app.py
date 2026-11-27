
import streamlit as st
import requests
import json
import pandas as pd
import hashlib
import csv
import time

from pathlib import Path
from datetime import datetime
from PIL import Image, ImageDraw, ImageFont
from streamlit_drawable_canvas import st_canvas


# ============================================================
# CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AI Vision",
    page_icon="👁️",
    layout="wide"
)

API_URL = "http://127.0.0.1:8000"

BASE_DIR = Path(__file__).parent

SAVE_DIR = BASE_DIR / "saved_annotations"
SAVE_DIR.mkdir(parents=True, exist_ok=True)

EXPERIMENT_DIR = BASE_DIR / "experiment_results"
EXPERIMENT_DIR.mkdir(parents=True, exist_ok=True)

EXPERIMENT_CSV = EXPERIMENT_DIR / "timing_results.csv"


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


CLASS_COLORS = {
    "helmet": "#22C55E",
    "gloves": "#06B6D4",
    "vest": "#F59E0B",
    "boots": "#8B5CF6",
    "goggles": "#EC4899",
    "Person": "#3B82F6",
    "no_helmet": "#EF4444",
    "no_goggle": "#F97316",
    "no_gloves": "#DC2626",
    "no_boots": "#A855F7",
    "forklift": "#14B8A6",
    "no_vest": "#E11D48"
}


# ============================================================
# SESSION STATE
# ============================================================

DEFAULTS = {
    "image": None,
    "filename": None,
    "annotations": [],
    "upload_signature": None,

    "raw_response": None,
    "prediction_count": 0,
    "invalid_count": 0,
    "prediction_error": None,

    "confidence_threshold": 0.50,
    "canvas_version": 0,
    "manual_debug": None,
    "manual_class": "helmet",

    "experiment_mode": None,
    "experiment_running": False,
    "experiment_start": None,
    "experiment_inference_seconds": 0.0,
    "experiment_image_signature": None
}

for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value

if st.session_state.manual_class not in CLASSES:
    st.session_state.manual_class = "helmet"


# ============================================================
# MANUAL CLASS CHANGE
# ============================================================

def on_manual_class_change():

    st.session_state.canvas_version += 1
    st.session_state.manual_debug = None


# ============================================================
# API FUNCTIONS
# ============================================================

def upload_image(file):

    response = requests.post(
        f"{API_URL}/upload",
        files={
            "file": (
                file.name,
                file.getvalue(),
                file.type or "application/octet-stream"
            )
        },
        timeout=60
    )

    response.raise_for_status()

    result = response.json()

    if not result.get("filename"):
        raise ValueError(f"Invalid upload response: {result}")

    return result["filename"]


def get_predictions(filename, threshold):

    response = requests.post(
        f"{API_URL}/predict/{filename}",
        params={"confidence": threshold},
        timeout=300
    )

    response.raise_for_status()

    return response.json()


# ============================================================
# PREDICTION PARSING
# ============================================================

def get_prediction_list(data):

    if isinstance(data, list):
        return data

    if isinstance(data, dict):

        for key in [
            "detections",
            "predictions",
            "results",
            "objects",
            "annotations"
        ]:

            if isinstance(data.get(key), list):
                return data[key]

    return []


def parse_class(prediction):

    class_id = prediction.get(
        "class_id",
        prediction.get("label_id", prediction.get("category_id"))
    )

    class_name = prediction.get(
        "class_name",
        prediction.get("label", prediction.get("class"))
    )

    if isinstance(class_name, dict):
        class_name = class_name.get("name")

    if isinstance(class_name, str) and class_name in CLASSES:
        class_id = CLASSES.index(class_name)

    elif class_name is not None:

        try:
            if class_id is None:
                class_id = int(class_name)
        except (ValueError, TypeError):
            pass

    try:
        class_id = int(class_id)
    except (ValueError, TypeError):
        return None, None

    if not 0 <= class_id < len(CLASSES):
        return None, None

    return class_id, CLASSES[class_id]


def parse_box(prediction):

    bbox = prediction.get(
        "bounding_box",
        prediction.get(
            "bbox",
            prediction.get("box", prediction.get("xyxy"))
        )
    )

    if isinstance(bbox, dict):

        values = [
            bbox.get("x_min", bbox.get("x1", bbox.get("xmin"))),
            bbox.get("y_min", bbox.get("y1", bbox.get("ymin"))),
            bbox.get("x_max", bbox.get("x2", bbox.get("xmax"))),
            bbox.get("y_max", bbox.get("y2", bbox.get("ymax")))
        ]

    elif isinstance(bbox, (list, tuple)) and len(bbox) == 4:
        values = bbox

    else:
        return None

    try:
        return [float(v) for v in values]
    except (ValueError, TypeError):
        return None


def normalize_prediction(prediction, image):

    if not isinstance(prediction, dict):
        return None

    class_id, class_name = parse_class(prediction)

    if class_id is None:
        return None

    box = parse_box(prediction)

    if box is None:
        return None

    try:
        confidence = float(
            prediction.get(
                "confidence",
                prediction.get("score", 0)
            )
        )
    except (ValueError, TypeError):
        return None

    x1, y1, x2, y2 = box

    x1 = max(0.0, min(float(image.width), x1))
    y1 = max(0.0, min(float(image.height), y1))
    x2 = max(0.0, min(float(image.width), x2))
    y2 = max(0.0, min(float(image.height), y2))

    if x2 <= x1 or y2 <= y1:
        return None

    return {
        "class_id": class_id,
        "class_name": class_name,
        "confidence": confidence,
        "x1": x1,
        "y1": y1,
        "x2": x2,
        "y2": y2,
        "source": "AI",
        "status": "Pending"
    }


# ============================================================
# AI ANNOTATIONS
# ============================================================

def generate_ai_annotations():

    image = st.session_state.image
    filename = st.session_state.filename

    if image is None or filename is None:
        return False

    try:

        response_data = get_predictions(
            filename,
            st.session_state.confidence_threshold
        )

        raw_predictions = get_prediction_list(response_data)

        annotations = []
        invalid = 0

        for prediction in raw_predictions:

            annotation = normalize_prediction(
                prediction,
                image
            )

            if annotation is None:
                invalid += 1
                continue

            annotations.append(annotation)

        st.session_state.annotations = annotations
        st.session_state.raw_response = response_data
        st.session_state.prediction_count = len(raw_predictions)
        st.session_state.invalid_count = invalid
        st.session_state.prediction_error = None

        st.session_state.canvas_version += 1

        return True

    except Exception as error:

        st.session_state.prediction_error = str(error)

        return False


# ============================================================
# STORAGE
# ============================================================

def get_annotation_save_path(signature):

    return SAVE_DIR / f"{signature}.json"


def save_annotations_to_disk():

    image = st.session_state.image
    signature = st.session_state.upload_signature

    if image is None or not signature:
        raise ValueError("No image is currently loaded.")

    save_data = {
        "image_signature": signature,
        "image_filename": st.session_state.filename,
        "image_width": image.width,
        "image_height": image.height,
        "saved_at": datetime.now().isoformat(timespec="seconds"),
        "annotation_count": len(st.session_state.annotations),
        "annotations": st.session_state.annotations
    }

    save_path = get_annotation_save_path(signature)

    with open(save_path, "w", encoding="utf-8") as file:
        json.dump(save_data, file, indent=4)

    return save_path


def load_annotations_from_disk():

    signature = st.session_state.upload_signature

    if not signature:
        raise ValueError("No image is currently loaded.")

    save_path = get_annotation_save_path(signature)

    if not save_path.exists():
        raise FileNotFoundError(
            "No saved annotations exist for this image."
        )

    with open(save_path, "r", encoding="utf-8") as file:
        saved_data = json.load(file)

    image = st.session_state.image

    if (
        saved_data.get("image_width") != image.width
        or saved_data.get("image_height") != image.height
    ):
        raise ValueError(
            "Saved annotation dimensions do not match the current image."
        )

    saved_annotations = saved_data.get("annotations", [])

    if not isinstance(saved_annotations, list):
        raise ValueError("Invalid saved annotation data.")

    st.session_state.annotations = saved_annotations
    st.session_state.canvas_version += 1

    return saved_data


# ============================================================
# EXPERIMENT STORAGE
# ============================================================

def save_experiment_result(mode, elapsed, annotation_count, inference_time):

    file_exists = EXPERIMENT_CSV.exists()

    with open(
        EXPERIMENT_CSV,
        "a",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        if not file_exists:

            writer.writerow([
                "timestamp",
                "image_signature",
                "image_filename",
                "mode",
                "elapsed_seconds",
                "inference_seconds",
                "annotation_count"
            ])

        writer.writerow([
            datetime.now().isoformat(timespec="seconds"),
            st.session_state.upload_signature,
            st.session_state.filename,
            mode,
            round(elapsed, 2),
            round(inference_time, 2),
            annotation_count
        ])


def start_experiment(mode):

    if st.session_state.image is None:
        return False

    if st.session_state.experiment_running:
        return False

    st.session_state.experiment_mode = mode
    st.session_state.experiment_running = True
    st.session_state.experiment_start = time.perf_counter()
    st.session_state.experiment_inference_seconds = 0.0

    st.session_state.experiment_image_signature = (
        st.session_state.upload_signature
    )

    if mode == "Manual":

        st.session_state.annotations = []
        st.session_state.raw_response = None
        st.session_state.canvas_version += 1

        return True

    if mode == "AI-assisted":

        inference_start = time.perf_counter()

        success = generate_ai_annotations()

        inference_elapsed = time.perf_counter() - inference_start

        st.session_state.experiment_inference_seconds = (
            inference_elapsed
        )

        if not success:

            st.session_state.experiment_running = False
            st.session_state.experiment_start = None

            return False

        return True

    return False


def finish_experiment():

    if not st.session_state.experiment_running:
        return None

    if (
        st.session_state.experiment_image_signature
        != st.session_state.upload_signature
    ):
        raise ValueError(
            "The image changed during the experiment."
        )

    elapsed = (
        time.perf_counter()
        - st.session_state.experiment_start
    )

    mode = st.session_state.experiment_mode

    if mode == "AI-assisted":

        completed = [
            a for a in st.session_state.annotations
            if a.get("source") == "AI"
            and a.get("status") == "Accepted"
        ]

    else:

        completed = [
            a for a in st.session_state.annotations
            if a.get("source") == "Manual"
        ]

    if len(completed) == 0:
        raise ValueError(
            "Complete at least one annotation before finishing."
        )

    save_experiment_result(
        mode=mode,
        elapsed=elapsed,
        annotation_count=len(completed),
        inference_time=st.session_state.experiment_inference_seconds
    )

    st.session_state.experiment_running = False
    st.session_state.experiment_start = None

    return elapsed


# ============================================================
# IMAGE RENDERING
# ============================================================

def get_font(size):

    for name in [
        "arialbd.ttf",
        "DejaVuSans-Bold.ttf"
    ]:

        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue

    return ImageFont.load_default()


def render_annotations(image, annotations):

    result = image.convert("RGBA").copy()

    overlay = Image.new(
        "RGBA",
        result.size,
        (0, 0, 0, 0)
    )

    draw = ImageDraw.Draw(overlay)

    font_size = max(
        12,
        min(22, image.width // 38)
    )

    font = get_font(font_size)

    outline_width = max(2, image.width // 350)
    padding_x = max(7, image.width // 120)
    padding_y = max(4, image.width // 200)

    for annotation in annotations:

        x1 = int(round(annotation["x1"]))
        y1 = int(round(annotation["y1"]))
        x2 = int(round(annotation["x2"]))
        y2 = int(round(annotation["y2"]))

        class_name = annotation["class_name"]
        confidence = annotation["confidence"]

        color = CLASS_COLORS.get(
            class_name,
            "#00B4FF"
        )

        label = f"{class_name} | {confidence:.0%}"

        draw.rectangle(
            (x1, y1, x2, y2),
            outline=color,
            width=outline_width
        )

        text_box = draw.textbbox(
            (0, 0),
            label,
            font=font
        )

        text_width = text_box[2] - text_box[0]
        text_height = text_box[3] - text_box[1]

        label_width = text_width + padding_x * 2
        label_height = text_height + padding_y * 2

        label_top = y1 - label_height - 3

        if label_top < 0:
            label_top = min(
                image.height - label_height,
                y1 + 3
            )

        label_left = max(
            0,
            min(x1, image.width - label_width)
        )

        label_right = min(
            image.width,
            label_left + label_width
        )

        label_bottom = min(
            image.height,
            label_top + label_height
        )

        draw.rounded_rectangle(
            (
                label_left,
                label_top,
                label_right,
                label_bottom
            ),
            radius=max(4, font_size // 3),
            fill=color
        )

        draw.text(
            (
                label_left + padding_x,
                label_top + padding_y - 1
            ),
            label,
            font=font,
            fill="#FFFFFF"
        )

    result = Image.alpha_composite(result, overlay)

    return result.convert("RGB")


# ============================================================
# MANUAL CANVAS
# ============================================================

def prepare_manual_canvas(image):

    image_width, image_height = image.size

    factor = min(
        1.0,
        1000 / image_width,
        650 / image_height
    )

    width = max(1, round(image_width * factor))
    height = max(1, round(image_height * factor))

    scale_x = width / image_width
    scale_y = height / image_height

    resized = image.resize(
        (width, height),
        Image.Resampling.LANCZOS
    )

    return resized, scale_x, scale_y


def parse_manual_rectangles(
    canvas_data,
    scale_x,
    scale_y,
    image,
    selected_class
):

    if not isinstance(canvas_data, dict):
        return []

    if selected_class not in CLASSES:
        return []

    objects = canvas_data.get("objects", [])

    if not isinstance(objects, list):
        return []

    selected_class_id = CLASSES.index(selected_class)

    new_annotations = []

    for obj in objects:

        if not isinstance(obj, dict):
            continue

        if str(obj.get("type", "")).lower() not in [
            "rect",
            "rectangle"
        ]:
            continue

        try:

            left = float(obj.get("left", 0))
            top = float(obj.get("top", 0))

            width = float(obj.get("width", 0))
            height = float(obj.get("height", 0))

            width *= float(obj.get("scaleX", 1))
            height *= float(obj.get("scaleY", 1))

            if width < 0:
                left += width
                width = abs(width)

            if height < 0:
                top += height
                height = abs(height)

            if width <= 1 or height <= 1:
                continue

            x1 = left / scale_x
            y1 = top / scale_y

            x2 = (left + width) / scale_x
            y2 = (top + height) / scale_y

            x1 = max(0.0, min(float(image.width), x1))
            y1 = max(0.0, min(float(image.height), y1))

            x2 = max(0.0, min(float(image.width), x2))
            y2 = max(0.0, min(float(image.height), y2))

            if x2 <= x1 or y2 <= y1:
                continue

            new_annotations.append({
                "class_id": selected_class_id,
                "class_name": selected_class,
                "confidence": 1.0,
                "x1": round(x1, 2),
                "y1": round(y1, 2),
                "x2": round(x2, 2),
                "y2": round(y2, 2),
                "source": "Manual",
                "status": "Accepted"
            })

        except (
            TypeError,
            ValueError,
            ZeroDivisionError
        ):
            continue

    return new_annotations


# ============================================================
# HEADER
# ============================================================

st.title("👁️ AI Vision")

st.subheader(
    "AI-Assisted Construction Safety Annotation Platform"
)

st.write(
    "Automatically detect construction safety equipment, "
    "review AI predictions, correct bounding boxes and export annotations."
)

st.divider()


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("Annotation Settings")

st.session_state.confidence_threshold = st.sidebar.slider(
    "AI confidence threshold",
    min_value=0.05,
    max_value=0.95,
    value=st.session_state.confidence_threshold,
    step=0.05
)


# ============================================================
# IMAGE UPLOAD
# ============================================================

uploaded_file = st.file_uploader(
    "Choose a construction-site image",
    type=["jpg", "jpeg", "png", "webp"]
)

if uploaded_file is not None:

    file_bytes = uploaded_file.getvalue()

    signature = hashlib.sha256(file_bytes).hexdigest()

    if signature != st.session_state.upload_signature:

        try:

            with st.spinner("Uploading image..."):

                image = Image.open(uploaded_file).convert("RGB")
                filename = upload_image(uploaded_file)

            st.session_state.image = image
            st.session_state.filename = filename
            st.session_state.annotations = []
            st.session_state.raw_response = None
            st.session_state.prediction_count = 0
            st.session_state.invalid_count = 0
            st.session_state.prediction_error = None
            st.session_state.upload_signature = signature
            st.session_state.canvas_version += 1
            st.session_state.manual_debug = None

            st.session_state.experiment_mode = None
            st.session_state.experiment_running = False
            st.session_state.experiment_start = None
            st.session_state.experiment_inference_seconds = 0.0

            st.success("Image uploaded successfully.")

            with st.spinner("AI is analysing the image..."):

                success = generate_ai_annotations()

            if success:

                st.success(
                    f"AI generated "
                    f"{len(st.session_state.annotations)} annotations."
                )

            else:

                st.error(
                    f"AI prediction failed: "
                    f"{st.session_state.prediction_error}"
                )

        except Exception as error:

            st.error(f"Upload failed: {error}")


# ============================================================
# MAIN APPLICATION
# ============================================================

if st.session_state.image is not None:

    image = st.session_state.image

    # --------------------------------------------------------
    # AI ASSISTANCE
    # --------------------------------------------------------

    st.divider()

    st.subheader("2. AI Assistance")

    st.write(
        "The model generates bounding boxes automatically. "
        "You can review and correct these predictions."
    )

    if st.button(
        "🤖 Generate AI Annotations Again",
        use_container_width=True,
        disabled=st.session_state.experiment_running
    ):

        with st.spinner("Running DETR object detection..."):

            success = generate_ai_annotations()

        if success:

            st.success(
                f"Generated {len(st.session_state.annotations)} annotations."
            )

            st.rerun()

        else:

            st.error(st.session_state.prediction_error)

    if st.session_state.raw_response is not None:

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Backend predictions",
            st.session_state.prediction_count
        )

        col2.metric(
            "Displayed annotations",
            len(st.session_state.annotations)
        )

        col3.metric(
            "Invalid predictions",
            st.session_state.invalid_count
        )

    # --------------------------------------------------------
    # ANNOTATION PREVIEW
    # --------------------------------------------------------

    st.divider()

    st.subheader("3. Annotation Preview")

    preview = render_annotations(
        image,
        st.session_state.annotations
    )

    st.image(
        preview,
        caption="AI Vision — Detected Objects",
        use_container_width=True
    )

    with st.expander("View class colour legend"):

        legend_columns = st.columns(3)

        for index, class_name in enumerate(CLASSES):

            with legend_columns[index % 3]:

                color = CLASS_COLORS[class_name]

                st.markdown(
                    f"<span style='color:{color};font-size:20px'>●</span> "
                    f"**{class_name}**",
                    unsafe_allow_html=True
                )

    # --------------------------------------------------------
    # MANUAL ANNOTATION
    # --------------------------------------------------------

    st.divider()

    st.subheader("4. Manual Annotation")

    st.write(
        "Select a class, draw its boxes and add them. "
        "Then select another class to annotate the next group."
    )

    st.info(
        "Important: Add your boxes before changing the class. "
        "Changing the class clears only unsubmitted canvas drawings; "
        "annotations already added are preserved."
    )

    st.selectbox(
        "Class for the new annotation",
        options=CLASSES,
        key="manual_class",
        on_change=on_manual_class_change,
        disabled=(
            st.session_state.experiment_running
            and st.session_state.experiment_mode == "AI-assisted"
        )
    )

    selected_class = st.session_state.manual_class

    st.caption(
        f"Current class: {selected_class} "
        f"| Class ID: {CLASSES.index(selected_class)}"
    )

    manual_image, scale_x, scale_y = prepare_manual_canvas(image)

    canvas_result = st_canvas(
        fill_color="rgba(34, 197, 94, 0.08)",
        stroke_width=2,
        stroke_color=CLASS_COLORS[selected_class],
        background_image=manual_image,
        update_streamlit=True,
        height=manual_image.height,
        width=manual_image.width,
        drawing_mode="rect",
        key=f"manual_canvas_{st.session_state.canvas_version}"
    )

    if st.button(
        f"➕ Add {selected_class} Boxes",
        use_container_width=True,
        disabled=(
            st.session_state.experiment_running
            and st.session_state.experiment_mode == "AI-assisted"
        )
    ):

        canvas_json = canvas_result.json_data

        st.session_state.manual_debug = canvas_json

        if canvas_json is None:

            st.error(
                "The canvas returned no drawing data. "
                "Draw a rectangle and try again."
            )

        else:

            selected_class = st.session_state.manual_class

            new_boxes = parse_manual_rectangles(
                canvas_json,
                scale_x,
                scale_y,
                image,
                selected_class
            )

            if not new_boxes:

                st.warning(
                    "No valid rectangles were found. "
                    "Draw at least one rectangle before adding."
                )

            else:

                st.session_state.annotations.extend(new_boxes)

                st.session_state.canvas_version += 1
                st.session_state.manual_debug = None

                st.success(
                    f"Added {len(new_boxes)} annotation(s) "
                    f"as '{selected_class}'."
                )

                st.rerun()

    if st.session_state.manual_debug is not None:

        with st.expander("Manual canvas diagnostics"):
            st.json(st.session_state.manual_debug)

    # --------------------------------------------------------
    # ANNOTATION MANAGEMENT
    # --------------------------------------------------------

    st.divider()

    st.subheader("5. Manage Annotations")

    annotations = st.session_state.annotations

    if annotations:

        pending_count = sum(
            1 for a in annotations
            if a.get("status") == "Pending"
        )

        accepted_count = sum(
            1 for a in annotations
            if a.get("status") == "Accepted"
        )

        ai_count = sum(
            1 for a in annotations
            if a.get("source") == "AI"
        )

        manual_count = sum(
            1 for a in annotations
            if a.get("source") == "Manual"
        )

        metric1, metric2, metric3, metric4 = st.columns(4)

        metric1.metric("Total", len(annotations))
        metric2.metric("Pending", pending_count)
        metric3.metric("Accepted", accepted_count)
        metric4.metric("AI / Manual", f"{ai_count} / {manual_count}")

        st.caption(
            "Expand an annotation number to view its bounding-box size. "
            "Accept or delete annotations directly from the list."
        )

        for index, annotation in enumerate(annotations):

            class_name = annotation.get("class_name", "Unknown")
            status = annotation.get("status", "Pending")
            source = annotation.get("source", "Unknown")
            confidence = float(annotation.get("confidence", 0))

            width = max(
                0,
                float(annotation["x2"]) - float(annotation["x1"])
            )

            height = max(
                0,
                float(annotation["y2"]) - float(annotation["y1"])
            )

            row1, row2, row3, row4 = st.columns(
                [5, 1.5, 1.2, 1.2],
                vertical_alignment="center"
            )

            # Numbered expandable section.
            # Only bounding-box size is displayed inside.

            with row1:

                with st.expander(
                    f"#{index + 1}  ·  {class_name}",
                    expanded=False
                ):

                    size_col1, size_col2 = st.columns(2)

                    size_col1.metric(
                        "Width",
                        f"{width:.1f} px"
                    )

                    size_col2.metric(
                        "Height",
                        f"{height:.1f} px"
                    )

            # Status and confidence.

            with row2:

                if status == "Accepted":
                    st.markdown(
                        "<span style='color:#16A34A;font-weight:600'>"
                        "✓ Accepted</span>",
                        unsafe_allow_html=True
                    )
                else:
                    st.markdown(
                        "<span style='color:#D97706;font-weight:600'>"
                        "● Pending</span>",
                        unsafe_allow_html=True
                    )

                st.caption(f"{confidence:.0%} · {source}")

            # Accept button.

            with row3:

                if status == "Pending":

                    if st.button(
                        "✓ Accept",
                        key=f"accept_annotation_{index}",
                        use_container_width=True,
                        disabled=st.session_state.experiment_running
                        and st.session_state.experiment_mode == "Manual"
                    ):

                        st.session_state.annotations[index]["status"] = (
                            "Accepted"
                        )

                        st.rerun()

                else:

                    st.button(
                        "Accepted",
                        key=f"accepted_annotation_{index}",
                        use_container_width=True,
                        disabled=True
                    )

            # Delete button.

            with row4:

                if st.button(
                    "✕ Delete",
                    key=f"delete_annotation_{index}",
                    use_container_width=True,
                    disabled=st.session_state.experiment_running
                    and st.session_state.experiment_mode == "Manual"
                ):

                    st.session_state.annotations.pop(index)

                    st.session_state.canvas_version += 1

                    st.rerun()

            st.divider()

    else:

        st.info("No annotations available.")

    # --------------------------------------------------------
    # SAVE AND LOAD
    # --------------------------------------------------------

    st.divider()

    st.subheader("6. Save and Load Annotations")

    save_path = get_annotation_save_path(
        st.session_state.upload_signature
    )

    storage_col1, storage_col2 = st.columns(2)

    with storage_col1:

        if st.button(
            "💾 Save Annotations",
            use_container_width=True
        ):

            try:

                saved_file = save_annotations_to_disk()

                st.success(
                    f"Saved {len(st.session_state.annotations)} "
                    f"annotations successfully."
                )

                st.caption(f"File: {saved_file.name}")

            except Exception as error:

                st.error(f"Could not save annotations: {error}")

    with storage_col2:

        if st.button(
            "📂 Load Saved Annotations",
            use_container_width=True,
            disabled=not save_path.exists()
        ):

            try:

                saved_data = load_annotations_from_disk()

                st.success(
                    f"Loaded {saved_data['annotation_count']} annotations."
                )

                st.rerun()

            except Exception as error:

                st.error(f"Could not load annotations: {error}")

    if save_path.exists():

        st.caption(
            f"Saved version available: {save_path.name}"
        )

    else:

        st.caption(
            "No saved version exists for this image yet."
        )

    # --------------------------------------------------------
    # TIME EXPERIMENT
    # --------------------------------------------------------

    st.divider()

    st.subheader("7. Annotation Time Experiment")

    st.write(
        "Compare the time needed to annotate an image manually "
        "against the time needed with AI assistance."
    )

    st.warning(
        "Use the same image and comparable annotation targets "
        "for both approaches."
    )

    experiment_col1, experiment_col2 = st.columns(2)

    with experiment_col1:

        st.markdown("### Manual Annotation")

        st.write(
            "Start with an empty annotation list and draw "
            "all required boxes yourself."
        )

        if st.button(
            "⏱️ Start Manual Experiment",
            use_container_width=True,
            disabled=st.session_state.experiment_running
        ):

            success = start_experiment("Manual")

            if success:

                st.success(
                    "Manual timer started. Draw and label all objects."
                )

                st.rerun()

    with experiment_col2:

        st.markdown("### AI-Assisted Annotation")

        st.write(
            "Generate AI predictions, then review, correct, "
            "accept and delete boxes as necessary."
        )

        if st.button(
            "🤖 Start AI-Assisted Experiment",
            use_container_width=True,
            disabled=st.session_state.experiment_running
        ):

            with st.spinner(
                "Generating AI predictions and starting experiment..."
            ):

                success = start_experiment("AI-assisted")

            if success:

                st.success(
                    "AI-assisted experiment started. "
                    "Review the predictions and accept valid annotations."
                )

                st.rerun()

            else:

                st.error(
                    st.session_state.prediction_error
                    or "Could not start the AI-assisted experiment."
                )

    if st.session_state.experiment_running:

        st.divider()

        st.markdown("### Experiment in progress")

        elapsed_now = (
            time.perf_counter()
            - st.session_state.experiment_start
        )

        st.metric(
            "Elapsed time",
            f"{elapsed_now:.1f} seconds"
        )

        st.write(
            f"Current mode: **{st.session_state.experiment_mode}**"
        )

        if st.session_state.experiment_mode == "AI-assisted":

            st.caption(
                "Model inference time: "
                f"{st.session_state.experiment_inference_seconds:.2f} seconds"
            )

            st.caption(
                "Only accepted AI annotations count as completed."
            )

        if st.button(
            "🏁 Finish Experiment and Save Result",
            use_container_width=True
        ):

            try:

                elapsed = finish_experiment()

                st.success(
                    f"Experiment completed in {elapsed:.2f} seconds."
                )

                st.rerun()

            except Exception as error:

                st.error(str(error))

    # --------------------------------------------------------
    # EXPERIMENT RESULTS
    # --------------------------------------------------------

    if EXPERIMENT_CSV.exists():

        st.markdown("### Recorded Experiment Results")

        results_df = pd.read_csv(EXPERIMENT_CSV)

        if not results_df.empty:

            st.dataframe(
                results_df,
                use_container_width=True,
                hide_index=True
            )

            st.download_button(
                "📊 Download Timing Results CSV",
                data=EXPERIMENT_CSV.read_bytes(),
                file_name="timing_results.csv",
                mime="text/csv",
                use_container_width=True
            )

            manual_results = results_df[
                results_df["mode"] == "Manual"
            ]

            ai_results = results_df[
                results_df["mode"] == "AI-assisted"
            ]

            if (
                not manual_results.empty
                and not ai_results.empty
            ):

                st.markdown("### Time Comparison")

                manual_average = manual_results[
                    "elapsed_seconds"
                ].mean()

                ai_average = ai_results[
                    "elapsed_seconds"
                ].mean()

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Average manual time",
                    f"{manual_average:.1f} sec"
                )

                col2.metric(
                    "Average AI-assisted time",
                    f"{ai_average:.1f} sec"
                )

                if manual_average > 0:

                    saved_percentage = (
                        (manual_average - ai_average)
                        / manual_average
                    ) * 100

                    col3.metric(
                        "Time saved",
                        f"{saved_percentage:.1f}%"
                    )

                else:

                    col3.metric(
                        "Time saved",
                        "N/A"
                    )

                st.caption(
                    "This percentage compares the average recorded "
                    "manual and AI-assisted times."
                )

    # --------------------------------------------------------
    # EXPORT
    # --------------------------------------------------------

    st.divider()

    st.subheader("8. Export Annotations")

    annotations = st.session_state.annotations

    if annotations:

        export_data = {
            "image": st.session_state.filename,
            "image_width": image.width,
            "image_height": image.height,
            "annotations": annotations
        }

        st.download_button(
            "📄 Download JSON",
            data=json.dumps(export_data, indent=4),
            file_name="annotations.json",
            mime="application/json",
            use_container_width=True
        )

        yolo_lines = []

        for annotation in annotations:

            x1 = annotation["x1"]
            y1 = annotation["y1"]
            x2 = annotation["x2"]
            y2 = annotation["y2"]

            center_x = ((x1 + x2) / 2) / image.width
            center_y = ((y1 + y2) / 2) / image.height

            box_width = (x2 - x1) / image.width
            box_height = (y2 - y1) / image.height

            yolo_lines.append(
                f"{annotation['class_id']} "
                f"{center_x:.6f} "
                f"{center_y:.6f} "
                f"{box_width:.6f} "
                f"{box_height:.6f}"
            )

        st.download_button(
            "📦 Download YOLO",
            data="\n".join(yolo_lines),
            file_name="annotations.txt",
            mime="text/plain",
            use_container_width=True
        )

    else:

        st.info("No annotations available for export.")

else:

    st.info("Upload an image to begin.")


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "AI Vision | AI-Assisted Construction Safety Annotation Platform"
)
