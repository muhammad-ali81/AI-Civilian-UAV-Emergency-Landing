
import streamlit as st
import cv2
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import time
import urllib.request
import hashlib

from pathlib import Path
from PIL import Image
from ultralytics import YOLO
from torchvision.models.segmentation import deeplabv3_resnet50


# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="UAV Intelligence Platform",
    page_icon="🚁",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent

CHECKPOINT_PATH = BASE_DIR / "semantic_model" / "best_model.pth"
CLASS_CSV_PATH = BASE_DIR / "dataset" / "class_dict_seg.csv"

MODEL_URL = (
    "https://github.com/muhammad-ali81/"
    "AI-Civilian-UAV-Emergency-Landing/"
    "releases/download/v1.0.0/best_model.pth"
)

EXPECTED_SHA256 = (
    "686da8205f6b3dbdf9c95843cba3d058"
    "d1af579e5d0fdccdbccf50bb0d03b585"
)


# ==================================================
# 2. PREMIUM DASHBOARD CSS
# ==================================================

st.markdown("""
<style>

.stApp {
    background: linear-gradient(
        135deg,
        #08111f 0%,
        #101d30 55%,
        #0b1524 100%
    );
    color: #e8eef8;
}

.block-container {
    padding-top: 1.8rem;
    padding-bottom: 3rem;
    max-width: 1500px;
}

section[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #101e32 0%,
        #0a1423 100%
    );
    border-right: 1px solid rgba(148,163,184,0.15);
}

section[data-testid="stSidebar"] * {
    color: #e2eaf5;
}

h1 {
    color: #f1f6ff !important;
    font-weight: 800 !important;
    letter-spacing: -1px;
}

h2, h3 {
    color: #dceaff !important;
    font-weight: 700 !important;
}

p, label, .stMarkdown {
    color: #c2cede;
}

.hero-card {
    background: linear-gradient(
        115deg,
        #142b49,
        #123b55,
        #15516a
    );
    padding: 35px;
    border-radius: 20px;
    border: 1px solid rgba(125,211,252,0.22);
    box-shadow: 0 12px 35px rgba(0,0,0,0.25);
    margin-bottom: 25px;
}

.hero-title {
    font-size: 35px;
    font-weight: 800;
    color: #ffffff;
    margin-bottom: 10px;
}

.hero-subtitle {
    font-size: 15px;
    color: #c4e4f5;
    line-height: 1.8;
}

.section-card {
    background: linear-gradient(145deg,#172a42,#132238);
    border: 1px solid rgba(148,163,184,0.18);
    border-radius: 16px;
    padding: 20px;
    margin: 10px 0;
}

div[data-testid="stMetric"] {
    background: linear-gradient(145deg,#172a42,#132238);
    border: 1px solid rgba(148,163,184,0.18);
    border-radius: 15px;
    padding: 18px 20px;
    box-shadow: 0 5px 18px rgba(0,0,0,0.15);
}

div[data-testid="stMetricLabel"] {
    color: #a9bfd8 !important;
}

div[data-testid="stMetricValue"] {
    color: #67d5ff !important;
    font-weight: 800;
}

.stButton > button {
    background: linear-gradient(100deg,#087ea4,#2563eb);
    color: white !important;
    border: none;
    border-radius: 11px;
    padding: 12px 22px;
    font-weight: 700;
}

.stButton > button:hover {
    background: linear-gradient(100deg,#0891b2,#3b82f6);
    border: none;
    transform: translateY(-2px);
}

[data-testid="stFileUploader"] {
    background: #14243a;
    border: 1px dashed #3987ad;
    border-radius: 15px;
    padding: 15px;
}

[data-testid="stDataFrame"] {
    border: 1px solid rgba(148,163,184,0.18);
    border-radius: 12px;
    overflow: hidden;
}

[data-testid="stImage"] img {
    border-radius: 13px;
    border: 1px solid rgba(148,163,184,0.18);
}

button[data-baseweb="tab"] {
    color: #b9cce2;
    font-weight: 600;
}

hr {
    border-color: rgba(148,163,184,0.18);
}

[data-testid="stAlert"] {
    border-radius: 12px;
}

[data-testid="stProgressBar"] > div > div {
    background: linear-gradient(90deg,#06b6d4,#3b82f6);
}

.sidebar-brand {
    font-size: 27px;
    font-weight: 800;
    color: #67d5ff;
}

.sidebar-subtitle {
    font-size: 11px;
    letter-spacing: 2px;
    color: #91a9c5;
}

.footer-text {
    text-align: center;
    color: #8299b4;
    font-size: 12px;
    padding: 25px;
    border-top: 1px solid rgba(148,163,184,0.15);
    line-height: 2;
}

.small-note {
    color: #91a9c5;
    font-size: 12px;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# 3. DASHBOARD HEADER
# ==================================================

st.markdown("""
<div class="hero-card">
    <div class="hero-title">
        🚁 UAV Intelligence Platform
    </div>
    <div class="hero-subtitle">
        AI-Driven Context-Aware Emergency Landing Zone Assessment
        <br>
        Computer Vision &nbsp; • &nbsp;
        Terrain Understanding &nbsp; • &nbsp;
        Visual Risk Analysis
        <br><br>
        <span style="color:#67d5ff;font-weight:600;">
            RESEARCH PROTOTYPE | DEEP LEARNING | UAV PERCEPTION
        </span>
    </div>
</div>
""", unsafe_allow_html=True)

top1, top2, top3 = st.columns(3)

top1.metric("AI Modules", "05", "Implemented")
top2.metric("Semantic Classes", "24", "Custom Dataset")
top3.metric("Semantic Architecture", "DeepLabV3", "ResNet50")

st.divider()


# ==================================================
# 4. DEVICE CONFIGURATION
# ==================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ==================================================
# 5. LOAD YOLO MODELS
# ==================================================

@st.cache_resource
def load_detection_model():
    return YOLO(str(BASE_DIR / "yolov8n.pt"))


@st.cache_resource
def load_instance_model():
    return YOLO(str(BASE_DIR / "yolov8n-seg.pt"))


# ==================================================
# 6. DOWNLOAD AND LOAD DEEPLABV3 MODEL
# ==================================================

def download_semantic_checkpoint():

    CHECKPOINT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    if CHECKPOINT_PATH.exists():
        return

    temp_path = CHECKPOINT_PATH.with_suffix(
        ".pth.download"
    )

    try:

        st.info(
            "Downloading trained DeepLabV3 model "
            "from GitHub Release. Please wait..."
        )

        progress = st.progress(0)
        status = st.empty()

        request = urllib.request.Request(
            MODEL_URL,
            headers={
                "User-Agent": "UAV-Intelligence-Platform"
            }
        )

        sha256 = hashlib.sha256()
        downloaded = 0

        with urllib.request.urlopen(
            request,
            timeout=120
        ) as response:

            total_size = int(
                response.headers.get(
                    "Content-Length",
                    0
                )
            )

            with open(temp_path, "wb") as output:

                while True:

                    chunk = response.read(
                        1024 * 1024
                    )

                    if not chunk:
                        break

                    output.write(chunk)
                    sha256.update(chunk)

                    downloaded += len(chunk)

                    if total_size:

                        percentage = min(
                            int(downloaded * 100 / total_size),
                            100
                        )

                        progress.progress(percentage)

                        status.text(
                            f"Downloaded {downloaded / (1024**2):.1f} MB "
                            f"of {total_size / (1024**2):.1f} MB"
                        )

        if sha256.hexdigest() != EXPECTED_SHA256:

            raise ValueError(
                "SHA-256 verification failed. "
                "The downloaded checkpoint may be corrupted."
            )

        temp_path.replace(CHECKPOINT_PATH)

        progress.progress(100)
        status.success(
            "DeepLabV3 model downloaded and verified."
        )

    except Exception as error:

        if temp_path.exists():
            temp_path.unlink()

        raise RuntimeError(
            f"Semantic model download failed: {error}"
        ) from error


@st.cache_resource
def load_semantic_model():

    download_semantic_checkpoint()

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    if "model_state_dict" in checkpoint:

        state_dict = checkpoint["model_state_dict"]

    elif "state_dict" in checkpoint:

        state_dict = checkpoint["state_dict"]

    else:

        raise KeyError(
            "Checkpoint does not contain model_state_dict "
            "or state_dict."
        )

    model = deeplabv3_resnet50(
        weights=None,
        weights_backbone=None,
        aux_loss=True
    )

    model.classifier[4] = nn.Conv2d(
        256,
        24,
        kernel_size=1
    )

    model.load_state_dict(
        state_dict,
        strict=True
    )

    model.to(DEVICE)
    model.eval()

    class_names = checkpoint.get(
        "class_names",
        checkpoint.get("classes", None)
    )

    mean = checkpoint.get(
        "mean",
        [0.485, 0.456, 0.406]
    )

    std = checkpoint.get(
        "std",
        [0.229, 0.224, 0.225]
    )

    image_size = checkpoint.get(
        "image_size",
        512
    )

    if isinstance(image_size, (list, tuple)):
        image_size = int(image_size[0])
    else:
        image_size = int(image_size)

    if class_names is None:
        raise KeyError(
            "Class names were not found in the model checkpoint."
        )

    if len(class_names) != 24:
        raise ValueError(
            f"Expected 24 class names, found {len(class_names)}."
        )

    return (
        model,
        checkpoint,
        class_names,
        mean,
        std,
        image_size
    )


# ==================================================
# 7. LOAD CLASS METADATA
# ==================================================

@st.cache_data
def load_class_metadata():

    # Use original dataset colour metadata if available.
    if CLASS_CSV_PATH.exists():

        df = pd.read_csv(CLASS_CSV_PATH)

        df.columns = [
            str(column).strip().lower()
            for column in df.columns
        ]

        required_columns = [
            "name",
            "r",
            "g",
            "b"
        ]

        for column in required_columns:

            if column not in df.columns:

                raise ValueError(
                    f"Required column '{column}' "
                    "missing from class_dict_seg.csv."
                )

        if len(df) != 24:

            raise ValueError(
                f"Expected 24 dataset classes, found {len(df)}."
            )

        class_colors = {}

        for class_id, row in df.iterrows():

            class_colors[int(class_id)] = [
                int(row["r"]),
                int(row["g"]),
                int(row["b"])
            ]

        return class_colors

    # Fallback colours for Streamlit Cloud
    # when the original dataset CSV is unavailable.

    rng = np.random.default_rng(42)

    class_colors = {}

    class_colors[0] = [0, 0, 0]

    for class_id in range(1, 24):

        class_colors[class_id] = [
            int(value)
            for value in rng.integers(
                50,
                256,
                size=3
            )
        ]

    return class_colors


# ==================================================
# 8. LOAD ALL MODELS
# ==================================================

try:

    with st.spinner("Initializing AI models..."):

        detection_model = load_detection_model()

        segmentation_model = load_instance_model()

        (
            semantic_model,
            semantic_checkpoint,
            semantic_class_names,
            NORMALIZATION_MEAN,
            NORMALIZATION_STD,
            IMAGE_SIZE
        ) = load_semantic_model()

        SEMANTIC_COLORS = load_class_metadata()

    CLASS_NAMES = {
        class_id: str(class_name)
        for class_id, class_name in enumerate(
            semantic_class_names
        )
    }

    st.success(
        "All three AI models initialized successfully."
    )

    st.caption(
        f"Device: {DEVICE}  |  "
        f"Input Size: {IMAGE_SIZE} × {IMAGE_SIZE}  |  "
        f"Semantic Classes: {len(CLASS_NAMES)}"
    )

except Exception as error:

    st.error(
        f"Model initialization failed: {error}"
    )

    st.exception(error)

    st.stop()


# ==================================================
# 9. SEMANTIC SEGMENTATION INFERENCE
# ==================================================

def predict_semantic_mask(image):

    original_width, original_height = image.size

    resized_image = image.resize(
        (IMAGE_SIZE, IMAGE_SIZE),
        Image.Resampling.BILINEAR
    )

    image_array = np.asarray(
        resized_image,
        dtype=np.float32
    ) / 255.0

    tensor = torch.from_numpy(
        image_array
    ).permute(2, 0, 1)

    mean = torch.tensor(
        NORMALIZATION_MEAN,
        dtype=torch.float32
    ).view(3, 1, 1)

    std = torch.tensor(
        NORMALIZATION_STD,
        dtype=torch.float32
    ).view(3, 1, 1)

    tensor = (
        (tensor - mean) / std
    ).unsqueeze(0)

    tensor = tensor.to(DEVICE)

    with torch.no_grad():

        predictions = semantic_model(tensor)

        logits = predictions["out"]

        class_mask = torch.argmax(
            logits,
            dim=1
        ).squeeze(0)

    class_mask = (
        class_mask.cpu().numpy().astype(np.uint8)
    )

    class_mask = cv2.resize(
        class_mask,
        (original_width, original_height),
        interpolation=cv2.INTER_NEAREST
    )

    return class_mask


# ==================================================
# 10. HELPER FUNCTIONS
# ==================================================

def generate_semantic_visualization(
    image_array,
    class_mask
):

    height, width = image_array.shape[:2]

    if class_mask.shape != (height, width):

        class_mask = cv2.resize(
            class_mask.astype(np.uint8),
            (width, height),
            interpolation=cv2.INTER_NEAREST
        )

    color_mask = np.zeros_like(
        image_array,
        dtype=np.uint8
    )

    for class_id, color in SEMANTIC_COLORS.items():

        color_mask[class_mask == class_id] = color

    overlay = cv2.addWeighted(
        image_array,
        0.55,
        color_mask,
        0.45,
        0
    )

    return color_mask, overlay


def calculate_class_percentages(
    class_mask,
    class_names
):

    total_pixels = class_mask.size

    results = []

    for class_id, class_name in class_names.items():

        pixel_count = int(
            np.sum(class_mask == int(class_id))
        )

        if pixel_count > 0:

            percentage = (
                pixel_count / total_pixels
            ) * 100

            results.append({

                "Terrain / Object Class": class_name,

                "Pixel Count": pixel_count,

                "Area Percentage": round(
                    percentage,
                    2
                )

            })

    return pd.DataFrame(results)


# ==================================================
# 11. LANDING ZONE ASSESSMENT
# ==================================================

def assess_landing_zone(
    class_mask,
    class_names
):

    total_pixels = class_mask.size

    if total_pixels == 0:
        return {}, 0, "Unknown"

    percentages = {}

    for class_id, class_name in class_names.items():

        percentages[class_name] = (
            np.sum(class_mask == int(class_id))
            / total_pixels
        ) * 100

    candidate_surface = (
        percentages.get("paved-area", 0)
        + percentages.get("grass", 0)
        + percentages.get("dirt", 0)
        + percentages.get("gravel", 0)
    )

    vegetation = percentages.get("vegetation", 0)
    buildings = percentages.get("roof", 0)
    walls = percentages.get("wall", 0)
    windows = percentages.get("window", 0)
    doors = percentages.get("door", 0)

    fences = (
        percentages.get("fence", 0)
        + percentages.get("fence-pole", 0)
    )

    people = percentages.get("person", 0)
    dogs = percentages.get("dog", 0)
    cars = percentages.get("car", 0)
    bicycles = percentages.get("bicycle", 0)

    trees = (
        percentages.get("tree", 0)
        + percentages.get("bald-tree", 0)
    )

    water = (
        percentages.get("water", 0)
        + percentages.get("pool", 0)
    )

    rocks = percentages.get("rocks", 0)
    obstacles = percentages.get("obstacle", 0)

    visual_risk = (
        vegetation * 0.25
        + buildings * 0.80
        + walls * 0.65
        + windows * 0.50
        + doors * 0.50
        + fences * 0.50
        + people * 1.00
        + dogs * 0.80
        + cars * 0.80
        + bicycles * 0.50
        + trees * 0.70
        + water * 1.00
        + rocks * 0.60
        + obstacles * 0.90
    )

    visual_risk = min(
        100,
        max(0, visual_risk)
    )

    if visual_risk < 20:
        risk_category = "Lower Visual Risk"

    elif visual_risk < 40:
        risk_category = "Moderate Visual Risk"

    elif visual_risk < 60:
        risk_category = "High Visual Risk"

    else:
        risk_category = "Very High Visual Risk"

    results = {

        "Candidate Surface Pixels (%)": round(
            candidate_surface,
            2
        ),

        "Vegetation (%)": round(
            vegetation,
            2
        ),

        "Buildings / Roof (%)": round(
            buildings,
            2
        ),

        "People (%)": round(
            people,
            2
        ),

        "Vehicles (%)": round(
            cars + bicycles,
            2
        ),

        "Water / Pool (%)": round(
            water,
            2
        ),

        "Trees (%)": round(
            trees,
            2
        ),

        "Rocks (%)": round(
            rocks,
            2
        ),

        "Other Obstacles (%)": round(
            obstacles,
            2
        ),

        "Experimental Visual Risk Score": round(
            visual_risk,
            2
        ),

        "Risk Category": risk_category
    }

    return results, visual_risk, risk_category


# ==================================================
# 12. SIDEBAR
# ==================================================

st.sidebar.markdown("""
<div style="padding:15px 5px 20px 5px;">
    <div class="sidebar-brand">🚁 UAV AI</div>
    <div class="sidebar-subtitle">
        INTELLIGENCE DASHBOARD
    </div>
</div>
""", unsafe_allow_html=True)

st.sidebar.divider()

st.sidebar.markdown("### ⚙️ Analysis Settings")

confidence = st.sidebar.slider(
    "Detection Confidence",
    min_value=0.10,
    max_value=0.95,
    value=0.40,
    step=0.05
)

st.sidebar.divider()

st.sidebar.markdown("### 🧠 AI Modules")

st.sidebar.markdown("""
🟢 Object Detection

🟢 Instance Segmentation

🟢 Semantic Segmentation

🟢 Landing Zone Assessment

🟢 Experimental Risk Scoring
""")

st.sidebar.divider()

st.sidebar.markdown("### 🔬 Research Roadmap")

st.sidebar.markdown("""
🟡 Robustness Testing

🟡 UAV Simulation

🟡 Extended Evaluation
""")

st.sidebar.info(
    "Preliminary research prototype. "
    "Not approved for real-world autonomous landing."
)

st.sidebar.caption(
    f"Processing Device: {DEVICE}"
)


# ==================================================
# 13. IMAGE INPUT
# ==================================================

st.markdown("## 📷 UAV Image Analysis")

st.markdown(
    "Upload an aerial image to perform AI-based perception "
    "and preliminary visual landing-zone assessment."
)

uploaded_file = st.file_uploader(
    "Upload an aerial or UAV image",
    type=["jpg", "jpeg", "png"]
)


# ==================================================
# 14. IMAGE ANALYSIS
# ==================================================

if uploaded_file is not None:

    try:

        image = Image.open(
            uploaded_file
        ).convert("RGB")

        image_array = np.array(image)

    except Exception as error:

        st.error(
            f"Could not read uploaded image: {error}"
        )

        st.stop()

    st.markdown("### 🖼️ Uploaded Image")

    image_col1, image_col2 = st.columns([2, 1])

    with image_col1:

        st.image(
            image_array,
            caption="Original UAV Image",
            width="stretch"
        )

    with image_col2:

        st.markdown("#### Image Information")

        st.metric(
            "Image Width",
            f"{image.width} px"
        )

        st.metric(
            "Image Height",
            f"{image.height} px"
        )

        st.metric(
            "Total Pixels",
            f"{image.width * image.height:,}"
        )

    st.divider()

    analyze_button = st.button(
        "🚀 RUN COMPLETE AI ANALYSIS",
        type="primary",
        width="stretch"
    )

    if analyze_button:

        total_start_time = time.time()

        # ==========================================
        # MODULE 1: OBJECT DETECTION
        # ==========================================

        st.markdown(
            "## 🔍 Module 1 — Object Detection"
        )

        st.caption(
            "YOLOv8-based detection of potential objects and obstacles."
        )

        with st.spinner(
            "Running YOLOv8 Object Detection..."
        ):

            start_time = time.time()

            detection_results = detection_model.predict(
                source=image_array,
                conf=confidence,
                verbose=False
            )

            detection_time = (
                time.time() - start_time
            )

            detection_result = detection_results[0]

            detection_output = detection_result.plot()

            detection_output = cv2.cvtColor(
                detection_output,
                cv2.COLOR_BGR2RGB
            )

        st.image(
            detection_output,
            caption="Object Detection Visualization",
            width="stretch"
        )

        detections = []

        if detection_result.boxes is not None:

            for box in detection_result.boxes:

                class_id = int(box.cls[0])

                class_name = detection_model.names[class_id]

                confidence_score = float(box.conf[0])

                x1, y1, x2, y2 = (
                    box.xyxy[0].cpu().numpy()
                )

                detections.append({

                    "Object": class_name,

                    "Confidence": round(
                        confidence_score,
                        3
                    ),

                    "X1": round(float(x1), 1),

                    "Y1": round(float(y1), 1),

                    "X2": round(float(x2), 1),

                    "Y2": round(float(y2), 1)

                })

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Detected Objects",
            len(detections)
        )

        col2.metric(
            "Inference Time",
            f"{detection_time:.3f} sec"
        )

        col3.metric(
            "Image Resolution",
            f"{image.width} × {image.height}"
        )

        with st.expander(
            "📋 View Object Detection Details"
        ):

            if detections:

                detection_df = pd.DataFrame(detections)

                st.dataframe(
                    detection_df,
                    width="stretch",
                    hide_index=True
                )

            else:

                st.warning(
                    "No objects detected at the selected "
                    "confidence threshold."
                )

        st.divider()


        # ==========================================
        # MODULE 2: INSTANCE SEGMENTATION
        # ==========================================

        st.markdown(
            "## 🎯 Module 2 — Instance Segmentation"
        )

        st.caption(
            "Pixel-level masks for individually detected objects."
        )

        with st.spinner(
            "Generating instance segmentation masks..."
        ):

            segmentation_start = time.time()

            segmentation_results = (
                segmentation_model.predict(
                    source=image_array,
                    conf=confidence,
                    verbose=False
                )
            )

            segmentation_time = (
                time.time() - segmentation_start
            )

            segmentation_result = segmentation_results[0]

            segmentation_output = (
                segmentation_result.plot()
            )

            segmentation_output = cv2.cvtColor(
                segmentation_output,
                cv2.COLOR_BGR2RGB
            )

        st.image(
            segmentation_output,
            caption="Instance Segmentation Visualization",
            width="stretch"
        )

        segmentation_details = []

        if segmentation_result.boxes is not None:

            for box in segmentation_result.boxes:

                class_id = int(box.cls[0])

                class_name = (
                    segmentation_model.names[class_id]
                )

                confidence_score = float(box.conf[0])

                segmentation_details.append({

                    "Object": class_name,

                    "Confidence": round(
                        confidence_score,
                        3
                    )

                })

        segmentation_count = len(
            segmentation_details
        )

        masks_generated = (
            segmentation_result.masks is not None
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Segmented Objects",
            segmentation_count
        )

        col2.metric(
            "Inference Time",
            f"{segmentation_time:.3f} sec"
        )

        col3.metric(
            "Masks Generated",
            "Yes" if masks_generated else "No"
        )

        with st.expander(
            "📋 View Instance Segmentation Details"
        ):

            if segmentation_details:

                segmentation_df = pd.DataFrame(
                    segmentation_details
                )

                st.dataframe(
                    segmentation_df,
                    width="stretch",
                    hide_index=True
                )

            else:

                st.warning(
                    "No instance segmentation masks generated."
                )

        st.divider()


        # ==========================================
        # MODULE 3: SEMANTIC SEGMENTATION
        # ==========================================

        st.markdown(
            "## 🌍 Module 3 — Terrain Semantic Segmentation"
        )

        st.caption(
            "Custom-trained DeepLabV3-ResNet50 model "
            "for 24 terrain and environmental classes."
        )

        with st.spinner(
            "Running trained DeepLabV3 semantic segmentation..."
        ):

            semantic_start = time.time()

            class_mask = predict_semantic_mask(image)

            semantic_time = (
                time.time() - semantic_start
            )

            color_mask, semantic_overlay = (
                generate_semantic_visualization(
                    image_array,
                    class_mask
                )
            )

        tab1, tab2 = st.tabs([
            "🎨 Semantic Class Mask",
            "🖼️ Original + Overlay"
        ])

        with tab1:

            st.image(
                color_mask,
                caption="Predicted Semantic Class Mask",
                width="stretch"
            )

        with tab2:

            st.image(
                semantic_overlay,
                caption="Semantic Overlay",
                width="stretch"
            )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Inference Time",
            f"{semantic_time:.3f} sec"
        )

        col2.metric(
            "Identified Classes",
            len(np.unique(class_mask))
        )

        col3.metric(
            "Total Dataset Classes",
            len(CLASS_NAMES)
        )

        st.markdown(
            "### 📊 Terrain Class Distribution"
        )

        class_df = calculate_class_percentages(
            class_mask,
            CLASS_NAMES
        )

        if not class_df.empty:

            distribution_col1, distribution_col2 = (
                st.columns([1, 1])
            )

            with distribution_col1:

                st.dataframe(
                    class_df,
                    width="stretch",
                    hide_index=True
                )

            with distribution_col2:

                st.bar_chart(
                    class_df.set_index(
                        "Terrain / Object Class"
                    )["Area Percentage"],
                    horizontal=True
                )

        with st.expander(
            "🎨 View Semantic Color Legend"
        ):

            legend_data = []

            for class_id, class_name in CLASS_NAMES.items():

                color = SEMANTIC_COLORS.get(
                    int(class_id),
                    [128, 128, 128]
                )

                legend_data.append({

                    "Class ID": class_id,

                    "Class": class_name,

                    "Color (RGB)": str(color)

                })

            st.dataframe(
                pd.DataFrame(legend_data),
                width="stretch",
                hide_index=True
            )

        st.divider()


        # ==========================================
        # MODULE 4: LANDING ZONE ASSESSMENT
        # ==========================================

        st.markdown(
            "## 🛬 Module 4 — Visual Landing Zone Assessment"
        )

        st.caption(
            "Preliminary identification of visually potential "
            "landing surfaces using semantic segmentation."
        )

        (
            assessment,
            visual_risk,
            risk_category
        ) = assess_landing_zone(
            class_mask,
            CLASS_NAMES
        )

        col1, col2 = st.columns(2)

        col1.metric(
            "Potential Surface Area",
            f"{assessment['Candidate Surface Pixels (%)']:.2f}%"
        )

        col2.metric(
            "Vegetation Coverage",
            f"{assessment['Vegetation (%)']:.2f}%"
        )

        st.markdown(
            "### 📋 Surface Assessment Results"
        )

        assessment_df = pd.DataFrame([

            {
                "Assessment Metric": key,
                "Value": value
            }

            for key, value in assessment.items()

        ])

        st.dataframe(
            assessment_df,
            width="stretch",
            hide_index=True
        )

        st.info("""
        Paved areas, grass, dirt, and gravel are treated as
        visually identified candidate surface classes.

        Their presence does not establish physical suitability,
        ground firmness, slope, clearance, or safe landing.
        """)

        st.divider()


        # ==========================================
        # MODULE 5: EXPERIMENTAL RISK SCORING
        # ==========================================

        st.markdown(
            "## ⚠️ Module 5 — Experimental Visual Risk Scoring"
        )

        st.caption(
            "Heuristic visual risk summary based on semantic class proportions."
        )

        risk_col1, risk_col2 = st.columns(2)

        risk_col1.metric(
            "Experimental Visual Risk Score",
            f"{visual_risk:.2f} / 100"
        )

        risk_col2.metric(
            "Visual Risk Category",
            risk_category
        )

        st.progress(
            int(visual_risk)
        )

        detected_people = sum(
            1 for item in detections
            if item["Object"] == "person"
        )

        detected_vehicles = sum(
            1 for item in detections
            if item["Object"] in [
                "car",
                "truck",
                "bus",
                "motorcycle",
                "bicycle"
            ]
        )

        st.markdown(
            "### 🚧 Detected Potential Hazards"
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Detected People",
            detected_people
        )

        col2.metric(
            "Detected Vehicles",
            detected_vehicles
        )

        col3.metric(
            "Total Detected Objects",
            len(detections)
        )

        st.warning("""
        This score uses semantic pixel proportions only.
        Object detections are displayed separately and are not
        incorporated into the score.

        It does not calculate actual obstacle distance,
        landing-zone dimensions, ground firmness, slope,
        wind, UAV altitude, or physical clearance.
        """)

        st.divider()


        # ==========================================
        # MODEL PERFORMANCE COMPARISON
        # ==========================================

        st.markdown(
            "## 📊 Model Performance Comparison"
        )

        comparison_df = pd.DataFrame({

            "Performance Metric": [
                "Detected / Segmented Objects",
                "Inference Time (seconds)"
            ],

            "Module 1 - Object Detection": [
                len(detections),
                round(detection_time, 4)
            ],

            "Module 2 - Instance Segmentation": [
                segmentation_count,
                round(segmentation_time, 4)
            ],

            "Module 3 - Semantic Segmentation": [
                len(np.unique(class_mask)),
                round(semantic_time, 4)
            ]

        })

        st.dataframe(
            comparison_df,
            width="stretch",
            hide_index=True
        )

        total_time = (
            time.time() - total_start_time
        )

        st.metric(
            "Total Analysis Time",
            f"{total_time:.3f} seconds"
        )

        st.divider()


        # ==========================================
        # RESEARCH LIMITATIONS
        # ==========================================

        st.markdown(
            "## ⚠️ Research Limitations"
        )

        with st.expander(
            "View Model Evaluation and Research Limitations",
            expanded=True
        ):

            st.markdown("""
            **Custom DeepLabV3-ResNet50 — Held-out Evaluation**

            | Metric | Result |
            |---|---:|
            | Pixel Accuracy | 82.73% |
            | Mean IoU | 30.60% |
            | Mean Dice | 37.60% |
            | Held-out Test Images | 40 |

            **Current Research Limitations**

            1. The custom model was trained on the Semantic Drone Dataset.
            2. Performance varies across semantic classes.
            3. Some small and less frequent classes remain challenging.
            4. Further validation on diverse real-world UAV imagery is required.
            5. RGB images cannot independently establish ground strength,
               firmness, or stability.
            6. Obstacle distance, spatial clearance, uncertainty,
               low-light robustness, shadows, and motion blur require
               further research and evaluation.
            7. The current risk score is experimental and must not
               be used for actual autonomous landing.
            """)


else:

    st.markdown("""
    <div class="section-card">
        <h3>🛰️ Ready for UAV Image Analysis</h3>
        <p>
            Upload an aerial or UAV image to start the AI perception
            pipeline and preliminary landing-zone assessment.
        </p>
        <p style="color:#67d5ff;">
            Object Detection → Instance Segmentation →
            Semantic Segmentation → Landing Assessment → Risk Analysis
        </p>
    </div>
    """, unsafe_allow_html=True)


# ==================================================
# 15. PROJECT DEVELOPMENT ROADMAP
# ==================================================

st.divider()

st.markdown(
    "## 🧪 Research Prototype Development Roadmap"
)

roadmap_df = pd.DataFrame({

    "Module": [
        "01",
        "02",
        "03",
        "04",
        "05",
        "06",
        "07"
    ],

    "Research Component": [
        "UAV Image-Based Object Detection",
        "Object Instance Segmentation",
        "Custom DeepLabV3 Semantic Segmentation",
        "Visual Landing Zone Assessment",
        "Experimental Visual Risk Scoring",
        "Robustness Testing (Low Light, Shadows, Blur)",
        "Performance Evaluation and UAV Simulation"
    ],

    "Status": [
        "Implemented",
        "Implemented",
        "Trained and Integrated",
        "Preliminary Implementation",
        "Preliminary Implementation",
        "Planned",
        "Planned"
    ]

})

st.dataframe(
    roadmap_df,
    width="stretch",
    hide_index=True
)


# ==================================================
# 16. FOOTER
# ==================================================

st.markdown("""
<div class="footer-text">
    <b style="color:#67d5ff;">
        🚁 UAV INTELLIGENCE PLATFORM
    </b>
    <br>
    AI-Driven Context-Aware Emergency Landing Zone Assessment
    <br>
    Computer Vision | Deep Learning | Risk-Aware Decision Support
    <br><br>
    Research Demonstration — Not for Operational Flight Use
</div>
""", unsafe_allow_html=True)
