
import streamlit as st
import cv2
import pandas as pd
import numpy as np
from PIL import Image
from ultralytics import YOLO
import time

# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Civilian UAV Emergency Landing AI",
    page_icon="🚁",
    layout="wide"
)

st.title("🚁 Civilian UAV Emergency Landing Assessment")

st.markdown(
    """
    AI-based visual perception and preliminary context-aware
    emergency landing assessment for civilian UAVs.
    """
)

st.divider()


# ==================================================
# 2. LOAD AI MODELS
# ==================================================

@st.cache_resource
def load_detection_model():
    return YOLO("yolov8n.pt")


@st.cache_resource
def load_instance_model():
    return YOLO("yolov8n-seg.pt")


@st.cache_resource
def load_semantic_model():
    return YOLO("yolo26n-sem.pt")


with st.spinner("Loading AI models..."):
    detection_model = load_detection_model()
    segmentation_model = load_instance_model()
    semantic_model = load_semantic_model()

st.success("All three AI models loaded successfully!")


# ==================================================
# 3. SEMANTIC CLASS COLORS
# ==================================================

SEMANTIC_COLORS = {
    0: [128, 64, 128],    # Road
    1: [244, 35, 232],    # Sidewalk
    2: [70, 70, 70],      # Building
    3: [102, 102, 156],  # Wall
    4: [190, 153, 153],  # Fence
    5: [153, 153, 153],  # Pole
    6: [250, 170, 30],    # Traffic light
    7: [220, 220, 0],     # Traffic sign
    8: [107, 142, 35],    # Vegetation
    9: [152, 251, 152],  # Terrain
    10: [70, 130, 180],   # Sky
    11: [220, 20, 60],    # Person
    12: [255, 0, 0],      # Rider
    13: [0, 0, 142],      # Car
    14: [0, 0, 70],       # Truck
    15: [0, 60, 100],     # Bus
    16: [0, 80, 100],     # Train
    17: [0, 0, 230],      # Motorcycle
    18: [119, 11, 32]     # Bicycle
}


# ==================================================
# 4. HELPER FUNCTIONS
# ==================================================

def generate_semantic_visualization(image_array, class_mask):

    height, width = image_array.shape[:2]

    if class_mask.shape != (height, width):
        class_mask = cv2.resize(
            class_mask.astype(np.uint8),
            (width, height),
            interpolation=cv2.INTER_NEAREST
        )

    color_mask = np.zeros_like(image_array)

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


def calculate_class_percentages(class_mask, class_names):

    total_pixels = class_mask.size
    results = []

    for class_id, class_name in class_names.items():

        pixel_count = int(np.sum(class_mask == int(class_id)))

        if pixel_count > 0:

            percentage = (
                pixel_count / total_pixels
            ) * 100

            results.append({
                "Terrain / Object Class": class_name,
                "Pixel Count": pixel_count,
                "Area Percentage": round(percentage, 2)
            })

    return pd.DataFrame(results)


def assess_landing_zone(class_mask, class_names):

    total_pixels = class_mask.size

    if total_pixels == 0:
        return {}, 0, "Unknown"

    percentages = {}

    for class_id, class_name in class_names.items():

        percentages[class_name] = (
            np.sum(class_mask == int(class_id))
            / total_pixels
        ) * 100

    # Visually identified candidate surface classes.
    candidate_surface = (
        percentages.get("road", 0)
        + percentages.get("terrain", 0)
    )

    vegetation = percentages.get("vegetation", 0)
    buildings = percentages.get("building", 0)
    walls = percentages.get("wall", 0)
    fences = percentages.get("fence", 0)
    people = percentages.get("person", 0)
    riders = percentages.get("rider", 0)
    cars = percentages.get("car", 0)
    trucks = percentages.get("truck", 0)
    buses = percentages.get("bus", 0)
    motorcycles = percentages.get("motorcycle", 0)
    bicycles = percentages.get("bicycle", 0)

    # Experimental visual risk score.
    # This is NOT a physically validated landing-safety model.

    visual_risk = (
        vegetation * 0.25
        + buildings * 0.80
        + walls * 0.65
        + fences * 0.50
        + people * 1.00
        + riders * 1.00
        + cars * 0.80
        + trucks * 0.80
        + buses * 0.80
        + motorcycles * 0.70
        + bicycles * 0.50
    )

    visual_risk = min(100, max(0, visual_risk))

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
            candidate_surface, 2
        ),
        "Vegetation (%)": round(vegetation, 2),
        "Buildings (%)": round(buildings, 2),
        "People (%)": round(people + riders, 2),
        "Vehicles (%)": round(
            cars + trucks + buses + motorcycles + bicycles, 2
        ),
        "Experimental Visual Risk Score": round(
            visual_risk, 2
        ),
        "Risk Category": risk_category
    }

    return results, visual_risk, risk_category


# ==================================================
# 5. SIDEBAR SETTINGS
# ==================================================

st.sidebar.title("⚙️ Analysis Settings")

confidence = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.10,
    max_value=0.95,
    value=0.40,
    step=0.05
)

st.sidebar.divider()

st.sidebar.subheader("Available Modules")

st.sidebar.markdown(
    """
    ✅ Module 1: Object Detection

    ✅ Module 2: Instance Segmentation

    ✅ Module 3: Semantic Segmentation

    ✅ Module 4: Landing Zone Assessment

    ✅ Module 5: Experimental Risk Scoring

    🔜 Module 6: Robustness Testing

    🔜 Module 7: UAV Simulation and Evaluation
    """
)

st.sidebar.info(
    "Preliminary research prototype. "
    "Not approved for real-world autonomous landing."
)


# ==================================================
# 6. IMAGE UPLOAD
# ==================================================

st.header("📷 UAV Image Input")

uploaded_file = st.file_uploader(
    "Upload an aerial or UAV image",
    type=["jpg", "jpeg", "png"]
)


# ==================================================
# 7. IMAGE ANALYSIS
# ==================================================

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    image_array = np.array(image)

    st.subheader("Original UAV Image")

    st.image(
        image_array,
        caption="Uploaded aerial image",
        width="stretch"
    )

    st.write(
        f"Image Resolution: {image.width} × {image.height}"
    )

    analyze_button = st.button(
        "🚀 Analyze UAV Image",
        type="primary",
        width="stretch"
    )

    if analyze_button:

        total_start_time = time.time()

        # ==================================================
        # MODULE 1: OBJECT DETECTION
        # ==================================================

        st.divider()

        st.header("🔍 Module 1: Object Detection")

        st.write(
            "Detecting potential obstacles and objects "
            "in the uploaded aerial image."
        )

        with st.spinner("Running YOLOv8 Object Detection..."):

            start_time = time.time()

            detection_results = detection_model.predict(
                source=image_array,
                conf=confidence,
                verbose=False
            )

            detection_time = time.time() - start_time

            detection_result = detection_results[0]

            detection_output = detection_result.plot()

            detection_output = cv2.cvtColor(
                detection_output,
                cv2.COLOR_BGR2RGB
            )

        st.subheader("Object Detection Visualization")

        st.image(
            detection_output,
            caption="YOLOv8 Object Detection Results",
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
                    "Confidence": round(confidence_score, 3),
                    "X1": round(float(x1), 1),
                    "Y1": round(float(y1), 1),
                    "X2": round(float(x2), 1),
                    "Y2": round(float(y2), 1)
                })

        col1, col2, col3 = st.columns(3)

        col1.metric("Detected Objects", len(detections))

        col2.metric(
            "Inference Time",
            f"{detection_time:.3f} sec"
        )

        col3.metric(
            "Image Resolution",
            f"{image.width} × {image.height}"
        )

        st.subheader("Object Detection Details")

        if detections:

            detection_df = pd.DataFrame(detections)

            st.dataframe(
                detection_df,
                width="stretch",
                hide_index=True
            )

        else:

            st.warning(
                "No objects detected at the selected confidence threshold."
            )


        # ==================================================
        # MODULE 2: INSTANCE SEGMENTATION
        # ==================================================

        st.divider()

        st.header("🎯 Module 2: Instance Segmentation")

        st.write(
            "Generating pixel-level masks for individually "
            "detected objects."
        )

        with st.spinner("Generating instance segmentation masks..."):

            segmentation_start = time.time()

            segmentation_results = segmentation_model.predict(
                source=image_array,
                conf=confidence,
                verbose=False
            )

            segmentation_time = (
                time.time() - segmentation_start
            )

            segmentation_result = segmentation_results[0]

            segmentation_output = segmentation_result.plot()

            segmentation_output = cv2.cvtColor(
                segmentation_output,
                cv2.COLOR_BGR2RGB
            )

        st.subheader("Instance Segmentation Visualization")

        st.image(
            segmentation_output,
            caption="YOLOv8 Instance Segmentation Results",
            width="stretch"
        )

        segmentation_details = []

        if segmentation_result.boxes is not None:

            for box in segmentation_result.boxes:

                class_id = int(box.cls[0])

                class_name = segmentation_model.names[class_id]

                confidence_score = float(box.conf[0])

                segmentation_details.append({
                    "Object": class_name,
                    "Confidence": round(confidence_score, 3)
                })

        segmentation_count = len(segmentation_details)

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

        st.subheader("Instance Segmentation Details")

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


        # ==================================================
        # MODULE 3: SEMANTIC SEGMENTATION
        # ==================================================

        st.divider()

        st.header("🌍 Module 3: Terrain Semantic Segmentation")

        st.write(
            "Identifying terrain and environmental classes "
            "using the YOLO26 semantic segmentation model."
        )

        with st.spinner("Running YOLO26 Semantic Segmentation..."):

            semantic_start = time.time()

            semantic_results = semantic_model.predict(
                source=image_array,
                conf=confidence,
                verbose=False
            )

            semantic_time = time.time() - semantic_start

            semantic_result = semantic_results[0]

            if semantic_result.semantic_mask is None:

                st.error(
                    "Semantic segmentation mask was not generated."
                )

                st.stop()

            class_mask = (
                semantic_result.semantic_mask.data
                .detach()
                .cpu()
                .numpy()
            )

            if class_mask.ndim == 3:
                class_mask = class_mask[0]

            class_mask = class_mask.astype(np.uint8)

            class_names = semantic_model.names

            color_mask, semantic_overlay = (
                generate_semantic_visualization(
                    image_array,
                    class_mask
                )
            )

        st.subheader("Semantic Segmentation Results")

        col1, col2 = st.columns(2)

        with col1:

            st.image(
                color_mask,
                caption="Semantic Class Mask",
                width="stretch"
            )

        with col2:

            st.image(
                semantic_overlay,
                caption="Original Image with Semantic Overlay",
                width="stretch"
            )

        col1, col2 = st.columns(2)

        col1.metric(
            "Inference Time",
            f"{semantic_time:.3f} sec"
        )

        col2.metric(
            "Identified Classes",
            len(np.unique(class_mask))
        )

        st.subheader("Terrain Class Distribution")

        class_df = calculate_class_percentages(
            class_mask,
            class_names
        )

        st.dataframe(
            class_df,
            width="stretch",
            hide_index=True
        )

        st.subheader("Semantic Color Legend")

        legend_data = []

        for class_id, class_name in class_names.items():

            color = SEMANTIC_COLORS.get(
                int(class_id),
                [128, 128, 128]
            )

            legend_data.append({
                "Class": class_name,
                "Color (RGB)": str(color)
            })

        st.dataframe(
            pd.DataFrame(legend_data),
            width="stretch",
            hide_index=True
        )


        # ==================================================
        # MODULE 4: LANDING ZONE ASSESSMENT
        # ==================================================

        st.divider()

        st.header("🛬 Module 4: Visual Landing Zone Assessment")

        st.write(
            """
            Preliminary identification of visually potential
            landing surfaces using semantic class distribution.
            """
        )

        assessment, visual_risk, risk_category = (
            assess_landing_zone(
                class_mask,
                class_names
            )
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

        st.subheader("Visual Surface Assessment")

        st.dataframe(
            pd.DataFrame([
                {
                    "Assessment Metric": key,
                    "Value": value
                }
                for key, value in assessment.items()
            ]),
            width="stretch",
            hide_index=True
        )

        st.info(
            """
            Road and terrain pixels are treated as visually
            potential surface candidates only. This does not
            establish their physical suitability for landing.
            """
        )


        # ==================================================
        # MODULE 5: EXPERIMENTAL RISK SCORING
        # ==================================================

        st.divider()

        st.header("⚠️ Module 5: Experimental Visual Risk Scoring")

        st.write(
            """
            The experimental score summarizes selected semantic
            classes. It is not a calibrated probability of landing
            failure or a real-world safety guarantee.
            """
        )

        col1, col2 = st.columns(2)

        col1.metric(
            "Experimental Visual Risk Score",
            f"{visual_risk:.2f} / 100"
        )

        col2.metric(
            "Visual Risk Category",
            risk_category
        )

        st.progress(
            int(visual_risk)
        )

        # Detection information for context
        detected_people = sum(
            1 for item in detections
            if item["Object"] in ["person"]
        )

        detected_vehicles = sum(
            1 for item in detections
            if item["Object"] in [
                "car", "truck", "bus", "motorcycle", "bicycle"
            ]
        )

        st.subheader("Detected Potential Hazards")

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

        st.warning(
            """
            This score uses semantic pixel proportions only.
            Object detections are displayed separately and are
            not yet incorporated into the score.

            The score does not calculate actual obstacle distance,
            landing-zone dimensions, ground firmness, slope,
            wind, UAV altitude, or physical clearance.
            """
        )


        # ==================================================
        # MODEL PERFORMANCE COMPARISON
        # ==================================================

        st.divider()

        st.header("📊 Model Performance Comparison")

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

        total_time = time.time() - total_start_time

        st.metric(
            "Total Analysis Time",
            f"{total_time:.3f} seconds"
        )


        # ==================================================
        # RESEARCH LIMITATIONS
        # ==================================================

        st.divider()

        st.header("⚠️ Research Limitations")

        st.warning(
            """
            1. The YOLO26 semantic model is pretrained on
               Cityscapes, not a dedicated UAV aerial dataset.

            2. Semantic class predictions require validation
               on representative UAV imagery.

            3. Road and terrain labels do not guarantee
               physical landing suitability.

            4. RGB images cannot independently establish
               ground strength, firmness, or stability.

            5. Obstacle distance, spatial clearance, uncertainty,
               low-light robustness, shadows and motion blur
               require further research and evaluation.

            6. The current risk score is experimental and
               must not be used for actual autonomous landing.
            """
        )


else:

    st.info(
        "Please upload an aerial/UAV image to begin analysis."
    )


# ==================================================
# 8. PROJECT DEVELOPMENT ROADMAP
# ==================================================

st.divider()

st.header("🧪 Research Prototype Development Roadmap")

st.markdown(
    """
    | Module | Research Component | Status |
    |---|---|---|
    | 1 | UAV Image-Based Object Detection | Implemented |
    | 2 | Object Instance Segmentation | Implemented |
    | 3 | Terrain Semantic Segmentation | Prototype implemented |
    | 4 | Visual Landing Zone Assessment | Preliminary implementation |
    | 5 | Experimental Visual Risk Scoring | Preliminary implementation |
    | 6 | Robustness Testing (Low Light, Shadows, Blur) | Planned |
    | 7 | Performance Evaluation and UAV Simulation | Planned |
    """
)

st.caption(
    "AI-Driven Context-Aware Emergency Landing Zone Assessment "
    "for Civilian UAVs | Preliminary Research Prototype"
)
