
import streamlit as st
import cv2
import numpy as np
import pandas as pd
import tempfile
import os
import time

from PIL import Image
from collections import Counter
from ultralytics import YOLO


# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Intelligent Traffic Monitoring",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================================
# CUSTOM CSS
# =====================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #0b1120;
    color: #e5e7eb;
}

[data-testid="stSidebar"] {
    background: #111827;
    border-right: 1px solid #263244;
}

[data-testid="stHeader"] {
    background: transparent;
}

.main-title {
    font-size: 34px;
    font-weight: 800;
    color: #f8fafc;
    margin-bottom: 5px;
}

.subtitle {
    color: #94a3b8;
    font-size: 14px;
    margin-bottom: 25px;
}

.section-title {
    font-size: 20px;
    font-weight: 700;
    color: #f8fafc;
    margin-top: 15px;
    margin-bottom: 12px;
}

.metric-card {
    background: linear-gradient(145deg, #172337, #111827);
    border: 1px solid #29384e;
    border-radius: 14px;
    padding: 20px;
    min-height: 115px;
}

.metric-label {
    color: #94a3b8;
    font-size: 13px;
    font-weight: 500;
}

.metric-value {
    color: #f8fafc;
    font-size: 29px;
    font-weight: 800;
    margin-top: 8px;
}

.metric-icon {
    font-size: 22px;
}

.info-card {
    background: #111c2e;
    border: 1px solid #26364b;
    border-radius: 12px;
    padding: 18px;
}

.stButton > button {
    background: linear-gradient(90deg, #0ea5e9, #2563eb);
    color: white;
    border: none;
    border-radius: 9px;
    font-weight: 600;
    min-height: 43px;
}

.stButton > button:hover {
    background: linear-gradient(90deg, #0284c7, #1d4ed8);
    color: white;
    border: none;
}

div[data-testid="stFileUploader"] {
    background: #111c2e;
    border: 1px dashed #3b82f6;
    border-radius: 12px;
    padding: 12px;
}

.footer {
    color: #64748b;
    text-align: center;
    font-size: 12px;
    padding: 25px 0;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# LOAD TRAINED MODEL
# =====================================================

MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "best.pt"
)


@st.cache_resource
def load_model():

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            "best.pt not found. Please place best.pt "
            "in the same folder as a app.py."
        )

    return YOLO(MODEL_PATH)


try:
    model = load_model()
    model_loaded = True

except Exception as e:
    model_loaded = False
    model_error = str(e)


# =====================================================
# HELPER FUNCTIONS
# =====================================================

def get_class_name(class_id):

    names = model.names

    if isinstance(names, dict):
        return names.get(class_id, str(class_id))

    return names[class_id]


def get_detection_summary(result):

    detections = []

    if result.boxes is None:
        return detections

    for box in result.boxes:

        class_id = int(box.cls[0])
        confidence = float(box.conf[0])

        detections.append({
            "Object": get_class_name(class_id),
            "Confidence": round(confidence, 3)
        })

    return detections


def display_metrics(detections):

    counts = Counter(
        item["Object"] for item in detections
    )

    total = len(detections)

    car_count = counts.get("car", 0)
    bus_count = counts.get("bus", 0)
    truck_count = counts.get("truck", 0)
    pedestrian_count = counts.get("pedestrian", 0)

    col1, col2, col3, col4, col5 = st.columns(5)

    metrics = [
        (col1, "Total Objects", total, "🎯"),
        (col2, "Cars", car_count, "🚗"),
        (col3, "Buses", bus_count, "🚌"),
        (col4, "Trucks", truck_count, "🚚"),
        (col5, "Pedestrians", pedestrian_count, "🚶")
    ]

    for col, label, value, icon in metrics:

        with col:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-icon">{icon}</div>
                <div class="metric-label">{label}</div>
                <div class="metric-value">{value}</div>
            </div>
            """, unsafe_allow_html=True)


def display_detection_table(detections):

    if not detections:
        st.info("No objects detected.")
        return

    df = pd.DataFrame(detections)

    df["Confidence"] = (
        df["Confidence"] * 100
    ).round(1).astype(str) + "%"

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )


# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:

    st.markdown("## 🚦 Traffic AI")

    st.caption("Intelligent Monitoring System")

    st.divider()

    st.markdown("### ⚙️ Detection Settings")

    confidence = st.slider(
        "Confidence Threshold",
        min_value=0.05,
        max_value=0.95,
        value=0.25,
        step=0.05
    )

    iou = st.slider(
        "IoU Threshold",
        min_value=0.1,
        max_value=0.9,
        value=0.7,
        step=0.05
    )

    st.divider()

    st.markdown("### 🧠 Model Information")

    st.markdown("""
    **Model:** YOLO26n

    **Architecture:** Object Detection

    **Classes:**
    - Pedestrian
    - Car
    - Bus
    - Truck

    **Framework:** PyTorch
    """)

    st.divider()

    if model_loaded:
        st.success("AI Model Loaded")
    else:
        st.error("Model Not Loaded")

    st.caption("Developed for Intelligent Traffic Monitoring")


# =====================================================
# MAIN HEADER
# =====================================================

st.markdown(
    '<div class="main-title">🚦 Intelligent Traffic Monitoring</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'AI-powered vehicle detection and traffic analysis dashboard'
    '</div>',
    unsafe_allow_html=True
)


if not model_loaded:

    st.error(f"Unable to load AI model: {model_error}")

    st.info(
        "Make sure best.pt is present in the same directory as app.py."
    )

    st.stop()


# =====================================================
# MODEL STATUS
# =====================================================

header_col1, header_col2 = st.columns([3, 1])

with header_col1:
    st.markdown(
        "### Welcome to Traffic Intelligence Dashboard"
    )

with header_col2:
    st.success("● System Online")


st.divider()


# =====================================================
# APPLICATION TABS
# =====================================================

image_tab, video_tab, about_tab = st.tabs([
    "🖼️ Image Detection",
    "🎥 Video Detection",
    "ℹ️ About System"
])


# =====================================================
# IMAGE DETECTION
# =====================================================

with image_tab:

    st.markdown(
        '<div class="section-title">Image Analysis</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Upload a traffic image to detect cars, buses, "
        "trucks and pedestrians."
    )

    uploaded_image = st.file_uploader(
        "Upload Traffic Image",
        type=["jpg", "jpeg", "png"],
        key="image_uploader"
    )

    if uploaded_image is not None:

        image = Image.open(uploaded_image).convert("RGB")

        st.markdown("#### Original Image")

        st.image(
            image,
            use_container_width=True
        )

        if st.button(
            "🚀 Analyze Image",
            use_container_width=True
        ):

            with st.spinner("AI is analyzing the image..."):

                image_array = np.array(image)

                image_bgr = cv2.cvtColor(
                    image_array,
                    cv2.COLOR_RGB2BGR
                )

                results = model.predict(
                    source=image_bgr,
                    conf=confidence,
                    iou=iou,
                    verbose=False
                )

                result = results[0]

                annotated = result.plot()

                annotated_rgb = cv2.cvtColor(
                    annotated,
                    cv2.COLOR_BGR2RGB
                )

                detections = get_detection_summary(result)

            st.success("Image analysis completed!")

            st.markdown("### Detection Results")

            st.image(
                annotated_rgb,
                caption="AI Detection Output",
                use_container_width=True
            )

            st.markdown("### Detection Statistics")

            display_metrics(detections)

            st.markdown("### Detected Objects")

            display_detection_table(detections)

            output_image = Image.fromarray(annotated_rgb)

            import io

            image_buffer = io.BytesIO()

            output_image.save(
                image_buffer,
                format="JPEG"
            )

            st.download_button(
                "⬇️ Download Detection Image",
                data=image_buffer.getvalue(),
                file_name="traffic_detection.jpg",
                mime="image/jpeg",
                use_container_width=True
            )


# =====================================================
# VIDEO DETECTION
# =====================================================

with video_tab:

    st.markdown(
        '<div class="section-title">Video Analysis</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Upload a traffic video and analyze the vehicles "
        "frame by frame."
    )

    uploaded_video = st.file_uploader(
        "Upload Traffic Video",
        type=["mp4", "avi", "mov", "mkv"],
        key="video_uploader"
    )

    max_frames = st.slider(
        "Maximum Frames to Process",
        min_value=100,
        max_value=2000,
        value=500,
        step=100
    )

    if uploaded_video is not None:

        st.video(uploaded_video)

        if st.button(
            "🎬 Start Video Analysis",
            use_container_width=True
        ):

            video_temp = tempfile.NamedTemporaryFile(
                delete=False,
                suffix=".mp4"
            )

            video_temp.write(uploaded_video.getbuffer())
            video_temp.close()

            cap = cv2.VideoCapture(video_temp.name)

            fps = cap.get(cv2.CAP_PROP_FPS)

            if not fps or fps <= 0:
                fps = 25.0

            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

            total_frames = int(
                cap.get(cv2.CAP_PROP_FRAME_COUNT)
            )

            if total_frames <= 0 or width <= 0 or height <= 0:

                st.error("Unable to read this video.")

                cap.release()
                os.unlink(video_temp.name)
                st.stop()

            frames_to_process = min(
                total_frames,
                max_frames
            )

            output_temp = tempfile.NamedTemporaryFile(
                delete=False,
                suffix=".mp4"
            )

            output_path = output_temp.name
            output_temp.close()

            writer = cv2.VideoWriter(
                output_path,
                cv2.VideoWriter_fourcc(*"mp4v"),
                fps,
                (width, height)
            )

            if not writer.isOpened():

                st.error("Could not create output video.")

                cap.release()
                os.unlink(video_temp.name)
                os.unlink(output_path)
                st.stop()

            progress_bar = st.progress(0)

            status_text = st.empty()

            frame_detections = Counter()

            processed_frames = 0
            total_detections = 0

            start_time = time.time()

            try:

                for frame_number in range(frames_to_process):

                    ret, frame = cap.read()

                    if not ret:
                        break

                    results = model.predict(
                        source=frame,
                        conf=confidence,
                        iou=iou,
                        verbose=False
                    )

                    result = results[0]

                    annotated_frame = result.plot()

                    writer.write(annotated_frame)

                    detections = get_detection_summary(result)

                    for item in detections:
                        frame_detections[item["Object"]] += 1

                    total_detections += len(detections)

                    processed_frames += 1

                    progress_bar.progress(
                        processed_frames / frames_to_process
                    )

                    status_text.write(
                        f"Processing frame "
                        f"{processed_frames}/{frames_to_process}"
                    )

            finally:

                cap.release()
                writer.release()

            processing_time = time.time() - start_time

            if processed_frames == 0:

                st.error("No video frames could be processed.")

                if os.path.exists(video_temp.name):
                    os.unlink(video_temp.name)

                if os.path.exists(output_path):
                    os.unlink(output_path)

                st.stop()

            st.success("Video analysis completed!")

            st.markdown("### Processed Video")

            st.video(output_path)

            st.markdown("### Video Analytics")

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric(
                    "Processed Frames",
                    processed_frames
                )

            with col2:
                st.metric(
                    "Total Detections",
                    total_detections
                )

            with col3:
                st.metric(
                    "Processing Time",
                    f"{processing_time:.1f} sec"
                )

            st.caption(
                "Object detections are counted per frame. "
                "They are not unique vehicle counts."
            )

            st.markdown("### Class-wise Detection Summary")

            summary_df = pd.DataFrame(
                frame_detections.items(),
                columns=["Object", "Frame Detections"]
            )

            if not summary_df.empty:

                st.bar_chart(
                    summary_df.set_index("Object")
                )

                st.dataframe(
                    summary_df,
                    use_container_width=True,
                    hide_index=True
                )

            else:
                st.info("No objects detected in this video.")

            with open(output_path, "rb") as f:

                video_bytes = f.read()

            st.download_button(
                "⬇️ Download Processed Video",
                data=video_bytes,
                file_name="traffic_analysis.mp4",
                mime="video/mp4",
                use_container_width=True
            )

            # Remove temporary input file
            if os.path.exists(video_temp.name):
                os.unlink(video_temp.name)


# =====================================================
# ABOUT SYSTEM
# =====================================================

with about_tab:

    st.markdown("## About Intelligent Traffic Monitoring")

    st.write("""
    This project uses deep learning and computer vision
    to identify road users from traffic images and videos.
    """)

    st.markdown("### Core Technologies")

    tech_col1, tech_col2, tech_col3 = st.columns(3)

    with tech_col1:
        st.markdown("""
        <div class="info-card">
            <h3>🧠 YOLO26n</h3>
            <p>Deep learning object detection model.</p>
        </div>
        """, unsafe_allow_html=True)

    with tech_col2:
        st.markdown("""
        <div class="info-card">
            <h3>👁️ OpenCV</h3>
            <p>Computer vision and video processing.</p>
        </div>
        """, unsafe_allow_html=True)

    with tech_col3:
        st.markdown("""
        <div class="info-card">
            <h3>🌐 Streamlit</h3>
            <p>Interactive web dashboard.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("### Detection Classes")

    st.write(
        "Pedestrian | Car | Bus | Truck"
    )

    st.markdown("### Current Capabilities")

    st.write("""
    - Image-based object detection
    - Video-based object detection
    - Bounding box visualization
    - Confidence score display
    - Class-wise detection statistics
    - Processed media downloads
    """)

    st.info(
        "Vehicle tracking, unique vehicle counting, "
        "speed estimation and number plate recognition "
        "are planned for future development."
    )


# =====================================================
# FOOTER
# =====================================================

st.markdown("""
<div class="footer">
    Intelligent Traffic Monitoring System |
    Powered by YOLO26n, OpenCV and Streamlit
</div>
""", unsafe_allow_html=True)
