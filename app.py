
import streamlit as st
import cv2
import numpy as np
import onnxruntime as ort
import time
from PIL import Image

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="VisionAI | Object Detection",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

MODEL_PATH = "models/yolov8n.onnx"

CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane",
    "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat",
    "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon",
    "bowl", "banana", "apple", "sandwich", "orange", "broccoli",
    "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet",
    "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator",
    "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush"
]

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
.stApp {
    background: #0b1120;
    color: #e5e7eb;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1450px;
}

section[data-testid="stSidebar"] {
    background: #111827;
    border-right: 1px solid #263449;
}

section[data-testid="stSidebar"] * {
    color: #e5e7eb;
}

.hero {
    background: linear-gradient(120deg, #172554, #172033 65%, #111827);
    border: 1px solid #263b63;
    border-radius: 18px;
    padding: 30px;
    margin-bottom: 26px;
}

.hero h1 {
    color: #ffffff;
    font-size: 34px;
    margin-bottom: 8px;
}

.hero p {
    color: #a5b4cc;
    font-size: 15px;
    margin-bottom: 0;
}

.tag {
    color: #60a5fa;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 2px;
    margin-bottom: 12px;
}

.section-title {
    color: #f1f5f9;
    font-size: 21px;
    font-weight: 700;
    margin-top: 25px;
    margin-bottom: 14px;
}

.metric-card {
    background: #151f32;
    border: 1px solid #28364c;
    border-radius: 14px;
    padding: 20px;
    min-height: 110px;
}

.metric-label {
    color: #94a3b8;
    font-size: 13px;
    margin-bottom: 9px;
}

.metric-value {
    color: #ffffff;
    font-size: 27px;
    font-weight: 700;
}

.metric-icon {
    color: #60a5fa;
    font-size: 19px;
}

.info-card {
    background: #151f32;
    border: 1px solid #28364c;
    border-radius: 14px;
    padding: 18px;
}

div.stButton > button {
    background: linear-gradient(90deg, #2563eb, #4f46e5);
    color: white;
    border: none;
    border-radius: 10px;
    min-height: 45px;
    font-weight: 700;
    width: 100%;
}

div.stButton > button:hover {
    border: 1px solid #60a5fa;
    color: white;
}

div[data-testid="stFileUploader"] {
    background: #151f32;
    border: 1px dashed #3b82f6;
    border-radius: 14px;
    padding: 15px;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #28364c;
    border-radius: 10px;
}

hr {
    border-color: #263449;
}

.footer {
    text-align: center;
    color: #64748b;
    font-size: 12px;
    padding-top: 35px;
}
</style>
""", unsafe_allow_html=True)


# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_model():
    return ort.InferenceSession(
        MODEL_PATH,
        providers=["CPUExecutionProvider"]
    )

session = load_model()
input_name = session.get_inputs()[0].name


# ---------------- DETECTION FUNCTION ----------------
def detect_objects(image, confidence=0.40):

    original_h, original_w = image.shape[:2]

    scale = min(640 / original_w, 640 / original_h)

    new_w = int(original_w * scale)
    new_h = int(original_h * scale)

    resized = cv2.resize(image, (new_w, new_h))

    canvas = np.full((640, 640, 3), 114, dtype=np.uint8)

    pad_x = (640 - new_w) // 2
    pad_y = (640 - new_h) // 2

    canvas[pad_y:pad_y + new_h,
           pad_x:pad_x + new_w] = resized

    blob = canvas.astype(np.float32) / 255.0
    blob = np.transpose(blob, (2, 0, 1))
    blob = np.expand_dims(blob, axis=0)

    output = session.run(None, {input_name: blob})[0]
    predictions = output[0].T

    boxes = []
    scores = []
    class_ids = []

    for prediction in predictions:

        class_scores = prediction[4:]
        class_id = int(np.argmax(class_scores))
        score = float(class_scores[class_id])

        if score < confidence:
            continue

        cx, cy, w, h = prediction[:4]

        x1 = (cx - w / 2 - pad_x) / scale
        y1 = (cy - h / 2 - pad_y) / scale
        x2 = (cx + w / 2 - pad_x) / scale
        y2 = (cy + h / 2 - pad_y) / scale

        x1 = int(np.clip(x1, 0, original_w))
        y1 = int(np.clip(y1, 0, original_h))
        x2 = int(np.clip(x2, 0, original_w))
        y2 = int(np.clip(y2, 0, original_h))

        boxes.append([x1, y1, x2 - x1, y2 - y1])
        scores.append(score)
        class_ids.append(class_id)

    indices = cv2.dnn.NMSBoxes(
        boxes, scores, confidence, 0.60
    )

    result = image.copy()
    detected = []

    if len(indices) > 0:

        for i in np.array(indices).flatten():

            x, y, w, h = boxes[i]
            class_id = class_ids[i]
            score = scores[i]

            label = CLASSES[class_id]

            cv2.rectangle(
                result, (x, y), (x + w, y + h),
                (0, 255, 0), 2
            )

            cv2.putText(
                result,
                f"{label} {score:.2f}",
                (x, max(y - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (0, 255, 0), 2
            )

            detected.append({
                "Object": label,
                "Confidence": f"{score:.2%}"
            })

    return result, detected


# ---------------- SIDEBAR ----------------
with st.sidebar:

    st.markdown("## 🎯 VisionAI")
    st.caption("COMPUTER VISION PLATFORM")

    st.divider()

    st.markdown("### ⚙️ Detection Settings")

    confidence = st.slider(
        "Confidence Threshold",
        0.10, 0.90, 0.40, 0.05
    )

    st.caption(
        "Higher threshold means fewer, more selective detections."
    )

    option = st.radio(
        "Input Source",
        ["Upload Image", "Webcam Capture"]
    )

    st.divider()

    st.markdown("### 🤖 Model Information")
    st.markdown("**Model:** YOLOv8n")
    st.markdown("**Runtime:** ONNX Runtime")
    st.markdown("**Input Size:** 640 × 640")
    st.markdown("**Classes:** 80 COCO Classes")

    st.divider()
    st.caption("VisionAI | Object Detection System")


# ---------------- MAIN HEADER ----------------
st.markdown("""
<div class="hero">
    <div class="tag">AI POWERED COMPUTER VISION</div>
    <h1>🎯 Object Detection Studio</h1>
    <p>Detect, identify and analyze objects in images using YOLOv8
    and ONNX Runtime.</p>
</div>
""", unsafe_allow_html=True)

st.markdown(
    '<div class="section-title">📷 Detection Workspace</div>',
    unsafe_allow_html=True
)


# ---------------- RESULT DISPLAY ----------------
def show_results(original, result, detected, elapsed):

    total = len(detected)

    unique_objects = len(set(
        item["Object"] for item in detected
    ))

    avg_confidence = (
        np.mean([
            float(item["Confidence"].strip("%"))
            for item in detected
        ]) if total else 0
    )

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">TOTAL OBJECTS</div>
            <div class="metric-value">🎯 {total}</div>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">UNIQUE CLASSES</div>
            <div class="metric-value">📦 {unique_objects}</div>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">AVG CONFIDENCE</div>
            <div class="metric-value">📊 {avg_confidence:.1f}%</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">🖼️ Detection Results</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Original Image**")
        st.image(original, use_container_width=True)

    with col2:
        st.markdown("**AI Detection Output**")
        st.image(result, use_container_width=True)

    st.caption(f"Processing time: {elapsed:.3f} seconds")

    st.markdown(
        '<div class="section-title">📋 Detected Objects</div>',
        unsafe_allow_html=True
    )

    if detected:
        st.dataframe(
            detected,
            use_container_width=True,
            hide_index=True
        )
        st.success(f"Detection completed successfully: {total} objects found.")

    else:
        st.info("No objects detected. Try lowering the confidence threshold.")


# ---------------- UPLOAD IMAGE ----------------
if option == "Upload Image":

    uploaded_file = st.file_uploader(
        "Choose an image to analyze",
        type=["jpg", "jpeg", "png"],
        help="Upload JPG or PNG images."
    )

    if uploaded_file:

        image = Image.open(uploaded_file).convert("RGB")
        image = np.array(image)

        st.markdown(
            '<div class="info-card">✅ Image uploaded successfully. Ready for analysis.</div>',
            unsafe_allow_html=True
        )

        st.markdown("")
        st.image(
            image,
            caption="Uploaded Image Preview",
            use_container_width=True
        )

        if st.button("🚀  Detect Objects", use_container_width=True):

            with st.spinner("AI is analyzing your image..."):

                start = time.perf_counter()

                result, detected = detect_objects(
                    image, confidence
                )

                elapsed = time.perf_counter() - start

            st.session_state["detection_result"] = (
                image, result, detected, elapsed
            )

        if "detection_result" in st.session_state:

            original, result, detected, elapsed = (
                st.session_state["detection_result"]
            )

            show_results(
                original, result, detected, elapsed
            )


# ---------------- WEBCAM ----------------
elif option == "Webcam Capture":

    camera_image = st.camera_input("Capture an image")

    if camera_image:

        image = Image.open(camera_image).convert("RGB")
        image = np.array(image)

        if st.button("🚀  Detect Objects"):

            with st.spinner("Analyzing captured image..."):

                start = time.perf_counter()

                result, detected = detect_objects(
                    image, confidence
                )

                elapsed = time.perf_counter() - start

            st.session_state["webcam_result"] = (
                image, result, detected, elapsed
            )

        if "webcam_result" in st.session_state:

            original, result, detected, elapsed = (
                st.session_state["webcam_result"]
            )

            show_results(
                original, result, detected, elapsed
            )


# ---------------- FOOTER ----------------
st.markdown("""
<div class="footer">
    VISIONAI OBJECT DETECTION SYSTEM<br>
    Powered by YOLOv8n • ONNX Runtime • OpenCV • Streamlit
</div>
""", unsafe_allow_html=True)
