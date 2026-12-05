from pathlib import Path
import json

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image

ROOT = Path(__file__).resolve().parent

MODEL_PATHS = {
    "Day 6 CNN": [
        ROOT / "Day6/src/models/vision_master_category_classifier.keras",
        ROOT / "src/models/vision_master_category_classifier.keras",
    ],
    "Day 7 MobileNetV2": [
        ROOT / "Day7/src/models/retailmind_vision_mobilenetv2.keras",
        ROOT / "src/models/retailmind_vision_mobilenetv2.keras",
    ],
}

CLASS_PATHS = [
    ROOT / "Day7/src/models/retailmind_vision_classes.json",
    ROOT / "src/models/retailmind_vision_classes.json",
]

HEATMAP_DIRS = [
    ROOT / "Day7/src/heatmap/output.png",
    ROOT / "Day7/src/heatmap/output1.png",
   
]

MODEL_METRICS = {
    "Day 6 CNN": {"Accuracy": "93.21%"},
    "Day 7 MobileNetV2": {"Accuracy": "98.75%"},
}


def first_existing(paths):
    return next((path for path in paths if path.exists()), None)


@st.cache_resource
def load_model(model_path):
    # Use safe_mode=False only for your own trusted saved model.
    return tf.keras.models.load_model(model_path, safe_mode=False)


@st.cache_data
def load_class_names():
    path = first_existing(CLASS_PATHS)
    if path is None:
        return []
    with open(path, "r", encoding="utf-8") as file:
        names = json.load(file)
    return names if isinstance(names, list) else list(names.values())


def prepare_image(pil_image, model, model_type):
    shape = model.input_shape[0] if isinstance(model.input_shape, list) else model.input_shape
    height, width = shape[1] or 224, shape[2] or 224

    image = pil_image.convert("RGB").resize((width, height))
    array = np.asarray(image, dtype=np.float32)

    if model_type == "Day 7 MobileNetV2":
        array = tf.keras.applications.mobilenet_v2.preprocess_input(array)
    else:
        array /= 255.0

    return np.expand_dims(array, axis=0)


def predict_image(pil_image, model, class_names, model_type):
    batch = prepare_image(pil_image, model, model_type)
    scores = model.predict(batch, verbose=0)[0]
    index = int(np.argmax(scores))
    label = class_names[index] if index < len(class_names) else f"Class {index}"
    return label, float(scores[index]), scores


def show_heatmaps():
    st.subheader("Grad-CAM Explainability")

    for path in HEATMAP_DIRS:
        if path.exists():
            st.image(str(path), caption=path.name, use_container_width=True)
        else:
            st.warning(f"Image not found: {path}")

    if not images:
        st.info("No Grad-CAM images found in Day7/heatmap/output or Day7/heatmap/output1.")
        return

    columns = st.columns(3)
    for i, path in enumerate(images):
        with columns[i % 3]:
            st.image(str(path), caption=path.name, use_container_width=True)


st.set_page_config(page_title="RetailMind AI | Phase 2", page_icon="🛍️", layout="wide")
st.title("RetailMind AI")
st.caption("Phase 2 · Explainable Product Classification")

class_names = load_class_names()

with st.sidebar:
    st.header("Classifier")
    selected_model = st.selectbox("Select model", list(MODEL_PATHS.keys()))
    model_path = first_existing(MODEL_PATHS[selected_model])
    if model_path:
        st.success(f"Found: {model_path.name}")
    else:
        st.error("Model not found. Update MODEL_PATHS in app.py.")

st.subheader("Model Performance")
metric_columns = st.columns(4)
for column, (metric, value) in zip(metric_columns, MODEL_METRICS[selected_model].items()):
    column.metric(metric, value)

st.divider()
st.subheader("Product Image Prediction")
uploaded_file = st.file_uploader("Upload a product image", type=["jpg", "jpeg", "png", "webp"])

if uploaded_file:
    uploaded_image = Image.open(uploaded_file).convert("RGB")
    image_col, result_col = st.columns(2)

    with image_col:
        st.image(uploaded_image, caption="Uploaded image", use_container_width=True)

    with result_col:
        if not class_names:
            st.warning("Class names file not found: retailmind_vision_classes.json")
        elif model_path is None:
            st.warning("Place the selected .keras model in the configured model directory.")
        elif st.button("Predict category", type="primary"):
            try:
                model = load_model(str(model_path))
                label, confidence, scores = predict_image(
                    uploaded_image, model, class_names, selected_model
                )
                st.success(f"Predicted category: {label}")
                st.metric("Confidence", f"{confidence * 100:.2f}%")

                top_indices = np.argsort(scores)[::-1][:5]
                top_results = pd.DataFrame({
                    "Category": [
                        class_names[i] if i < len(class_names) else f"Class {i}"
                        for i in top_indices
                    ],
                    "Confidence": [float(scores[i]) for i in top_indices],
                }).set_index("Category")
                st.caption("Top 5 predictions")
                st.bar_chart(top_results)

            except Exception as error:
                st.error(f"Prediction failed: {error}")

st.divider()
show_heatmaps()
st.caption("RetailMind AI · Phase 2")
