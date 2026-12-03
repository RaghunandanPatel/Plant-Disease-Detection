import json
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

st.set_page_config(page_title="Plant Leaf Disease Assistant", page_icon="🌿")
st.title("🌿 Plant Leaf Disease Detection")
st.caption("MobileNetV2 transfer-learning prototype trained on PlantVillage tomato classes.")

@st.cache_resource
def load_assets():
    model = tf.keras.models.load_model("plant_leaf_model.keras")
    with open("class_names.json", "r", encoding="utf-8") as f:
        class_names = json.load(f)
    return model, class_names

try:
    model, class_names = load_assets()
except Exception:
    st.error("Model files not found. Put plant_leaf_model.keras and class_names.json in the same folder as app.py.")
    st.stop()

uploaded = st.file_uploader("Upload a clear tomato leaf image", type=["jpg", "jpeg", "png"])
if uploaded:
    image = Image.open(uploaded).convert("RGB")
    st.image(image, caption="Uploaded leaf", use_container_width=True)

    resized = image.resize((224, 224))
    arr = np.asarray(resized, dtype=np.float32)
    arr = tf.keras.applications.mobilenet_v2.preprocess_input(arr)
    probabilities = model.predict(np.expand_dims(arr, axis=0), verbose=0)[0]

    best_idx = int(np.argmax(probabilities))
    confidence = float(probabilities[best_idx])
    label = class_names[best_idx].replace("Tomato___", "").replace("_", " ")

    st.subheader("Prediction")
    st.metric("Predicted class", label)
    st.progress(confidence)
    st.write(f"Model confidence: **{confidence * 100:.1f}%**")

    if confidence < 0.55:
        st.warning("The model is uncertain. Retake the photo in good lighting or ask an agricultural expert.")
    elif "healthy" in label.lower():
        st.success("The model classified this image as healthy.")
    else:
        st.info("The model detected visual patterns associated with this disease class.")

    st.subheader("Top 3 predictions")
    for idx in np.argsort(probabilities)[-3:][::-1]:
        readable = class_names[int(idx)].replace("Tomato___", "").replace("_", " ")
        st.write(f"- {readable}: {probabilities[int(idx)] * 100:.1f}%")

st.divider()
st.caption(
    "Educational prototype only. Predictions may be unreliable on field images, other crops, "
    "unusual lighting, or leaves with multiple conditions. Do not use as the sole basis for "
    "pesticide or treatment decisions."
)
