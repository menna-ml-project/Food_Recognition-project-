"""Streamlit front end. Run from the project root: streamlit run frontend/streamlit_app py"""
import sys
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data_utils import IMAGE_SIZE, SELECTED_CLASSES
from src.model_utils import MODEL_CONFIGS

# Best test accuracy first, so the default is the best model that exists on disk.
ORDER = ["EfficientNetB0", "ResNet50", "DenseNet121", "VGG16", "MobileNetV2"]


def pretty(name):
    return name.replace("_", " ").title()


@st.cache_resource(show_spinner="Loading model...")
def load_model(name):
    return tf.keras.models.load_model(ROOT / "models" / f"{name}_food101.keras", compile=False)


def predict(image, name):
    # Same resizing and preprocessing as training.
    x = tf.image.resize(np.asarray(image), IMAGE_SIZE)
    x = MODEL_CONFIGS[name][1](tf.cast(x, tf.float32)[None, ...])
    return load_model(name).predict(x, verbose=0)[0]


st.set_page_config(page_title="Food Recognition", page_icon="🍽️")
st.title("What food is this?")
st.write("Upload a photo of one of these dishes: "
         + ", ".join(pretty(c).lower() for c in SELECTED_CLASSES) + ".")

available = [m for m in ORDER if (ROOT / "models" / f"{m}_food101.keras").exists()]
if not available:
    st.error("No trained models found. Put the .keras files in the models folder.")
    st.stop()

model_name = st.selectbox("Model", available)
source = st.radio("Photo source", ["Upload a file", "Use camera"], horizontal=True)
if source == "Upload a file":
    file = st.file_uploader("Photo", type=["jpg", "jpeg", "png", "webp"])
else:
    file = st.camera_input("Take a photo")

if file:
    try:
        image = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
    except Exception:
        st.error("This file couldn't be read as an image. Try another photo.")
        st.stop()

    left, right = st.columns(2)
    left.image(image, use_container_width=True)
    try:
        probs = predict(image, model_name)
    except Exception as error:
        right.error(f"{model_name} failed to run: {error}")
        st.stop()

    top = np.argsort(probs)[::-1][:3]
    right.subheader(pretty(SELECTED_CLASSES[top[0]]))
    for i in top:
        right.progress(float(probs[i]), text=f"{pretty(SELECTED_CLASSES[i])}: {probs[i]:.1%}")
    right.caption("The model only knows these 10 dishes. Any other photo will still "
                  "get one of these names.")