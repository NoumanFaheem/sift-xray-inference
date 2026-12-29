import streamlit as st
import numpy as np
import cv2
import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path
import tempfile
import json

from inference.pipeline import run_pipeline, load_artifacts

st.set_page_config(page_title="Region-aware SIFT Chest X-ray Demo", layout="wide")
st.title("Region-aware SIFT Chest X-ray Analysis")
st.caption("Research demonstration only — not a medical diagnosis or a substitute for professional clinical interpretation.")

MODEL_PATH = Path("models/sift_inference_model.joblib")
META_PATH = Path("models/model_metadata.json")

@st.cache_resource
def get_artifacts():
    return load_artifacts(MODEL_PATH, META_PATH)

@st.cache_resource
def get_segmentation_model():
    import torchxrayvision as xrv
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = xrv.baseline_models.chestx_det.PSPNet().to(device)
    model.eval()
    return model, device

if not MODEL_PATH.exists():
    st.error("Model file missing. Copy sift_inference_model.joblib into the models folder.")
    st.stop()

try:
    artifacts = get_artifacts()
except Exception as e:
    st.exception(e)
    st.stop()

uploaded = st.file_uploader("Upload a chest X-ray image", type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"])
if uploaded:
    pil = Image.open(uploaded).convert("RGB")
    st.subheader("Stage 1 — Uploaded image")
    st.image(pil, caption="Original uploaded image", width=520)

    if st.button("Run complete pipeline", type="primary"):
        with st.spinner("Preprocessing, segmenting lungs, extracting SIFT features and predicting..."):
            try:
                suffix = Path(uploaded.name).suffix or ".png"
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
                    f.write(uploaded.getbuffer())
                    temp_path = f.name
                try:
                    seg_model, device = get_segmentation_model()
                    result = run_pipeline(temp_path, artifacts, seg_model, device)
                finally:
                    Path(temp_path).unlink(missing_ok=True)

                st.success("Pipeline completed.")

                st.subheader("Stage 2 — Standardized 512 × 512 grayscale image")
                st.image(result["gray"], clamp=True, caption="XRayCenterCrop + XRayResizer(512)")

                st.subheader("Stage 3 — CLAHE enhancement")
                st.image(result["clahe"], clamp=True, caption="CLAHE: clipLimit=2.0, tileGridSize=(8, 8)")

                st.subheader("Stage 4 — PSPNet lung segmentation")
                c1, c2, c3 = st.columns(3)
                c1.image(result["left_mask"], caption="Left lung mask", clamp=True)
                c2.image(result["right_mask"], caption="Right lung mask", clamp=True)
                c3.image(result["seg_overlay"], caption="Both lung masks over image", clamp=True)

                st.subheader("Stage 5 — Six anatomical regions")
                st.image(result["zone_overlay"], caption="Six regions: upper, middle and lower for each lung", clamp=True)

                st.subheader("Stage 6 — Dense SIFT keypoints")
                st.image(result["keypoint_image"], caption=f"SIFT keypoints inside lung regions: {result['descriptor_count']}")

                st.subheader("Stage 7 — Six regional visual-word histograms")
                fig, ax = plt.subplots(figsize=(12, 3.5))
                ax.imshow(result["histograms"], aspect="auto", interpolation="nearest")
                ax.set_yticks(range(6), result["zone_names"])
                ax.set_xlabel("Visual word (0–99)")
                ax.set_title("Square-root normalized histogram for each lung region")
                st.pyplot(fig, clear_figure=True)

                st.write(f"Feature vector shape: **{result['features'].shape[0]}** (6 regions × 100 visual words)")
                st.subheader("Stage 8 — Model output")
                rows = []
                for label, score, pred in zip(result["labels"], result["scores"], result["predictions"]):
                    rows.append({"Finding": label, "Decision score": float(score),
                                 "Binary output": "Model-positive" if pred else "Model-negative"})
                st.dataframe(rows, use_container_width=True, hide_index=True)
                st.info("Decision scores are not probabilities. A positive/negative output is based on the model's decision threshold (score ≥ 0).")
            except Exception as e:
                st.error("The pipeline failed. Check the error details below.")
                st.exception(e)
else:
    st.info("Upload one chest X-ray to begin.")
