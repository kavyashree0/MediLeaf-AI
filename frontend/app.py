"""
MediLeaf AI — Integrated Streamlit Frontend
=============================================
This file is the API-connected version of the original app.py.
All UI layout, CSS styling, page structure, and feature set are
preserved exactly. ML operations are delegated to the FastAPI
backend via frontend/api_client.py.

The original app.py at the project root is NOT modified.

Run this frontend:
    streamlit run frontend/app.py

The FastAPI backend must be running first:
    uvicorn backend.main:app --host 0.0.0.0 --port 8000

Configure the backend URL via environment variable:
    API_BASE_URL=http://localhost:8000  (default)
"""

import io
import hashlib
import base64

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from frontend.api_client import (
    APIError,
    API_BASE_URL,
    health_check,
    list_models,
    predict as api_predict,
    predict_all as api_predict_all,
    explain_gradcam as api_gradcam,
    explain_shap as api_shap,
)

# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="MediLeaf AI",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------------------------
# 2. CUSTOM CSS  (identical to original app.py)
# --------------------------------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: linear-gradient(135deg, #f3faf3, #ffffff, #e8f5e9);
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #063b27, #075b36);
}

[data-testid="stSidebar"] * {
    color: white !important;
}

.hero {
    background: linear-gradient(110deg, #063b27, #12834b);
    padding: 35px;
    border-radius: 22px;
    color: white;
    margin-bottom: 25px;
    box-shadow: 0 8px 25px rgba(0,80,40,.13);
}

.hero h1 {
    font-size: 43px;
    font-weight: 800;
    margin-bottom: 8px;
}

.hero p {
    font-size: 17px;
    color: #e0f4e7;
}

.section-title {
    color: #075b36;
    font-size: 25px;
    font-weight: 800;
    margin-top: 15px;
    margin-bottom: 15px;
}

.info-card {
    background: white;
    border: 1px solid #d8eadc;
    border-radius: 18px;
    padding: 22px;
    min-height: 145px;
    box-shadow: 0 4px 15px rgba(0,70,30,.05);
}

.info-card h3 {
    color: #087443;
    margin-bottom: 8px;
}

.info-card p {
    color: #52665a;
    font-size: 14px;
}

.result-card {
    background: linear-gradient(120deg, #e3f8e9, #ffffff);
    border: 1px solid #b9e5c4;
    border-radius: 18px;
    padding: 23px;
    margin-bottom: 12px;
}

.result-card h2 {
    color: #075b36;
}

.small-note {
    color: #64756a;
    font-size: 13px;
}

.stButton > button {
    background: linear-gradient(90deg, #087443, #16a05d);
    color: white;
    border: none;
    border-radius: 12px;
    padding: 10px 22px;
    font-weight: 700;
    width: 100%;
}

.stButton > button:hover {
    background: #075b36;
    color: white;
    border: none;
}

.footer {
    background: #063b27;
    color: white;
    text-align: center;
    padding: 19px;
    border-radius: 15px;
    margin-top: 35px;
}

.backend-status-ok {
    background: #e3f8e9;
    border: 1px solid #b9e5c4;
    border-radius: 10px;
    padding: 8px 14px;
    color: #075b36;
    font-size: 13px;
}

.backend-status-err {
    background: #fff3f3;
    border: 1px solid #f5c6c6;
    border-radius: 10px;
    padding: 8px 14px;
    color: #c0392b;
    font-size: 13px;
}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# 3. BACKEND HEALTH  (replaces load_models)
# --------------------------------------------------

@st.cache_data(ttl=30)
def get_backend_health() -> dict | None:
    """
    Poll GET /health once per 30 s and cache the result.
    Returns the health dict on success, None on APIError.
    """
    try:
        return health_check()
    except APIError:
        return None


@st.cache_data(ttl=300)
def get_models_list() -> dict | None:
    """
    Fetch GET /models and cache for 5 minutes.
    Returns the models dict on success, None on APIError.
    """
    try:
        return list_models()
    except APIError:
        return None


def _backend_status_banner() -> bool:
    """
    Show a small inline status indicator in the sidebar.
    Returns True if backend is reachable and models are loaded.
    """
    health = get_backend_health()

    if health is None:
        st.sidebar.markdown(
            '<div class="backend-status-err">'
            '🔴 Backend unreachable<br>'
            f'<small>{API_BASE_URL}</small>'
            '</div>',
            unsafe_allow_html=True
        )
        return False

    if not health.get("models_loaded", False):
        st.sidebar.markdown(
            '<div class="backend-status-err">'
            '🟡 Backend running — models not loaded'
            '</div>',
            unsafe_allow_html=True
        )
        return False

    st.sidebar.markdown(
        '<div class="backend-status-ok">'
        '🟢 Backend connected'
        '</div>',
        unsafe_allow_html=True
    )
    return True


# --------------------------------------------------
# 4. IMAGE DISPLAY HELPER
# --------------------------------------------------

def _display_uploaded_image(image: Image.Image) -> None:
    """Show the uploaded image at 224×224 as displayed in original app.py."""
    st.image(
        image,
        caption="Uploaded Mango Leaf",
        use_container_width=True,
    )


# --------------------------------------------------
# 5. SIDEBAR NAVIGATION  (identical to original app.py)
# --------------------------------------------------

with st.sidebar:

    st.markdown(
        "<h1 style='text-align:center;'>🌿</h1>",
        unsafe_allow_html=True
    )

    st.markdown(
        "<h2 style='text-align:center;'>MediLeaf AI</h2>",
        unsafe_allow_html=True
    )

    st.markdown(
        "<p style='text-align:center;'>Smart Diagnosis.<br>Healthier Harvest.</p>",
        unsafe_allow_html=True
    )

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Home",
            "Disease Detection",
            "Explainable AI",
            "About Project"
        ]
    )

    st.divider()

    # Backend connection indicator
    backend_ok = _backend_status_banner()

    st.divider()

    st.markdown(
        "<p style='text-align:center;'>🌱 Healthy Leaves,<br>Healthy Future</p>",
        unsafe_allow_html=True
    )


# --------------------------------------------------
# 6. HERO SECTION  (identical to original app.py)
# --------------------------------------------------

def show_hero() -> None:
    st.markdown("""
    <div class="hero">
        <h1>🌿 MediLeaf AI</h1>
        <h3>AI-Powered Mango Leaf Disease Detection</h3>
        <p>
        Understand predictions through Explainable Artificial Intelligence.
        </p>
        <p><b>Predict   •   Understand   •   Protect</b></p>
    </div>
    """, unsafe_allow_html=True)


# --------------------------------------------------
# 7. HOME PAGE  (identical to original app.py)
# --------------------------------------------------

if page == "Home":

    show_hero()

    st.markdown(
        '<div class="section-title">Welcome to MediLeaf AI</div>',
        unsafe_allow_html=True
    )

    st.write(
        "MediLeaf AI is a deep-learning-based mango leaf "
        "disease classification system. It combines three "
        "trained models with Explainable AI techniques "
        "to make model predictions easier to inspect."
    )

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div class="info-card">
            <h3>🌿 Disease Detection</h3>
            <p>
            Upload a mango leaf image and obtain
            predictions from three trained models.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="info-card">
            <h3>🔍 Explainable AI</h3>
            <p>
            Explore SHAP feature contributions and
            Grad-CAM heatmaps to inspect model outputs.
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    col3, col4, col5 = st.columns(3)

    with col3:
        st.metric("Classification Models", "3")

    with col4:
        st.metric("Disease Classes", "8")

    with col5:
        st.metric("Dataset Images", "3,979")

    if not backend_ok:
        st.error(
            "⚠️ The FastAPI backend is not reachable. "
            f"Start it with: `uvicorn backend.main:app --host 0.0.0.0 --port 8000` "
            f"and ensure API_BASE_URL is set to `{API_BASE_URL}`."
        )
    else:
        st.info(
            "Go to Disease Detection from the sidebar to upload "
            "a mango leaf image and start the analysis."
        )


# --------------------------------------------------
# 8. DISEASE DETECTION PAGE
# --------------------------------------------------

elif page == "Disease Detection":

    show_hero()

    st.markdown(
        '<div class="section-title">🍃 Upload Your Mango Leaf</div>',
        unsafe_allow_html=True
    )

    if not backend_ok:
        st.error(
            "⚠️ The FastAPI backend is not reachable. "
            "Disease detection requires the backend to be running. "
            f"Start it with: `uvicorn backend.main:app --host 0.0.0.0 --port 8000`"
        )
        st.stop()

    uploaded_file = st.file_uploader(
        "Choose a mango leaf image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        file_bytes = uploaded_file.getvalue()
        filename   = uploaded_file.name or "leaf.jpg"
        image_hash = hashlib.md5(file_bytes).hexdigest()

        # Display the uploaded image (resize to 224×224 for display,
        # matching the original app.py behaviour)
        display_image = Image.open(io.BytesIO(file_bytes)).convert("RGB").resize((224, 224))

        col1, col2 = st.columns([1, 1])

        with col1:
            _display_uploaded_image(display_image)

        with col2:
            st.markdown("### Image Information")
            st.write("Image format:", uploaded_file.type or "RGB")
            st.write("Image size:", "224 × 224")
            st.write("Color channels:", "RGB")
            st.markdown(
                '<p class="small-note">The image will be passed '
                'to all three trained classification models.</p>',
                unsafe_allow_html=True
            )

        if st.button(
            "🔍 Analyze Leaf Image",
            use_container_width=True
        ):
            with st.spinner("Analyzing image using all three models..."):
                try:
                    response = api_predict_all(file_bytes, filename)

                    # Normalise to the same dict shape used in session_state
                    results = {}
                    for model_name, res in response["results"].items():
                        results[model_name] = {
                            "class":         res["predicted_class"],
                            "confidence":    res["confidence"],
                            "probabilities": res["probabilities"],
                        }

                    st.session_state["results"]     = results
                    st.session_state["image_hash"]  = image_hash
                    st.session_state["file_bytes"]  = file_bytes
                    st.session_state["filename"]    = filename
                    st.session_state["image_array"] = np.array(display_image)

                    # Clear stale explanation results for a new image
                    st.session_state.pop("shap_result",    None)
                    st.session_state.pop("gradcam_result", None)

                except APIError as exc:
                    st.error(f"Analysis failed: {exc}")
                    st.stop()

            st.success("Image analysis completed!")

        # Display results for the current image
        if (
            "results" in st.session_state
            and st.session_state.get("image_hash") == image_hash
        ):
            results = st.session_state["results"]

            st.markdown(
                '<div class="section-title">Prediction Results</div>',
                unsafe_allow_html=True
            )

            cols = st.columns(3)

            for col, (model_name, result) in zip(cols, results.items()):
                with col:
                    st.markdown(
                        f"""
                        <div class="result-card">
                            <h3>{model_name}</h3>
                            <h2>{result['class']}</h2>
                            <p><b>Confidence:</b>
                            {result['confidence']:.2f}%</p>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

            st.markdown("### Model Comparison")

            comparison = pd.DataFrame([
                {
                    "Model":            name,
                    "Predicted Class":  result["class"],
                    "Confidence (%)":   round(result["confidence"], 2),
                }
                for name, result in results.items()
            ])

            st.dataframe(
                comparison,
                use_container_width=True,
                hide_index=True
            )

            predicted_classes = [r["class"] for r in results.values()]

            if len(set(predicted_classes)) == 1:
                st.success(
                    "All three models agree on the predicted class."
                )
            else:
                st.warning(
                    "The models produced different predictions. "
                    "Review their individual results."
                )

            st.info(
                "Confidence is the model's predicted probability "
                "for its selected class. It does not guarantee "
                "that the prediction is correct."
            )


# --------------------------------------------------
# 9. EXPLAINABLE AI PAGE
# --------------------------------------------------

elif page == "Explainable AI":

    show_hero()

    st.markdown(
        '<div class="section-title">✨ Explainable AI Insights</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Explainable AI helps us inspect how our trained models "
        "arrive at their predictions. We use SHAP and Grad-CAM "
        "to provide complementary explanations."
    )

    if not backend_ok:
        st.error(
            "⚠️ The FastAPI backend is not reachable. "
            "XAI explanations require the backend to be running."
        )
        st.stop()

    if "results" not in st.session_state:
        st.warning(
            "Please visit Disease Detection, upload a leaf image "
            "and click Analyze Leaf Image first."
        )

    else:
        results    = st.session_state["results"]
        file_bytes = st.session_state["file_bytes"]
        filename   = st.session_state.get("filename", "leaf.jpg")

        MODEL_NAMES = list(results.keys())

        selected_model = st.selectbox(
            "Select a model to explain",
            MODEL_NAMES
        )

        result      = results[selected_model]
        class_index = list({
            "Anthracnose": 0, "Bacterial Canker": 1, "Cutting Weevil": 2,
            "Die Back": 3, "Gall Midge": 4, "Healthy": 5,
            "Powdery Mildew": 6, "Sooty Mould": 7,
        }.values())[list({
            "Anthracnose": 0, "Bacterial Canker": 1, "Cutting Weevil": 2,
            "Die Back": 3, "Gall Midge": 4, "Healthy": 5,
            "Powdery Mildew": 6, "Sooty Mould": 7,
        }.keys()).index(result["class"])]

        st.markdown(
            f"""
            <div class="result-card">
                <h3>Selected Model: {selected_model}</h3>
                <h2>Prediction: {result['class']}</h2>
                <p>Confidence: {result['confidence']:.2f}%</p>
            </div>
            """,
            unsafe_allow_html=True
        )

        tab1, tab2 = st.tabs([
            "🔍 SHAP Explanation",
            "🔥 Grad-CAM Visualization"
        ])

        # ---- SHAP tab ----
        with tab1:

            st.markdown("### SHAP Feature Contribution")

            st.write(
                "SHAP estimates how input image features "
                "contribute to the selected model output."
            )

            st.info(
                "SHAP calculations may take some time. "
                "They are generated only when requested."
            )

            if st.button("Generate SHAP Explanation", key="shap_button"):

                try:
                    with st.spinner("Calculating SHAP feature contributions..."):
                        shap_img, pred_class, pred_idx = api_shap(
                            file_bytes, filename, selected_model
                        )

                    st.session_state["shap_result"] = (selected_model, class_index)

                    st.image(
                        shap_img,
                        caption=f"SHAP Explanation — {selected_model}: {pred_class}",
                        use_container_width=True,
                    )

                    st.success("SHAP explanation generated successfully.")

                except APIError as exc:
                    st.error(f"Unable to generate SHAP explanation: {exc}")

            elif st.session_state.get("shap_result") == (selected_model, class_index):
                st.caption(
                    "The SHAP explanation was generated earlier. "
                    "Click Generate SHAP Explanation to calculate it again."
                )

            st.markdown("""
            **How to interpret SHAP:**
            - Positive contributions support the selected model output.
            - Negative contributions oppose the selected model output.
            - Contribution strength depends on the SHAP value.
            """)

        # ---- Grad-CAM tab ----
        with tab2:

            st.markdown("### Grad-CAM Heatmap")

            st.write(
                "Grad-CAM highlights spatial regions that "
                "influenced the selected class score."
            )

            if st.button("Generate Grad-CAM", key="gradcam_button"):

                try:
                    with st.spinner("Generating Grad-CAM heatmap..."):
                        overlay_img, pred_class, pred_idx = api_gradcam(
                            file_bytes, filename, selected_model
                        )

                    st.session_state["gradcam_result"] = (selected_model, class_index)

                    st.image(
                        overlay_img,
                        caption=f"Grad-CAM — {selected_model}: {pred_class}",
                        use_container_width=True,
                    )

                    st.success("Grad-CAM visualization generated successfully.")

                except APIError as exc:
                    st.error(f"Unable to generate Grad-CAM: {exc}")

            st.markdown("""
            **How to interpret Grad-CAM:**
            - Warm regions indicate stronger activation in the heatmap.
            - Cooler regions indicate relatively weaker activation.
            - The visualization helps inspect regions influencing the selected class score.
            """)

    st.markdown("---")

    st.markdown("### Why use both techniques?")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div class="info-card">
            <h3>🔍 SHAP</h3>
            <p>
            Estimates the contribution of input image
            features to the selected model output.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="info-card">
            <h3>🔥 Grad-CAM</h3>
            <p>
            Visualizes spatial regions that influenced
            the selected class score.
            </p>
        </div>
        """, unsafe_allow_html=True)


# --------------------------------------------------
# 10. ABOUT PROJECT PAGE  (identical to original app.py)
# --------------------------------------------------

elif page == "About Project":

    show_hero()

    st.markdown(
        '<div class="section-title">About MediLeaf AI</div>',
        unsafe_allow_html=True
    )

    st.write(
        "MediLeaf AI combines deep learning and Explainable "
        "Artificial Intelligence to classify mango leaf images "
        "and provide visual and feature-contribution explanations."
    )

    st.markdown("### Dataset")

    st.write(
        "MangoLeafBD dataset containing 3,979 images "
        "across eight classification categories."
    )

    st.markdown("### Deep Learning Models")

    st.write("""
    - Custom CNN
    - MobileNetV2
    - EfficientNetB0
    """)

    st.markdown("### Explainable AI Techniques")

    st.write("""
    - SHAP – SHapley Additive exPlanations
    - Grad-CAM – Gradient-weighted Class Activation Mapping
    """)

    st.markdown("### Technologies Used")

    st.write("""
    Python • TensorFlow • Keras • FastAPI • Streamlit • SHAP •
    NumPy • Pandas • Matplotlib • Pillow
    """)

    st.markdown("### Architecture")

    st.write(
        "The frontend communicates with a separate FastAPI backend "
        "that handles all model inference, Grad-CAM, and SHAP computations. "
        "The Streamlit app sends images over HTTP and displays the results "
        "returned by the backend."
    )

    # Show live model metrics if backend is available
    models_data = get_models_list()

    if models_data:
        st.markdown("### Model Performance (Test Set — 597 images)")

        metrics_rows = []
        for m in models_data["models"]:
            metrics_rows.append({
                "Model":     m["name"],
                "Accuracy":  f"{m['accuracy']:.6f}",
                "Macro F1":  f"{m['macro_f1']:.6f}",
            })

        st.dataframe(
            pd.DataFrame(metrics_rows),
            use_container_width=True,
            hide_index=True,
        )

    st.markdown("### Project Objective")

    st.write(
        "To develop a mango leaf disease classification "
        "application that combines model comparison with "
        "Explainable AI techniques for better interpretation "
        "of model predictions."
    )

    st.markdown("### Backend")

    st.write(f"Connected to: `{API_BASE_URL}`")

    health = get_backend_health()
    if health:
        st.write(f"Status: {health.get('message', 'Running')}")
    else:
        st.warning("Backend is currently unreachable.")


# --------------------------------------------------
# 11. FOOTER  (identical to original app.py)
# --------------------------------------------------

st.markdown("""
<div class="footer">
    🌿 <b>MediLeaf AI</b>
      |   Powered by Deep Learning
      •   Explained by XAI
    <br><br>
    <i>Smarter Agriculture. A Greener Tomorrow.</i>
</div>
""", unsafe_allow_html=True)
