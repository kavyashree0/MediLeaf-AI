# 🌿 MediLeaf AI

**Explainable Deep Learning Based Mango Leaf Disease Classification**

MediLeaf AI classifies mango leaf diseases from images using three trained deep learning models and provides visual explanations through Grad-CAM and SHAP. The system is built as a full-stack application with a FastAPI backend and a Streamlit frontend.

---

## Table of Contents

- [Overview](#overview)
- [Disease Classes](#disease-classes)
- [Model Performance](#model-performance)
- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [Technology Stack](#technology-stack)
- [Installation](#installation)
- [Running the Application](#running-the-application)
- [API Documentation](#api-documentation)
- [Explainable AI](#explainable-ai)
- [Notebook](#notebook)
- [Dataset](#dataset)
- [Important Notes](#important-notes)

---

## Overview

MediLeaf AI was built to support the early detection of mango leaf diseases using deep learning. The system accepts a mango leaf image and returns:

- Predicted disease class and confidence score from up to three models
- Model agreement indicator across all three classifiers
- Grad-CAM heatmap showing which image regions influenced the prediction
- SHAP feature contribution map showing pixel-level importance

The project does not retrain models. All three `.keras` model files are trained artefacts loaded at startup. Evaluation metrics are locked from the original test run on 597 images.

---

## Disease Classes

The system classifies mango leaf images into eight categories:

| Index | Class |
|---|---|
| 0 | Anthracnose |
| 1 | Bacterial Canker |
| 2 | Cutting Weevil |
| 3 | Die Back |
| 4 | Gall Midge |
| 5 | Healthy |
| 6 | Powdery Mildew |
| 7 | Sooty Mould |

---

## Model Performance

Test set: **597 images** from the MangoLeafBD dataset.

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 |
|---|---|---|---|---|---|
| Custom CNN | 0.994975 | 0.995109 | 0.995000 | 0.994999 | 0.994974 |
| MobileNetV2 | 0.996650 | 0.996711 | 0.996621 | 0.996643 | 0.996650 |
| EfficientNetB0 | 0.996650 | 0.996667 | 0.996667 | 0.996667 | 0.996650 |

These metrics are from the original training evaluation and are not modified.

---

## Architecture

```
┌─────────────────────────────────┐        HTTP (multipart/form-data)
│        Streamlit Frontend        │ ─────────────────────────────────►
│       frontend/app.py            │                                   │
│  - Image upload                  │◄───────────────────────────────── │
│  - Model selection               │        JSON + base64 PNG          │
│  - Results display               │                                   ▼
│  - Grad-CAM visualisation        │          ┌──────────────────────────────┐
│  - SHAP explanation              │          │      FastAPI Backend           │
└─────────────────────────────────┘          │      backend/main.py          │
                                              │                              │
                                              │  Routes:                     │
                                              │  GET  /health                │
                                              │  GET  /models                │
                                              │  POST /predict               │
                                              │  POST /predict-all           │
                                              │  POST /explain/gradcam       │
                                              │  POST /explain/shap          │
                                              │                              │
                                              │  Services:                   │
                                              │  - ModelService (singleton)  │
                                              │  - PredictionService         │
                                              │  - GradCAMService            │
                                              │  - SHAPService               │
                                              └──────────────────────────────┘
                                                           │
                                              ┌────────────▼─────────────────┐
                                              │     Trained Keras Models      │
                                              │  models_retrained/ (Drive)    │
                                              │  - Custom CNN      (5.3 MB)   │
                                              │  - MobileNetV2    (13.0 MB)   │
                                              │  - EfficientNetB0 (20.0 MB)   │
                                              └──────────────────────────────┘
```

**Key design decisions:**

- The Streamlit frontend contains no ML logic. All inference, Grad-CAM, and SHAP computations run in the FastAPI backend.
- Models are loaded once at startup using a module-level singleton. They are never reloaded per request.
- Preprocessing is identical for all three models: PIL open → RGB → resize 224×224 → float32 array. No normalisation is applied. This matches training behaviour exactly.
- SHAP uses `GradientExplainer` with 2 background samples and `nsamples=5`.
- Grad-CAM uses three separate code paths: layer-walk for Custom CNN, sub-model extraction for MobileNetV2 and EfficientNetB0.

---

## Project Structure

```
MediLeaf-AI/
│
├── app.py                          # Original Streamlit app (Drive only, not modified)
├── requirements.txt                # All Python dependencies
├── .env.example                    # Environment variable template
├── .gitignore
├── .gitattributes                  # Git LFS configuration
├── README.md
│
├── backend/                        # FastAPI backend
│   ├── main.py                     # App entry point, lifespan startup
│   ├── config.py                   # All constants and path configuration
│   ├── routes/
│   │   ├── health.py               # GET /  GET /health
│   │   ├── prediction.py           # GET /models  POST /predict  POST /predict-all
│   │   └── explanation.py          # POST /explain/gradcam  POST /explain/shap
│   ├── services/
│   │   ├── model_service.py        # Singleton model loader
│   │   ├── prediction_service.py   # preprocess_image + predict_single + predict_all
│   │   ├── gradcam_service.py      # Three-path Grad-CAM + overlay renderer
│   │   └── shap_service.py        # GradientExplainer + select_shap_class + renderer
│   └── schemas/
│       └── response.py             # Pydantic response models
│
├── frontend/                       # Streamlit frontend (API-connected)
│   ├── app.py                      # Full Streamlit UI
│   └── api_client.py               # HTTP client for FastAPI communication
│
├── models/                         # Trained model files (Git LFS)
│   ├── custom_cnn_retrained_best.keras
│   ├── mobilenetv2_retrained_final.keras
│   └── efficientnetb0_retrained_final.keras
│
├── notebooks/
│   └── MediLeaf_AI_Master_Notebook.ipynb   # 22-section master Colab notebook
│
├── shap/                           # SHAP background data (Git LFS)
│   └── shap_background_images.npy
│
├── gradcam/                        # Grad-CAM output images (generated at runtime)
├── plots/                          # Performance charts (generated at runtime)
├── results/                        # Evaluation CSVs and summaries
├── assets/                         # Static assets
├── docs/
│   └── screenshots/                # Application screenshots
└── tests/
    ├── test_health.py
    ├── test_prediction.py
    └── test_models.py
```

---

## Technology Stack

| Layer | Technology |
|---|---|
| Deep Learning | TensorFlow 2.x · Keras |
| Explainability | SHAP (GradientExplainer) · Grad-CAM |
| Backend API | FastAPI · Uvicorn · Pydantic |
| Frontend | Streamlit |
| Image Processing | Pillow · NumPy |
| Data & Visualisation | Pandas · Matplotlib |
| Environment | Python 3.10+ · python-dotenv |
| Model Storage | Git LFS |

---

## Installation

### Prerequisites

- Python 3.10 or later
- Git with Git LFS installed (`git lfs install`)
- The three trained `.keras` model files and `shap_background_images.npy` from Google Drive

### Steps

**1. Clone the repository**

```bash
git clone https://github.com/<your-username>/MediLeaf-AI.git
cd MediLeaf-AI
```

**2. Pull Git LFS files**

```bash
git lfs pull
```

**3. Create a virtual environment**

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate
```

**4. Install dependencies**

```bash
pip install -r requirements.txt
```

**5. Configure environment variables**

```bash
cp .env.example .env
```

Edit `.env` and set the correct paths:

```env
PROJECT_DIR=/content/drive/MyDrive/MediLeaf_AI   # or your local path
MODEL_DIR=/path/to/models_retrained
SHAP_DIR=/path/to/shap
API_BASE_URL=http://localhost:8000
```

**6. Place model files**

Copy the three `.keras` files into the `models/` directory and `shap_background_images.npy` into `shap/`.

---

## Running the Application

### Start the FastAPI backend

```bash
uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

The backend loads all three models on startup. Wait for the log line:

```
All 3 models loaded successfully.
```

### Start the Streamlit frontend

Open a second terminal in the same directory:

```bash
streamlit run frontend/app.py
```

Then open `http://localhost:8501` in your browser.

### Running in Google Colab

See `notebooks/MediLeaf_AI_Master_Notebook.ipynb` Section 18–20 for complete Colab setup instructions including Drive mounting, backend startup with `nest_asyncio`, and public tunnel via `localtunnel`.

---

## API Documentation

Interactive API docs are available at `http://localhost:8000/docs` once the backend is running.

### Endpoints

#### `GET /`
Returns API name and version.

#### `GET /health`
Returns backend status and model loading state.

```json
{
  "status": "ok",
  "models_loaded": true,
  "models_available": ["Custom CNN", "MobileNetV2", "EfficientNetB0"],
  "message": "MediLeaf AI backend is running. All models loaded."
}
```

#### `GET /models`
Returns all available models with their locked test metrics.

#### `POST /predict`
Run prediction with a single model.

**Form fields:** `file` (image), `model_name` (string)

```json
{
  "result": {
    "model_name": "MobileNetV2",
    "predicted_class": "Anthracnose",
    "class_index": 0,
    "confidence": 97.43,
    "probabilities": [0.9743, 0.012, ...]
  }
}
```

#### `POST /predict-all`
Run all three models on the same image.

**Form fields:** `file` (image)

```json
{
  "results": {
    "Custom CNN":     { ... },
    "MobileNetV2":    { ... },
    "EfficientNetB0": { ... }
  },
  "agreement": true,
  "predicted_classes": ["Anthracnose", "Anthracnose", "Anthracnose"]
}
```

#### `POST /explain/gradcam`
Generate a Grad-CAM heatmap overlay.

**Form fields:** `file` (image), `model_name` (string)

Returns a base64-encoded PNG of the original image with heatmap overlay.

#### `POST /explain/shap`
Generate a SHAP feature contribution plot.

**Form fields:** `file` (image), `model_name` (string)

Returns a base64-encoded PNG of the SHAP image plot.

> **Note:** SHAP computation takes 20–60 seconds depending on hardware. The request timeout for `/explain/shap` is set to 300 seconds in the frontend.

---

## Explainable AI

MediLeaf AI uses two complementary XAI techniques:

### Grad-CAM

Gradient-weighted Class Activation Mapping highlights the spatial regions of the input image that most influenced the predicted class score. The heatmap is overlaid on the original image using a jet colour map (warm = high activation, cool = low activation).

Target layers used (verified from original `app.py`):

| Model | Target Layer |
|---|---|
| Custom CNN | `conv2d_3` (layer-walk strategy) |
| MobileNetV2 | `Conv_1` inside `mobilenetv2_1.00_224` |
| EfficientNetB0 | `top_conv` inside `efficientnetb0` |

### SHAP

SHapley Additive exPlanations estimates the contribution of each input pixel to the model output using `shap.GradientExplainer`. Positive contributions (red) support the predicted class. Negative contributions (blue) oppose it.

Configuration: 2 background reference samples, 5 integration samples (`nsamples=5`).

---

## Notebook

`notebooks/MediLeaf_AI_Master_Notebook.ipynb` is a 22-section Google Colab notebook that covers the full project lifecycle from Drive mount to GitHub preparation. It is executable from top to bottom and saves all outputs back to Google Drive.

| Sections | Content |
|---|---|
| 1–4 | Introduction, Drive mount, environment setup, path configuration |
| 5–7 | Dataset verification, model file check, model loading |
| 8–10 | Preprocessing, single prediction, three-model comparison |
| 11–13 | Evaluation metrics, confusion matrices, performance charts |
| 14–16 | Grad-CAM, SHAP, XAI side-by-side comparison |
| 17–19 | Backend installation, startup, API testing (8 tests) |
| 20–21 | Streamlit integration, end-to-end application test |
| 22 | Export, file size check, GitHub preparation |

---

## Dataset

**MangoLeafBD** — publicly available mango leaf disease dataset.

- Total images: 3,979
- Classes: 8 (see [Disease Classes](#disease-classes))
- Image format: JPEG
- Input size used for training and inference: 224 × 224 × 3

The dataset is not included in this repository.

---

## Important Notes

1. **Preprocessing** — All three models use identical preprocessing: PIL open, RGB convert, resize to 224×224, cast to float32. No normalisation is applied. Changing this will produce incorrect predictions.
2. **Class ordering** — The eight class names must remain in the exact order defined in `backend/config.py`. Changing the order will corrupt all predictions.
3. **Model files** — Do not replace or modify the `.keras` files. The Grad-CAM layer names are tied to the specific trained model architectures.
4. **Credentials** — Never commit `.env`, Google Drive tokens, or GitHub tokens to this repository. Use `.env.example` as a template only.
5. **Git LFS** — Run `git lfs install` before cloning or the model files will be downloaded as pointer text files, not binary model files.

---

## License

This project was developed for academic demonstration purposes.  
Dataset credits: MangoLeafBD (publicly available).

---

*MediLeaf AI — Smarter Agriculture. A Greener Tomorrow.*
