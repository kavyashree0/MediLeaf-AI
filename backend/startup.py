"""
MediLeaf AI — Model Startup / Download
========================================
Downloads model files and SHAP background data from Hugging Face Hub
into a local cache directory on first startup. Subsequent startups
use the cached files without downloading again.

Required environment variables:
    HF_REPO_ID       — Hugging Face repo, e.g. "kavyashree0/medileaf-models"
    MODEL_CACHE_DIR  — local directory to store downloaded files
                       (defaults to /tmp/medileaf_models on Render)

Optional:
    HF_TOKEN         — only needed for private HF repositories
"""

import os
import logging

logger = logging.getLogger(__name__)

# Files to download from the HF repo
REQUIRED_FILES = [
    "custom_cnn_retrained_best.keras",
    "mobilenetv2_retrained_final.keras",
    "efficientnetb0_retrained_final.keras",
    "shap_background_images.npy",
]


def download_models_if_needed() -> dict[str, str]:
    """
    Check if model files are present in MODEL_CACHE_DIR.
    Download any missing files from Hugging Face Hub.

    Returns
    -------
    dict mapping logical name to local file path:
        {
            "model_dir": "/tmp/medileaf_models",
            "shap_dir":  "/tmp/medileaf_models",
        }
    Raises RuntimeError if HF_REPO_ID is not set.
    Raises FileNotFoundError if download fails for any required file.
    """
    hf_repo_id      = os.getenv("HF_REPO_ID", "")
    model_cache_dir = os.getenv("MODEL_CACHE_DIR", "/tmp/medileaf_models")
    hf_token        = os.getenv("HF_TOKEN", None) or None

    if not hf_repo_id:
        raise RuntimeError(
            "HF_REPO_ID environment variable is not set.\n"
            "Set it to your Hugging Face model repository, "
            "e.g. 'kavyashree0/medileaf-models'.\n"
            "If running locally with MODEL_DIR set, you can skip "
            "HF download by ensuring MODEL_DIR contains the model files."
        )

    os.makedirs(model_cache_dir, exist_ok=True)

    # Check which files are already cached
    missing = [
        f for f in REQUIRED_FILES
        if not os.path.exists(os.path.join(model_cache_dir, f))
    ]

    if not missing:
        logger.info(
            "All %d model files found in cache at %s — skipping download.",
            len(REQUIRED_FILES), model_cache_dir
        )
        return {"model_dir": model_cache_dir, "shap_dir": model_cache_dir}

    logger.info(
        "%d file(s) missing from cache. Downloading from HF Hub repo '%s' ...",
        len(missing), hf_repo_id
    )

    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        raise RuntimeError(
            "huggingface_hub is not installed. "
            "Add 'huggingface-hub' to requirements.txt."
        )

    for filename in missing:
        logger.info("  Downloading %s ...", filename)
        try:
            local_path = hf_hub_download(
                repo_id=hf_repo_id,
                filename=filename,
                local_dir=model_cache_dir,
                token=hf_token,
            )
            size_mb = os.path.getsize(local_path) / (1024 ** 2)
            logger.info("  Downloaded %s  (%.1f MB)", filename, size_mb)
        except Exception as exc:
            raise FileNotFoundError(
                f"Failed to download '{filename}' from HF Hub repo '{hf_repo_id}': {exc}\n"
                "Check that HF_REPO_ID is correct and the file exists in the repository."
            ) from exc

    logger.info(
        "All model files ready in %s.", model_cache_dir
    )
    return {"model_dir": model_cache_dir, "shap_dir": model_cache_dir}
