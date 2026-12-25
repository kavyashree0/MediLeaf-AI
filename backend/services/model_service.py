"""
MediLeaf AI — Model Service
=============================
Singleton loader that holds all three Keras models in memory.
Replaces Streamlit's @st.cache_resource with a module-level instance.

Loading rules (verified from app.py):
  - compile=False for all three models
  - FileNotFoundError raised immediately if any model file is missing
  - Models are loaded once at application startup via lifespan()
"""

import os
import logging
import tensorflow as tf

from backend.config import MODEL_DIR, MODEL_FILES

logger = logging.getLogger(__name__)


class ModelService:
    """
    Loads and holds the three trained Keras models.
    Instantiate once; inject via FastAPI dependency or lifespan state.
    """

    def __init__(self) -> None:
        self._models: dict[str, tf.keras.Model] = {}
        self._loaded: bool = False

    # --------------------------------------------------
    # Loading
    # --------------------------------------------------

    def load_all(self) -> None:
        """
        Load all three models from MODEL_DIR with compile=False.
        Raises FileNotFoundError if any model file is absent.
        Idempotent — subsequent calls are no-ops.
        """
        if self._loaded:
            logger.info("Models already loaded — skipping reload.")
            return

        for name, filename in MODEL_FILES.items():
            path = os.path.join(MODEL_DIR, filename)

            if not os.path.exists(path):
                raise FileNotFoundError(
                    f"Model file not found: {path}\n"
                    f"Ensure MODEL_DIR points to the models_retrained/ folder "
                    f"and the file '{filename}' exists."
                )

            logger.info("Loading model '%s' from %s ...", name, path)
            self._models[name] = tf.keras.models.load_model(
                path,
                compile=False   # preserved exactly from app.py
            )
            logger.info(
                "Model '%s' loaded. Input: %s  Output: %s",
                name,
                self._models[name].input_shape,
                self._models[name].output_shape,
            )

        self._loaded = True
        logger.info("All %d models loaded successfully.", len(self._models))

    # --------------------------------------------------
    # Accessors
    # --------------------------------------------------

    def get_model(self, name: str) -> tf.keras.Model:
        """
        Return a single loaded model by its display name.
        Raises KeyError if the name is not recognised.
        Raises RuntimeError if load_all() has not been called.
        """
        if not self._loaded:
            raise RuntimeError(
                "Models have not been loaded. Call load_all() first."
            )
        if name not in self._models:
            raise KeyError(
                f"Unknown model '{name}'. "
                f"Available: {list(self._models.keys())}"
            )
        return self._models[name]

    def get_all(self) -> dict[str, tf.keras.Model]:
        """Return the full model dict."""
        if not self._loaded:
            raise RuntimeError(
                "Models have not been loaded. Call load_all() first."
            )
        return self._models

    def is_loaded(self) -> bool:
        return self._loaded

    def available_names(self) -> list[str]:
        return list(MODEL_FILES.keys())


# --------------------------------------------------
# Module-level singleton
# --------------------------------------------------

# Import this instance in routes and main.py.
model_service = ModelService()
