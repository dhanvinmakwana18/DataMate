import os
import platform
import logging

logger = logging.getLogger("datamate.hf_utils")

def configure_hf_for_windows():
    """
    Suppresses Windows symlink warnings and configures local Hugging Face cache.
    """
    if platform.system() == "Windows":
        os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
        os.environ["HF_HUB_DISABLE_SYMLINKS"] = "1"
        if not os.getenv("TERM"):
            os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

    # Set project-local cache location
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    cache_dir = os.path.join(base_dir, ".hf_cache")
    os.environ.setdefault("HF_HOME", cache_dir)
    os.environ.setdefault("TRANSFORMERS_CACHE", os.path.join(cache_dir, "transformers"))
    os.environ.setdefault("HF_DATASETS_CACHE", os.path.join(cache_dir, "datasets"))

configure_hf_for_windows()
