"""
Folders used by all scripts. Override with environment variables:

  WELDSEG_DATA    the dataset (Hugging Face fhi/weld-seam-polar-rgb), default <repo>/data
  WELDSEG_WORK    derived datasets, evaluation cache, default <repo>/work
  WELDSEG_MODELS  checkpoints, one folder per model family as in the Hugging Face
                  model repositories (yolo/, rfdetr/, mask2former/), default <WORK>/models
"""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.abspath(os.environ.get("WELDSEG_DATA", os.path.join(ROOT, "data")))
WORK = os.path.abspath(os.environ.get("WELDSEG_WORK", os.path.join(ROOT, "work")))
MODELS = os.path.abspath(os.environ.get("WELDSEG_MODELS", os.path.join(WORK, "models")))
DS = os.path.join(WORK, "datasets")
CACHE = os.path.join(WORK, "eval_cache")
CONFIGS = os.path.join(ROOT, "configs")
