"""ShellSort ML: hand-written shell-shape classifiers (NumPy only)."""
from .data import CLASS_NAMES, FEATURE_NAMES, generate_dataset, stratified_split
from .models import CentroidClassifier, KNNClassifier, SoftmaxRegression
__all__ = ["CLASS_NAMES","FEATURE_NAMES","generate_dataset","stratified_split",
           "CentroidClassifier","KNNClassifier","SoftmaxRegression"]
__version__ = "0.1.0"
