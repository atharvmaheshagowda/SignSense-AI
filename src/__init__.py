"""Core package for the offline AI Sign Language Detector."""

from src.camera import CameraError, initialize_camera, read_frame, release_camera
from src.dataset_collector import (
    CSV_HEADER,
    DEFAULT_DATASET_PATH,
    DatasetCollector,
    DatasetCollectorError,
    TARGET_SAMPLES_PER_CLASS,
)
from src.hand_detector import DEFAULT_MODEL_PATH, DetectedHand, HandDetector, HandDetectorError
from src.landmark_features import (
    ASL_STATIC_CLASSES,
    LandmarkFeatureError,
    NUM_FEATURES,
    NUM_LANDMARKS,
    extract_landmark_features,
)
from src.sign_recognizer import (
    PredictionResult,
    PredictionSmoother,
    SentenceBuilder,
    SignRecognizer,
    SignRecognizerError,
)

__all__ = [
    "ASL_STATIC_CLASSES",
    "CSV_HEADER",
    "CameraError",
    "DEFAULT_DATASET_PATH",
    "DEFAULT_MODEL_PATH",
    "DatasetCollector",
    "DatasetCollectorError",
    "DetectedHand",
    "HandDetector",
    "HandDetectorError",
    "LandmarkFeatureError",
    "NUM_FEATURES",
    "NUM_LANDMARKS",
    "PredictionResult",
    "PredictionSmoother",
    "SentenceBuilder",
    "SignRecognizer",
    "SignRecognizerError",
    "TARGET_SAMPLES_PER_CLASS",
    "extract_landmark_features",
    "initialize_camera",
    "read_frame",
    "release_camera",
]
