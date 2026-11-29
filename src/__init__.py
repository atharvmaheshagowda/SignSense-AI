"""Core package for the offline AI Sign Language Detector."""

from src.camera import CameraError, initialize_camera, read_frame, release_camera
from src.dataset_collector import (
    CSV_HEADER,
    DEFAULT_DATASET_PATH,
    DatasetCollector,
    DatasetCollectorError,
    TARGET_SAMPLES_PER_CLASS,
)
from src.dynamic_dataset_collector import (
    DEFAULT_DYNAMIC_DATA_DIR,
    DEFAULT_DYNAMIC_LABELS,
    DynamicDatasetCollector,
    DynamicDatasetError,
)
from src.dynamic_sign_recognizer import (
    DEFAULT_DYNAMIC_METADATA_PATH,
    DEFAULT_DYNAMIC_MODEL_PATH,
    DynamicSignRecognizer,
    DynamicSignRecognizerError,
)
from src.hand_detector import DEFAULT_MODEL_PATH, DetectedHand, HandDetector, HandDetectorError
from src.landmark_features import (
    ASL_STATIC_CLASSES,
    LandmarkFeatureError,
    NUM_FEATURES,
    NUM_LANDMARKS,
    extract_landmark_features,
)
from src.mode_manager import ModeManager, ModeState, SignMode
from src.motion_detector import MotionConfig, MotionDetector
from src.sequence_buffer import SequenceBuffer
from src.sign_recognizer import (
    DuplicateSignGuard,
    IGNORED_SIGNS,
    PredictionResult,
    PredictionSmoother,
    SentenceBuilder,
    SignRecognizer,
    SignRecognizerError,
)
from src.speech import SpeechManager

__all__ = [
    "ASL_STATIC_CLASSES",
    "CSV_HEADER",
    "CameraError",
    "DEFAULT_DATASET_PATH",
    "DEFAULT_DYNAMIC_DATA_DIR",
    "DEFAULT_DYNAMIC_LABELS",
    "DEFAULT_DYNAMIC_METADATA_PATH",
    "DEFAULT_DYNAMIC_MODEL_PATH",
    "DEFAULT_MODEL_PATH",
    "DatasetCollector",
    "DatasetCollectorError",
    "DetectedHand",
    "DuplicateSignGuard",
    "DynamicDatasetCollector",
    "DynamicDatasetError",
    "DynamicSignRecognizer",
    "DynamicSignRecognizerError",
    "HandDetector",
    "HandDetectorError",
    "IGNORED_SIGNS",
    "LandmarkFeatureError",
    "ModeManager",
    "ModeState",
    "MotionConfig",
    "MotionDetector",
    "NUM_FEATURES",
    "NUM_LANDMARKS",
    "PredictionResult",
    "PredictionSmoother",
    "SentenceBuilder",
    "SequenceBuffer",
    "SignMode",
    "SignRecognizer",
    "SignRecognizerError",
    "SpeechManager",
    "TARGET_SAMPLES_PER_CLASS",
    "extract_landmark_features",
    "initialize_camera",
    "read_frame",
    "release_camera",
]
