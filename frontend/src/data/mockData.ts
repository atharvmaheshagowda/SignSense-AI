import type {
  DatasetClassStat,
  HistoryEntry,
  ModelArtifactSummary,
  PredictionSample,
  SignSenseSettings,
} from '../types/signSense';

export const STATIC_ASL_CLASSES = [
  'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H',
  'I', 'K', 'L', 'M', 'N', 'O', 'P', 'Q',
  'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y',
] as const;

export const DYNAMIC_PRESET_LABELS = [
  'HELLO',
  'THANK_YOU',
  'NO_SIGN',
  'YES',
  'NO',
  'PLEASE',
  'J',
  'Z',
] as const;

export const SAMPLE_LIVE_PREDICTIONS: PredictionSample[] = [
  {
    id: 'pred-h',
    label: 'H',
    displayLabel: 'H',
    pipeline: 'STATIC',
    confidence: 0.964,
    latencyMs: 3.2,
  },
  {
    id: 'pred-i',
    label: 'I',
    displayLabel: 'I',
    pipeline: 'STATIC',
    confidence: 0.948,
    latencyMs: 2.9,
  },
  {
    id: 'pred-hello',
    label: 'HELLO',
    displayLabel: 'HELLO',
    pipeline: 'DYNAMIC',
    confidence: 0.919,
    latencyMs: 9.0,
  },
  {
    id: 'pred-thank-you',
    label: 'THANK_YOU',
    displayLabel: 'THANK YOU',
    pipeline: 'DYNAMIC',
    confidence: 0.97,
    latencyMs: 8.8,
  },
  {
    id: 'pred-no-sign',
    label: 'NO_SIGN',
    displayLabel: 'No Active Sign',
    pipeline: 'DYNAMIC',
    confidence: 0.616,
    isBackground: true,
    latencyMs: 9.1,
  },
  {
    id: 'pred-uncertain',
    label: 'Uncertain',
    displayLabel: 'Uncertain',
    pipeline: 'STATIC',
    confidence: 0.43,
    isUncertain: true,
    latencyMs: 3.1,
  },
];

export const INITIAL_DATASET_STATS: DatasetClassStat[] = [
  { label: 'HELLO', samples: 30, target: 60, sessions: 1, category: 'dynamic' },
  { label: 'THANK_YOU', samples: 31, target: 60, sessions: 1, category: 'dynamic' },
  { label: 'NO_SIGN', samples: 21, target: 60, sessions: 1, category: 'dynamic' },
  { label: 'A–Y Static (24 classes)', samples: 6000, target: 6000, sessions: 1, category: 'static' },
];

/**
 * Reflects actual recorded metrics from local training artifacts (reports/)
 * and clearly documents dataset/session limitations.
 */
export const MODEL_ARTIFACTS: ModelArtifactSummary[] = [
  {
    id: 'static-svm',
    name: 'Static ASL Alphabet Classifier',
    architecture: 'StandardScaler + SVC (RBF kernel, probability=True)',
    artifactPath: 'models/sign_classifier.joblib',
    inputShape: '(63,) wrist-normalized landmarks',
    classesCount: 24,
    classesPreview: 'A–Y (excluding motion letters J and Z)',
    datasetSize: 6000,
    splitSummary: '4,200 train / 900 val / 900 test (stratified)',
    accuracyLabel: '100.0% (held-out split)',
    macroF1Label: '1.000',
    avgLatencyMs: 3.22,
    dataNote:
      'Artifact metric from single-session stratified split; near-duplicate consecutive webcam frames can make random-split metrics optimistic.',
    perClassMetrics: [
      { label: 'A', precision: 1.0, recall: 1.0, f1: 1.0, support: 38 },
      { label: 'B', precision: 1.0, recall: 1.0, f1: 1.0, support: 37 },
      { label: 'C', precision: 1.0, recall: 1.0, f1: 1.0, support: 38 },
      { label: 'L', precision: 1.0, recall: 1.0, f1: 1.0, support: 37 },
    ],
    trainingEpochs: [
      { epoch: 1, trainLoss: 0.42, valLoss: 0.19, valAccuracy: 0.94 },
      { epoch: 2, trainLoss: 0.12, valLoss: 0.06, valAccuracy: 0.99 },
      { epoch: 3, trainLoss: 0.03, valLoss: 0.01, valAccuracy: 1.0 },
    ],
  },
  {
    id: 'dynamic-lstm',
    name: 'Dynamic ASL Sequence Classifier',
    architecture: 'Masking(0.0) → LSTM(64) → Dropout(0.3) → LSTM(32) → Dense(32) → Softmax',
    artifactPath: 'models/dynamic_sign_model.keras',
    inputShape: '(45, 63) post-padded landmark sequence',
    classesCount: 3,
    classesPreview: 'HELLO, NO_SIGN, THANK_YOU',
    datasetSize: 82,
    splitSummary: '57 train / 12 val / 13 test (recording-level split)',
    accuracyLabel: '92.31% (13 held-out recordings)',
    macroF1Label: '0.903',
    avgLatencyMs: 9.02,
    dataNote:
      'Trained on 82 samples across 2 sessions (each class currently appears in 1 session). Multi-session collection is needed before cross-session generalization claims.',
    perClassMetrics: [
      { label: 'HELLO', precision: 1.0, recall: 1.0, f1: 1.0, support: 5 },
      { label: 'NO_SIGN', precision: 1.0, recall: 0.67, f1: 0.8, support: 3 },
      { label: 'THANK_YOU', precision: 0.83, recall: 1.0, f1: 0.91, support: 5 },
    ],
    trainingEpochs: [
      { epoch: 1, trainLoss: 0.927, valLoss: 0.694, valAccuracy: 0.75 },
      { epoch: 2, trainLoss: 0.625, valLoss: 0.512, valAccuracy: 0.917 },
      { epoch: 3, trainLoss: 0.474, valLoss: 0.426, valAccuracy: 0.917 },
      { epoch: 4, trainLoss: 0.359, valLoss: 0.381, valAccuracy: 0.917 },
      { epoch: 5, trainLoss: 0.264, valLoss: 0.363, valAccuracy: 0.917 },
      { epoch: 6, trainLoss: 0.195, valLoss: 0.361, valAccuracy: 0.917 },
    ],
  },
];

export const SAMPLE_ANALYTICS_SERIES = [
  { label: 'HELLO', count: 14, avgConfidence: 0.92 },
  { label: 'THANK YOU', count: 11, avgConfidence: 0.95 },
  { label: 'Static Letters (A–Y)', count: 38, avgConfidence: 0.96 },
  { label: 'Uncertain (Filtered)', count: 6, avgConfidence: 0.46 },
  { label: 'NO_SIGN (Suppressed)', count: 19, avgConfidence: 0.64 },
];

export const SAMPLE_LATENCY_BREAKDOWN = [
  { stage: 'Webcam Capture + Flip', ms: 14.2 },
  { stage: 'MediaPipe HandLandmarker (CPU)', ms: 33.1 },
  { stage: 'Static SVM Inference', ms: 3.22 },
  { stage: 'Dynamic LSTM Inference (@tf.function)', ms: 9.02 },
];

export const INITIAL_HISTORY: HistoryEntry[] = [
  {
    id: 'hist-1',
    timestamp: '14:52:10',
    sign: 'HELLO',
    mode: 'AUTO',
    pipeline: 'DYNAMIC',
    confidence: 0.919,
    spoken: true,
  },
  {
    id: 'hist-2',
    timestamp: '14:52:18',
    sign: 'H',
    mode: 'STATIC',
    pipeline: 'STATIC',
    confidence: 0.964,
    spoken: false,
  },
  {
    id: 'hist-3',
    timestamp: '14:52:21',
    sign: 'I',
    mode: 'STATIC',
    pipeline: 'STATIC',
    confidence: 0.948,
    spoken: false,
  },
  {
    id: 'hist-4',
    timestamp: '14:52:29',
    sign: 'THANK YOU',
    mode: 'AUTO',
    pipeline: 'DYNAMIC',
    confidence: 0.97,
    spoken: true,
  },
];

export const DEFAULT_SETTINGS: SignSenseSettings = {
  defaultMode: 'AUTO',
  cameraIndex: 0,
  staticConfidenceThreshold: 0.6,
  dynamicConfidenceThreshold: 0.65,
  staticSmoothingWindow: 8,
  dynamicSmoothingWindow: 5,
  duplicateCooldownSeconds: 1.5,
  motionEnterThreshold: 0.025,
  motionExitThreshold: 0.012,
  dynamicInferenceIntervalMs: 200,
  autoSpeak: false,
  speechRate: 0,
  mirrorCamera: true,
};
