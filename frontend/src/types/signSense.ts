export type PageId =
  | 'overview'
  | 'live'
  | 'dataset'
  | 'training'
  | 'analytics'
  | 'history'
  | 'settings';

export type RecognitionMode = 'AUTO' | 'STATIC' | 'DYNAMIC';

export type ActivePipeline = 'STATIC' | 'DYNAMIC';

export type BadgeTone = 'neutral' | 'accent' | 'green' | 'amber' | 'red';

export interface PredictionSample {
  id: string;
  label: string;
  displayLabel: string;
  pipeline: ActivePipeline;
  confidence: number;
  isUncertain?: boolean;
  isBackground?: boolean;
  latencyMs: number;
}

export interface DatasetClassStat {
  label: string;
  samples: number;
  target: number;
  sessions: number;
  category: 'static' | 'dynamic';
}

export interface ModelArtifactSummary {
  id: 'static-svm' | 'dynamic-lstm';
  name: string;
  architecture: string;
  artifactPath: string;
  inputShape: string;
  classesCount: number;
  classesPreview: string;
  datasetSize: number;
  splitSummary: string;
  accuracyLabel: string;
  macroF1Label: string;
  avgLatencyMs: number;
  dataNote: string;
  perClassMetrics: Array<{
    label: string;
    precision: number;
    recall: number;
    f1: number;
    support: number;
  }>;
  trainingEpochs: Array<{
    epoch: number;
    trainLoss: number;
    valLoss: number;
    valAccuracy: number;
  }>;
}

export interface HistoryEntry {
  id: string;
  timestamp: string;
  sign: string;
  mode: RecognitionMode;
  pipeline: ActivePipeline;
  confidence: number | null;
  spoken: boolean;
}

export interface SignSenseSettings {
  defaultMode: RecognitionMode;
  cameraIndex: number;
  staticConfidenceThreshold: number;
  dynamicConfidenceThreshold: number;
  staticSmoothingWindow: number;
  dynamicSmoothingWindow: number;
  duplicateCooldownSeconds: number;
  motionEnterThreshold: number;
  motionExitThreshold: number;
  dynamicInferenceIntervalMs: number;
  autoSpeak: boolean;
  speechRate: number;
  mirrorCamera: boolean;
}
