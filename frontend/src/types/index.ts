export type CameraStatus = 'off' | 'starting' | 'ready' | 'error'
export type CameraMode = 'browser' | 'local_opencv'
export type SocketStatus = 'connecting' | 'open' | 'closed'

export interface TopPrediction { label: string; confidence: number }
export interface HandOut { mediapipe_label: string; slot: string; points: number[][] }

export interface RecognitionResult {
  type: 'result'
  frame_id: number
  timestamp_ms: number
  camera_mode: string
  hands_detected: number
  pose_detected: boolean
  hands: HandOut[]
  pose: number[][] | null
  buffer_frames: number
  buffer_span_ms: number
  window_ms: number
  expected_sequence_length: number
  ran_model: boolean
  raw_prediction: string | null
  confidence: number
  top3: TopPrediction[]
  threshold: number
  stability: number
  stability_required: number
  accepted_gesture: string | null
  rejection_reason: string | null
  inference_ms: number
  processing_ms: number
  frames_received: number
  frames_processed: number
  frames_dropped: number
  processing_fps: number
  model_loaded: boolean
  error?: string | null
  extra?: Record<string, unknown>
}

export interface ReadyMessage {
  type: 'ready'
  session_id: string
  model_loaded: boolean
  model_error: string | null
  classes: string[]
  sequence_length: number
  window_ms: number
  threshold: number
}

export interface GestureInfo {
  id: string
  official_label: string
  display_name: string
  class_index: number
  reference_video: string | null
  contact_sheet: string | null
  instructions: string[]
  reference_split: string | null
  source: string | null
}

export interface Health {
  status: string
  model_loaded: boolean
  model_error: string | null
  num_classes: number
  mediapipe_models_present: boolean
  active_sessions: number
  local_camera_active: boolean
  speech_fallback_available: boolean
}

export interface HistoryEntry { word: string; time: number }
